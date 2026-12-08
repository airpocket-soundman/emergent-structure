"""Run substrate v2 without a task and measure what it grows into.

    python -m experiments.self_organization.run --stim rest --out experiments/self_organization/results/pilot/rest_s0
    python -m experiments.self_organization.run sweep --root experiments/self_organization/results/pilot \
        --stims rest random structured --seeds 0 1 2 --jobs 12

A run grows for --grow steps from no connection at all, then keeps running for --measure steps
while the spikes are recorded (the rules stay on). metrics.json holds the activity (rate,
branching ratio, avalanche exponents), the structure (degrees, turnover) and both against the
hop distance from the boundary units; hysteresis.npz holds the drive and state of a sample of
connections at every plastic update during the measurement.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from . import measures as M
from .substrate import Config, Substrate

FIELDS = [f for f in Config.__dataclass_fields__]


def make(cfg):
    from .spatial import SpatialConfig, SpatialSubstrate

    return SpatialSubstrate(cfg) if isinstance(cfg, SpatialConfig) else Substrate(cfg)


def run_one(cfg: Config, grow: int, measure: int, out: Path, n_track: int = 40):
    from scipy import sparse

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sub = make(cfg)
    grow_log = []
    chunk = max(1, grow // 20)
    for _ in range(grow // chunk):
        a = sub.run(chunk, record=True)
        A = sub.A
        grow_log.append({"t": sub.t, "rate": float(a.mean() / cfg.n), "in_degree": float(A.sum(1).mean()),
                         "sigma_struct": float(cfg.w * A.sum(0).mean()), "sigma_hat": M.branching_ratio(a),
                         "silent": float(np.mean(a == 0))})
    on0, off0 = sub.n_on.copy(), sub.n_off.copy()
    rng = np.random.default_rng(cfg.seed + 7)
    # follow connections whose drive is near a threshold
    c, a_, th, may = sub.edges()
    cand = np.flatnonzero((np.abs(c - th) < 0.3) & may)
    track = np.sort(rng.choice(cand, min(n_track, len(cand)), replace=False)) if len(cand) else np.zeros(0, int)
    hist_c, hist_a = [], []
    t_start = sub.t
    idx, ptr = [], [0]
    for t in range(measure):
        s = sub.step()
        nz = np.flatnonzero(s)
        idx.append(nz)
        ptr.append(ptr[-1] + len(nz))
        if sub.t % cfg.plastic_every == 0 and len(track):
            c, a_, _, _ = sub.edges()
            hist_c.append(c[track].copy())
            hist_a.append(a_[track].copy())
    ind = np.concatenate(idx) if idx else np.zeros(0, int)
    spikes = sparse.csr_matrix((np.ones(len(ind), np.float32), ind, np.array(ptr)), shape=(measure, cfg.n))
    counts = np.diff(ptr)
    sizes, durs = M.avalanches(counts)
    a_s, a_d = M.powerlaw_mle(sizes), M.powerlaw_mle(durs)
    A = sub.A
    dist = M.hops_from(A, sub.boundary)
    switches = (sub.n_on - on0) + (sub.n_off - off0)  # per connection, during the measurement
    turnover_in = sub.per_post(switches) / (measure / 1e4)  # incoming switches per unit per 10^4 steps
    local_sigma = M.local_branching(spikes, A)
    rate = np.asarray(spikes.sum(0)).ravel() / measure
    period = cfg.n_groups * cfg.group_steps + cfg.pause_steps
    lock = M.phase_locking(spikes, period, t0=t_start)  # the random / rest runs are the chance level
    per_unit = {"rate": rate, "sigma_local": local_sigma, "turnover_in": turnover_in,
                "in_degree": A.sum(1).astype(float), "out_degree": A.sum(0).astype(float), "locking": lock}

    def profile(d):
        bd = M.by_distance(rate, d)
        res = {"units": {k: v[1] for k, v in bd.items()}}
        for name, v in per_unit.items():
            res[name] = {k: vv[0] for k, vv in M.by_distance(v, d).items()}
        return res

    m = {
        "config": cfg.to_dict(), "grow": grow, "measure": measure, "seconds": round(time.time() - t0, 1),
        "grow_log": grow_log,
        "rate": float(rate.mean()), "rate_cv_units": float(rate.std() / max(rate.mean(), 1e-12)),
        "silent": float(np.mean(counts == 0)),
        "sigma_hat": M.branching_ratio(counts), "sigma_struct": float(cfg.w * A.sum(0).mean()),
        "sigma_local_mean": float(np.nanmean(local_sigma)),
        "in_degree": float(A.sum(1).mean()), "density": float(A.mean()),
        "n_avalanches": int(len(sizes)), "size_max": int(sizes.max()) if len(sizes) else 0,
        "alpha_size": a_s, "alpha_duration": a_d,
        "ks_size": M.ks_distance(sizes, a_s), "ks_duration": M.ks_distance(durs, a_d),
        "turnover_per_unit": float(turnover_in.mean()),
        "unreachable": int((~np.isfinite(dist)).sum()),
        "max_hops": float(dist[np.isfinite(dist)].max()),
        "by_distance": profile(dist),
    }
    if hasattr(sub, "x"):
        m["by_column"] = profile(sub.x.astype(float))
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    _, _, th, _ = sub.edges()
    np.savez_compressed(out / "hysteresis.npz", c=np.array(hist_c), a=np.array(hist_a), track=sub.pairs(track),
                        theta_on=th[track])
    np.savez_compressed(out / "avalanches.npz", sizes=sizes, durations=durs, counts=counts[: min(measure, 20000)])
    np.savez_compressed(out / "structure.npz", post=np.nonzero(A)[0], pre=np.nonzero(A)[1], dist=dist,
                        **{k: v for k, v in per_unit.items()})
    return m


def _job(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg, grow, measure, out = job
    if (Path(out) / "metrics.json").exists():
        return json.loads((Path(out) / "metrics.json").read_text(encoding="utf-8"))
    return run_one(cfg, grow, measure, out)


def cfg_from(args, **over):
    kw = {f: getattr(args, f) for f in FIELDS if hasattr(args, f)}
    kw.update(over)
    side = kw.pop("side", 0) or getattr(args, "side", 0)
    if side:
        from .spatial import SpatialConfig

        kw.pop("n", None), kw.pop("n_in", None)
        return SpatialConfig(side=side, radius=kw.pop("radius", getattr(args, "radius", 3.0)), boundary_cols=args.boundary_cols, **kw)
    kw.pop("radius", None)
    return Config(**kw)


def add_config_args(p):
    for f, fld in Config.__dataclass_fields__.items():
        if f in ("seed", "stim", "width", "spread"):
            continue
        if fld.type in ("bool", bool):
            p.add_argument(f"--{f.replace('_', '-')}", dest=f, action="store_true")
        else:
            typ = {"int": int, "float": float, "str": str}.get(str(fld.type), float)
            p.add_argument(f"--{f.replace('_', '-')}", dest=f, type=typ, default=fld.default)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")
    one = sub.add_parser("one")
    sw = sub.add_parser("sweep", help="every combination of the listed values, in parallel")
    for q in (one, sw):
        add_config_args(q)
        q.add_argument("--grow", type=int, default=200_000)
        q.add_argument("--measure", type=int, default=200_000)
        q.add_argument("--side", type=int, default=0, help="> 0: units on a side x side grid (spatial.py)")
        q.add_argument("--boundary-cols", type=int, default=1)
    one.add_argument("--radius", type=float, default=3.0)
    sw.add_argument("--radii", nargs="+", type=float, default=[3.0], help="with --side: reach of a connection")
    one.add_argument("--stim", default="rest")
    one.add_argument("--width", type=float, default=0.3)
    one.add_argument("--spread", type=float, default=0.05)
    one.add_argument("--seed", type=int, default=0)
    one.add_argument("--out", required=True)
    sw.add_argument("--root", required=True)
    sw.add_argument("--stims", nargs="+", default=["rest"])
    sw.add_argument("--widths", nargs="+", type=float, default=[0.3])
    sw.add_argument("--spreads", nargs="+", type=float, default=[0.05])
    sw.add_argument("--seeds", nargs="+", type=int, default=[0])
    sw.add_argument("--jobs", type=int, default=1)
    args = p.parse_args(argv)
    if args.cmd == "sweep":
        jobs = []
        for stim in args.stims:
            for wd in args.widths:
                for sp in args.spreads:
                    for rad in (args.radii if args.side else [None]):
                        for seed in args.seeds:
                            geo = f"_side{args.side}_r{rad:g}" if args.side else ""
                            name = f"{stim}{'_fixed' if args.fixed_activity else ''}{geo}_w{wd:g}_sp{sp:g}_s{seed}"
                            over = dict(stim=stim, width=wd, spread=sp, seed=seed)
                            if args.side:
                                over["radius"] = rad
                            jobs.append((cfg_from(args, **over), args.grow, args.measure, Path(args.root) / name))
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.jobs) as ex:
            for (cfg, *_rest, out), m in zip(jobs, ex.map(_job, jobs)):
                print(f"{out.name}: rate {m['rate']:.4f} sigma {m['sigma_hat']:.3f} alpha_S {m['alpha_size']:.2f} "
                      f"ks {m['ks_size']:.3f} deg {m['in_degree']:.1f} hops {m['max_hops']:g} ({m['seconds']}s)", flush=True)
    else:
        args.cmd = "one"
        m = run_one(cfg_from(args), args.grow, args.measure, Path(args.out))
        print(json.dumps({k: v for k, v in m.items() if k not in ("config", "grow_log", "by_distance", "by_column")}, indent=1))


if __name__ == "__main__":
    main()
