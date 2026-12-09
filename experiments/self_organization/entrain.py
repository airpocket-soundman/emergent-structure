"""What decides whether the stimulus period entrains the whole grid? Follow each run through its
growth: every --every steps, from the spikes of that window and the connections at its end,

  lock        chi-square / dof of the spikes over the phases of the stimulus cycle, per column
  chirality   direction of the connections in y, per range of columns (waves.RANGES)
  band_dir    boundary column: (forward - backward) / all, between the bands of the boundary groups
  period      of the total activity (autocorrelation peak) and its strength
  xdir        direction of the connections in x, per range of columns of the sender:
              (away from the boundary - towards it) / all connections that change column
  xprof       the same per column; rate_col the firing rate per column
  rate, in_degree, out0 (connections from the boundary column into the grid)

The runs use the same seeds and the same random sequence as waves.py, so at --steps = 200000 they
reach the same state as those runs.

    python -m experiments.self_organization.entrain --out experiments/self_organization/results/entrain \
        --windows 10 30 --seeds 0 1 2 3 4 5 6 7 8 9 --steps 400000 --jobs 20
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .spatial import SpatialConfig, SpatialSubstrate
from .waves import RANGES, connection_measures, locking_by_column, ratio, strongest_period


def x_profile(sub):
    """Per column of the sender: (away from the boundary - towards it) / connections that change
    the distance from the boundary (sub.dist; on the torus the shorter way round)."""
    side = sub.cfg.side
    dq, dp, xp = sub.dist[sub.post[sub.a]], sub.dist[sub.pre[sub.a]], sub.pre[sub.a] // side
    a = np.bincount(xp[dq > dp], minlength=side)
    b = np.bincount(xp[dq < dp], minlength=side)
    return [round(float(v), 3) for v in (a - b) / np.maximum(a + b, 1)]


def x_direction(sub):
    """As x_profile, per range of distances of the sender from the boundary (waves.RANGES)."""
    xq, xp = sub.dist[sub.post[sub.a]], sub.dist[sub.pre[sub.a]]
    return {f"{a}-{b}": ratio(((xp >= a) & (xp <= b) & (xq > xp)).sum(), ((xp >= a) & (xp <= b) & (xq < xp)).sum())
            for a, b in RANGES}


def track(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg, steps, every, path = job
    if Path(path).exists():
        return path
    sub = SpatialSubstrate(cfg)
    side = cfg.side
    period = cfg.n_groups * cfg.group_steps + cfg.pause_steps
    log = []
    for _ in range(steps // every):
        t0 = sub.t
        S = np.array([sub.step() for _ in range(every)]).reshape(every, side, side)
        chir, band = connection_measures(sub)
        p, ps = strongest_period(S.sum((1, 2)).astype(float))
        out0 = int((sub.a & (sub.pre // side == 0) & (sub.post // side >= 1)).sum())
        log.append({"t": sub.t, "lock": locking_by_column(S, period, t0, side), "chirality": chir, "band_dir": band, "xdir": x_direction(sub), "xprof": x_profile(sub),
                    "rate_col": [round(float(v), 5) for v in S.mean((0, 2))],
                    "period": p, "period_strength": ps, "rate": float(S.mean()),
                    "in_degree": float(sub.a.sum() / cfg.n), "out0": out0})
    Path(path).write_text(json.dumps({"config": cfg.to_dict(), "log": log}), encoding="utf-8")
    return path


def entrained(log, col=20, thr=5.0, last=5):
    """Entrained at the end: locking at column `col` above `thr` in most of the last windows."""
    return np.mean([w["lock"][col] > thr for w in log[-last:]]) > 0.5


def figure(rs, out, lock_col=20):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("lock20", f"locking at column {lock_col}", True), ("lock1", "locking at column 1", True),
              ("x15", "columns 1-5: connections away from the boundary - towards it", False),
              ("x615", "columns 6-15: connections away from the boundary - towards it", False),
              ("chir", "interior (columns 6-15): direction of the connections in y", False),
              ("period", "period of the total activity (steps)", False)]
    get = {"lock20": lambda w: w["lock"][lock_col], "lock1": lambda w: w["lock"][1], "chir": lambda w: w["chirality"]["6-15"],
           "band0": lambda w: w["band_dir"]["0-0"],
           "x15": lambda w: w["xdir"]["1-5"], "x615": lambda w: w["xdir"]["6-15"], "out0": lambda w: w["out0"],
           "period": lambda w: w["period"] if w["period_strength"] > 0.1 else np.nan}
    wins = sorted({r["config"]["hebb_window"] for r in rs})
    fig, axes = plt.subplots(len(panels), len(wins), figsize=(6.2 * len(wins), 2.3 * len(panels)), squeeze=False, sharex=True)
    for c, win in enumerate(wins):
        for r in rs:
            if r["config"]["hebb_window"] != win:
                continue
            ent = entrained(r["log"], col=lock_col)
            t = [w["t"] / 1e3 for w in r["log"]]
            for k, (key, title, logy) in enumerate(panels):
                ax = axes[k, c]
                ax.plot(t, [get[key](w) for w in r["log"]], "-", lw=1.4 if ent else 0.9,
                        color="#d0602a" if ent else "#7f7f7f", alpha=0.9 if ent else 0.6)
                ax.set_title(f"window {win:g}: {title}", fontsize=8)
                if logy:
                    ax.set_yscale("log")
                if key == "period":
                    for m in range(1, 7):
                        ax.axhline(60 * m, color="#bbbbbb", lw=0.8, ls=":")
                ax.grid(alpha=0.2)
        axes[-1, c].set_xlabel("step (x1000)", fontsize=8)
    fig.suptitle(f"{rs[0]['config']['stim']} stimulus, one line per seed; orange: entrained at the end (locking at column {lock_col} > 5)", fontsize=9)
    fig.tight_layout()
    fig.savefig(Path(out) / "entrain.png", dpi=100)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--stim", default="structured")
    p.add_argument("--windows", nargs="+", type=float, default=[30.0])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--steps", type=int, default=400_000)
    p.add_argument("--every", type=int, default=10_000)
    p.add_argument("--radius", type=float, default=3.0)
    p.add_argument("--periodic-x", action="store_true", help="the grid is a torus (no edge opposite the boundary)")
    p.add_argument("--lock-col", type=int, default=20, help="column whose locking decides 'entrained'")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(SpatialConfig(side=32, radius=args.radius, stim=args.stim, hebb_mode="diff", hebb_window=w, seed=s,
                           periodic_x=args.periodic_x),
             args.steps, args.every, out / f"{args.stim}_win{w:g}_s{s}.json") for w in args.windows for s in args.seeds]
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(args.jobs) as ex:
        list(ex.map(track, jobs))
    rs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(out.glob("*.json"))]
    figure(rs, out, args.lock_col)
    for r in rs:
        c, log = r["config"], r["log"]
        print(c["stim"], c["hebb_window"], c["seed"], "entrained" if entrained(log, col=args.lock_col) else "-",
              " ".join(f"{w['lock'][args.lock_col]:.0f}" for w in log))


if __name__ == "__main__":
    main()


def torus_state(xprof, thr=0.2):
    """listen | speak | rotate | other, from the x-direction profile of a torus run: mean over the
    columns 2-13 (one side of the boundary) and 19-30 (the other side), away from the boundary and
    the opposite column (both trivially one-way)."""
    side = len(xprof)
    a = float(np.mean(xprof[2:side // 2 - 2]))
    b = float(np.mean(xprof[side // 2 + 3:side - 1]))
    if a > thr and b > thr:
        return "listen"
    if a < -thr and b < -thr:
        return "speak"
    if (a > thr and b < -thr) or (a < -thr and b > thr):
        return "rotate"
    return "other"
