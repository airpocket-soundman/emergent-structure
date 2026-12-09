"""When and how does the grid pick its flow direction (away from the boundary or towards it)?
Record the first steps of growth finely (every --every steps), with the same seeds and random
sequence as entrain.py, so each run ends in the same state as there.

Per window:
  xdir     connections from columns 1-5 (and 6-15): (away from the boundary - towards it) / all
  xflow    activity: spikes in column x at t followed by spikes in column x + d at t + dt
           (d = 1..3, dt = 1..4, x in 1..15), over chance; (away - towards) / all
  origin   bursts: mean column of the spikes in the first 3 steps of each burst (a step with at
           least burst_min spikes after at least 3 quiet steps), averaged over the window
  rate     per column
  formed   connections formed in the window, per column of the sender, split by direction

    python -m experiments.self_organization.onset --out experiments/self_organization/results/onset \
        --stims structured random --seeds 0 1 2 3 4 5 6 7 8 9 --steps 80000 --every 1000 --jobs 20
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .entrain import x_direction
from .spatial import SpatialConfig, SpatialSubstrate


def ratio(f, b):
    return float((f - b) / (f + b)) if f + b > 0 else float("nan")


def x_flow(C, lo=1, hi=15, dmax=3, dtmax=4):
    """C: (T, side) spikes per column. Excess co-occurrence over chance, away vs towards the boundary."""
    T = len(C)
    m = C.mean(0)
    away = towards = 0.0
    for dt in range(1, dtmax + 1):
        a, b = C[:-dt], C[dt:]
        for d in range(1, dmax + 1):
            xs = np.arange(lo, hi + 1)
            away += max(((a[:, xs] * b[:, xs + d]).mean(0) - m[xs] * m[xs + d]).sum(), 0)
            towards += max(((a[:, xs] * b[:, xs - d]).mean(0) - m[xs] * m[xs - d]).sum(), 0)
    return ratio(away, towards)


def burst_origin(C, burst_min, quiet=3, head=3):
    tot = C.sum(1)
    cols = np.arange(C.shape[1])
    out = []
    t = quiet
    while t < len(tot) - head:
        if tot[t] >= burst_min and tot[t - quiet:t].max() < burst_min / 4:
            h = C[t:t + head].sum(0)
            out.append(float((h * cols).sum() / h.sum()))
            t += head
        t += 1
    return out


def follow(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg, steps, every, path = job
    if Path(path).exists():
        return path
    sub = SpatialSubstrate(cfg)
    side = cfg.side
    away = sub.post // side > sub.pre // side
    towards = sub.post // side < sub.pre // side
    log = []
    for _ in range(steps // every):
        on0 = sub.n_on.copy()
        S = np.array([sub.step() for _ in range(every)]).reshape(every, side, side)
        C = S.sum(2).astype(float)
        new = sub.n_on - on0 > 0
        xc = sub.pre // side
        org = burst_origin(C, burst_min=max(5, int(0.02 * cfg.n)))
        log.append({"t": sub.t, "xdir": x_direction(sub), "xflow": x_flow(C), "origin": org,
                    "rate": [float(v) for v in C.mean(0) / side],
                    "formed_away": np.bincount(xc[new & away], minlength=side).tolist(),
                    "formed_towards": np.bincount(xc[new & towards], minlength=side).tolist()})
    Path(path).write_text(json.dumps({"config": cfg.to_dict(), "log": log}), encoding="utf-8")
    return path


def kymographs(dirs, out, lock_col=20):
    """Per seed: direction of the connections in x, per column (horizontal) and time (vertical),
    from entrain.py runs that logged xprof. One row of panels per directory."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .entrain import entrained

    rows = [[json.loads(f.read_text(encoding="utf-8")) for f in sorted(Path(d).glob("*.json"))] for d in dirs]
    ncol = max(len(r) for r in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(1.75 * ncol, 3.1 * len(rows)), squeeze=False, sharey=True)
    for i, rs in enumerate(rows):
        for j, r in enumerate(sorted(rs, key=lambda r: r["config"]["seed"])):
            ax = axes[i, j]
            log = r["log"]
            img = np.array([w["xprof"] for w in log])
            t = [w["t"] / 1e3 for w in log]
            im = ax.imshow(img, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-1, vmax=1,
                           extent=(-0.5, img.shape[1] - 0.5, t[0], t[-1]))
            c = r["config"]
            mark = "  entrained" if entrained(log, col=lock_col) else ""
            ax.set_title(f"{c['stim']} s{c['seed']}{mark}", fontsize=7)
            ax.set_xlabel("column", fontsize=7)
            ax.tick_params(labelsize=6)
        axes[i, 0].set_ylabel("step (x1000)", fontsize=7)
    fig.colorbar(im, ax=axes, shrink=0.6, label="connections away from the boundary - towards it")
    fig.suptitle("direction of the connections in x (red: away from the boundary, blue: towards it), per column and time", fontsize=9)
    fig.savefig(Path(out), dpi=100, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--stims", nargs="+", default=["structured", "random"])
    p.add_argument("--window", type=float, default=30.0)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--steps", type=int, default=80_000)
    p.add_argument("--every", type=int, default=1000)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(SpatialConfig(side=32, radius=3.0, stim=st, hebb_mode="diff", hebb_window=args.window, seed=s),
             args.steps, args.every, out / f"{st}_win{args.window:g}_s{s}.json") for st in args.stims for s in args.seeds]
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(args.jobs) as ex:
        for q in ex.map(follow, jobs):
            print(q)


if __name__ == "__main__":
    main()
