"""When and where does the spatial substrate start to settle into structure? Record every unit of
the grid at regular intervals from the very first step, and draw it as an animation and as
space-time plots (time against the column, i.e. the distance from the boundary).

    python -m experiments.self_organization.timeline --out experiments/self_organization/results/timeline \
        --radii 2 3 8 --stims structured random --jobs 6

Per unit and per window of --every steps:
  stable    share of its incoming connections that have existed for at least --age-min steps
            (structure that has stopped changing; 0 when it has no connection)
  rewiring  connections into the unit that formed or broke during the window
  rate      spikes per step
  locking   chi-square / dof of its spikes over the phases of the stimulus cycle (phase bins of
            group_steps); about 1 when the firing ignores the stimulus
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from .spatial import SpatialConfig, SpatialSubstrate

QUANT = [("stable", "stable incoming connections", "viridis", (0, 1)),
         ("rewiring", "rewiring per window", "magma", None),
         ("rate", "firing rate", "cividis", None),
         ("locking", "locking to the stimulus (log10)", "RdPu", (0, 1.5))]


def record(cfg: SpatialConfig, steps: int, every: int, age_min: int):
    sub = SpatialSubstrate(cfg)
    n = cfg.n
    period = cfg.n_groups * cfg.group_steps + cfg.pause_steps
    n_bins = -(-period // cfg.group_steps)
    out = {k: [] for k, *_ in QUANT}
    out["degree"] = []
    times = []
    sw0 = sub.n_on + sub.n_off
    for w in range(steps // every):
        spikes = np.zeros(n)
        ph = np.zeros((n_bins, n))
        for _ in range(every):
            b = (sub.t % period) // cfg.group_steps
            s = sub.step()
            spikes += s
            ph[b] += s
        sw = sub.n_on + sub.n_off
        out["rewiring"].append(np.bincount(sub.post, weights=sw - sw0, minlength=n))
        sw0 = sw
        deg = np.bincount(sub.post, weights=sub.a, minlength=n)
        old = np.bincount(sub.post, weights=sub.a & (sub.age >= age_min), minlength=n)
        out["stable"].append(np.where(deg > 0, old / np.maximum(deg, 1), 0.0))
        out["degree"].append(deg)
        out["rate"].append(spikes / every)
        occ = np.bincount((np.arange(sub.t - every, sub.t) % period) // cfg.group_steps, minlength=n_bins)[:, None]
        expect = occ / every * spikes[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            chi = ((ph - expect) ** 2 / expect).sum(0) / (n_bins - 1)
        chi[spikes < 4 * n_bins] = np.nan
        out["locking"].append(chi)
        times.append(sub.t)
    return {"t": np.array(times), **{k: np.array(v, np.float32) for k, v in out.items()}}


def _job(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg, steps, every, age_min, path = job
    if Path(path).exists():
        return path
    rec = record(cfg, steps, every, age_min)
    np.savez_compressed(path, side=cfg.side, **rec)
    return path


def _lim(v, q=99):
    f = v[np.isfinite(v)]
    return (0, float(np.percentile(f, q))) if len(f) else (0, 1)


def draw(path, frames_every=1, fps=10):
    """space-time plots (png) and the grid animation (gif) of one recorded run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    z = np.load(path)
    side, t = int(z["side"]), z["t"]
    name = Path(path).stem
    grids = {}
    for k, *_ in QUANT:
        v = z[k].reshape(len(t), side, side)  # [time, x, y]
        grids[k] = np.log10(v) if k == "locking" else v
    lims = {k: (lim if lim else _lim(grids[k])) for k, _, _, lim in QUANT}

    # space-time: mean over the rows (y) of every column x
    fig, axes = plt.subplots(1, len(QUANT), figsize=(4.0 * len(QUANT), 4.2))
    for ax, (k, title, cmap, _) in zip(axes, QUANT):
        with np.errstate(all="ignore"):
            kymo = np.nanmean(grids[k], axis=2)
        im = ax.imshow(kymo, aspect="auto", origin="lower", cmap=cmap, vmin=lims[k][0], vmax=lims[k][1],
                       extent=(-0.5, side - 0.5, t[0] / 1e3, t[-1] / 1e3))
        ax.set_xlabel("column (0 = boundary)")
        ax.set_ylabel("step (x1000)")
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(name, fontsize=10)
    fig.tight_layout()
    fig.savefig(Path(path).with_name(name + "_spacetime.png"), dpi=100)
    plt.close(fig)

    # animation of the grid: x to the right (boundary on the left edge), y up
    fig, axes = plt.subplots(1, len(QUANT), figsize=(3.4 * len(QUANT), 3.6))
    ims = []
    for ax, (k, title, cmap, _) in zip(axes, QUANT):
        im = ax.imshow(grids[k][0].T, origin="lower", cmap=cmap, vmin=lims[k][0], vmax=lims[k][1], interpolation="nearest")
        ax.axvline(-0.5, color="#d0602a", lw=4)
        ax.set_title(title, fontsize=8)
        ax.set_xticks([0, side // 2, side - 1])
        ax.set_yticks([])
        ax.set_xlabel("column (0 = boundary, orange edge)", fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.75)
        ims.append(im)
    label = fig.suptitle("", fontsize=10)
    fig.tight_layout()
    idx = list(range(0, len(t), frames_every))

    def update(i):
        for im, (k, *_) in zip(ims, QUANT):
            im.set_data(grids[k][i].T)
        label.set_text(f"{name}   step {t[i]:,}")
        return ims

    FuncAnimation(fig, update, frames=idx, blit=False).save(Path(path).with_name(name + ".gif"),
                                                          writer=PillowWriter(fps=fps), dpi=70)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--side", type=int, default=32)
    p.add_argument("--radii", nargs="+", type=float, default=[3.0])
    p.add_argument("--stims", nargs="+", default=["structured"])
    p.add_argument("--width", type=float, default=0.3)
    p.add_argument("--spread", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=400_000)
    p.add_argument("--every", type=int, default=4000)
    p.add_argument("--age-min", type=int, default=20000)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(SpatialConfig(side=args.side, radius=r, stim=s, width=args.width, spread=args.spread, seed=args.seed),
             args.steps, args.every, args.age_min, out / f"{s}_r{r:g}_w{args.width:g}_s{args.seed}.npz")
            for r in args.radii for s in args.stims]
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(args.jobs) as ex:
        paths = list(ex.map(_job, jobs))
    with ProcessPoolExecutor(args.jobs) as ex:
        list(ex.map(draw, paths))
    for q in paths:
        print(q)


if __name__ == "__main__":
    main()
