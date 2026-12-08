"""Travelling waves of the spatial substrate (Hebb on the order, with a time window).

Grow a substrate, then record every spike for a while and measure, per run:
  chirality   of the connections: (to larger y - to smaller y) / all, per range of columns
  band_dir    of the connections that cross between the bands of neighbouring boundary groups:
              (forward - backward) / all (forward = group k to group k + 1, the stimulus order)
  flow        of the activity: spikes at (t, x, y) followed by spikes at (t + dt, x, y + dy),
              dt = 1..dt_max, |dy| <= dy_max, over chance; (to larger y - to smaller y) / all.
              Its sign says which way the waves run; nothing in it refers to the connections
  speed       rows per step of the strongest excess (dy / dt)
  locking     chi-square / dof of the spikes over the phases of the stimulus cycle, per column
  period      strongest period of the total activity between 10 and 400 steps

    python -m experiments.self_organization.waves --out experiments/self_organization/results/waves \
        --stims structured random --windows 30 --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 20

Every run is written to <out>/<name>.json; summary.md and waves.png are drawn from all of them
(rerunning skips the runs already written).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .spatial import SpatialConfig, SpatialSubstrate

RANGES = ((0, 0), (1, 5), (6, 15), (16, 31))


def ratio(f, b):
    return float((f - b) / (f + b)) if f + b else float("nan")


def connection_measures(sub):
    side, ng = sub.cfg.side, sub.cfg.n_groups
    post, pre = sub.post[sub.a], sub.pre[sub.a]
    xp = pre // side
    dy = ((post % side) - (pre % side) + side // 2) % side - side // 2
    d = ((post % side) * ng // side - (pre % side) * ng // side) % ng
    chir, band = {}, {}
    for a, b in RANGES:
        m = (xp >= a) & (xp <= b)
        chir[f"{a}-{b}"] = ratio((dy[m] > 0).sum(), (dy[m] < 0).sum())
        band[f"{a}-{b}"] = ratio((m & (d == 1)).sum(), (m & (d == ng - 1)).sum())
    return chir, band


def flow(S, side, dt_max=6, dy_max=4):
    """S: (T, x, y) spikes. Excess of later spikes dy rows away (periodic in y), per column range."""
    T = S.shape[0]
    F = np.fft.rfft(S.astype(np.float32), axis=2)
    out = {}
    for a, b in RANGES:
        f = F[:, a:b + 1]
        n = S[:, a:b + 1].sum(axis=(0, 2)).astype(float)
        exc = np.zeros((dt_max, 2 * dy_max + 1))
        for dt in range(1, dt_max + 1):
            # cc[x, dy] = sum_t sum_y S[t, x, y] S[t + dt, x, y + dy]
            cc = np.fft.irfft((np.conj(f[:-dt]) * f[dt:]).sum(0), n=side, axis=1)
            chance = n[:, None] ** 2 / (T * side)
            v = (cc - chance).sum(0)
            exc[dt - 1] = np.roll(v, dy_max)[: 2 * dy_max + 1]  # dy = -dy_max .. dy_max
        pos = np.clip(exc[:, dy_max + 1:], 0, None).sum()
        neg = np.clip(exc[:, :dy_max], 0, None).sum()
        i, j = np.unravel_index(np.argmax(np.abs(exc[:, np.r_[0:dy_max, dy_max + 1:2 * dy_max + 1]])), (dt_max, 2 * dy_max))
        dy = (j - dy_max) if j < dy_max else (j - dy_max + 1)
        out[f"{a}-{b}"] = {"flow": ratio(pos, neg), "speed": float(dy / (i + 1))}
    return out


def locking_by_column(S, period, t0, side):
    T = S.shape[0]
    ph = (np.arange(T) + t0) % period
    counts = np.zeros((period, side))
    np.add.at(counts, ph, S.sum(2))
    occ = np.bincount(ph, minlength=period)[:, None]
    tot = counts.sum(0)
    exp = occ / T * tot[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = ((counts - exp) ** 2 / exp).sum(0) / (period - 1)
    return [float(v) for v in chi]


def strongest_period(total, lo=10, hi=400):
    """First local peak (lo..hi steps) of the autocorrelation of the total activity that reaches 0.8 of
    the highest one (so a multiple of the period is not taken for the period), and the autocorrelation
    there (near 0 for noise)."""
    a = total - total.mean()
    n = len(a)
    ac = np.fft.irfft(np.abs(np.fft.rfft(a, 2 * n)) ** 2)[: hi + 2]
    ac = ac / ac[0]
    lags = np.arange(lo, hi + 1)
    peak = lags[(ac[lags] > ac[lags - 1]) & (ac[lags] >= ac[lags + 1]) & (ac[lags] > 0)]
    if not len(peak):
        return float("nan"), 0.0
    top = ac[peak].max()
    lag = peak[ac[peak] >= 0.8 * top][0]
    return float(lag), float(ac[lag])


def run(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg, grow, record, path = job
    if Path(path).exists():
        return path
    sub = SpatialSubstrate(cfg)
    sub.run(grow)
    t0 = sub.t
    S = np.array([sub.step() for _ in range(record)]).reshape(record, cfg.side, cfg.side)
    chir, band = connection_measures(sub)
    period = cfg.n_groups * cfg.group_steps + cfg.pause_steps
    res = {"config": cfg.to_dict(), "grow": grow, "record": record, "chirality": chir, "band_dir": band,
           "activity": flow(S, cfg.side), "locking": locking_by_column(S, period, t0, cfg.side),
           **dict(zip(("period", "period_strength"), strongest_period(S.sum((1, 2)).astype(float)))), "rate": float(S.mean())}
    Path(path).write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.save(Path(path).with_suffix(".npy"), np.packbits(S[:600], axis=2))  # first 600 steps, for rasters
    return path


def summarize(out):
    rs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(Path(out).glob("*.json"))]
    lines = ["| 刺激 | 窓 | 種 | 発火率 | 周期(自己相関) | " + " | ".join(f"接続の向き 列{k}" for k in ("0-0", "1-5", "6-15", "16-31"))
             + " | 帯の向き 列0 | 活動の流れ 列1-5 | 列16-31 | 速さ 列16-31 | 同期 列8 | 列20 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rs, key=lambda r: (r["config"]["stim"], r["config"]["hebb_window"], r["config"]["seed"])):
        c = r["config"]
        lines.append(f"| {c['stim']} | {c['hebb_window']:g} | {c['seed']} | {r['rate']:.4f} | {r['period']:.0f} ({r['period_strength']:.2f}) | "
                     + " | ".join(f"{r['chirality'][k]:+.2f}" for k in ("0-0", "1-5", "6-15", "16-31"))
                     + f" | {r['band_dir']['0-0']:+.2f} | {r['activity']['1-5']['flow']:+.2f} | {r['activity']['16-31']['flow']:+.2f}"
                     f" | {r['activity']['16-31']['speed']:+.2f} | {r['locking'][8]:.3g} | {r['locking'][20]:.3g} |")
    text = "\n".join(lines) + "\n"
    (Path(out) / "summary.md").write_text(text, encoding="utf-8")
    return rs, text


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--side", type=int, default=32)
    p.add_argument("--radius", type=float, default=3.0)
    p.add_argument("--stims", nargs="+", default=["structured", "random"])
    p.add_argument("--windows", nargs="+", type=float, default=[30.0])
    p.add_argument("--mode", default="diff")
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--grow", type=int, default=200_000)
    p.add_argument("--record", type=int, default=20_000)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(SpatialConfig(side=args.side, radius=args.radius, stim=s, hebb_mode=args.mode, hebb_window=w, seed=sd),
             args.grow, args.record, out / f"{s}_{args.mode}_win{w:g}_r{args.radius:g}_s{sd}.json")
            for s in args.stims for w in args.windows for sd in args.seeds]
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(args.jobs) as ex:
        list(ex.map(run, jobs))
    rs, text = summarize(out)
    figure(rs, out)
    print(text)



def figure(rs, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"random": "#2f6fb0", "structured": "#d0602a"}
    marks = {10.0: "o", 30.0: "s"}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for r in rs:
        c = r["config"]
        kw = dict(color=colors[c["stim"]], marker=marks.get(c["hebb_window"], "^"), ms=7, ls="", alpha=0.8)
        axes[0].plot(r["band_dir"]["0-0"], r["chirality"]["6-15"], **kw)
        axes[1].plot(r["chirality"]["6-15"], r["locking"][20], **kw)
        axes[2].plot(r["period"], r["locking"][20], **kw)
    axes[0].set_xlabel("boundary column: forward - backward (stimulus order)", fontsize=8)
    axes[0].set_ylabel("interior (columns 6-15): direction of the connections in y", fontsize=8)
    axes[1].set_xlabel("interior (columns 6-15): direction of the connections in y", fontsize=8)
    axes[1].set_ylabel("locking to the stimulus at column 20", fontsize=8)
    axes[2].set_xlabel("period of the total activity (steps; stimulus cycle = 60)", fontsize=8)
    for k in range(1, 7):
        axes[2].axvline(60 * k, color="#bbbbbb", lw=1, ls=":")
    for ax in axes[1:]:
        ax.set_yscale("log")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.axhline(0 if ax is axes[0] else 1, color="#444444", lw=0.8)
    axes[0].axvline(0, color="#444444", lw=0.8)
    from matplotlib.lines import Line2D

    axes[0].legend(handles=[Line2D([], [], color=colors[s], marker=marks[w], ls="", label=f"{s}, window {w:g}")
                            for s in colors for w in marks], fontsize=7, frameon=False)
    fig.suptitle("travelling waves, Hebb on the order with a time window, radius 3, one point per seed", fontsize=9)
    fig.tight_layout()
    fig.savefig(Path(out) / "waves.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
