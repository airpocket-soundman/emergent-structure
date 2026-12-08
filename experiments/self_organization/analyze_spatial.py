"""Profiles of the spatial runs against the distance from the boundary (H17), per reach (radius).

    python -m experiments.self_organization.analyze_spatial --root experiments/self_organization/results/spatial

The distance is the column x (0 = the boundary). Two curves decide whether there is a "shore"
(stable, yet still reached by the outside): the rewiring of incoming connections (stability) and
the locking of the firing to the phase of the structured stimulus (reach of the outside signal;
the same measure under random input or at rest is its chance level). Writes spatial.md and
spatial_profiles.png, spatial_width.png into --root.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

QUANT = [("turnover_in", "rewiring into a unit / 1e4 steps"), ("locking", "locking to the stimulus phase (1 = none)"),
         ("sigma_local", "local branching"), ("in_degree", "in-degree"), ("rate", "rate")]


def load(root):
    g = defaultdict(list)
    for f in sorted(Path(root).glob("*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        c = m["config"]
        g[(c["radius"], c["stim"], c["width"])].append(m)
    return g


def prof(ms, key, by="by_column"):
    """Mean over seeds, per distance; a distance missing in a seed is left out of that mean."""
    ds = sorted({int(d) for m in ms for d in m[by][key]})
    out = {}
    for d in ds:
        v = [m[by][key].get(str(d), np.nan) for m in ms]
        v = np.array([np.nan if x is None else x for x in v], float)
        out[d] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
    return out


def mean(ms, k):
    return float(np.nanmean([m[k] for m in ms]))


def shore(g, radius, width, factor=1.5):
    """Columns where the structured stimulus still locks the firing (above `factor` x the random
    run's locking at that column) and the rewiring is below its value at the boundary column."""
    st, rnd = g.get((radius, "structured", width)), g.get((radius, "random", width))
    if not st or not rnd:
        return None
    lk, lk0, tv = prof(st, "locking"), prof(rnd, "locking"), prof(st, "turnover_in")
    reach = [d for d in lk if np.isfinite(lk[d]) and lk[d] > factor * lk0.get(d, np.nan)]
    return {"reach": max(reach) if reach else -1, "locking": lk, "chance": lk0, "turnover": tv}


def table(g):
    lines = ["| 半径 | 刺激 | 幅 | 種 | 届く相手 | 発火率 | 無音 | σ̂ | α_S | KS | 入次数 | 最大段数 | つなぎ替え |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    from .spatial import allowed_pairs

    for (rad, stim, wd), ms in sorted(g.items()):
        side = ms[0]["config"]["side"]
        k = len(allowed_pairs(side, rad)[0]) / side ** 2
        lines.append(f"| {rad:g} | {stim} | {wd:g} | {len(ms)} | {k:.0f} | {mean(ms, 'rate'):.4f} | {mean(ms, 'silent'):.2f} "
                     f"| {mean(ms, 'sigma_hat'):.3f} | {mean(ms, 'alpha_size'):.2f} | {mean(ms, 'ks_size'):.3f} "
                     f"| {mean(ms, 'in_degree'):.1f} | {mean(ms, 'max_hops'):.1f} | {mean(ms, 'turnover_per_unit'):.3f} |")
    return "\n".join(lines)


def profile_table(g, width, cols=(0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 31)):
    lines = ["| 半径 | 刺激 | 量 | " + " | ".join(f"x={c}" for c in cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for rad in sorted({k[0] for k in g}):
        for stim in ("rest", "random", "structured"):
            ms = g.get((rad, stim, width))
            if not ms:
                continue
            for key, _ in QUANT:
                p = prof(ms, key)
                lines.append(f"| {rad:g} | {stim} | {key} | " + " | ".join(f"{p.get(c, np.nan):.3g}" for c in cols) + " |")
    return "\n".join(lines)


def figures(g, root, width=0.3):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    radii = sorted({k[0] for k in g})
    colors = {"rest": "#8a8a8a", "random": "#2f6fb0", "structured": "#d0602a"}
    fig, axes = plt.subplots(len(QUANT), len(radii), figsize=(3.6 * len(radii), 2.6 * len(QUANT)), squeeze=False)
    for c, rad in enumerate(radii):
        for r, (key, title) in enumerate(QUANT):
            ax = axes[r, c]
            for stim, col in colors.items():
                ms = g.get((rad, stim, width))
                if ms:
                    p = prof(ms, key)
                    ax.plot(list(p), list(p.values()), "-", color=col, lw=2, label=stim)
            if key == "locking":
                ax.set_yscale("log")
            ax.set_title(f"radius {rad:g}: {title}", fontsize=8)
            ax.set_xlabel("column (0 = boundary)", fontsize=8)
            ax.grid(alpha=0.2)
        axes[0, c].legend(fontsize=7, frameon=False)
    fig.suptitle(f"loop width {width:g}, mean of seeds", fontsize=9)
    fig.tight_layout()
    fig.savefig(Path(root) / "spatial_profiles.png", dpi=110)
    plt.close(fig)

    widths = sorted({k[2] for k in g})
    fig, axes = plt.subplots(2, len(radii), figsize=(3.6 * len(radii), 5.2), squeeze=False)
    for c, rad in enumerate(radii):
        for wd in widths:
            ms = g.get((rad, "structured", wd))
            if not ms:
                continue
            for r, key in enumerate(("turnover_in", "locking")):
                p = prof(ms, key)
                axes[r, c].plot(list(p), list(p.values()), "-", lw=2, label=f"width {wd:g}")
        axes[1, c].set_yscale("log")
        axes[0, c].set_title(f"radius {rad:g}: rewiring (structured)", fontsize=8)
        axes[1, c].set_title(f"radius {rad:g}: locking (structured)", fontsize=8)
        for r in range(2):
            axes[r, c].set_xlabel("column (0 = boundary)", fontsize=8)
            axes[r, c].grid(alpha=0.2)
        axes[0, c].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(Path(root) / "spatial_width.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--width", type=float, default=0.3, help="loop width of the profile table and figure")
    args = p.parse_args(argv)
    g = load(args.root)
    lines = ["## 全体\n", table(g), f"\n## 列ごと(幅 {args.width:g}、種の平均)\n", profile_table(g, args.width),
             "\n## 外の信号が届く列(構造あり刺激の同期が、ランダムの 1.5 倍を超える最も遠い列)\n",
             "| 半径 | 幅 | 届く最遠の列 |", "|---|---|---|"]
    for rad in sorted({k[0] for k in g}):
        for wd in sorted({k[2] for k in g}):
            s = shore(g, rad, wd)
            if s:
                lines.append(f"| {rad:g} | {wd:g} | {s['reach']} |")
    text = "\n".join(lines) + "\n"
    (Path(args.root) / "spatial.md").write_text(text, encoding="utf-8")
    figures(g, args.root, args.width)
    print(text)


if __name__ == "__main__":
    main()
