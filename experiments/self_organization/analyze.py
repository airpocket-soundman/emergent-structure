"""Summarise a sweep of substrate v2 runs: phase maps over (width, spread) per stimulus, the
dependence on the distance from the boundary, and the hysteresis loops of single connections.

    python -m experiments.self_organization.analyze --root experiments/self_organization/results/phase_b

Writes summary.md (tables) and phase_map.png, by_distance.png, loops.png into --root.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

KEYS = ["rate", "silent", "sigma_hat", "sigma_struct", "alpha_size", "ks_size", "size_max", "in_degree",
        "turnover_per_unit", "unreachable"]


def load(root):
    runs = []
    for f in sorted(Path(root).glob("*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        m["dir"] = f.parent
        runs.append(m)
    return runs


def group(runs):
    g = defaultdict(list)
    for m in runs:
        c = m["config"]
        g[(c["stim"], c["fixed_activity"], c["width"], c["spread"])].append(m)
    return g


def mean(ms, k):
    v = np.array([m[k] for m in ms], float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def dist_profile(ms, key, max_d=4):
    """Mean over seeds of a by-distance profile; distances beyond max_d are pooled into max_d."""
    out = {}
    for d in range(max_d + 1):
        vals = []
        for m in ms:
            bd = m["by_distance"]
            ds = [k for k in bd[key] if (int(k) == d if d < max_d else int(k) >= d)]
            if ds:
                w = np.array([bd["units"][k] for k in ds], float)
                v = np.array([bd[key][k] for k in ds], float)
                ok = np.isfinite(v)
                if ok.any():
                    vals.append(float((v[ok] * w[ok]).sum() / w[ok].sum()))
        out[d] = float(np.mean(vals)) if vals else float("nan")
    return out


def table(g):
    lines = ["| 刺激 | 活動 | 幅 | ばらつき | 種 | 発火率 | 無音 | σ̂ | σ構造 | α_S | KS | 最大雪崩 | 入次数 | 張り替え | 届かない |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (stim, fixed, wd, sp), ms in sorted(g.items()):
        lines.append(f"| {stim} | {'固定' if fixed else '自由'} | {wd:g} | {sp:g} | {len(ms)} | {mean(ms, 'rate'):.4f} "
                     f"| {mean(ms, 'silent'):.2f} | {mean(ms, 'sigma_hat'):.2f} | {mean(ms, 'sigma_struct'):.2f} "
                     f"| {mean(ms, 'alpha_size'):.2f} | {mean(ms, 'ks_size'):.3f} | {mean(ms, 'size_max'):.0f} "
                     f"| {mean(ms, 'in_degree'):.1f} | {mean(ms, 'turnover_per_unit'):.2f} | {mean(ms, 'unreachable'):.0f} |")
    return "\n".join(lines)


def distance_table(g, keys=("units", "in_degree", "sigma_local", "turnover_in")):
    lines = ["| 刺激 | 幅 | ばらつき | 量 | 距離 0 | 1 | 2 | 3 | 4 以上 |", "|---|---|---|---|---|---|---|---|---|"]
    for (stim, fixed, wd, sp), ms in sorted(g.items()):
        if fixed or stim == "rest":
            continue
        for k in keys:
            if k == "units":
                prof = {d: np.mean([sum(v for kk, v in m["by_distance"]["units"].items()
                                        if (int(kk) == d if d < 4 else int(kk) >= d)) for m in ms]) for d in range(5)}
            else:
                prof = dist_profile(ms, k)
            lines.append(f"| {stim} | {wd:g} | {sp:g} | {k} | " + " | ".join(f"{prof[d]:.3g}" for d in range(5)) + " |")
    return "\n".join(lines)


def figures(g, root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stims = sorted({k[0] for k in g})
    widths = sorted({k[2] for k in g if not k[1]})
    spreads = sorted({k[3] for k in g if not k[1]})
    panels = [("sigma_hat", "branching ratio σ̂", "RdBu_r", (0.6, 1.4)), ("ks_size", "KS distance (size)", "viridis_r", (0, 0.4)),
              ("turnover_per_unit", "rewiring per unit per 1e4 steps", "viridis", None), ("in_degree", "in-degree", "viridis", None)]
    fig, axes = plt.subplots(len(panels), len(stims), figsize=(3.6 * len(stims), 2.9 * len(panels)), squeeze=False)
    for r, (k, title, cmap, lim) in enumerate(panels):
        for c, stim in enumerate(stims):
            M = np.full((len(spreads), len(widths)), np.nan)
            for i, sp in enumerate(spreads):
                for j, wd in enumerate(widths):
                    ms = g.get((stim, False, wd, sp))
                    if ms:
                        M[i, j] = mean(ms, k)
            ax = axes[r, c]
            kw = dict(vmin=lim[0], vmax=lim[1]) if lim else {}
            im = ax.imshow(M, origin="lower", cmap=cmap, aspect="auto", **kw)
            for i in range(len(spreads)):
                for j in range(len(widths)):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="black" if np.isnan(M[i, j]) else "white" if cmap.startswith("viridis") else "black")
            ax.set_xticks(range(len(widths)), [f"{w:g}" for w in widths])
            ax.set_yticks(range(len(spreads)), [f"{s:g}" for s in spreads])
            ax.set_xlabel("loop width")
            ax.set_ylabel("threshold spread")
            ax.set_title(f"{stim}: {title}", fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(Path(root) / "phase_map.png", dpi=110)
    plt.close(fig)

    # turnover and local branching by distance, one line per width (spread pooled)
    fig, axes = plt.subplots(2, len(stims), figsize=(3.8 * len(stims), 5.6), squeeze=False)
    for c, stim in enumerate(stims):
        for wd in widths:
            ms = [m for (s, f, w_, sp), v in g.items() if s == stim and not f and w_ == wd for m in v]
            if not ms:
                continue
            for r, k in enumerate(("turnover_in", "sigma_local")):
                prof = dist_profile(ms, k)
                axes[r, c].plot(list(prof), list(prof.values()), "o-", lw=2, ms=5, label=f"width {wd:g}")
        for r, k in enumerate(("rewiring into a unit / 1e4 steps", "local branching")):
            axes[r, c].set_title(f"{stim}: {k}", fontsize=9)
            axes[r, c].set_xlabel("hops from the boundary (4 = 4 or more)")
        axes[0, c].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(Path(root) / "by_distance.png", dpi=110)
    plt.close(fig)

    # hysteresis loops: drive c against the state of tracked connections, seed 0, spread 0.05
    fig, axes = plt.subplots(1, len(widths), figsize=(3.2 * len(widths), 3.0), squeeze=False)
    for j, wd in enumerate(widths):
        ms = [m for m in g.get(("random", False, wd, 0.05), []) if m["config"]["seed"] == 0]
        ax = axes[0, j]
        if ms:
            z = np.load(ms[0]["dir"] / "hysteresis.npz")
            c, a, th = z["c"], z["a"], z["theta_on"]
            n_sw = 0
            for q in range(c.shape[1]):
                if a[:, q].min() != a[:, q].max():
                    n_sw += 1
                    ax.plot(c[:, q] - th[q], a[:, q] + 0.02 * np.random.default_rng(q).standard_normal(len(a)),
                            ",", alpha=0.4)
            ax.set_title(f"width {wd:g}: {n_sw}/{c.shape[1]} switched", fontsize=9)
        ax.set_xlabel("drive − on-threshold")
        ax.set_ylabel("connected")
    fig.tight_layout()
    fig.savefig(Path(root) / "loops.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    args = p.parse_args(argv)
    g = group(load(args.root))
    text = "## 全体\n\n" + table(g) + "\n\n## 境界からの距離(刺激あり、種で平均)\n\n" + distance_table(g) + "\n"
    (Path(args.root) / "summary.md").write_text(text, encoding="utf-8")
    figures(g, args.root)
    print(text)


if __name__ == "__main__":
    main()
