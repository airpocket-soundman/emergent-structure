"""Was the order of the structured stimulus written into the connections?

The structured stimulus drives the boundary groups 0, 1, 2, 3 in turn (then a pause), so group
k fires just before group k + 1. Hebb drives a connection j -> i up when j fires just before i,
so if the order is written into the network, connections should run "forward" (from the part
driven by group k to the part driven by group k + 1) more often than backward. Nothing in the
rules refers to the groups or their order; the rest and random runs are the comparison groups
(no order to learn: the asymmetry should be about 0).

Spatial runs: the boundary is column 0, and group k is the band of rows y in [k * side / 4,
(k + 1) * side / 4) (rows are periodic, so band 3 borders band 0 as well). For every connection
whose two ends lie in bands that are neighbours in the cycle, forward = band(post) = band(pre)
+ 1 (mod 4), backward = band(post) = band(pre) - 1. The two directions are symmetric in space,
so only the timing of the stimulus can tell them apart. Reported per column of the presynaptic
unit: (forward - backward) / (forward + backward).

Dense runs (no space): paths of 1 and 2 connections from the boundary units of group k to those
of group k + 1, against those to group k - 1.

    python -m experiments.self_organization.analyze_order --root experiments/self_organization/results

Writes order.md and order.png into --root.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

STIMS = ("rest", "random", "structured")


def spatial_asym(z, side, n_groups=4):
    post, pre = z["post"], z["pre"]
    xp, yp = pre // side, pre % side
    bp, bq = yp * n_groups // side, (post % side) * n_groups // side
    d = (bq - bp) % n_groups
    fwd = np.bincount(xp[d == 1], minlength=side).astype(float)
    bwd = np.bincount(xp[d == n_groups - 1], minlength=side).astype(float)
    return fwd, bwd


def spatial_cross(z, side, n_groups=4):
    """Per column of the sender: share of its outgoing connections that end in another band."""
    post, pre = z["post"], z["pre"]
    xp = pre // side
    cross = (pre % side) * n_groups // side != (post % side) * n_groups // side
    return np.bincount(xp[cross], minlength=side) / np.maximum(np.bincount(xp, minlength=side), 1)


def dense_asym(z, n, n_in, n_groups=4):
    A = np.zeros((n, n), np.int64)
    A[z["post"], z["pre"]] = 1  # A[i, j]: j -> i
    groups = np.array_split(np.arange(n_in), n_groups)
    out = {}
    for hops, M in ((1, A), (2, A @ A)):
        f = b = 0
        for k, g in enumerate(groups):
            src = M[:, g].sum(1)  # paths from group k to each unit
            f += src[groups[(k + 1) % n_groups]].sum()
            b += src[groups[(k - 1) % n_groups]].sum()
        out[hops] = (float(f), float(b))
    inb = A[:n_in, :n_in]  # connections among the boundary units
    lab = np.repeat(np.arange(n_groups), [len(g) for g in groups])
    same = lab[:, None] == lab[None, :]
    out["within"], out["between"] = float(inb[same].sum()), float(inb[~same].sum())
    return out


def ratio(f, b):
    return (f - b) / (f + b) if f + b else np.nan


RANGES = ((0, 0), (1, 2), (3, 5), (6, 10), (11, 31))


def conditions(root):
    """One condition per subdirectory of root (spatial runs only): share of connections into
    another band and direction across bands, per range of sender columns, and the locking."""
    rows = []
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        runs = []
        for f in sorted(d.glob("*/structure.npz")):
            m = json.loads((f.parent / "metrics.json").read_text(encoding="utf-8"))
            c = m["config"]
            z = np.load(f)
            fw, bw = spatial_asym(z, c["side"], c["n_groups"])
            key = set(zip(z["post"].tolist(), z["pre"].tolist()))
            recip = np.mean([(j, i) in key for i, j in key]) if key else np.nan
            runs.append((c, spatial_cross(z, c["side"], c["n_groups"]), fw, bw, m["by_column"]["locking"], recip, m))
        if runs:
            rows.append((d.name, runs))
    head = " | ".join(f"x={a}" if a == b else f"x={a}〜{b}" for a, b in RANGES)
    lines = [f"| 条件 | 刺激 | 群の長さ | Hebb | 形 / 目盛り / 窓 | 種 | 発火率 | σ̂ | つなぎ替え | 双方向 | 別の帯へ: {head} | 向き: {head} | 同期: {head} |",
             "|---|---|---|---|---|---|---|---|---|---|" + "---|" * (3 * len(RANGES))]
    for name, runs in rows:
        c = runs[0][0]
        cross = [np.mean([r[1][a:b + 1].mean() for r in runs]) for a, b in RANGES]
        dirn = [ratio(sum(r[2][a:b + 1].sum() for r in runs), sum(r[3][a:b + 1].sum() for r in runs)) for a, b in RANGES]
        lock = [np.nanmean([np.nanmean([np.nan if r[4].get(str(x)) is None else r[4][str(x)] for x in range(a, b + 1)])
                            for r in runs]) for a, b in RANGES]
        g = lambda k: np.nanmean([r[6][k] for r in runs])
        lines.append(f"| {name} | {c['stim']} | {c['group_steps']} | {c['eta_hebb']:g} | {c.get('hebb_mode', 'ratio')} / "
                     f"{c.get('hebb_scale', 1):g} / {c.get('hebb_window', 0):g} | {len(runs)} | {g('rate'):.4f} | {g('sigma_hat'):.3f} "
                     f"| {g('turnover_per_unit'):.3f} | {np.mean([r[5] for r in runs]):.3f} | "
                     + " | ".join(f"{v:.3f}" for v in cross) + " | " + " | ".join(f"{v:+.2f}" for v in dirn)
                     + " | " + " | ".join(f"{v:.2g}" for v in lock) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--conditions", action="store_true", help="root holds one subdirectory per condition (spatial)")
    args = p.parse_args(argv)
    root = Path(args.root)
    if args.conditions:
        text = conditions(root)
        (root / "order_conditions.md").write_text(text, encoding="utf-8")
        print(text)
        return

    sp = defaultdict(list)  # (radius, stim) -> list of (fwd, bwd) per column
    cr = defaultdict(list)  # (radius, stim) -> share of connections into another band, per column
    for f in sorted((root / "spatial").glob("*/structure.npz")):
        c = json.loads((f.parent / "metrics.json").read_text(encoding="utf-8"))["config"]
        if c["width"] != 0.3 or c["side"] % c["n_groups"]:
            continue
        sp[(c["radius"], c["stim"])].append(spatial_asym(np.load(f), c["side"], c["n_groups"]))
        cr[(c["radius"], c["stim"])].append(spatial_cross(np.load(f), c["side"], c["n_groups"]))

    de = defaultdict(list)
    for sub in ("phase_b", "dense_n512", "dense_n1024"):
        for f in sorted((root / sub).glob("*/structure.npz")):
            c = json.loads((f.parent / "metrics.json").read_text(encoding="utf-8"))["config"]
            if c.get("fixed_activity") or c["width"] != 0.3 or c["spread"] != 0.05:
                continue
            de[(c["n"], c["stim"])].append(dense_asym(np.load(f), c["n"], c["n_in"], c["n_groups"]))

    cols = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 31)
    lines = ["## 空間版:群の帯をまたぐ接続の向きの偏り (前向き − 後ろ向き) / 合計、送り手の列ごと\n",
             "種ごとの値の平均(括弧内は種の間の最小〜最大)。列 0 が境界。\n",
             "| 半径 | 刺激 | 全体 | " + " | ".join(f"x={c}" for c in cols) + " |",
             "|---|---|---|" + "---|" * len(cols)]
    prof = {}
    for (rad, stim), runs in sorted(sp.items()):
        per_seed = np.array([[ratio(f[x], b[x]) for x in range(len(f))] for f, b in runs])
        total = [ratio(f.sum(), b.sum()) for f, b in runs]
        prof[(rad, stim)] = per_seed
        m = np.nanmean(per_seed, 0)
        lines.append(f"| {rad:g} | {stim} | {np.mean(total):+.3f} ({min(total):+.2f}〜{max(total):+.2f}) | "
                     + " | ".join(f"{m[c]:+.2f}" for c in cols) + " |")
    lines += ["\n## 空間版:送り手の列ごとの、別の群の帯へ向かう接続の割合(種の平均)\n",
              "| 半径 | 刺激 | " + " | ".join(f"x={c}" for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for (rad, stim), runs in sorted(cr.items()):
        m = np.mean(runs, 0)
        lines.append(f"| {rad:g} | {stim} | " + " | ".join(f"{m[c]:.3f}" for c in cols) + " |")
    lines += ["\n## 全結合版:群 k の境界から群 k+1 への経路と群 k−1 への経路の偏り\n",
              "| 単位数 | 刺激 | 種 | 1 本(直接) | 2 本(内部を経由) | 本数 前 / 後(直接、種の合計) | 境界どうしの接続 同じ群 / 別の群 |",
              "|---|---|---|---|---|---|---|"]
    for (n, stim), runs in sorted(de.items()):
        r1 = [ratio(*r[1]) for r in runs]
        r2 = [ratio(*r[2]) for r in runs]
        lines.append(f"| {n} | {stim} | {len(runs)} | {np.nanmean(r1):+.3f} ({np.nanmin(r1):+.2f}〜{np.nanmax(r1):+.2f}) "
                     f"| {np.nanmean(r2):+.3f} ({np.nanmin(r2):+.2f}〜{np.nanmax(r2):+.2f}) "
                     f"| {sum(r[1][0] for r in runs):.0f} / {sum(r[1][1] for r in runs):.0f} "
                     f"| {sum(r['within'] for r in runs):.0f} / {sum(r['between'] for r in runs):.0f} |")
    text = "\n".join(lines) + "\n"
    (root / "order.md").write_text(text, encoding="utf-8")
    print(text)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"rest": "#8a8a8a", "random": "#2f6fb0", "structured": "#d0602a"}
    radii = sorted({k[0] for k in prof})
    fig, axes = plt.subplots(2, len(radii), figsize=(3.6 * len(radii), 6.2), squeeze=False, sharey="row")
    for c, rad in enumerate(radii):
        for stim, col in colors.items():
            for r, data in enumerate((prof, {k: np.array(v) for k, v in cr.items()})):
                if (rad, stim) not in data:
                    continue
                v = data[(rad, stim)]
                x = np.arange(v.shape[1])
                axes[r, c].plot(x, np.nanmean(v, 0), "-", color=col, lw=2, label=stim)
                axes[r, c].fill_between(x, np.nanmin(v, 0), np.nanmax(v, 0), color=col, alpha=0.15, lw=0)
        axes[0, c].axhline(0, color="#444444", lw=1)
        axes[0, c].set_title(f"radius {rad:g}: direction across bands", fontsize=9)
        axes[1, c].set_title(f"radius {rad:g}: share of connections into another band", fontsize=9)
        for r in range(2):
            axes[r, c].set_xlabel("column of the sender (0 = boundary)", fontsize=8)
            axes[r, c].grid(alpha=0.2)
    axes[0, 0].set_ylabel("(forward - backward) / total", fontsize=8)
    axes[1, 0].set_ylabel("share", fontsize=8)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("band = rows of boundary group k; lines: mean of seeds, shade: min to max", fontsize=9)
    fig.tight_layout()
    fig.savefig(root / "order.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
