"""Scale or reach? Fully connectable (dense) substrates of 256, 512 and 1024 units against the
spatial 32 x 32 grid (1024 units, connections only within a radius), all at loop width 0.3 and
spread 0.05. If the spatial runs sit closer to criticality because they are larger, the dense
1024 runs should sit there too; if it is the limited reach, they should not.

    python -m experiments.self_organization.analyze_scale --root experiments/self_organization/results

Writes scale.md and scale.png into --root.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KEYS = [("sigma_hat", "σ̂"), ("sigma_struct", "w·入次数"), ("sigma_local_mean", "局所分岐"), ("alpha_size", "α_S"),
        ("ks_size", "KS"), ("silent", "無音"), ("size_max", "最大雪崩"), ("turnover_per_unit", "つなぎ替え")]
STIMS = ("rest", "random", "structured")


def groups(root):
    root = Path(root)
    out = {}
    for sub, label in (("phase_b", "dense 256"), ("dense_n512", "dense 512"), ("dense_n1024", "dense 1024")):
        for f in sorted((root / sub).glob("*/metrics.json")):
            m = json.loads(f.read_text(encoding="utf-8"))
            c = m["config"]
            if c.get("fixed_activity") or c["width"] != 0.3 or c["spread"] != 0.05 or "radius" in c:
                continue
            out.setdefault((label, c["stim"]), []).append(m)
    for f in sorted((root / "spatial").glob("*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        c = m["config"]
        if c["width"] != 0.3:
            continue
        out.setdefault((f"spatial r{c['radius']:g}", c["stim"]), []).append(m)
    return out


def mean(ms, k):
    v = [m.get(k) for m in ms]
    return float(np.nanmean([np.nan if x is None else x for x in v]))


def order(label):
    kind, x = label.split(" ")
    return (kind != "dense", float(x.lstrip("r")))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    args = p.parse_args(argv)
    g = groups(args.root)
    labels = sorted({k[0] for k in g}, key=order)
    lines = ["| 系 | 刺激 | 種 | " + " | ".join(t for _, t in KEYS) + " |", "|---|---|---|" + "---|" * len(KEYS)]
    for lab in labels:
        for s in STIMS:
            ms = g.get((lab, s))
            if ms:
                lines.append(f"| {lab} | {s} | {len(ms)} | " + " | ".join(f"{mean(ms, k):.3g}" for k, _ in KEYS) + " |")
    text = "\n".join(lines) + "\n"
    (Path(args.root) / "scale.md").write_text(text, encoding="utf-8")
    print(text)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"rest": "#8a8a8a", "random": "#2f6fb0", "structured": "#d0602a"}
    panels = [("sigma_hat", "measured branching σ̂"), ("ks_size", "KS distance to a power law"), ("alpha_size", "size exponent α_S")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.8))
    x = np.arange(len(labels))
    for ax, (k, title) in zip(axes, panels):
        for i, s in enumerate(STIMS):
            ys = [mean(g[(lab, s)], k) if (lab, s) in g else np.nan for lab in labels]
            ax.plot(x + (i - 1) * 0.12, ys, "o", ms=8, color=colors[s], label=s)
        ax.axvline(2.5, color="#bbbbbb", lw=1, ls="--")
        ax.set_xticks(x, [lab.replace(" ", "\n") for lab in labels], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.2, axis="y")
        if k == "sigma_hat":
            ax.axhline(1, color="#444444", lw=1)
        if k == "alpha_size":
            ax.axhline(1.5, color="#444444", lw=1)
            ax.text(x[-1], 1.5, " mean field", va="bottom", ha="right", fontsize=7)
            ax.axhline(1.27, color="#444444", lw=1, ls=":")
            ax.text(x[-1], 1.27, " 2D DP", va="bottom", ha="right", fontsize=7)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("dense (any pair may connect) vs spatial 32x32 grid (1024 units), loop width 0.3, mean of seeds", fontsize=9)
    fig.tight_layout()
    fig.savefig(Path(args.root) / "scale.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
