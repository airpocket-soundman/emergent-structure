"""Tables and a figure for the closed-loop runs (closed_loop.py).

    python -m experiments.self_organization.analyze_pong --root experiments/self_organization/results/pong

Per rule and feedback: the hit rate early in the game (first --early steps) and late (last --late
steps), its change within each run, and the branching ratio before and during the game.
DishBrain feedback is compared with each control by the Mann-Whitney U test on the late hit rate,
and the change within runs by the Wilcoxon signed-rank test. Writes pong.md and pong.png.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FEEDBACKS = ("dishbrain", "silent", "shuffled", "open_loop")


def rate(r, a, b):
    """Hit rate over the game steps [a, b) counted from the start of the game (from the event list)."""
    ev = np.load(Path(r["_path"]).with_suffix(".npy"))
    t0 = r["grow"]
    m = (ev[:, 0] >= t0 + a) & (ev[:, 0] < t0 + b)
    return float(ev[m, 1].mean()) if m.any() else float("nan")


def load(root):
    g = defaultdict(list)
    for f in sorted(Path(root).glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        r["_path"] = str(f)
        rule = "diff30" if r["config"]["hebb_mode"] == "diff" else "ratio"
        fb = r["game"]["feedback"] + ("+flip" if r["game"].get("flip") else "")
        g[(rule, fb)].append(r)
    return g


def main(argv=None):
    from scipy.stats import mannwhitneyu, wilcoxon

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--early", type=int, default=60_000)
    p.add_argument("--late", type=int, default=100_000)
    args = p.parse_args(argv)
    g = load(args.root)
    lines = ["| 規則 | フィードバック | 種 | 全体の当たり | 最初 | 最後 | 変化(種の平均) | 変化 > 0 の種 | p(変化、Wilcoxon) "
             "| p(最後、DishBrain との比較) | σ̂ ゲーム前 | σ̂ ゲーム中 | 発火率 ゲーム中 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    late = {}
    labels = sorted({k[1] for k in g}, key=lambda f: (f.endswith("+flip") is False, FEEDBACKS.index(f.split("+")[0])))
    for rule in ("ratio", "diff30"):
        for fb in labels:
            rs = g.get((rule, fb))
            if not rs:
                continue
            play = rs[0]["play"]
            e = np.array([rate(r, 0, args.early) for r in rs])
            lt = np.array([rate(r, play - args.late, play) for r in rs])
            late[(rule, fb)] = lt
            tot = np.mean([r["hits"] / max(r["hits"] + r["misses"], 1) for r in rs])
            d = lt - e
            pw = wilcoxon(d).pvalue if np.any(d != 0) else float("nan")
            s0 = np.nanmean([r["before_game"]["sigma_hat"] for r in rs])
            s1 = np.nanmean([np.nanmean([w["sigma_hat"] for w in r["windows"]]) for r in rs])
            rt = np.nanmean([np.nanmean([w["rate"] for w in r["windows"]]) for r in rs])
            pd = "—"
            ref = "dishbrain" + ("+flip" if fb.endswith("+flip") else "")
            if fb != ref and (rule, ref) in late:
                pd = f"{mannwhitneyu(late[(rule, ref)], lt).pvalue:.2f}"
            lines.append(f"| {rule} | {fb} | {len(rs)} | {tot:.3f} | {e.mean():.3f} | {lt.mean():.3f} | {d.mean():+.3f} "
                         f"| {(d > 0).sum()} / {len(d)} | {pw:.2f} | {pd} | {s0:.3f} | {s1:.3f} | {rt:.4f} |")
    text = "\n".join(lines) + "\n"
    (Path(args.root) / "pong.md").write_text(text, encoding="utf-8")
    print(text)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = {"dishbrain": "#d0602a", "silent": "#8a8a8a", "shuffled": "#2f6fb0", "open_loop": "#5a9e4b"}
    colors = {f: base[f.split("+")[0]] for f in labels}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, rule in zip(axes, ("ratio", "diff30")):
        for fb, col in colors.items():
            rs = g.get((rule, fb))
            if not rs:
                continue
            t = np.array([w["t"] - rs[0]["grow"] for w in rs[0]["windows"]]) / 1e3
            h = np.array([[w["hit_rate"] for w in r["windows"]] for r in rs])
            m = np.nanmean(h, 0)
            se = np.nanstd(h, 0) / np.sqrt(len(rs))
            ax.plot(t, m, "-" if fb.endswith("+flip") or not any(x.endswith("+flip") for x in labels) else "--",
                    color=col, lw=2, label=fb)
            ax.fill_between(t, m - se, m + se, color=col, alpha=0.15, lw=0)
        ax.axhline(rs[0]["game"]["paddle"] / rs[0]["game"]["height"], color="#444444", lw=0.8, ls=":")
        ax.set_title(f"Hebb rule: {rule}", fontsize=9)
        ax.set_xlabel("game step (x1000)", fontsize=8)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("hit rate (mean of seeds, shade: s.e.)", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Pong in a closed loop; dotted: chance (paddle / height)", fontsize=9)
    fig.tight_layout()
    fig.savefig(Path(args.root) / "pong.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
