"""One overview figure per run: wiring, what blocks carry, what blocks are needed for, learning.

The figure shows measured values only. Block positions are their index; no
layer or role is drawn in.
"""
from __future__ import annotations

import os

import numpy as np


def plot_run(model, task, history, raw, path, title=""):
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "DejaVu Sans"]
    g = {k: v.detach().cpu().numpy() for k, v in model.gates().items()}
    goal = task.goals[0]
    r = raw["goals"][goal]
    n = model.cfg.n_blocks

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), gridspec_kw={"width_ratios": [1.5, 1]})

    # (a) gates: inputs | blocks | out | use | leak
    ax = axes[0, 0]
    leak = model.leak().detach().cpu().numpy()
    mat = np.concatenate([g["in"], g["bb"], g["out"][:, None], g["use"][:, None], leak[:, None]], 1)
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    s = g["in"].shape[1]
    for x in (s - 0.5, s + n - 0.5):
        ax.axvline(x, color="#191919", lw=1)
    names = task.source_names() + [f"b{j}" for j in range(n)] + ["out", "use", "leak"]
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(n), [f"b{i}" for i in range(n)], fontsize=7)
    ax.set_title("ゲート(行 = 受け取る側のブロック、対角を含む)", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.03)

    # (b) probe: what can be read from each block
    ax = axes[0, 1]
    im = ax.imshow(r["probe"], cmap="Greens", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(r["probe_names"])), r["probe_names"], fontsize=9)
    ax.set_yticks(range(n), [f"b{i}" for i in range(n)], fontsize=7)
    ax.set_title(f"読み出せる量(線形プローブ、未学習入力)  {goal}", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.05)

    # (c) causal: accuracy lost when one block is switched off
    ax = axes[1, 1]
    cols = [r["drop"][:, k] for k in range(r["drop"].shape[1])] + [r["drop_all"]]
    cols += [r["block_spec"][:, k] for k in range(r["block_spec"].shape[1])]
    cm = np.stack(cols, 1)
    vmax = max(0.05, float(np.abs(cm).max()))
    im = ax.imshow(cm, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    npair = r["drop"].shape[1]
    ax.axvline(npair + 0.5, color="#191919", lw=1)
    ax.set_xticks(range(cm.shape[1]), [f"低下 p{k}" for k in range(npair)] + ["低下 全体"] +
                  [f"特異性 p{k}" for k in range(npair)], rotation=45, fontsize=8)
    ax.set_yticks(range(n), [f"b{i}" for i in range(n)], fontsize=7)
    ax.set_title("1ブロックを止めたとき: 精度低下 | 特異性(学習入力)", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.05)

    # (d) learning curves
    ax = axes[1, 0]
    its = [h["iter"] for h in history]
    colors = ["#257de0", "#d9822b", "#2e9e6b", "#a23b5a"]
    for c, gl in zip(colors, task.goals):
        ax.plot(its, [h[f"{gl}/train"] for h in history], "-", color=c, lw=2, label=f"{gl} 学習入力")
        ax.plot(its, [h[f"{gl}/test"] for h in history], "--", color=c, lw=2, label=f"{gl} 未学習入力")
    ax.set_ylim(0.4, 1.02)
    ax.set_xlabel("反復", fontsize=9)
    ax.set_title("正解率", fontsize=11)
    ax.grid(axis="y", color="#e6e6e6")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
