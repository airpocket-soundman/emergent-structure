"""Measures of how far the identical blocks have differentiated, and figures.

* ablation matrix: per-class accuracy drop when one block is switched off
* class selectivity: how unevenly a block's activity spreads over classes
* input preference: how concentrated a block's input gates are over patches
* representational similarity: mean pairwise linear CKA between blocks
* modularity: Newman's Q of the learnt block-to-block graph
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .model import BlockNet


# ---------------------------------------------------------------------------
# basic quantities
# ---------------------------------------------------------------------------
def normalized_entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    """Entropy of a non-negative distribution divided by log(k); 0 = one-hot, 1 = uniform."""
    p = np.clip(p, 0, None)
    s = p.sum(axis=axis, keepdims=True)
    p = np.where(s > 0, p / np.where(s > 0, s, 1), 1.0 / p.shape[axis])
    k = p.shape[axis]
    h = -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=axis)
    return h / math.log(k)


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA between two (n_samples, features) matrices."""
    x = x - x.mean(0)
    y = y - y.mean(0)
    hsic = np.linalg.norm(x.T @ y, "fro") ** 2
    nx = np.linalg.norm(x.T @ x, "fro")
    ny = np.linalg.norm(y.T @ y, "fro")
    if nx == 0 or ny == 0:
        return 0.0
    return float(hsic / (nx * ny))


def modularity(adj: np.ndarray, communities: np.ndarray) -> float:
    """Newman's Q for an undirected weighted graph."""
    a = np.asarray(adj, dtype=float)
    m2 = a.sum()
    if m2 <= 0:
        return 0.0
    k = a.sum(1)
    same = communities[:, None] == communities[None, :]
    return float(((a - np.outer(k, k) / m2) * same).sum() / m2)


def spectral_communities(adj: np.ndarray, max_depth: int = 4) -> np.ndarray:
    """Recursive leading-eigenvector bisection (Newman 2006). Returns labels."""
    a = np.asarray(adj, dtype=float)
    n = a.shape[0]
    labels = np.zeros(n, dtype=int)
    m2 = a.sum()
    if m2 <= 0:
        return labels
    k = a.sum(1)
    b_full = a - np.outer(k, k) / m2

    def split(idx, depth):
        nonlocal labels
        if depth >= max_depth or len(idx) < 2:
            return
        b = b_full[np.ix_(idx, idx)].copy()
        b -= np.diag(b.sum(1))  # generalised modularity matrix of the subgraph
        w, v = np.linalg.eigh(b)
        if w[-1] <= 1e-9:
            return
        s = np.where(v[:, -1] >= 0, 1, -1)
        if np.all(s == s[0]):
            return
        gain = s @ b @ s
        if gain <= 1e-9:
            return
        new = labels.max() + 1
        labels[idx[s < 0]] = new
        split(idx[s >= 0], depth + 1)
        split(idx[s < 0], depth + 1)

    split(np.arange(n), 0)
    return labels


# ---------------------------------------------------------------------------
# model-level analysis
# ---------------------------------------------------------------------------
@torch.no_grad()
def per_class_accuracy(model: BlockNet, x, y, n_classes: int = 10, batch: int = 2000):
    model.eval()
    correct = torch.zeros(n_classes)
    total = torch.zeros(n_classes)
    dev = next(model.parameters()).device
    for i in range(0, len(x), batch):
        xb, yb = x[i : i + batch].to(dev), y[i : i + batch].to(dev)
        pred = model(xb).argmax(1)
        for c in range(n_classes):
            sel = yb == c
            total[c] += sel.sum().item()
            correct[c] += (pred[sel] == c).sum().item()
    return (correct / total.clamp(min=1)).numpy()


@torch.no_grad()
def ablation_matrix(model: BlockNet, x, y, n_classes: int = 10):
    """drop[i, c] = per-class accuracy lost when block i is switched off."""
    base = per_class_accuracy(model, x, y, n_classes)
    saved = model.block_mask.clone()
    n = model.cfg.n_blocks
    drop = np.zeros((n, n_classes))
    for i in range(n):
        if saved[i] == 0:
            continue
        model.block_mask.copy_(saved)
        model.block_mask[i] = 0
        drop[i] = base - per_class_accuracy(model, x, y, n_classes)
    model.block_mask.copy_(saved)
    return base, drop


@torch.no_grad()
def block_states(model: BlockNet, x, batch: int = 2000):
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(x), batch):
        _, h = model(x[i : i + batch].to(dev), return_states=True)
        out.append(h.cpu())
    return torch.cat(out).numpy()  # (samples, n_blocks, dim)


def differentiation_report(model: BlockNet, x, y, n_classes: int = 10, threshold: float = 0.05,
                           max_samples: int = 2000):
    """All differentiation measures in one dict (plus raw arrays for the figures)."""
    x, y = x[:max_samples], y[:max_samples]
    g = {k: v.detach().cpu().numpy() for k, v in model.gates().items()}
    active = g["use"] >= threshold
    base, drop = ablation_matrix(model, x, y, n_classes)
    states = block_states(model, x)
    yn = y.numpy()

    # class selectivity: how far each class's mean state sits from the overall mean.
    # (block outputs are layer-normed, so raw activation norms say nothing.)
    mu = states.mean(0)  # (n, d)
    cent = np.stack([states[yn == c].mean(0) - mu for c in range(n_classes)], 1)  # (n, C, d)
    class_act = np.linalg.norm(cent, axis=2)  # (n, C)
    selectivity = 1.0 - normalized_entropy(class_act ** 2, axis=1)
    counts = np.array([(yn == c).sum() for c in range(n_classes)], float)
    between = (counts[None, :] * class_act**2).sum(1) / max(len(yn), 1)
    total_var = ((states - mu) ** 2).sum(2).mean(0)
    class_var_ratio = between / np.clip(total_var, 1e-12, None)  # (n,) in [0, 1]

    # ablation specialisation: how concentrated a block's damage is over classes
    pos_drop = np.clip(drop, 0, None)
    ablation_spec = 1.0 - normalized_entropy(pos_drop + 1e-12, axis=1)
    importance = pos_drop.mean(1)

    # input preference over patches
    input_spec = 1.0 - normalized_entropy(g["in"], axis=1)

    # representational similarity between active blocks
    idx = np.where(active)[0]
    ckas = [linear_cka(states[:, i], states[:, j]) for a, i in enumerate(idx) for j in idx[a + 1 :]]
    mean_cka = float(np.mean(ckas)) if ckas else float("nan")

    # modularity of the learnt graph among active blocks
    a = g["bb"] * (g["bb"] >= threshold)
    a = a[np.ix_(idx, idx)] if len(idx) else a[:0, :0]
    sym = a + a.T
    labels = spectral_communities(sym) if len(idx) > 1 else np.zeros(len(idx), int)
    q = modularity(sym, labels) if len(idx) > 1 else 0.0

    def mean_active(v):
        return float(v[active].mean()) if active.any() else float("nan")

    summary = {
        "accuracy": float(base.mean()),
        "active_blocks": int(active.sum()),
        "class_selectivity": mean_active(selectivity),
        "class_variance_ratio": mean_active(class_var_ratio),
        "ablation_specialisation": mean_active(ablation_spec),
        "input_specialisation": mean_active(input_spec),
        "mean_pairwise_cka": mean_cka,
        "differentiation": float(1.0 - mean_cka) if ckas else float("nan"),
        "max_block_importance": float(importance.max()),
        "importance_gini": gini(importance[active]) if active.any() else float("nan"),
        "modularity_q": float(q),
        "n_modules": int(len(set(labels.tolist()))) if len(idx) else 0,
    }
    raw = {
        "gates": g,
        "ablation_drop": drop,
        "class_activation": class_act,
        "selectivity": selectivity,
        "importance": importance,
        "modules": dict(zip(idx.tolist(), labels.tolist())),
    }
    return summary, raw


def gini(v: np.ndarray) -> float:
    v = np.sort(np.clip(np.asarray(v, float), 0, None))
    if v.sum() == 0:
        return 0.0
    n = len(v)
    return float((2 * np.arange(1, n + 1) - n - 1) @ v / (n * v.sum()))


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def plot_wiring(raw, path, threshold: float = 0.05, title: str = ""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = raw["gates"]
    n, s = g["in"].shape
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    # (a) gate matrix: rows = receiving block, cols = inputs | blocks, plus out/use
    mat = np.concatenate([g["in"], g["bb"], g["out"][:, None], g["use"][:, None]], 1)
    ax = axes[0]
    im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.axvline(s - 0.5, color="w", lw=1)
    ax.axvline(s + n - 0.5, color="w", lw=1)
    ax.set_xticks(list(range(s)) + [s + n // 2, s + n, s + n + 1])
    ax.set_xticklabels([f"p{k}" for k in range(s)] + ["from block j", "out", "use"], rotation=45)
    ax.set_ylabel("receiving block i")
    ax.set_title("gates (rows receive)")
    fig.colorbar(im, ax=ax, fraction=0.046)

    # (b) graph on a ring, coloured by module
    ax = axes[1]
    ang = 2 * np.pi * np.arange(n) / n
    pos = np.stack([np.cos(ang), np.sin(ang)], 1)
    ipos = np.stack([np.linspace(-1.6, 1.6, s), np.full(s, 1.75)], 1)
    opos = np.array([0.0, -1.75])
    active = g["use"] >= threshold
    cmap = plt.get_cmap("tab10")
    for i in range(n):
        for j in range(n):
            w = g["bb"][i, j]
            if w >= threshold and active[i] and active[j]:
                ax.annotate("", xy=pos[i], xytext=pos[j],
                            arrowprops=dict(arrowstyle="-|>", lw=0.3 + 2.5 * w, alpha=0.2 + 0.6 * w,
                                            color="0.3", shrinkA=9, shrinkB=9))
        for k in range(s):
            w = g["in"][i, k]
            if w >= threshold and active[i]:
                ax.plot(*zip(ipos[k], pos[i]), color="tab:blue", lw=0.3 + 2 * w, alpha=0.15 + 0.5 * w)
        if g["out"][i] >= threshold and active[i]:
            w = g["out"][i]
            ax.plot(*zip(pos[i], opos), color="tab:red", lw=0.3 + 2 * w, alpha=0.15 + 0.5 * w)
    for i in range(n):
        mod = raw["modules"].get(i, -1)
        color = cmap(mod % 10) if mod >= 0 else "0.85"
        ax.scatter(*pos[i], s=280, color=color, edgecolor="k", zorder=3)
        ax.text(*pos[i], str(i), ha="center", va="center", fontsize=8, zorder=4)
    for k in range(s):
        ax.scatter(*ipos[k], s=200, marker="s", color="tab:blue", zorder=3)
        ax.text(ipos[k][0], ipos[k][1] + 0.15, f"p{k}", ha="center", fontsize=8)
    ax.scatter(*opos, s=250, marker="D", color="tab:red", zorder=3)
    ax.text(opos[0], opos[1] - 0.2, "readout", ha="center", fontsize=8)
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2.1, 2.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("learnt wiring (grey: inactive block, colour: module)")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_roles(raw, path, title: str = ""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    drop = raw["ablation_drop"]
    lim = max(abs(drop).max(), 1e-3)
    im = axes[0].imshow(drop, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    axes[0].set_xlabel("class")
    axes[0].set_ylabel("block switched off")
    axes[0].set_title("accuracy drop per class when a block is removed")
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    act = raw["class_activation"]
    act = act / np.clip(act.max(1, keepdims=True), 1e-9, None)
    im = axes[1].imshow(act, cmap="magma", vmin=0, vmax=1, aspect="auto")
    axes[1].set_xlabel("class")
    axes[1].set_ylabel("block")
    axes[1].set_title("class-mean offset per block (row-normalised)")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
