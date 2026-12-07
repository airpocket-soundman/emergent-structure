"""BlockNet: N identical, undifferentiated blocks whose wiring is learnt.

Every block has the same shape (d -> 2d -> d MLP with LayerNorm) and its own
weights. Nothing tells a block what to do: which inputs it reads, which blocks
it listens to, whether it feeds the readout and whether it is used at all are
all learnable gates.

Sources of a block's message at step t:
    m_i^t = sum_s  G_in[i, s]  * W_in[i, s]  * x_s           (input patches)
          + sum_j  G_bb[i, j]  * W_bb[i, j]  * h_j^{t-1}     (other blocks)
    h_i^t = u_i * LayerNorm(Block_i(m_i^t))
The readout is   y = Head( sum_i G_out[i] * h_i^T ).

G = sigmoid(logit / temperature) is "is there a connection", W = tanh(w) is a
signed strength bounded to (-1, 1), u_i = sigmoid(b_i) is "is the block used".
The norm sits on the block's output, not on its input, so the size of the
incoming message matters: shrinking every gate is not free, and the strength
cannot grow to hide a shrinking gate. The sparsity penalty is
on G and u, optionally weighted by wiring length (blocks sit on a ring).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BlockNetConfig:
    n_blocks: int = 16
    dim: int = 32
    steps: int = 3  # rounds of message passing between blocks
    patch_grid: int = 2  # image split into patch_grid x patch_grid input sources
    n_classes: int = 10
    image_size: int = 28
    gate_init: float = 1.0  # initial gate logit (sigmoid(1) ~ 0.73: dense start)
    gate_noise: float = 0.5  # noise on the initial logits, breaks the symmetry
    temperature: float = 1.0
    self_loops: bool = False

    def to_dict(self):
        return asdict(self)


class BlockNet(nn.Module):
    def __init__(self, cfg: BlockNetConfig):
        super().__init__()
        self.cfg = cfg
        n, d, h = cfg.n_blocks, cfg.dim, 2 * cfg.dim
        p = cfg.image_size // cfg.patch_grid
        assert p * cfg.patch_grid == cfg.image_size, "image_size must divide by patch_grid"
        self.n_sources = cfg.patch_grid**2
        self.patch_pixels = p * p

        # Input stem: one projection per patch (shared by all blocks).
        self.stem = nn.Parameter(torch.randn(self.n_sources, self.patch_pixels, d) / math.sqrt(self.patch_pixels))
        self.stem_bias = nn.Parameter(torch.zeros(self.n_sources, d))

        # Identical-shaped blocks, stacked so all N run in one einsum.
        self.ln_w = nn.Parameter(torch.ones(n, d))
        self.ln_b = nn.Parameter(torch.zeros(n, d))
        self.w1 = nn.Parameter(torch.randn(n, d, h) / math.sqrt(d))
        self.b1 = nn.Parameter(torch.zeros(n, h))
        self.w2 = nn.Parameter(torch.randn(n, h, d) / math.sqrt(h))
        self.b2 = nn.Parameter(torch.zeros(n, d))

        # Wiring: existence gates (logits) and signed strengths.
        def logits(*shape):
            return nn.Parameter(cfg.gate_init + cfg.gate_noise * torch.randn(*shape))

        self.in_logit = logits(n, self.n_sources)
        self.bb_logit = logits(n, n)
        self.out_logit = logits(n)
        self.use_logit = nn.Parameter(torch.full((n,), 2.0))  # blocks start "on"
        self.in_strength = nn.Parameter(torch.full((n, self.n_sources), 1.0))
        self.bb_strength = nn.Parameter(0.5 * torch.randn(n, n))
        self.head = nn.Linear(d, cfg.n_classes)

        mask = torch.ones(n, n) if cfg.self_loops else 1.0 - torch.eye(n)
        self.register_buffer("bb_mask", mask)
        # Hard masks used after pruning (1 = kept). Ablation uses block_mask.
        self.register_buffer("in_keep", torch.ones(n, self.n_sources))
        self.register_buffer("bb_keep", torch.ones(n, n))
        self.register_buffer("out_keep", torch.ones(n))
        self.register_buffer("block_mask", torch.ones(n))

    # ---- gates -------------------------------------------------------------
    def gates(self):
        t = self.cfg.temperature
        return {
            "in": torch.sigmoid(self.in_logit / t) * self.in_keep,
            "bb": torch.sigmoid(self.bb_logit / t) * self.bb_mask * self.bb_keep,
            "out": torch.sigmoid(self.out_logit / t) * self.out_keep,
            "use": torch.sigmoid(self.use_logit / t) * self.block_mask,
        }

    def sparsity_penalty(self, wire_cost: torch.Tensor | None = None):
        """Mean gate value; with ``wire_cost`` the block-to-block gates are
        weighted by wiring length (Clune et al. 2013 style connection cost)."""
        g = self.gates()
        bb = g["bb"] if wire_cost is None else g["bb"] * wire_cost
        n_bb = self.bb_mask.sum().clamp(min=1)
        return g["in"].mean() + bb.sum() / n_bb + g["out"].mean() + g["use"].mean()

    # ---- forward -----------------------------------------------------------
    def _patches(self, x):
        b = x.shape[0]
        g, p = self.cfg.patch_grid, self.cfg.image_size // self.cfg.patch_grid
        x = x.reshape(b, g, p, g, p).permute(0, 1, 3, 2, 4).reshape(b, g * g, p * p)
        return torch.einsum("bsp,spd->bsd", x, self.stem) + self.stem_bias  # (b, S, d)

    def _blocks(self, m):  # m: (b, n, d)
        z = F.gelu(torch.einsum("bnd,ndh->bnh", m, self.w1) + self.b1)
        z = torch.einsum("bnh,nhd->bnd", z, self.w2) + self.b2
        return F.layer_norm(z, (z.shape[-1],)) * self.ln_w + self.ln_b

    def forward(self, x, return_states: bool = False):
        g = self.gates()
        src = self._patches(x)
        a_in = g["in"] * torch.tanh(self.in_strength)  # (n, S)
        a_bb = g["bb"] * torch.tanh(self.bb_strength)  # (n, n)
        drive = torch.einsum("ns,bsd->bnd", a_in, src)
        h = torch.zeros_like(drive)
        for _ in range(self.cfg.steps):
            m = drive + torch.einsum("nj,bjd->bnd", a_bb, h)
            h = g["use"][None, :, None] * self._blocks(m)
        pooled = torch.einsum("n,bnd->bd", g["out"], h)
        logits = self.head(pooled)
        return (logits, h) if return_states else logits

    def gate_parameters(self):
        return [self.in_logit, self.bb_logit, self.out_logit, self.use_logit]

    # ---- structure ---------------------------------------------------------
    @torch.no_grad()
    def prune(self, threshold: float = 0.05):
        """Turn gates below ``threshold`` off for good (hard masks)."""
        g = self.gates()
        self.in_keep.mul_((g["in"] >= threshold).float())
        self.bb_keep.mul_((g["bb"] >= threshold).float())
        self.out_keep.mul_((g["out"] >= threshold).float())
        self.block_mask.mul_((g["use"] >= threshold).float())

    @torch.no_grad()
    def structure_summary(self, threshold: float = 0.05):
        g = {k: v.detach().cpu() for k, v in self.gates().items()}
        n_bb = int(self.bb_mask.sum().item())
        active = g["use"] >= threshold
        both = active[:, None] & active[None, :]
        return {  # edges are counted only where every block they touch is active
            "active_blocks": int(active.sum()),
            "edges_in": int(((g["in"] >= threshold) & active[:, None]).sum()),
            "edges_bb": int(((g["bb"] >= threshold) & both).sum()),
            "edges_out": int(((g["out"] >= threshold) & active).sum()),
            "density_bb": float(((g["bb"] >= threshold) & both).sum() / max(n_bb, 1)),
            "mean_gate_bb": float(g["bb"].sum() / max(n_bb, 1)),
        }


def ring_distance(n: int) -> torch.Tensor:
    """Wiring length between blocks placed evenly on a ring, scaled to mean 1."""
    i = torch.arange(n)
    d = (i[:, None] - i[None, :]).abs()
    d = torch.minimum(d, n - d).float()
    off = d[~torch.eye(n, dtype=torch.bool)]
    return d / off.mean()
