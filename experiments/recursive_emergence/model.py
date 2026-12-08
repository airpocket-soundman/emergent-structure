"""A homogeneous, directed, recurrent substrate of identical blocks.

Every block i has the same form: a state h_i, its own weights, and a leak a_i.
Nothing marks a block as an expert, a controller or a layer. One synchronous
step reads only the previous states, so loops, self-loops and any direction of
connection are well defined:

    m_i[t]   = sum_s  G_in[i,s] * tanh(w_in[i,s]) * e_s(u_s)        input sources
             + sum_j  G_bb[i,j] * tanh(w_bb[i,j]) * h_j[t]           other blocks and itself
    h_i[t+1] = k_i * ( (1 - a_i) * h_i[t] + a_i * u_i * LayerNorm(f_i(m_i[t])) )
    y[t]     = head( sum_i G_out[i] * h_i[t] )

G = sigmoid(logit) is "is there a connection", tanh(w) a signed strength in
(-1, 1), a_i = sigmoid(leak logit) the update speed, u_i the learnt use gate.
k_i is the hard block mask used for pruning and interventions: a masked block
is held at zero from the start (zero ablation).

With n_in_blocks / n_out_blocks set, only some blocks touch the inputs or the readout, so the
others form an interior reached only through other blocks (the boundary of H17).

Topologies (which connections exist at all) for comparison groups:
    "all"     every direction, self-loops included (the default)
    "noself"  every direction, no self-loops
    "ff"      j -> i only for j < i, no self-loops, a_i fixed at 1: a feedforward
              DAG in a fixed block order (a comparison group, not the substrate)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RecurrentConfig:
    n_blocks: int = 16
    dim: int = 16
    n_sources: int = 8
    n_out: int = 1
    steps: int = 6  # synchronous update steps per input
    topology: str = "all"  # all | noself | ff
    leak_init: float = 0.5  # initial a_i
    learn_leak: bool = True
    gate_init: float = 1.0
    gate_noise: float = 0.5
    # boundary and interior (H17): only the first n_in_blocks read the input sources and only
    # the last n_out_blocks are read out; 0 = every block touches the inputs / the readout.
    # Which block ends up doing what inside is still learnt; this only fixes where the world is.
    n_in_blocks: int = 0
    n_out_blocks: int = 0

    def to_dict(self):
        return asdict(self)


class RecurrentBlockNet(nn.Module):
    def __init__(self, cfg: RecurrentConfig):
        super().__init__()
        self.cfg = cfg
        n, d, s, h = cfg.n_blocks, cfg.dim, cfg.n_sources, 2 * cfg.dim

        # input sources: each scalar source s gets its own embedding e_s(u) = u * v_s + c_s
        self.src_vec = nn.Parameter(torch.randn(s, d) / math.sqrt(d))
        self.src_bias = nn.Parameter(torch.zeros(s, d))

        # identical-form blocks with their own weights
        self.w1 = nn.Parameter(torch.randn(n, d, h) / math.sqrt(d))
        self.b1 = nn.Parameter(torch.zeros(n, h))
        self.w2 = nn.Parameter(torch.randn(n, h, d) / math.sqrt(h))
        self.b2 = nn.Parameter(torch.zeros(n, d))
        self.ln_w = nn.Parameter(torch.ones(n, d))
        self.ln_b = nn.Parameter(torch.zeros(n, d))

        def logits(*shape):
            return nn.Parameter(cfg.gate_init + cfg.gate_noise * torch.randn(*shape))

        self.in_logit = logits(n, s)
        self.bb_logit = logits(n, n)
        self.out_logit = logits(n)
        self.use_logit = nn.Parameter(torch.full((n,), 2.0))
        self.in_strength = nn.Parameter(torch.ones(n, s))
        self.bb_strength = nn.Parameter(0.5 * torch.randn(n, n))
        leak = min(max(cfg.leak_init, 1e-3), 1 - 1e-3)
        self.leak_logit = nn.Parameter(torch.full((n,), math.log(leak / (1 - leak))),
                                       requires_grad=cfg.learn_leak and cfg.topology != "ff")
        self.head = nn.Linear(d, cfg.n_out)

        self.register_buffer("bb_mask", self._topology_mask(cfg.topology, n))
        # intervention / pruning masks (1 = kept)
        self.register_buffer("in_keep", torch.ones(n, s))
        self.register_buffer("bb_keep", torch.ones(n, n))
        self.register_buffer("out_keep", torch.ones(n))
        self.register_buffer("block_keep", torch.ones(n))
        if cfg.n_in_blocks:
            self.in_keep[cfg.n_in_blocks:] = 0
        if cfg.n_out_blocks:
            self.out_keep[: n - cfg.n_out_blocks] = 0

    @staticmethod
    def _topology_mask(topology, n):
        if topology == "all":
            return torch.ones(n, n)
        if topology == "noself":
            return 1.0 - torch.eye(n)
        if topology == "ff":
            return torch.tril(torch.ones(n, n), diagonal=-1)  # row i receives from j < i
        raise ValueError(f"unknown topology {topology!r}")

    # ---- gates -------------------------------------------------------------
    def gates(self):
        return {
            "in": torch.sigmoid(self.in_logit) * self.in_keep,
            "bb": torch.sigmoid(self.bb_logit) * self.bb_mask * self.bb_keep,
            "out": torch.sigmoid(self.out_logit) * self.out_keep,
            "use": torch.sigmoid(self.use_logit) * self.block_keep,
        }

    def leak(self):
        if self.cfg.topology == "ff":
            return torch.ones_like(self.leak_logit)
        return torch.sigmoid(self.leak_logit)

    def gate_parameters(self):
        return [self.in_logit, self.bb_logit, self.out_logit, self.use_logit]

    def sparsity_penalty(self):
        g = self.gates()
        n_bb = self.bb_mask.sum().clamp(min=1)
        # averaged over the gates that can exist, so lam means the same with or without an interior
        n, s = self.cfg.n_blocks, self.cfg.n_sources
        n_in, n_out = (self.cfg.n_in_blocks or n) * s, self.cfg.n_out_blocks or n
        return g["in"].sum() / n_in + g["bb"].sum() / n_bb + g["out"].sum() / n_out + g["use"].mean()

    # ---- dynamics ----------------------------------------------------------
    def sources(self, u):  # u: (b, S) -> (b, S, d)
        return u[:, :, None] * self.src_vec + self.src_bias

    def step(self, h, src, g=None):
        """One synchronous update: h[t] -> h[t+1]. Reads only h[t]."""
        g = self.gates() if g is None else g
        a_in = g["in"] * torch.tanh(self.in_strength)
        a_bb = g["bb"] * torch.tanh(self.bb_strength)
        m = torch.einsum("ns,bsd->bnd", a_in, src) + torch.einsum("nj,bjd->bnd", a_bb, h)
        z = F.gelu(torch.einsum("bnd,ndh->bnh", m, self.w1) + self.b1)
        z = torch.einsum("bnh,nhd->bnd", z, self.w2) + self.b2
        z = F.layer_norm(z, (z.shape[-1],)) * self.ln_w + self.ln_b
        a = (self.leak() * g["use"])[None, :, None]
        keep = self.block_keep[None, :, None]
        return keep * ((1 - self.leak()[None, :, None]) * h + a * z)

    def readout(self, h, g=None):
        g = self.gates() if g is None else g
        return self.head(torch.einsum("n,bnd->bd", g["out"], h))

    def forward(self, u, steps: int | None = None, return_states: bool = False, clamp=None):
        """Logits after ``steps`` updates. ``clamp`` = (block_index, (b, d) state) holds one
        block's state fixed at every step (an activity-clamp intervention)."""
        steps = self.cfg.steps if steps is None else steps
        g = self.gates()
        src = self.sources(u)
        h = torch.zeros(u.shape[0], self.cfg.n_blocks, self.cfg.dim, device=u.device)
        states = []
        for _ in range(steps):
            h = self.step(h, src, g)
            if clamp is not None:
                h = h.clone()
                h[:, clamp[0]] = clamp[1]
            states.append(h)
        y = self.readout(h, g)
        return (y, torch.stack(states, 1)) if return_states else y

    # ---- structure ---------------------------------------------------------
    @torch.no_grad()
    def prune(self, threshold: float = 0.05):
        g = self.gates()
        self.in_keep.mul_((g["in"] >= threshold).float())
        self.bb_keep.mul_((g["bb"] >= threshold).float())
        self.out_keep.mul_((g["out"] >= threshold).float())
        self.block_keep.mul_((g["use"] >= threshold).float())

    @torch.no_grad()
    def structure_summary(self, threshold: float = 0.05):
        g = {k: v.detach().cpu() for k, v in self.gates().items()}
        active = g["use"] >= threshold
        n_bb = int(self.bb_mask.sum().item())
        bb = (g["bb"] >= threshold)
        return {
            "active_blocks": int(active.sum()),
            "edges_in": int((g["in"] >= threshold).sum()),
            "edges_bb": int(bb.sum()),
            "self_loops": int(bb.diagonal().sum()),
            "edges_out": int((g["out"] >= threshold).sum()),
            "density_bb": float(bb.sum() / max(n_bb, 1)),
            "mean_leak": float(self.leak().mean()),
        }

    @torch.no_grad()
    def permuted(self, perm):
        """The same network with blocks renumbered: new block k is old block perm[k].
        Used to check that block identity carries no meaning beyond its wiring."""
        perm = torch.as_tensor(perm)
        other = RecurrentBlockNet(self.cfg)
        other.load_state_dict(self.state_dict())
        per_block = ["w1", "b1", "w2", "b2", "ln_w", "ln_b", "in_logit", "out_logit", "use_logit",
                     "in_strength", "leak_logit", "in_keep", "out_keep", "block_keep"]
        for name in per_block:
            getattr(other, name).copy_(getattr(self, name)[perm])
        for name in ["bb_logit", "bb_strength", "bb_keep", "bb_mask"]:
            getattr(other, name).copy_(getattr(self, name)[perm][:, perm])
        return other
