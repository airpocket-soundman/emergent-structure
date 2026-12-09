"""Substrate v2 laid out in space, so that the interior can lie many connections away from the boundary.

The units sit on a side x side grid (periodic in y, open in x; with periodic_x also periodic in x,
so the grid is a torus, the boundary is a band around it and has no opposite edge). A connection j -> i can only form
when i and j are at most `radius` apart; that is a physical limit on reach (like axon length), not
a role: which of the allowed connections form is still left to homeostasis and Hebb, exactly as in
substrate.py. The boundary is the left column (x < boundary_cols); stimuli and both rules are the
same as in substrate.py. Since only the allowed pairs are stored (an edge list instead of an
n x n matrix), a grid of 1024 units runs about as fast as the 256 units of the full version.

Unit index = x * side + y, so the boundary units come first as in substrate.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .substrate import Config, Substrate, hebb_term, window_decay, window_sum


@dataclass
class SpatialConfig(Config):
    side: int = 32
    radius: float = 3.0
    boundary_cols: int = 1
    periodic_x: bool = False

    def __post_init__(self):
        self.n = self.side * self.side
        self.n_in = self.side * self.boundary_cols


def allowed_pairs(side, radius, periodic_x=False):
    """(post, pre) of every pair at most `radius` apart; y wraps around, x only with periodic_x."""
    x, y = np.divmod(np.arange(side * side), side)
    r = int(np.floor(radius))
    post, pre = [], []
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            if (dx, dy) == (0, 0) or dx * dx + dy * dy > radius * radius:
                continue
            xs = (x + dx) % side if periodic_x else x + dx
            ok = (xs >= 0) & (xs < side)
            j = xs[ok] * side + (y[ok] + dy) % side
            post.append(np.flatnonzero(ok))
            pre.append(j)
    post, pre = np.concatenate(post), np.concatenate(pre)
    order = np.lexsort((pre, post))
    return post[order], pre[order]


class SpatialSubstrate(Substrate):
    def __init__(self, cfg: SpatialConfig):
        self.cfg = cfg
        n = cfg.n
        self.rng = np.random.default_rng(cfg.seed)
        self.post, self.pre = allowed_pairs(cfg.side, cfg.radius, cfg.periodic_x)
        m = len(self.post)
        key = self.post * cfg.n + self.pre  # sorted (allowed_pairs sorts by post, then pre)
        self.rev = np.searchsorted(key, self.pre * cfg.n + self.post)  # the pair i -> j of every j -> i
        self.a = np.zeros(m, bool)  # starts with no connection at all
        self.c = np.full(m, cfg.c_init) + 0.01 * self.rng.standard_normal(m)
        self.theta_on = cfg.theta_on + cfg.spread * self.rng.standard_normal(m)
        self.age = np.zeros(m)
        self.s = np.zeros(n, bool)
        self.tr = np.zeros(n)
        self.r = np.full(n, cfg.rate_target)
        self.e = np.full(m, cfg.rate_target ** 2 * window_sum(cfg))
        self.co = np.zeros(m)
        self.n_on = np.zeros(m, np.int32)
        self.n_off = np.zeros(m, np.int32)
        self.t = 0
        self.x = np.arange(n) // cfg.side  # column
        self.boundary = self.x < cfg.boundary_cols
        b = cfg.boundary_cols
        # distance from the boundary in columns (on the torus: the shorter way round)
        self.dist = np.minimum(np.maximum(self.x - b + 1, 0), cfg.side - self.x) if cfg.periodic_x else self.x
        self.groups = np.array_split(np.arange(cfg.n_in), cfg.n_groups)

    @property
    def A(self):
        """Dense A[i, j] (j -> i) of the present connections, for the measurements."""
        A = np.zeros((self.cfg.n, self.cfg.n), bool)
        A[self.post[self.a], self.pre[self.a]] = True
        return A

    # the edge-level view used by run.py (the same names exist on Substrate)
    def edges(self):
        return self.c, self.a, self.theta_on, np.ones(len(self.c), bool)

    def per_post(self, x):
        return np.bincount(self.post, weights=x, minlength=self.cfg.n)

    def pairs(self, idx):
        return np.stack([self.post[idx], self.pre[idx]], 1)

    def step(self):
        cfg = self.cfg
        live = self.a & self.s[self.pre]
        lam = cfg.w * np.bincount(self.post[live], minlength=cfg.n) + self.external(self.t)
        if cfg.fixed_activity:
            k = max(1, int(round(cfg.rate_target * cfg.n)))
            score = lam + 1e-9 * self.rng.random(cfg.n)
            score[self.s] = -np.inf
            new = np.zeros(cfg.n, bool)
            new[np.argpartition(-score, k)[:k]] = True
        else:
            new = self.rng.random(cfg.n) < 1 - np.exp(-lam)
            new &= ~self.s
        if cfg.hebb_window > 0:
            self.tr = self.tr * window_decay(cfg) + self.s
            if new.any():
                hit = new[self.post]
                self.co[hit] += self.tr[self.pre[hit]]
        elif new.any() and self.s.any():
            self.co += new[self.post] & self.s[self.pre]
        self.r += (new - self.r) / cfg.tau_r
        self.s = new
        self.t += 1
        if self.t % cfg.plastic_every == 0:
            self.plastic()
        return new

    def plastic(self):
        cfg = self.cfg
        k = cfg.plastic_every
        decay = np.exp(-k / cfg.tau_e)
        self.e = decay * self.e + (1 - decay) * self.co / k
        self.co[:] = 0
        grow = np.clip((cfg.rate_target - self.r) / cfg.rate_target, -1, 1)
        hebb = hebb_term(cfg, self.e, self.e[self.rev], self.r[self.post] * self.r[self.pre] * window_sum(cfg))
        self.c += k * (cfg.eta_home * (grow[self.post] + grow[self.pre]) / 2 + cfg.eta_hebb * hebb)
        np.clip(self.c, -cfg.c_lim, cfg.c_lim, out=self.c)
        self.age[self.a] += k
        off_at = self.theta_on - cfg.width - cfg.inertia * (1 - np.exp(-self.age / cfg.tau_age))
        on = ~self.a & (self.c > self.theta_on)
        off = self.a & (self.c < off_at)
        self.a[on] = True
        self.age[on] = 0
        self.a[off] = False
        self.n_on += on
        self.n_off += off
