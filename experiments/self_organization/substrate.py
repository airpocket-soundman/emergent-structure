"""Substrate v2 (plan step B): task-free self-organisation of a sparse, running network.

N identical units spike stochastically and never stop running. A spike of unit j reaches unit i
only when the connection j -> i exists (A[i, j] = 1); each connection carries the same weight w,
so a unit's expected number of offspring is w times its out-degree (a branching process):

    lambda_i(t) = w * sum_j A[i, j] s_j(t) + ext_i(t)
    P(s_i(t+1) = 1) = 1 - exp(-lambda_i(t))      (no spike right after a spike: refractory)

Only the first n_in units receive the outside stimulus (the boundary); the others are reached
through the network (the interior). Every unit has the same two rules and nothing else; no task,
no role and no target structure is given:

  homeostasis  each unit tracks its rate r_i; if it fires less than the set point, its incoming
               and outgoing connections are driven to form, if more, to break (Butz & van Ooyen)
  Hebb         a connection j -> i is driven up when j fires just before i more often than chance

hebb_mode = "diff" compares the order instead: j-then-i minus i-then-j co-activity (both over
chance), a form close to spike-timing-dependent plasticity. Correlations that are the same in both
orders (common drive) cancel; the order of the firing remains.

hebb_window > 0 widens "just before" from one step to a decaying window of earlier steps.

Both act on a continuous drive c[i, j] of every possible connection, never on A directly. The
connection itself has hysteresis: an absent connection forms when c > theta_on[i, j]; a present
one is kept until c < theta_on[i, j] - width - inertia * (1 - exp(-age / tau_age)). width = 0
is a plain threshold (like a continuous gate); width = inf never breaks (like permanent growth).
theta_on varies between connections with standard deviation `spread` (Sethna et al. 1993: the
spread sets whether rewiring happens in system-wide jumps or in avalanches of every size).

fixed_activity is the comparison group that fixes the activity by hand (the k units with the
largest input fire every step), as the LayerNorm in Phase 1 fixes the activity's size.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Config:
    n: int = 256
    n_in: int = 32
    w: float = 0.1  # weight of one connection = expected offspring through it
    rate_target: float = 0.01  # homeostatic set point, spikes per unit per step
    h0: float = 1e-4  # spontaneous drive of every unit (rest)
    stim: str = "rest"  # rest | random | structured
    h_in: float = 0.005  # extra drive of the boundary units (random / structured); below the set point, so
    # the boundary still needs input from the network (above it, homeostasis cuts the boundary off)
    n_groups: int = 4  # structured: the boundary units form groups stimulated in a fixed order
    group_steps: int = 10  # structured: steps per group; one cycle = n_groups * group_steps + pause
    pause_steps: int = 20
    tau_r: float = 1000.0  # steps, rate trace
    tau_e: float = 1000.0  # steps, co-activity trace
    plastic_every: int = 10  # steps between updates of the connection drives
    eta_home: float = 2e-4  # per step
    eta_hebb: float = 1e-4  # per step
    hebb_mode: str = "ratio"  # ratio: co-activity j-then-i over chance, minus 1 | diff: j-then-i minus i-then-j, over chance
    hebb_scale: float = 1.0  # the Hebb term is divided by this before it is clipped to [-1, 1]
    hebb_window: float = 0.0  # 0: "j then i" means j at t, i at t + 1; > 0: j at any earlier step, weighted
    # exp(-(lag - 1) / hebb_window) (a trace of j's spikes), and chance is scaled by the sum of the weights
    theta_on: float = 0.5
    width: float = 0.3
    spread: float = 0.05
    inertia: float = 0.1
    tau_age: float = 1e4
    c_lim: float = 1.0
    c_init: float = 0.0
    fixed_activity: bool = False
    seed: int = 0

    def to_dict(self):
        return asdict(self)


def window_decay(cfg):
    return float(np.exp(-1 / cfg.hebb_window)) if cfg.hebb_window > 0 else 0.0


def window_sum(cfg):
    """Sum of the weights of all lags: the co-activity of two independent units is r_i r_j times this."""
    return 1 / (1 - window_decay(cfg))


def hebb_term(cfg, e_fwd, e_rev, chance):
    """e_fwd: co-activity pre-then-post of each connection, e_rev: post-then-pre."""
    if cfg.hebb_mode == "ratio":
        h = e_fwd / (chance + 1e-12) - 1
    elif cfg.hebb_mode == "diff":
        h = (e_fwd - e_rev) / (chance + 1e-12)
    else:
        raise ValueError(f"unknown hebb_mode {cfg.hebb_mode!r}")
    return np.clip(h / cfg.hebb_scale, -1, 1)


class Substrate:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        n = cfg.n
        self.rng = np.random.default_rng(cfg.seed)
        self.A = np.zeros((n, n), bool)  # A[i, j]: j -> i; starts with no connection at all
        self.c = np.full((n, n), cfg.c_init) + 0.01 * self.rng.standard_normal((n, n))
        self.theta_on = cfg.theta_on + cfg.spread * self.rng.standard_normal((n, n))
        self.age = np.zeros((n, n))
        self.s = np.zeros(n, bool)
        self.r = np.full(n, cfg.rate_target)
        self.e = np.full((n, n), cfg.rate_target ** 2 * window_sum(cfg))
        self.co = np.zeros((n, n))  # co-activity counts since the last plastic update
        self.n_on = np.zeros((n, n), np.int32)
        self.n_off = np.zeros((n, n), np.int32)
        self.tr = np.zeros(n)  # trace of each unit's past spikes (hebb_window > 0)
        self.t = 0
        self.eye = np.eye(n, dtype=bool)
        self.boundary = np.zeros(n, bool)
        self.boundary[: cfg.n_in] = True
        self.groups = np.array_split(np.arange(cfg.n_in), cfg.n_groups)

    # ---- edge-level view shared with spatial.SpatialSubstrate -------------------
    def edges(self):
        """Flat views of every possible connection: drive, present, on-threshold, may exist."""
        return self.c.ravel(), self.A.ravel(), self.theta_on.ravel(), ~self.eye.ravel()

    def per_post(self, x):
        """Sum a per-connection quantity over the incoming connections of each unit."""
        return np.asarray(x).reshape(self.cfg.n, self.cfg.n).sum(1)

    def pairs(self, idx):
        return np.stack(np.unravel_index(idx, (self.cfg.n, self.cfg.n)), 1)

    # ---- outside world -------------------------------------------------------
    def external(self, t):
        cfg = self.cfg
        ext = np.full(cfg.n, cfg.h0)
        if cfg.stim == "random":
            ext[: cfg.n_in] += cfg.h_in
        elif cfg.stim == "structured":
            cycle = cfg.n_groups * cfg.group_steps + cfg.pause_steps
            k = (t % cycle) // cfg.group_steps
            if k < cfg.n_groups:  # the same mean drive per boundary unit as `random`
                ext[self.groups[k]] += cfg.h_in * cycle / cfg.group_steps
        elif cfg.stim != "rest":
            raise ValueError(f"unknown stimulus {cfg.stim!r}")
        return ext

    # ---- dynamics -------------------------------------------------------------
    def step(self):
        cfg = self.cfg
        lam = cfg.w * (self.A @ self.s) + self.external(self.t)
        if cfg.fixed_activity:
            k = max(1, int(round(cfg.rate_target * cfg.n)))
            score = lam + 1e-9 * self.rng.random(cfg.n)
            score[self.s] = -np.inf
            new = np.zeros(cfg.n, bool)
            new[np.argpartition(-score, k)[:k]] = True
        else:
            new = self.rng.random(cfg.n) < 1 - np.exp(-lam)
            new &= ~self.s  # refractory
        post = np.flatnonzero(new)
        if cfg.hebb_window > 0:
            self.tr = self.tr * window_decay(cfg) + self.s
            pre = np.flatnonzero(self.tr > 1e-3)
            if len(post) and len(pre):
                self.co[np.ix_(post, pre)] += self.tr[pre]
        else:
            pre = np.flatnonzero(self.s)
            if len(post) and len(pre):
                self.co[np.ix_(post, pre)] += 1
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
        hebb = hebb_term(cfg, self.e, self.e.T, np.outer(self.r, self.r) * window_sum(cfg))
        self.c += k * (cfg.eta_home * (grow[:, None] + grow[None, :]) / 2 + cfg.eta_hebb * hebb)
        np.clip(self.c, -cfg.c_lim, cfg.c_lim, out=self.c)
        self.age[self.A] += k
        off_at = self.theta_on - cfg.width - cfg.inertia * (1 - np.exp(-self.age / cfg.tau_age))
        on = ~self.A & (self.c > self.theta_on) & ~self.eye
        off = self.A & (self.c < off_at)
        self.A[on] = True
        self.age[on] = 0
        self.A[off] = False
        self.n_on += on
        self.n_off += off

    def run(self, steps, record=False):
        acts = np.zeros(steps, np.int32) if record else None
        for t in range(steps):
            s = self.step()
            if record:
                acts[t] = s.sum()
        return acts
