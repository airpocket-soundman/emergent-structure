"""Measurements for substrate v2: is the running activity critical, and does that depend on the
distance from the boundary (H15, H17)?

All of them read only the activity and the connections; none feeds back into the substrate.
"""
from __future__ import annotations

import numpy as np


def avalanches(counts):
    """Sizes and durations of runs of non-silent steps separated by silent steps (0 spikes)."""
    active = np.asarray(counts) > 0
    sizes, durs = [], []
    size = dur = 0
    for a, c in zip(active, counts):
        if a:
            size += int(c)
            dur += 1
        elif dur:
            sizes.append(size)
            durs.append(dur)
            size = dur = 0
    return np.array(sizes), np.array(durs)  # a run still going at the end is dropped


def powerlaw_mle(x, xmin=1):
    """Exponent of a discrete power law P(x) ~ x^-alpha for x >= xmin (Clauset et al. 2009, eq. 3.7)."""
    x = np.asarray(x, float)
    x = x[x >= xmin]
    if len(x) < 10:
        return float("nan")
    return float(1 + len(x) / np.sum(np.log(x / (xmin - 0.5))))


def ks_distance(x, alpha, xmin=1, xmax=None):
    """Largest gap between the empirical CCDF and a discrete power law with that exponent (truncated at xmax)."""
    x = np.asarray(x)
    x = x[x >= xmin]
    if not len(x) or not np.isfinite(alpha):
        return float("nan")
    xmax = int(x.max()) if xmax is None else xmax
    k = np.arange(xmin, xmax + 1)
    p = k ** -alpha
    p /= p.sum()
    model_ccdf = 1 - np.cumsum(p) + p
    emp = np.array([(x >= v).mean() for v in k])
    return float(np.abs(emp - model_ccdf).max())


def branching_ratio(counts):
    """Slope of A(t+1) on A(t): the mean number of spikes one spike leads to in the next step
    (the constant drive goes into the intercept)."""
    a = np.asarray(counts, float)
    if a[:-1].std() == 0:
        return float("nan")
    return float(np.polyfit(a[:-1], a[1:], 1)[0])


def hops_from(A, start):
    """Fewest connections from any unit in `start` to each unit; A[i, j] = connection j -> i."""
    n = len(A)
    dist = np.full(n, np.inf)
    frontier = np.flatnonzero(start)
    dist[frontier] = 0
    d = 0
    while len(frontier):
        d += 1
        reach = A[:, frontier].any(1) & ~np.isfinite(dist)
        frontier = np.flatnonzero(reach)
        dist[frontier] = d
    return dist


def local_branching(spikes, A):
    """Per unit j: extra spikes among j's targets in the next step after j fires, beyond their
    usual rate. spikes is (T, n) bool. A unit with no target gets 0."""
    s = spikes.astype(np.float32)
    rate = s.mean(0)
    nxt = s[1:] @ A.T.astype(np.float32)  # nxt[t, j] = spikes at t+1 among the targets of j
    fired = s[:-1]
    n_fire = fired.sum(0)
    after = (fired * nxt).sum(0) / np.maximum(n_fire, 1)
    base = A.T.astype(np.float32) @ rate  # expected target spikes without the conditioning
    out = after - base
    out[n_fire == 0] = np.nan
    return out


def by_distance(values, dist, max_d=None):
    """Mean of `values` for each hop distance (unreachable units are left out)."""
    finite = np.isfinite(dist)
    ds = sorted(set(dist[finite].astype(int)))
    if max_d is not None:
        ds = [d for d in ds if d <= max_d]
    return {int(d): (float(np.nanmean(values[dist == d])), int((dist == d).sum())) for d in ds}
