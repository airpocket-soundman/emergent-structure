"""Phase 1 tasks: 8-bit logic with shared sub-problems.

The environment alone knows how the answer is made:

    p_k = x[2k] XOR x[2k+1]                       (k = 0..3, the four "pairs")
    goal "and_or":  y = (p0 AND p1) OR  (p2 AND p3)   <- the task in the handoff spec
    goal "or_and":  y = (p0 OR  p1) AND (p2 OR  p3)
    goal "and_and": y = (p0 AND p1) AND (p2 AND p3)
    goal "or_or":   y = (p0 OR  p1) OR  (p2 OR  p3)
    goal "and_or_x": y = (p0 AND p2) OR  (p1 AND p3)   <- the pairs grouped the other way
    goal "or_and_x": y = (p0 OR  p2) AND (p1 OR  p3)

and_or, or_and, and_or_x and or_and_x make a 2 x 2 of two switches at two levels of the
answer: how the pairs are grouped (01|23 or 02|13, which XORs meet first) and how the groups
are combined (AND-OR or OR-AND). With the goal cue the network sees only which of the four
goals is asked (one-hot), not the two factors; ``goal_factors`` is for the analysis only.

All goals share the four XOR sub-problems; they differ only in how the XORs are
combined. Switching between goals that share sub-problems is Kashtan & Alon's
(2005) "modularly varying goals". The network is never given p_k, the goal
formula or any wiring; with ``context`` it only sees a one-hot cue of which
goal is asked.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

N_BITS = 8
N_PAIRS = 4
GOALS = ("and_or", "or_and", "and_and", "or_or", "and_or_x", "or_and_x")


def all_inputs() -> torch.Tensor:
    """All 256 inputs as a (256, 8) float tensor of 0/1, row r is the binary of r."""
    r = torch.arange(2**N_BITS)
    return ((r[:, None] >> torch.arange(N_BITS - 1, -1, -1)[None, :]) & 1).float()


def pairs(x: torch.Tensor) -> torch.Tensor:
    """The four XOR sub-problems, (n, 4) of 0/1. Environment side only."""
    xb = x.round().long()
    return (xb[:, 0::2] ^ xb[:, 1::2]).float()


def goal_output(x: torch.Tensor, goal: str) -> torch.Tensor:
    p = pairs(x).bool()
    a, b, c, d = (0, 2, 1, 3) if goal.endswith("_x") else (0, 1, 2, 3)
    left_and, right_and = p[:, a] & p[:, b], p[:, c] & p[:, d]
    left_or, right_or = p[:, a] | p[:, b], p[:, c] | p[:, d]
    y = {
        "and_or": left_and | right_and,
        "or_and": left_or & right_or,
        "and_and": left_and & right_and,
        "or_or": left_or | right_or,
    }[goal.removesuffix("_x")]
    return y.float()


def goal_factors(goal: str) -> dict:
    """The two switches behind a goal (environment side, for the analysis only)."""
    return {"grouping": "02|13" if goal.endswith("_x") else "01|23", "rule": goal.removesuffix("_x")}


def sensitive_to_pair(x: torch.Tensor, goal: str, k: int) -> torch.Tensor:
    """Inputs where flipping p_k (one bit of pair k) changes the answer: the
    inputs on which pair k is causally needed. Environment side only."""
    flipped = x.clone()
    flipped[:, 2 * k] = 1 - flipped[:, 2 * k]
    return goal_output(x, goal) != goal_output(flipped, goal)


@dataclass
class LogicTask:
    """Train/test split of the 256 inputs, shared by every goal.

    ``test_frac`` of the inputs are never trained on; a solution built from
    the XOR sub-problems should still get them right.
    """

    goals: tuple[str, ...] = ("and_or",)
    context: bool = False  # give a one-hot cue of the goal as extra input sources
    test_frac: float = 0.25
    seed: int = 0
    # control: train on the answers of a fixed random permutation of the inputs (same base
    # rate, no sub-problem structure). The analysis keeps using goal_output, the true structure.
    shuffle_labels: bool = False

    @classmethod
    def from_args(cls, a) -> "LogicTask":
        """The task of a run, from its argparse namespace or the args saved in config.json."""
        a = a if isinstance(a, dict) else vars(a)
        return cls(goals=tuple(a["goals"]), context=a["context"], test_frac=a["test_frac"], seed=a["seed"],
                   shuffle_labels=a.get("shuffle_labels", False))

    def __post_init__(self):
        for g in self.goals:
            if g not in GOALS:
                raise ValueError(f"unknown goal {g!r}; choose from {GOALS}")
        x = all_inputs()
        gen = torch.Generator().manual_seed(self.seed)
        perm = torch.randperm(len(x), generator=gen)
        n_test = int(round(self.test_frac * len(x)))
        self.test_idx = perm[:n_test].sort().values
        self.train_idx = perm[n_test:].sort().values
        self.x = x
        self.label_perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(self.seed + 1000))             if self.shuffle_labels else None

    @property
    def n_sources(self) -> int:
        return N_BITS + (len(self.goals) if self.context else 0)

    def source_names(self) -> list[str]:
        names = [f"x{i}" for i in range(N_BITS)]
        if self.context:
            names += [f"ctx:{g}" for g in self.goals]
        return names

    def encode(self, x: torch.Tensor, goal: str) -> torch.Tensor:
        """Network input: bits as -1/+1, plus the goal cue as -1/+1 if ``context``."""
        u = 2 * x - 1
        if self.context:
            cue = -torch.ones(len(x), len(self.goals))
            cue[:, self.goals.index(goal)] = 1
            u = torch.cat([u, cue], 1)
        return u

    def split(self, goal: str, part: str = "train", noise: float = 0.0, gen: torch.Generator | None = None):
        """(inputs, targets, raw bits) for one goal and one part of the split."""
        idx = self.train_idx if part == "train" else self.test_idx if part == "test" else torch.arange(len(self.x))
        x = self.x[idx]
        u = self.encode(x, goal)
        if noise > 0:
            u = u + noise * torch.randn(u.shape, generator=gen)
        if self.label_perm is None:
            return u, goal_output(x, goal), x
        return u, goal_output(self.x[self.label_perm], goal)[idx], x
