"""Plan step C, first slice: the spatial substrate in a closed loop with a Pong-like game, and
outcome feedback of the DishBrain kind (Kagan et al., Neuron 2022).

Layout (open grid, side x side): the sensory units are column 0, the motor units column side - 1;
the interior lies between them. Nothing else is given a role.

Game: a ball moves on an H x W field (one cell per ball_every steps) and bounces off the top, the
bottom and the back wall. When it reaches the paddle's side, it is a hit if the paddle (P cells
tall) covers its row, else a miss. After either, the game pauses for fb_steps steps of feedback,
then the ball restarts at the back wall towards the paddle, in a random row and direction.

Sensing: while the game runs, the sensory rows matching the ball's row get extra drive h_ball
(place code; DishBrain also coded the distance by frequency, left out here).

Motor: every move_every steps, the paddle moves one cell up if the upper half of the motor column
fired more than the lower half over that period, down if less, else stays.

Feedback during the pause (all on the sensory column, the same mean drive per unit and step):
  dishbrain    hit: predictable (all sensory units together, a pulse every fb_period steps)
               miss: unpredictable (each sensory unit at random times)
  silent       no stimulus (the pause only)
  shuffled     predictable or unpredictable at random, regardless of the outcome
  open_loop    as dishbrain, but the paddle ignores the motor units and moves at random

    python -m experiments.self_organization.closed_loop --out experiments/self_organization/results/pong \
        --feedbacks dishbrain silent shuffled open_loop --rules ratio diff30 --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 20
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .measures import avalanches, branching_ratio, powerlaw_mle
from .spatial import SpatialConfig, SpatialSubstrate

FEEDBACKS = ("dishbrain", "silent", "shuffled", "open_loop")


@dataclass
class Game:
    height: int = 16
    width: int = 16
    paddle: int = 4
    ball_every: int = 10
    move_every: int = 10
    h_ball: float = 0.05  # drive of the sensory rows of the ball's row
    fb_steps: int = 100
    fb_period: int = 10  # predictable feedback: one pulse every fb_period steps
    h_fb: float = 0.5  # drive of one pulse
    feedback: str = "dishbrain"


class Pong:
    def __init__(self, g: Game, rng):
        self.g, self.rng = g, rng
        self.paddle_y = (g.height - g.paddle) // 2
        self.pause = 0
        self.fb_kind = None
        self.hits = self.misses = 0
        self.events = []  # (substrate step, 1 = hit, 0 = miss)
        self.serve()

    def serve(self):
        g = self.g
        self.bx, self.by = g.width - 1, int(self.rng.integers(g.height))
        self.vx, self.vy = -1, int(self.rng.choice([-1, 1]))

    def ball_step(self, t):
        g = self.g
        self.by += self.vy
        if self.by < 0 or self.by >= g.height:
            self.vy = -self.vy
            self.by += 2 * self.vy
        self.bx += self.vx
        if self.bx >= g.width - 1:
            self.bx, self.vx = g.width - 1, -1
        if self.bx <= 0:  # the paddle's side
            hit = self.paddle_y <= self.by < self.paddle_y + g.paddle
            self.events.append((t, int(hit)))
            self.hits += hit
            self.misses += not hit
            kind = ("predictable" if hit else "unpredictable")
            if g.feedback == "shuffled":
                kind = "predictable" if self.rng.random() < 0.5 else "unpredictable"
            elif g.feedback == "silent":
                kind = None
            self.fb_kind, self.pause = kind, g.fb_steps
            self.serve()

    def move(self, up, down):
        g = self.g
        if g.feedback == "open_loop":
            d = int(self.rng.integers(-1, 2))
        else:
            d = int(np.sign(up - down))
        self.paddle_y = int(np.clip(self.paddle_y - d, 0, g.height - g.paddle))  # up = towards row 0


class ClosedLoopSubstrate(SpatialSubstrate):
    """The spatial substrate whose sensory column is driven by a Pong game and whose motor column
    moves the paddle. Before `game_start` the sensory column gets the random stimulus of step B."""

    def __init__(self, cfg: SpatialConfig, game: Game, game_start: int):
        super().__init__(cfg)
        self.game_cfg, self.game_start = game, game_start
        self.pong = Pong(game, np.random.default_rng(cfg.seed + 10_000))
        side = cfg.side
        self.sensory = np.arange(side)  # column 0
        self.motor_up = (side - 1) * side + np.arange(side // 2)
        self.motor_down = (side - 1) * side + np.arange(side // 2, side)
        self.up = self.down = 0
        self.fb_rng = np.random.default_rng(cfg.seed + 20_000)

    def external(self, t):
        cfg, g, p = self.cfg, self.game_cfg, self.pong
        ext = np.full(cfg.n, cfg.h0)
        if t < self.game_start:
            ext[self.sensory] += cfg.h_in
            return ext
        side = cfg.side
        if p.pause > 0:
            k = g.fb_steps - p.pause
            if p.fb_kind == "predictable" and k % g.fb_period == 0:
                ext[self.sensory] += g.h_fb
            elif p.fb_kind == "unpredictable":
                hit = self.fb_rng.random(side) < 1 / g.fb_period
                ext[self.sensory[hit]] += g.h_fb
        else:
            rows = side // g.height
            ext[self.sensory[p.by * rows:(p.by + 1) * rows]] += g.h_ball
        return ext

    def step(self):
        t = self.t
        new = super().step()
        if t < self.game_start:
            return new
        g, p = self.game_cfg, self.pong
        self.up += int(new[self.motor_up].sum())
        self.down += int(new[self.motor_down].sum())
        if p.pause > 0:
            p.pause -= 1
            self.up = self.down = 0
            return new
        k = t - self.game_start
        if k % g.move_every == g.move_every - 1:
            p.move(self.up, self.down)
            self.up = self.down = 0
        if k % g.ball_every == g.ball_every - 1:
            p.ball_step(t)
        return new


def run(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg, game, grow, play, every, path = job
    if Path(path).exists():
        return path
    sub = ClosedLoopSubstrate(cfg, game, game_start=grow)
    counts = np.zeros(grow + play, np.int32)
    for t in range(grow + play):
        counts[t] = sub.step().sum()
    ev = np.array(sub.pong.events, int).reshape(-1, 2)
    windows = []
    for a in range(grow, grow + play, every):
        m = (ev[:, 0] >= a) & (ev[:, 0] < a + every)
        c = counts[a:a + every]
        sizes, _ = avalanches(c)
        windows.append({"t": a + every, "hits": int(ev[m, 1].sum()), "events": int(m.sum()),
                        "hit_rate": float(ev[m, 1].mean()) if m.any() else float("nan"),
                        "sigma_hat": branching_ratio(c), "alpha_size": powerlaw_mle(sizes), "rate": float(c.mean() / cfg.n)})
    c0 = counts[grow - every:grow]
    res = {"config": asdict(cfg), "game": asdict(game), "grow": grow, "play": play,
           "hits": sub.pong.hits, "misses": sub.pong.misses, "windows": windows,
           "before_game": {"sigma_hat": branching_ratio(c0), "alpha_size": powerlaw_mle(avalanches(c0)[0]),
                           "rate": float(c0.mean() / cfg.n)}}
    Path(path).write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.save(Path(path).with_suffix(".npy"), ev)
    return path


RULES = {"ratio": dict(hebb_mode="ratio", hebb_window=0.0), "diff30": dict(hebb_mode="diff", hebb_window=30.0)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--feedbacks", nargs="+", default=list(FEEDBACKS))
    p.add_argument("--rules", nargs="+", default=list(RULES))
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--grow", type=int, default=100_000)
    p.add_argument("--play", type=int, default=300_000)
    p.add_argument("--every", type=int, default=20_000)
    p.add_argument("--side", type=int, default=32)
    p.add_argument("--radius", type=float, default=3.0)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(SpatialConfig(side=args.side, radius=args.radius, stim="random", seed=s, **RULES[r]), Game(feedback=f),
             args.grow, args.play, args.every, out / f"{r}_{f}_s{s}.json")
            for r in args.rules for f in args.feedbacks for s in args.seeds]
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(args.jobs) as ex:
        for q in ex.map(run, jobs):
            r = json.loads(Path(q).read_text(encoding="utf-8"))
            hr = [w["hit_rate"] for w in r["windows"]]
            print(Path(q).stem, f"hits {r['hits']} misses {r['misses']}", " ".join(f"{h:.2f}" for h in hr))


if __name__ == "__main__":
    main()
