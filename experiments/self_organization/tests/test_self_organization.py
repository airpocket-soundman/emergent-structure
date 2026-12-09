import numpy as np

from experiments.self_organization import measures as M
from experiments.self_organization.substrate import Config, Substrate


def test_connections_have_hysteresis_and_inertia():
    s = Substrate(Config(n=4, theta_on=0.5, width=0.3, spread=0.0, inertia=0.0, eta_home=0, eta_hebb=0))
    s.c[:] = 0.4
    s.plastic()
    assert not s.A.any()  # below theta_on: nothing forms
    s.c[:] = 0.6
    s.plastic()
    assert s.A.sum() == 12 and not s.A.diagonal().any()  # every pair but self-loops
    s.c[:] = 0.3
    s.plastic()
    assert s.A.sum() == 12  # inside the loop: kept
    s.c[:] = 0.1
    s.plastic()
    assert not s.A.any()  # below theta_on - width: broken
    assert s.n_on.sum() == 12 and s.n_off.sum() == 12
    # inertia: an old connection survives a drive that breaks a young one
    old = Substrate(Config(n=3, spread=0.0, width=0.3, inertia=0.2, tau_age=10, eta_home=0, eta_hebb=0))
    old.c[:] = 0.6
    old.plastic()
    old.age[old.A] = 1e6
    old.c[:] = 0.15  # below 0.2 (young) but above 0.0 (old)
    old.plastic()
    assert old.A.sum() == 6


def test_starts_empty_and_only_the_boundary_is_stimulated():
    s = Substrate(Config(n=16, n_in=4, stim="random", h0=0.0, h_in=0.5))
    assert not s.A.any()
    ext = s.external(0)
    assert (ext[:4] == 0.5).all() and (ext[4:] == 0).all()
    st = Substrate(Config(n=16, n_in=4, n_groups=2, stim="structured", h0=0.0, h_in=0.5, group_steps=5, pause_steps=10))
    assert (st.external(0)[:2] > 0).all() and (st.external(0)[2:] == 0).all()
    assert (st.external(5)[2:4] > 0).all() and (st.external(12)[:2] == 0).all()
    assert (st.external(10) == 0).all()  # the pause
    # over a cycle each boundary unit gets the same mean drive as under random stimulation
    assert np.isclose(np.mean([st.external(t)[:4].mean() for t in range(20)]), 0.5)


def test_fixed_activity_fires_exactly_k_units():
    s = Substrate(Config(n=100, rate_target=0.05, fixed_activity=True))
    counts = s.run(50, record=True)
    assert (counts == 5).all()


def test_homeostasis_grows_a_silent_network():
    s = Substrate(Config(n=64, n_in=8, seed=1))
    s.run(30000)
    assert s.A.sum() > 0 and 0.002 < s.r.mean() < 0.05


def test_avalanches_and_measures():
    sizes, durs = M.avalanches([0, 2, 3, 0, 0, 1, 0, 4])
    assert sizes.tolist() == [5, 1] and durs.tolist() == [2, 1]  # the run at the end is dropped
    rng = np.random.default_rng(0)
    x = np.floor((1 - rng.random(20000)) ** (-1 / 0.5)).astype(int)  # P(x) ~ x^-1.5
    assert abs(M.powerlaw_mle(x, xmin=5) - 1.5) < 0.1
    A = np.zeros((4, 4), bool)
    A[1, 0] = A[2, 1] = True  # 0 -> 1 -> 2, 3 unreachable
    d = M.hops_from(A, np.array([True, False, False, False]))
    assert d[:3].tolist() == [0, 1, 2] and np.isinf(d[3])
    a = np.zeros(2000)
    a[0] = 100
    for t in range(1, 2000):
        a[t] = 0.9 * a[t - 1] + 1
    assert abs(M.branching_ratio(a) - 0.9) < 1e-6


def test_spatial_substrate_only_connects_neighbours():
    from experiments.self_organization.spatial import SpatialConfig, SpatialSubstrate, allowed_pairs

    post, pre = allowed_pairs(8, 1.5)
    x, y = np.divmod(np.arange(64), 8)
    dy = np.minimum(np.abs(y[post] - y[pre]), 8 - np.abs(y[post] - y[pre]))
    assert ((x[post] - x[pre]) ** 2 + dy ** 2 <= 1.5 ** 2).all() and (post != pre).all()
    assert np.bincount(post, minlength=64)[8:56].tolist() == [8] * 48  # interior columns: 8 neighbours
    assert np.bincount(post, minlength=64)[0] == 5  # the left edge (open in x)
    cfg = SpatialConfig(side=8, radius=1.5, spread=0.0, width=0.3, inertia=0.0, eta_home=0, eta_hebb=0)
    s = SpatialSubstrate(cfg)
    assert cfg.n == 64 and cfg.n_in == 8 and s.boundary[:8].all() and not s.boundary[8:].any()
    s.c[:] = 0.6
    s.plastic()
    assert s.A.sum() == len(post)
    s.c[:] = 0.3
    s.plastic()
    assert s.a.all()  # inside the loop
    s.c[:] = 0.1
    s.plastic()
    assert not s.a.any()
    # radius 1.5 allows only 8 connections in (w * 8 < 1): too sparse to reach the set point; 2.5 allows 20
    grown = SpatialSubstrate(SpatialConfig(side=8, radius=2.5, seed=1, stim="random"))
    grown.run(30000)
    assert grown.a.sum() > 0 and grown.r.mean() > 0.002  # it grows (settling at the set point takes ~1e5 steps)


def test_local_branching_and_phase_locking():
    from scipy import sparse

    rng = np.random.default_rng(0)
    T, n = 4000, 3
    s = np.zeros((T, n), bool)
    s[:, 0] = rng.random(T) < 0.1
    s[1:, 1] = s[:-1, 0]  # 0 -> 1 always, one step later
    s[:, 2] = rng.random(T) < 0.1
    A = np.zeros((n, n), bool)
    A[1, 0] = True
    A[0, 2] = True
    dense = M.local_branching(s, A)
    assert np.allclose(dense, M.local_branching(sparse.csr_matrix(s), A))
    assert dense[0] > 0.8 and abs(dense[2]) < 0.05
    locked = np.zeros((T, 2), bool)
    locked[::10, 0] = True  # fires at phase 0 of a 10-step cycle
    locked[:, 1] = rng.random(T) < 0.1
    chi = M.phase_locking(locked, 10)
    assert chi[0] > 50 and chi[1] < 3


def test_hebb_diff_keeps_the_order_and_cancels_common_drive():
    from experiments.self_organization.substrate import hebb_term

    cfg = Config(hebb_mode="diff", hebb_scale=1.0)
    chance = np.full((2, 2), 1e-4)
    e = np.array([[0.0, 3e-4], [1e-4, 0.0]])  # e[i, j]: j then i; 1 -> 0 more often than 0 -> 1
    h = hebb_term(cfg, e, e.T, chance)
    assert h[0, 1] > 0 and h[1, 0] < 0 and np.isclose(h[0, 1], -h[1, 0])
    sym = np.full((2, 2), 5e-4)  # the same co-activity in both orders: no drive
    assert np.allclose(hebb_term(cfg, sym, sym.T, chance), 0)
    assert np.all(hebb_term(Config(), sym, sym.T, chance) > 0)  # the ratio rule rewards it


def test_spatial_hebb_diff_uses_the_reverse_pair():
    from experiments.self_organization.spatial import SpatialConfig, SpatialSubstrate

    sub = SpatialSubstrate(SpatialConfig(side=8, radius=2.5, hebb_mode="diff", seed=1))
    assert (sub.post[sub.rev] == sub.pre).all() and (sub.pre[sub.rev] == sub.post).all()
    sub.run(2000)
    assert np.isfinite(sub.c).all()


def test_hebb_window_matches_chance_for_independent_units():
    from experiments.self_organization.substrate import window_sum

    for win in (0.0, 5.0):
        cfg = Config(n=64, n_in=8, h0=0.01, eta_home=0.0, eta_hebb=0.0, hebb_window=win, seed=3)
        sub = Substrate(cfg)  # no connection ever forms: the units fire independently
        sub.run(30000)
        off = ~sub.eye
        ratio = sub.e[off] / (np.outer(sub.r, sub.r)[off] * window_sum(cfg))
        assert abs(ratio.mean() - 1) < 0.1, (win, ratio.mean())


def test_spatial_hebb_window_runs():
    from experiments.self_organization.spatial import SpatialConfig, SpatialSubstrate

    sub = SpatialSubstrate(SpatialConfig(side=8, radius=2.5, hebb_mode="diff", hebb_window=10.0, seed=1))
    sub.run(2000)
    assert np.isfinite(sub.c).all() and sub.tr.max() > 0


def test_periodic_x_makes_a_torus_and_measures_distance_both_ways():
    from experiments.self_organization.spatial import SpatialConfig, SpatialSubstrate, allowed_pairs

    side, r = 8, 2.5
    open_, torus = allowed_pairs(side, r), allowed_pairs(side, r, periodic_x=True)
    assert len(torus[0]) > len(open_[0])  # the columns at x = 0 and x = side - 1 now meet
    deg = np.bincount(torus[0], minlength=side * side)
    assert (deg == deg[0]).all()  # every unit has the same neighbours on a torus
    sub = SpatialSubstrate(SpatialConfig(side=side, radius=r, periodic_x=True))
    assert sub.dist[0] == 0 and sub.dist[1 * side] == 1 and sub.dist[(side - 1) * side] == 1
    assert sub.dist.max() == side // 2
    sub_open = SpatialSubstrate(SpatialConfig(side=side, radius=r))
    assert (sub_open.dist == sub_open.x).all()


def test_pong_hits_when_the_paddle_covers_the_ball_and_pauses_for_feedback():
    from experiments.self_organization.closed_loop import Game, Pong

    g = Game(height=8, width=4, paddle=2, feedback="dishbrain")
    p = Pong(g, np.random.default_rng(0))
    p.bx, p.by, p.vx, p.vy = 1, 3, -1, 1  # next ball step: row 4, column 0
    p.paddle_y = 3  # covers rows 3 and 4
    p.ball_step(t=100)
    assert p.hits == 1 and p.fb_kind == "predictable" and p.pause == g.fb_steps
    assert p.bx == g.width - 1 and p.vx == -1  # served again from the back wall
    p.pause = 0
    p.bx, p.by, p.vx, p.vy = 1, 3, -1, 1
    p.paddle_y = 0  # covers rows 0 and 1
    p.ball_step(t=200)
    assert p.misses == 1 and p.fb_kind == "unpredictable"
    assert p.events == [(100, 1), (200, 0)]
    p.move(up=5, down=1)
    assert p.paddle_y == 0  # already at the top
    p.move(up=0, down=3)
    assert p.paddle_y == 1


def test_closed_loop_substrate_reads_the_motor_column_and_drives_the_sensory_one():
    from experiments.self_organization.closed_loop import ClosedLoopSubstrate, Game
    from experiments.self_organization.spatial import SpatialConfig

    cfg = SpatialConfig(side=8, radius=2.5, stim="random", seed=0)
    sub = ClosedLoopSubstrate(cfg, Game(height=4, width=4, paddle=1), game_start=10)
    ext = sub.external(0)
    assert np.allclose(ext[sub.sensory], cfg.h0 + cfg.h_in) and np.allclose(ext[8:], cfg.h0)
    sub.run(10)
    ext = sub.external(sub.t)
    rows = cfg.side // 4
    ball = sub.sensory[sub.pong.by * rows:(sub.pong.by + 1) * rows]
    assert np.allclose(ext[ball], cfg.h0 + sub.game_cfg.h_ball)
    assert ext[sub.sensory].sum() > ext[ball].sum()  # only the ball's rows get the extra drive
    sub.run(3000)
    assert sub.pong.hits + sub.pong.misses > 0


def test_closed_loop_motor_column_and_flip():
    from experiments.self_organization.closed_loop import ClosedLoopSubstrate, Game
    from experiments.self_organization.spatial import SpatialConfig

    cfg = SpatialConfig(side=8, radius=2.5, stim="random", seed=0)
    a = ClosedLoopSubstrate(cfg, Game(motor_col=2), game_start=0)
    b = ClosedLoopSubstrate(cfg, Game(motor_col=2, flip=True), game_start=0)
    assert list(a.motor_up) == [16, 17, 18, 19] and list(a.motor_down) == [20, 21, 22, 23]
    assert list(b.motor_up) == list(a.motor_down) and list(b.motor_down) == list(a.motor_up)
    assert list(ClosedLoopSubstrate(cfg, Game(), game_start=0).motor_up) == [56, 57, 58, 59]


def test_relative_sense_codes_the_ball_seen_from_the_paddle():
    from experiments.self_organization.closed_loop import ClosedLoopSubstrate, Game
    from experiments.self_organization.spatial import SpatialConfig

    sub = ClosedLoopSubstrate(SpatialConfig(side=8, radius=2.5, stim="random", seed=0),
                              Game(height=8, width=4, paddle=2, sense="relative"), game_start=0)
    p = sub.pong
    p.paddle_y, p.by = 3, 4  # level with the paddle's centre (rows 3-4, centre row 4)
    assert sub.relative_bin() == 4
    p.by = 0
    assert sub.relative_bin() == 0  # far above
    p.by = 7
    assert sub.relative_bin() == 7  # below
