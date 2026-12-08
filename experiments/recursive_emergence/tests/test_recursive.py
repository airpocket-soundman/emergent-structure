"""Minimum tests from the handoff spec (section 8.2) that apply to Phase 1."""
import json

import numpy as np
import pytest
import torch

from experiments.recursive_emergence.environments import (
    LogicTask, all_inputs, goal_output, pairs, sensitive_to_pair,
)
from experiments.recursive_emergence.model import RecurrentBlockNet, RecurrentConfig


def small(**kw):
    cfg = dict(n_blocks=5, dim=4, n_sources=8, steps=3)
    cfg.update(kw)
    torch.manual_seed(0)
    return RecurrentBlockNet(RecurrentConfig(**cfg))


# ---- environment ----------------------------------------------------------
def test_logic_task_truth_table():
    x = all_inputs()
    assert x.shape == (256, 8) and set(x.unique().tolist()) == {0.0, 1.0}
    one = torch.tensor([[1, 0, 1, 0, 0, 0, 0, 0.]])  # p = 1,1,0,0
    assert pairs(one).tolist() == [[1, 1, 0, 0]]
    assert goal_output(one, "and_or").item() == 1  # (1 and 1) or (0 and 0)
    assert goal_output(one, "or_and").item() == 0  # (1 or 1) and (0 or 0)
    # flipping a bit of pair 2 matters for or_and here, not for and_or
    assert not sensitive_to_pair(one, "and_or", 2).item()
    assert sensitive_to_pair(one, "or_and", 2).item()


def test_split_is_disjoint_and_seeded():
    a, b = LogicTask(seed=3), LogicTask(seed=3)
    assert torch.equal(a.train_idx, b.train_idx)
    assert len(set(a.train_idx.tolist()) & set(a.test_idx.tolist())) == 0
    assert len(a.train_idx) + len(a.test_idx) == 256


def test_context_cue_is_only_extra_input():
    t = LogicTask(goals=("and_or", "or_and"), context=True)
    u, y, _ = t.split("or_and", "all")
    assert u.shape == (256, 10) and t.n_sources == 10
    assert (u[:, 9] == 1).all() and (u[:, 8] == -1).all()


# ---- model ----------------------------------------------------------------
def test_same_seed_same_result():
    u = torch.randn(7, 8)
    assert torch.equal(small()(u), small()(u))


def test_block_permutation_is_equivalent():
    m = small()
    u = torch.randn(6, 8)
    perm = [3, 0, 4, 1, 2]
    y, h = m(u, return_states=True)
    y2, h2 = m.permuted(perm)(u, return_states=True)
    assert torch.allclose(y, y2, atol=1e-5)
    assert torch.allclose(h[:, :, perm], h2, atol=1e-5)


def test_step_reads_only_previous_states_and_masked_edges_do_nothing():
    m = small()
    src = m.sources(torch.randn(2, 8))
    h = torch.randn(2, 5, 4)
    base = m.step(h, src)
    h2 = h.clone()
    h2[:, 1] += 1.0
    changed = (m.step(h2, src) - base).abs().sum((0, 2))
    assert changed[1] > 0  # block 1 reads itself (self-loop and leak)
    assert changed[0] > 0  # block 0 reads block 1
    m.bb_keep[0, 1] = 0  # cut 1 -> 0
    assert torch.allclose(m.step(h2, src)[:, 0], m.step(h, src)[:, 0])


def test_feedforward_topology_is_a_dag_without_memory():
    m = small(topology="ff")
    assert torch.equal(m.bb_mask, torch.tril(torch.ones(5, 5), -1))
    assert torch.equal(m.leak(), torch.ones(5))
    src = m.sources(torch.randn(2, 8))
    h = torch.randn(2, 5, 4)
    h2 = h.clone()
    h2[:, 4] += 1.0  # the last block feeds nobody
    assert torch.allclose(m.step(h, src), m.step(h2, src))


def test_gate_gradients_flow_and_leak_in_range():
    m = small()
    loss = m(torch.randn(4, 8)).sum() + m.sparsity_penalty()
    loss.backward()
    for p in m.gate_parameters() + [m.leak_logit]:
        assert p.grad is not None and p.grad.abs().sum() > 0
    a = m.leak()
    assert ((a > 0) & (a < 1)).all()


def test_switched_off_block_stays_silent_and_clamp_holds():
    m = small()
    m.block_keep[2] = 0
    _, h = m(torch.randn(3, 8), return_states=True)
    assert h[:, :, 2].abs().max() == 0
    m.block_keep[2] = 1
    fixed = torch.full((3, 4), 0.5)
    _, h = m(torch.randn(3, 8), return_states=True, clamp=(1, fixed))
    assert torch.allclose(h[:, :, 1], fixed[:, None].expand(3, 3, 4))  # held at every step


def test_unknown_topology_rejected():
    with pytest.raises(ValueError):
        small(topology="layers")


# ---- training and analysis -----------------------------------------------
def test_training_smoke_and_analysis(tmp_path):
    from experiments.recursive_emergence.train import main

    out = tmp_path / "run"
    res = main(["--iters", "60", "--log-every", "30", "--blocks", "6", "--dim", "8", "--device", "cpu",
                "--out", str(out)])
    assert res["history"][-1]["and_or/train"] > 0.6
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    s = m["analysis"]["summary"]
    assert {"graph", "and_or"} <= set(s)
    assert "q_z" in s["graph"] and len(s["and_or"]["subnetwork_sizes"]) == 4
    for row in m["analysis"]["per_goal"]["and_or"]["subnetworks"]:
        if row["size"]:
            assert "drop_random_p95" in row  # every subnetwork is checked against random sets
            assert {"spec_set", "spec_random_p95", "specific"} <= set(row) and len(row["spec_set_by_pair"]) == 4
    assert (out / "overview.png").exists() and (out / "config.json").exists()


def test_alternate_schedule_with_two_goals(tmp_path):
    from experiments.recursive_emergence.train import goal_at, main

    assert goal_at(0, ("a", "b"), "alternate", 10) == ["a"]
    assert goal_at(10, ("a", "b"), "alternate", 10) == ["b"]
    assert goal_at(5, ("a", "b"), "mixed", 10) == ["a", "b"]
    res = main(["--goals", "and_or", "or_and", "--schedule", "alternate", "--switch-every", "10", "--iters", "40",
                "--log-every", "20", "--blocks", "5", "--dim", "4", "--device", "cpu", "--out", str(tmp_path / "alt")])
    assert "cross_goal_jaccard" in res["analysis"]["summary"]
    assert np.isfinite(res["final"]["or_and/all"])


def test_reanalyse_and_grid_summary(tmp_path):
    import argparse

    from experiments.recursive_emergence import run_experiment as rx
    from experiments.recursive_emergence.train import main, reanalyse

    out = tmp_path / "rec_d4_l0.05_s0"
    main(["--iters", "40", "--log-every", "20", "--blocks", "5", "--dim", "4", "--device", "cpu", "--out", str(out)])
    m = reanalyse(out)
    assert "subnetworks_specific" in m["analysis"]["summary"]["and_or"]
    for row in m["analysis"]["per_goal"]["and_or"]["specific_subnetworks"]:
        if "spec_heldout" in row:
            assert "spec_random_p95" in row and isinstance(row["specific"], bool)
    names = rx.grid_groups([4, 8], [0.01, 0.05])
    assert "rec_d8_l0.01" in names and rx.GROUPS["rec_d4_l0.05"][1][-1] == "0.05"
    rx.cmd_grid(argparse.Namespace(root=str(tmp_path), fig=str(tmp_path / "grid.png")))
    assert (tmp_path / "grid.png").exists() and "| 4 | 0.05 | 1 |" in (tmp_path / "grid.md").read_text(encoding="utf-8")


def test_checkpoints_and_trajectory(tmp_path):
    from experiments.recursive_emergence import trajectory
    from experiments.recursive_emergence.train import main

    out = tmp_path / "rec_d4_l0.02_s0"
    main(["--iters", "40", "--log-every", "20", "--save-every", "20", "--blocks", "5", "--dim", "4",
          "--device", "cpu", "--out", str(out)])
    assert sorted(p.name for p in (out / "ckpt").iterdir()) == ["iter_0000.pt", "iter_0020.pt", "iter_0040.pt"]
    trajectory.main(["--root", str(tmp_path), "--n-random", "5", "--jobs", "2"])
    t = json.loads((tmp_path / "trajectory.json").read_text(encoding="utf-8"))[0]
    assert [r["iter"] for r in t["rows"]] == [0, 20, 40]
    # the last checkpoint is the final model
    assert t["rows"][-1]["test"] == pytest.approx(t["final_test"])
    assert (tmp_path / "trajectory.png").exists()


def test_pruning_during_training_makes_the_structure_literal(tmp_path):
    from experiments.recursive_emergence.train import accuracy, main

    out = tmp_path / "pruned"
    main(["--iters", "60", "--warmup", "20", "--prune-every", "20", "--scale-decay", "0.01", "--lam", "0.5",
          "--log-every", "30", "--blocks", "5", "--dim", "4", "--device", "cpu", "--no-analysis", "--out", str(out)])
    ckpt = torch.load(out / "model.pt", map_location="cpu")
    m = RecurrentBlockNet(RecurrentConfig(**ckpt["config"]))
    m.load_state_dict(ckpt["state_dict"])
    g = m.gates()
    for k in ("in", "bb", "out", "use"):  # nothing is left between zero and the threshold
        assert not ((g[k] > 0) & (g[k] < 0.05)).any()
    task = LogicTask()
    before = accuracy(m, task, "and_or", "all")
    m.prune(0.05)
    assert accuracy(m, task, "and_or", "all") == before


def test_block_pair_test_is_by_inputs_and_reports_division():
    from experiments.recursive_emergence.metrics import block_pair_test

    m = small(n_blocks=4)
    rows, info = block_pair_test(m, LogicTask(), "and_or", n_perm=50)
    assert len(rows) == 4 and all(0 < r["p"] <= 1 and 0 <= r["pair"] < 4 for r in rows)
    assert info["n_specialised"] == sum(r["specialised"] for r in rows)
    assert info["division_of_labour"] == (len(info["specialised_pairs"]) >= 2)
    m.block_keep[1] = 0  # a switched-off block is not tested
    rows, _ = block_pair_test(m, LogicTask(), "and_or", n_perm=50)
    assert [r["block"] for r in rows] == [0, 2, 3]


def test_compare_groups_counts_and_controls(tmp_path):
    import json

    from experiments.recursive_emergence.compare_groups import compare, load

    def fake(name, spec, blocks, test, pairs):
        d = tmp_path / name
        d.mkdir()
        m = {"final": {"and_or/test": test}, "structure": {"active_blocks": blocks, "edges_bb": 2 * blocks},
             "analysis": {"summary": {"and_or": {"n_specialised_blocks": spec, "specialised_pairs": pairs,
                                                 "division_of_labour": len(pairs) >= 2, "prune_drop": 0.0}}}}
        (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")

    for s in range(4):
        fake(f"a_s{s}", 4, 6, 1.0, [0, 2])
        fake(f"b_s{s}", 1, 4, 0.9 if s else 1.0, [1])
    a, b = load(str(tmp_path / "a_s*"), "and_or"), load(str(tmp_path / "b_s*"), "and_or")
    rows, drop = compare(a, b)
    got = {r[0]: r for r in rows}
    assert got["分業あり"][1:3] == ("4/4", "0/4")
    assert got["左右の両方に特化"][1:3] == ("4/4", "0/4")
    assert got["特化したブロックの割合"][1:3] == ("0.67", "0.25")
    assert got["特化したブロック(正解率 0.95 以上の種だけ)"][2] == "1.00(n=1)"
    assert drop == 0.0


def test_shuffled_labels_keep_the_base_rate_and_lose_the_structure():
    from experiments.recursive_emergence.environments import LogicTask, goal_output

    real, shuf = LogicTask(seed=2), LogicTask(seed=2, shuffle_labels=True)
    _, y_real, x = real.split("and_or", "all")
    _, y_shuf, x2 = shuf.split("and_or", "all")
    assert torch.equal(x, x2) and y_real.sum() == y_shuf.sum()  # same inputs, same base rate
    assert (y_real != y_shuf).float().mean() > 0.2  # but other answers
    assert torch.equal(shuf.split("and_or", "test")[1], y_shuf[shuf.test_idx])  # parts agree with "all"
    assert torch.equal(goal_output(x, "and_or"), y_real)  # the analysis side still sees the true structure
    assert LogicTask.from_args({"goals": ["and_or"], "context": False, "test_frac": 0.25, "seed": 2,
                                "shuffle_labels": True}).shuffle_labels


def test_goal_selector_test_needs_the_cue_and_reports_every_open_block():
    import pytest

    from experiments.recursive_emergence.environments import LogicTask
    from experiments.recursive_emergence.metrics import goal_selector_test
    from experiments.recursive_emergence.model import RecurrentBlockNet, RecurrentConfig

    torch.manual_seed(0)
    with pytest.raises(ValueError):
        goal_selector_test(RecurrentBlockNet(RecurrentConfig(n_blocks=4, dim=4)), LogicTask())
    task = LogicTask(goals=("and_or", "or_and"), context=True)
    m = RecurrentBlockNet(RecurrentConfig(n_blocks=4, dim=4, n_sources=task.n_sources))
    m.block_keep[3] = 0
    rows, info = goal_selector_test(m, task)
    assert [r["block"] for r in rows] == [0, 1, 2]
    assert info["n_disagree"] == 96  # and_or and or_and differ on 96 of the 256 inputs
    for r in rows:
        for k in ("transfer", "code_transfer", "ko_follow", "ko_agree", "ko_ignored"):
            assert 0.0 <= r[k] <= 1.0
        assert 0.0 <= r["code_purity"] <= 1.0 + 1e-6


def test_interior_blocks_never_touch_the_inputs_or_the_readout():
    from experiments.recursive_emergence.model import RecurrentBlockNet, RecurrentConfig

    torch.manual_seed(0)
    full = RecurrentBlockNet(RecurrentConfig(n_blocks=8, dim=4))
    m = RecurrentBlockNet(RecurrentConfig(n_blocks=8, dim=4, n_in_blocks=2, n_out_blocks=3))
    g = m.gates()
    assert g["in"][2:].abs().sum() == 0 and g["in"][:2].min() > 0
    assert g["out"][:5].abs().sum() == 0 and g["out"][5:].min() > 0
    m.prune(0.05)  # the boundary survives pruning and a reload
    m2 = RecurrentBlockNet(m.cfg)
    m2.load_state_dict(m.state_dict())
    assert m2.gates()["in"][2:].abs().sum() == 0
    # the penalty is averaged over the gates that can exist: all-boundary keeps the old value
    gf = full.gates()
    old = gf["in"].mean() + gf["bb"].sum() / full.bb_mask.sum() + gf["out"].mean() + gf["use"].mean()
    assert torch.isclose(full.sparsity_penalty(), old)


def test_hops_counts_edges_from_the_start_blocks():
    import numpy as np

    from experiments.recursive_emergence.nested import hops

    # 0 -> 1 -> 2, 3 unreachable
    adj = [[False, True, False, False], [False, False, True, False], [False] * 4, [False] * 4]
    assert hops(adj, [0]) == [0, 1, 2, np.inf]
    assert hops(adj, [0, 2]) == [0, 1, 0, np.inf]
