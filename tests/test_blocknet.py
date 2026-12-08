import numpy as np
import torch
import torch.nn.functional as F

from emergent.analysis import (
    differentiation_report,
    linear_cka,
    modularity,
    normalized_entropy,
    spectral_communities,
)
from emergent.data import synthetic_digits
from emergent.model import BlockNet, BlockNetConfig, ring_distance
from emergent.train import main as train_main


def small(**kw):
    torch.manual_seed(0)
    return BlockNet(BlockNetConfig(n_blocks=6, dim=8, steps=2, **kw))


def test_forward_shapes():
    m = small()
    logits, h = m(torch.rand(5, 28, 28), return_states=True)
    assert logits.shape == (5, 10)
    assert h.shape == (5, 6, 8)


def test_gates_in_range_and_no_self_loops():
    g = small().gates()
    for v in g.values():
        assert (v >= 0).all() and (v <= 1).all()
    assert torch.all(torch.diagonal(g["bb"]) == 0)


def test_penalty_reaches_every_gate():
    m = small()
    m.sparsity_penalty().backward()
    for name in ("in_logit", "bb_logit", "out_logit", "use_logit"):
        assert getattr(m, name).grad.abs().sum() > 0, name


def test_ring_wire_cost_prefers_neighbours():
    d = ring_distance(8)
    assert d[0, 1] < d[0, 4]
    assert torch.allclose(d, d.T)


def test_prune_removes_weak_gates_and_disabled_block_is_silent():
    m = small()
    with torch.no_grad():
        m.bb_logit.fill_(-10)
        m.use_logit[2] = -10
    m.prune(0.05)
    s = m.structure_summary()
    assert s["edges_bb"] == 0
    assert s["active_blocks"] == 5
    _, h = m(torch.rand(3, 28, 28), return_states=True)
    assert torch.all(h[:, 2] == 0)


def test_training_on_synthetic_task_reduces_loss():
    torch.manual_seed(0)
    x, y = synthetic_digits(256)
    m = BlockNet(BlockNetConfig(n_blocks=6, dim=16, steps=2))
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    first = F.cross_entropy(m(x), y).item()
    for _ in range(60):
        loss = F.cross_entropy(m(x), y) + 0.01 * m.sparsity_penalty()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert F.cross_entropy(m(x), y).item() < 0.5 * first


def test_normalized_entropy_extremes():
    assert np.isclose(normalized_entropy(np.array([1.0, 0, 0, 0])), 0.0)
    assert np.isclose(normalized_entropy(np.ones(4)), 1.0)


def test_cka_identity_and_independence():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(500, 8))
    assert np.isclose(linear_cka(a, a), 1.0)
    assert linear_cka(a, rng.normal(size=(500, 8))) < 0.2


def test_modularity_finds_two_cliques():
    adj = np.zeros((8, 8))
    adj[:4, :4] = 1
    adj[4:, 4:] = 1
    adj[3, 4] = adj[4, 3] = 1
    np.fill_diagonal(adj, 0)
    labels = spectral_communities(adj)
    assert len(set(labels[:4])) == 1 and len(set(labels[4:])) == 1 and labels[0] != labels[4]
    assert modularity(adj, labels) > 0.3


def test_differentiation_report_keys():
    m = small()
    x, y = synthetic_digits(64)
    summary, raw = differentiation_report(m, x, y)
    for k in ("class_selectivity", "ablation_specialisation", "differentiation", "modularity_q"):
        assert k in summary
    assert raw["ablation_drop"].shape == (6, 10)


def test_train_cli_smoke(tmp_path):
    summary = train_main(["--synthetic", "--blocks", "4", "--dim", "8", "--epochs", "1",
                          "--finetune-epochs", "0", "--cpu", "--out", str(tmp_path)])
    assert (tmp_path / "wiring.png").exists()
    assert (tmp_path / "roles.png").exists()
    assert (tmp_path / "metrics.json").exists()
    assert 0.0 <= summary["test_acc_final"] <= 1.0


def test_sweep_runs_and_summarises(tmp_path):
    from emergent.sweep import main as sweep_main

    root = tmp_path / "sweep"
    sweep_main(["run", "--lams", "0", "0.3", "--seeds", "0", "--epochs", "1", "--root", str(root),
                "--", "--synthetic", "--finetune-epochs", "0", "--limit", "256"])
    sweep_main(["summary", "--root", str(root), "--fig", str(root / "fig.png")])
    assert (root / "summary.csv").read_text(encoding="utf-8").count("\n") == 3  # header + 2 runs
    assert "| none | 0.3 | 1 |" in (root / "summary.md").read_text(encoding="utf-8")
    assert (root / "fig.png").exists()
