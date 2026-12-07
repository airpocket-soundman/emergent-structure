"""Train BlockNet on MNIST, prune the wiring, and write metrics and figures.

    python -m emergent.train --epochs 5 --out runs/mnist_base
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .analysis import differentiation_report, plot_roles, plot_wiring
from .data import load_mnist, synthetic_digits
from .model import BlockNet, BlockNetConfig, ring_distance


def evaluate(model, x, y, batch=2000):
    model.eval()
    dev = next(model.parameters()).device
    correct = 0
    with torch.no_grad():
        for i in range(0, len(x), batch):
            correct += (model(x[i : i + batch].to(dev)).argmax(1).cpu() == y[i : i + batch]).sum().item()
    return correct / len(x)


def make_optimizer(model, lr, gate_lr_mult=10.0, weight_decay=1e-4):
    """Gate logits get their own (larger) learning rate and no weight decay,
    so the wiring can actually change within a short run."""
    gates = {id(p) for p in model.gate_parameters()}
    rest = [p for p in model.parameters() if id(p) not in gates]
    return torch.optim.AdamW([
        {"params": rest, "lr": lr, "weight_decay": weight_decay},
        {"params": model.gate_parameters(), "lr": lr * gate_lr_mult, "weight_decay": 0.0},
    ])


def train_epochs(model, x, y, epochs, lr, batch, lam, wire_cost, dev, log=print, warmup_epochs=0,
                 gate_lr_mult=10.0, freeze_gates=False):
    """AdamW training with cross-entropy + lam * sparsity penalty.
    During the first ``warmup_epochs`` the penalty is ramped up linearly."""
    opt = make_optimizer(model, lr, 0.0 if freeze_gates else gate_lr_mult)
    n = len(x)
    steps_per_epoch = (n + batch - 1) // batch
    step = 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        t0, ce_sum, pen_sum = time.time(), 0.0, 0.0
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            xb, yb = x[idx].to(dev), y[idx].to(dev)
            ramp = min(1.0, step / max(1, warmup_epochs * steps_per_epoch)) if warmup_epochs else 1.0
            ce = F.cross_entropy(model(xb), yb)
            pen = model.sparsity_penalty(wire_cost)
            loss = ce + lam * ramp * pen
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ce_sum += ce.item() * len(idx)
            pen_sum += pen.item() * len(idx)
            step += 1
        log(f"epoch {ep + 1}/{epochs}  ce {ce_sum / n:.4f}  penalty {pen_sum / n:.4f}  "
            f"{model.structure_summary()}  ({time.time() - t0:.1f}s)")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--blocks", type=int, default=16)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--steps", type=int, default=3, help="message-passing rounds")
    p.add_argument("--patch-grid", type=int, default=2, help="input split into G x G patches")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--finetune-epochs", type=int, default=1, help="epochs after pruning, no penalty")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lam", type=float, default=0.05, help="weight of the sparsity penalty")
    p.add_argument("--gate-lr-mult", type=float, default=10.0, help="learning-rate multiplier for gate logits")
    p.add_argument("--warmup-epochs", type=int, default=1, help="ramp the penalty up over these epochs")
    p.add_argument("--wire-cost", choices=["none", "ring"], default="none",
                   help="'ring': penalty grows with distance between blocks on a ring")
    p.add_argument("--threshold", type=float, default=0.05, help="gates below this are pruned")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default="data/mnist")
    p.add_argument("--synthetic", action="store_true", help="use the tiny synthetic task (smoke test)")
    p.add_argument("--limit", type=int, default=0, help="use only the first N training images")
    p.add_argument("--out", default="runs/mnist")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "log.txt", "w", encoding="utf-8")

    def log(msg):
        print(msg)
        log_f.write(msg + "\n")
        log_f.flush()

    if args.synthetic:
        x_tr, y_tr = synthetic_digits(2048, seed=args.seed)
        x_te, y_te = synthetic_digits(512, seed=args.seed + 1)
    else:
        x_tr, y_tr, x_te, y_te = load_mnist(args.data)
    if args.limit:
        x_tr, y_tr = x_tr[: args.limit], y_tr[: args.limit]

    cfg = BlockNetConfig(n_blocks=args.blocks, dim=args.dim, steps=args.steps, patch_grid=args.patch_grid)
    model = BlockNet(cfg).to(dev)
    wire = ring_distance(cfg.n_blocks).to(dev) if args.wire_cost == "ring" else None
    log(f"device {dev}  params {sum(p.numel() for p in model.parameters())}  args {vars(args)}")

    train_epochs(model, x_tr, y_tr, args.epochs, args.lr, args.batch, args.lam, wire, dev, log,
                 warmup_epochs=args.warmup_epochs, gate_lr_mult=args.gate_lr_mult)
    acc_dense = evaluate(model, x_te, y_te)
    model.prune(args.threshold)
    acc_pruned = evaluate(model, x_te, y_te)
    log(f"test acc before prune {acc_dense:.4f}  after prune {acc_pruned:.4f}  {model.structure_summary()}")
    if args.finetune_epochs:
        # fine-tune the weights on the pruned wiring; the gates stay where they are
        train_epochs(model, x_tr, y_tr, args.finetune_epochs, args.lr / 2, args.batch, 0.0, None, dev, log,
                     freeze_gates=True)
    acc_final = evaluate(model, x_te, y_te)
    log(f"test acc final {acc_final:.4f}")

    summary, raw = differentiation_report(model, x_te, y_te, threshold=args.threshold)
    summary.update(test_acc_dense=acc_dense, test_acc_pruned=acc_pruned, test_acc_final=acc_final,
                   structure=model.structure_summary(args.threshold))
    log(json.dumps(summary, indent=2))
    title = f"blocks={cfg.n_blocks} lam={args.lam} wire={args.wire_cost} acc={acc_final:.3f}"
    plot_wiring(raw, out / "wiring.png", args.threshold, title)
    plot_roles(raw, out / "roles.png", title)
    (out / "metrics.json").write_text(json.dumps({"args": vars(args), "config": cfg.to_dict(), **summary},
                                                 indent=2), encoding="utf-8")
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, out / "model.pt")
    log_f.close()
    return summary


if __name__ == "__main__":
    main()
