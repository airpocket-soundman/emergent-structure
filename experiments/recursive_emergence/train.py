"""Phase 1: train the recurrent block substrate on the 8-bit logic task, then
measure which blocks the task causally uses.

    python -m experiments.recursive_emergence.train --goals and_or --out experiments/recursive_emergence/results/smoke --iters 300 --device cpu
    python -m experiments.recursive_emergence.train --goals and_or or_and --schedule alternate --switch-every 500

Schedules:
    mixed      every iteration trains on all listed goals (pass --context so the
               network can tell them apart)
    alternate  one goal at a time, switching every --switch-every iterations
               (Kashtan & Alon's modularly varying goals; no cue unless --context)
Learning here is plain backpropagation through time on the final-step output;
no intermediate answers, roles or wiring are given to the network.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .environments import GOALS, LogicTask
from .model import RecurrentBlockNet, RecurrentConfig


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except Exception:  # noqa: BLE001 - provenance is best effort
        return "unknown"


@torch.no_grad()
def accuracy(model, task, goal, part="test", dev="cpu"):
    model.eval()
    u, y, _ = task.split(goal, part)
    pred = (model(u.to(dev)).squeeze(-1) > 0).float().cpu()
    return float((pred == y).float().mean())


def goal_at(it, goals, schedule, switch_every):
    if schedule == "alternate":
        return [goals[(it // switch_every) % len(goals)]]
    return list(goals)


def train(model, task, args, dev, log=print):
    gate_ids = {id(p) for p in model.gate_parameters()}
    rest = [p for p in model.parameters() if id(p) not in gate_ids and p.requires_grad]
    opt = torch.optim.Adam([
        {"params": rest, "lr": args.lr},
        {"params": model.gate_parameters(), "lr": args.lr * args.gate_lr_mult},
    ])
    gen = torch.Generator().manual_seed(args.seed + 1)
    history = []
    t0 = time.time()
    save_every = getattr(args, "save_every", 0)
    prune_every = getattr(args, "prune_every", 0)
    scale_decay = getattr(args, "scale_decay", 0.0)
    ckpt_dir = Path(args.out) / "ckpt" if save_every else None
    if ckpt_dir:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ckpt_dir / "iter_0000.pt")
    for it in range(args.iters):
        model.train()
        ramp = min(1.0, it / max(1, args.warmup)) if args.warmup else 1.0
        ce = 0.0
        for goal in goal_at(it, task.goals, args.schedule, args.switch_every):
            u, y, _ = task.split(goal, "train", noise=args.noise, gen=gen)
            ce = ce + F.binary_cross_entropy_with_logits(model(u.to(dev)).squeeze(-1), y.to(dev))
        pen = model.sparsity_penalty()
        loss = ce + args.lam * ramp * pen
        if scale_decay:
            # bound the downstream gain, so a gate cannot shrink below the threshold while
            # the LayerNorm gain and the readout grow to keep its signal alive
            loss = loss + scale_decay * (model.ln_w.pow(2).mean() + model.head.weight.pow(2).sum())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at iteration {it}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        if prune_every and it + 1 > args.warmup and (it + 1) % prune_every == 0:
            with torch.no_grad():
                model.prune(args.threshold)  # what is below the threshold is cut for good
        if ckpt_dir and ((it + 1) % save_every == 0 or it == args.iters - 1):
            torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                       ckpt_dir / f"iter_{it + 1:04d}.pt")
        if (it + 1) % args.log_every == 0 or it == args.iters - 1:
            rec = {"iter": it + 1, "ce": ce.item(), "penalty": pen.item(),
                   **{f"{g}/{p}": accuracy(model, task, g, p, dev) for g in task.goals for p in ("train", "test")},
                   **model.structure_summary(args.threshold)}
            history.append(rec)
            accs = "  ".join(f"{g} {rec[g + '/train']:.3f}/{rec[g + '/test']:.3f}" for g in task.goals)
            log(f"iter {it + 1}  ce {ce.item():.4f}  pen {pen.item():.3f}  acc(train/test) {accs}  "
                f"blocks {rec['active_blocks']} bb {rec['edges_bb']} self {rec['self_loops']} "
                f"leak {rec['mean_leak']:.2f}  ({time.time() - t0:.0f}s)")
    return history


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--goals", nargs="+", default=["and_or"], choices=GOALS)
    p.add_argument("--schedule", choices=["mixed", "alternate"], default="mixed")
    p.add_argument("--switch-every", type=int, default=500)
    p.add_argument("--context", action="store_true", help="give a one-hot cue of the goal as input sources")
    p.add_argument("--test-frac", type=float, default=0.25)
    p.add_argument("--shuffle-labels", action="store_true",
                   help="control: train on the answers of a fixed random permutation of the inputs")
    p.add_argument("--noise", type=float, default=0.0, help="Gaussian noise on the +-1 inputs during training")
    p.add_argument("--blocks", type=int, default=16)
    p.add_argument("--dim", type=int, default=16)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--topology", choices=["all", "noself", "ff"], default="all")
    p.add_argument("--leak", type=float, default=0.5)
    p.add_argument("--fixed-leak", action="store_true")
    p.add_argument("--in-blocks", type=int, default=0, help="only the first N blocks read the inputs (0 = all)")
    p.add_argument("--out-blocks", type=int, default=0, help="only the last N blocks are read out (0 = all)")
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--gate-lr-mult", type=float, default=10.0)
    p.add_argument("--lam", type=float, default=0.05, help="weight of the gate sparsity penalty")
    p.add_argument("--warmup", type=int, default=500, help="iterations over which the penalty ramps up")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--threshold", type=float, default=0.05)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--prune-every", type=int, default=0,
                   help="after the warmup, cut every gate below --threshold every N iterations (0 = never)")
    p.add_argument("--scale-decay", type=float, default=0.0,
                   help="L2 weight on the LayerNorm gains (mean) and the readout weights (sum)")
    p.add_argument("--save-every", type=int, default=0, help="save the weights every N iterations into out/ckpt (0 = off)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--no-analysis", action="store_true")
    p.add_argument("--out", default="experiments/recursive_emergence/results/run")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                       "cpu" if args.device == "auto" else args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "log.txt", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    task = LogicTask.from_args(args)
    cfg = RecurrentConfig(n_blocks=args.blocks, dim=args.dim, n_sources=task.n_sources, steps=args.steps,
                          topology=args.topology, leak_init=args.leak, learn_leak=not args.fixed_leak,
                          n_in_blocks=args.in_blocks, n_out_blocks=args.out_blocks)
    model = RecurrentBlockNet(cfg).to(dev)
    provenance = {"commit": git_commit(), "torch": torch.__version__, "python": platform.python_version(),
                  "device": str(dev), "deterministic_note": "CUDA einsum may be non-deterministic"}
    (out / "config.json").write_text(json.dumps({"args": vars(args), "model": cfg.to_dict(), **provenance},
                                                indent=2), encoding="utf-8")
    log(f"device {dev}  params {sum(p.numel() for p in model.parameters())}  commit {provenance['commit']}")
    history = train(model, task, args, dev, log)
    model = model.cpu()
    result = {"history": history,
              "final": {f"{g}/{p}": accuracy(model, task, g, p) for g in task.goals for p in ("train", "test", "all")},
              "structure": model.structure_summary(args.threshold)}
    if not args.no_analysis:
        from .metrics import analyse
        from .visualize import plot_run

        result["analysis"], raw = analyse(model, task, threshold=args.threshold, seed=args.seed)
        plot_run(model, task, history, raw, out / "overview.png", title=out.name)
        log(json.dumps(result["analysis"]["summary"], indent=2, ensure_ascii=False))
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, out / "model.pt")
    log(f"final {json.dumps(result['final'])}")
    log_f.close()
    return result



def reanalyse(run_dir):
    """Recompute the analysis of a finished run from its saved model (after the metrics change)."""
    from .metrics import analyse
    from .visualize import plot_run

    run_dir = Path(run_dir)
    conf = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    a = conf["args"]
    task = LogicTask.from_args(a)
    ckpt = torch.load(run_dir / "model.pt", map_location="cpu")
    model = RecurrentBlockNet(RecurrentConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    result = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    result["analysis"], raw = analyse(model, task, threshold=a["threshold"], seed=a["seed"])
    plot_run(model, task, result["history"], raw, run_dir / "overview.png", title=run_dir.name)
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
