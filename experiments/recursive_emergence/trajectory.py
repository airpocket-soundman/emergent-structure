"""Follow a run through its saved checkpoints (train.py --save-every) and compare seeds.

For every checkpoint: accuracy, open blocks and edges, single-block specificity
(how many block-pair combinations reach spec >= 0.05, and the largest
concentration), and whether the specificity-selected sets T_k beat random sets
on the held-out inputs. Seeds are then split by the *final* analysis (did any
T_k win at the end) and the two groups' curves are drawn together.

    python -m experiments.recursive_emergence.trajectory --root experiments/recursive_emergence/results/phase1_traj
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import torch

from .environments import LogicTask
from .metrics import _active, block_pair_test, specific_subnetworks
from .model import RecurrentBlockNet, RecurrentConfig
from .train import accuracy


def load_run(run_dir):
    conf = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    a = conf["args"]
    task = LogicTask(goals=tuple(a["goals"]), context=a["context"], test_frac=a["test_frac"], seed=a["seed"])
    return conf, a, task


def trace(run_dir, n_random=100, spec_threshold=0.05, n_perm=1000):
    run_dir = Path(run_dir)
    conf, a, task = load_run(run_dir)
    goal = task.goals[0]
    model = RecurrentBlockNet(RecurrentConfig(**conf["model"]))
    rows = []
    # sort by the number: iter_10000 must come after iter_9750, not after iter_1000
    for f in sorted((run_dir / "ckpt").glob("iter_*.pt"), key=lambda f: int(f.stem.split("_")[1])):
        model.load_state_dict(torch.load(f, map_location="cpu"))
        model.eval()
        st = model.structure_summary(a["threshold"])
        sub, extra = specific_subnetworks(model, task, goal, spec_threshold=spec_threshold, n_random=n_random,
                                          seed=a["seed"], threshold=a["threshold"])
        spec = extra["block_spec"]
        act = _active(model, a["threshold"])
        # does the thresholded structure describe the working network? (0 = yes)
        _, bp = block_pair_test(model, task, goal, n_perm=n_perm, seed=a["seed"], threshold=a["threshold"])
        cut = copy.deepcopy(model)
        cut.prune(a["threshold"])
        prune_drop = accuracy(model, task, goal, "all") - accuracy(cut, task, goal, "all")
        rows.append({
            "iter": int(f.stem.split("_")[1]),
            "train": accuracy(model, task, goal, "train"), "test": accuracy(model, task, goal, "test"),
            "active_blocks": st["active_blocks"], "edges_bb": st["edges_bb"], "self_loops": st["self_loops"],
            "mean_leak": st["mean_leak"],
            "spec_cells": int((spec[act] >= spec_threshold).sum()) if act else 0,
            "spec_blocks": int((spec[act] >= spec_threshold).any(1).sum()) if act else 0,
            "max_concentration": extra["max_concentration"], "prune_drop": prune_drop,
            "n_specialised": bp["n_specialised"], "n_specialised_pairs": len(bp["specialised_pairs"]),
            "division_of_labour": int(bp["division_of_labour"]),
            "tested": sum("specific" in r for r in sub), "wins": sum(bool(r.get("specific")) for r in sub),
        })
    final = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    s = final["analysis"]["summary"][goal]
    return {"run": run_dir.name, "seed": a["seed"], "final_wins": int(s["specific_subnetworks_heldout"]),
            "final_test": final["final"][f"{goal}/test"], "rows": rows}


def _trace_one(job):
    torch.set_num_threads(1)
    return trace(*job)


def late_mean(rows, frac):
    """Mean of the T_k wins over the last `frac` of training (a steadier verdict than the last checkpoint)."""
    start = rows[-1]["iter"] * (1 - frac)
    vals = [r["wins"] for r in rows if r["iter"] >= start]
    return float(np.mean(vals))


def first_iter(rows, cond):
    for r in rows:
        if cond(r):
            return r["iter"]
    return None


def table(traces, warmup, frac=0.2):
    lines = ["| 種 | 最終の勝ち | 後半の勝ちの平均 | 未学習入力 正解率 | 0.95 到達 | 残ブロックが最終値に到達 | 特異ブロック数の最大(時点) "
             "| 勝ちが初めて出た時点 | 勝ちが出た時点の数 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for t in sorted(traces, key=lambda t: (-t["final_wins"], t["seed"])):
        r = t["rows"]
        fb = r[-1]["active_blocks"]
        peak = max(r, key=lambda x: x["spec_blocks"])
        lines.append(f"| {t['seed']} | {t['final_wins']} | {late_mean(r, frac):.2f} | {t['final_test']:.3f} | "
                     f"{first_iter(r, lambda x: x['test'] >= 0.95)} | {first_iter(r, lambda x: x['active_blocks'] <= fb)} | "
                     f"{peak['spec_blocks']} ({peak['iter']}) | {first_iter(r, lambda x: x['wins'] > 0)} | "
                     f"{sum(x['wins'] > 0 for x in r)}/{len(r)} |")
    lines.append(f"\n罰則の立ち上げ(warmup)は 0〜{warmup} 反復。後半 = 学習の最後の {frac:.0%}。"
                 "偶然だけなら 1 時点あたりの勝ちは 4 × 5 % = 0.2 前後。")
    return "\n".join(lines) + "\n"


def wins_at(t, it):
    return next(r["wins"] for r in t["rows"] if r["iter"] == it)


def plot(traces, path, warmup, title="", split_at=None):
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "DejaVu Sans"]
    panels = [("test", "未学習入力の正解率"), ("active_blocks", "開いているブロック数"),
              ("edges_bb", "ブロック間の辺の数"), ("spec_blocks", "特異性 ≥ 0.05 のブロック数"),
              ("max_concentration", "1ブロックの特異性の偏りの最大"), ("wins", "T_k が無作為集合に勝った数"),
              ("prune_drop", "しきい値未満を 0 にしたときの正解率の低下"),
              ("n_specialised", "特化したブロック数(入力の並べ替え検定)")]
    if split_at is None:
        when = "最終解析"
        groups = [("最終的に分業あり", "#257de0", lambda t: t["final_wins"] > 0),
                  ("最終的に分業なし", "#d9822b", lambda t: t["final_wins"] == 0)]
    else:
        when = f"{split_at} 反復の時点"
        groups = [(f"{split_at} 反復で分業あり", "#257de0", lambda t: wins_at(t, split_at) > 0),
                  (f"{split_at} 反復で分業なし", "#d9822b", lambda t: wins_at(t, split_at) == 0)]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.5))
    for ax, (key, name) in zip(axes.flat, panels):
        for label, color, sel in groups:
            ts = [t for t in traces if sel(t)]
            if not ts:
                continue
            its = [r["iter"] for r in ts[0]["rows"]]
            mat = np.array([[r.get(key, np.nan) for r in t["rows"]] for t in ts], float)
            for m in mat:
                ax.plot(its, m, color=color, lw=0.8, alpha=0.35)
            ax.plot(its, np.nanmean(mat, 0), color=color, lw=2.5, label=f"{label}(n={len(ts)}、太線は平均)")
        ax.axvspan(0, warmup, color="#e6e6e6", lw=0)
        if split_at is not None:
            ax.axvline(split_at, color="#191919", lw=1, ls=":")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("反復(灰色 = 罰則の立ち上げ期間)", fontsize=9)
        ax.grid(axis="y", color="#e6e6e6")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"{title}種 {len(traces)} 個の途中経過(色は{when}で分ける)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--n-random", type=int, default=100)
    p.add_argument("--fig", default=None)
    p.add_argument("--jobs", type=int, default=1, help="runs analysed in parallel (one thread each)")
    p.add_argument("--late", type=float, default=0.2, help="fraction of training at the end used for the late mean")
    p.add_argument("--title", default="状態 4 次元・λ=0.02、")
    p.add_argument("--split-at", type=int, default=None, help="colour seeds by their wins at this iteration (default: final)")
    p.add_argument("--from-json", action="store_true", help="reuse root/trajectory.json instead of recomputing")
    args = p.parse_args(argv)
    root = Path(args.root)
    runs = sorted(d for d in root.iterdir() if (d / "ckpt").is_dir() and (d / "metrics.json").exists())
    if args.from_json:
        traces = json.loads((root / "trajectory.json").read_text(encoding="utf-8"))
        for t in traces:
            t["rows"].sort(key=lambda r: r["iter"])
    elif args.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.jobs) as ex:
            traces = list(ex.map(_trace_one, [(d, args.n_random) for d in runs]))
    else:
        traces = [trace(d, args.n_random) for d in runs]
    warmup = json.loads((runs[0] / "config.json").read_text(encoding="utf-8"))["args"]["warmup"]
    (root / "trajectory.json").write_text(json.dumps(traces, indent=1, ensure_ascii=False), encoding="utf-8")
    text = table(traces, warmup, args.late)
    (root / "trajectory.md").write_text(text, encoding="utf-8")
    plot(traces, args.fig or root / "trajectory.png", warmup, args.title, args.split_at)
    print(text)


if __name__ == "__main__":
    main()
