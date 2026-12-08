"""Run named Phase 1 comparison groups over several seeds, then summarise.

    python -m experiments.recursive_emergence.run_experiment run --groups rec ff rec_lam0 alt mixed --seeds 0 1 2 3 4 --jobs 3
    python -m experiments.recursive_emergence.run_experiment summary

Each group is a set of train.py arguments. Runs that already have metrics.json
are skipped, so an interrupted sweep can be resumed. Runs go through separate
processes on the CPU (these models are tiny; the GPU is left to other work).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path("experiments/recursive_emergence/results/phase1")

# name -> (description, train.py arguments)
GROUPS = {
    "rec": ("共有リカレント基盤(自己ループ・任意方向)、and_or のみ", ["--goals", "and_or"]),
    "ff": ("比較群: 固定順序のフィードフォワード(DAG、記憶なし)", ["--goals", "and_or", "--topology", "ff"]),
    "rec_lam0": ("rec から疎さのペナルティを外す", ["--goals", "and_or", "--lam", "0"]),
    "alt": ("and_or と or_and を 500 反復ごとに入れ替え(合図なし、Kashtan & Alon 型)",
            ["--goals", "and_or", "or_and", "--schedule", "alternate", "--switch-every", "500"]),
    "mixed": ("and_or と or_and を同時に学習(どちらかの合図を入力)",
              ["--goals", "and_or", "or_and", "--schedule", "mixed", "--context"]),
    "rec_small": ("rec のブロックを小さく(状態 4 次元)、ペナルティを弱く(λ=0.02)",
                  ["--goals", "and_or", "--dim", "4", "--lam", "0.02"]),
    "ff_small": ("ff を rec_small と同じ大きさで", ["--goals", "and_or", "--topology", "ff", "--dim", "4", "--lam", "0.02"]),
}
COMMON = ["--iters", "3000", "--device", "cpu", "--log-every", "250"]


def grid_groups(dims, lams):
    """Register rec_d{dim}_l{lam} groups for the size x sparsity search."""
    names = []
    for d in dims:
        for lam in lams:
            name = f"rec_d{d}_l{lam:g}"
            GROUPS[name] = (f"rec、状態 {d} 次元、λ={lam:g}", ["--goals", "and_or", "--dim", str(d), "--lam", str(lam)])
            names.append(name)
    return names


def run_one(group, seed, root):
    out = root / f"{group}_s{seed}"
    if (out / "metrics.json").exists():
        return f"skip {out}"
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}
    cmd = [sys.executable, "-m", "experiments.recursive_emergence.train", *COMMON, *GROUPS[group][1],
           "--seed", str(seed), "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env)
    if r.returncode:
        return f"FAILED {out}\n{r.stderr[-2000:]}"
    return f"done {out}  " + r.stdout.strip().splitlines()[-1]


def cmd_run(args):
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    groups = list(args.groups or ([] if args.grid_dims else GROUPS))
    if args.grid_dims:
        groups += grid_groups(args.grid_dims, args.grid_lams)
    jobs = [(g, s) for g in groups for s in args.seeds]
    with ThreadPoolExecutor(args.jobs) as ex:
        for msg in ex.map(lambda gs: run_one(*gs, root), jobs):
            print(msg, flush=True)


def row_of(m):
    a = m["args"] if "args" in m else {}
    s = m["analysis"]["summary"]
    goals = [k for k in s if k not in ("graph", "cross_goal_jaccard")]
    # with alternating goals the network only solves the goal it learnt last; analyse that one
    main_goal = max(goals, key=lambda g: m["final"][f"{g}/all"])
    g0 = s[main_goal]
    subs = m["analysis"]["per_goal"][main_goal]["subnetworks"]
    sizes = [r["size"] for r in subs]
    return {
        "test_acc": float(np.mean([m["final"][f"{g}/test"] for g in goals])),
        "train_acc": float(np.mean([m["final"][f"{g}/train"] for g in goals])),
        "blocks": s["graph"]["active_blocks"],
        "edges_bb": s["graph"]["edges_bb"],
        "self_loops": s["graph"]["self_loops"],
        "reciprocity": s["graph"]["reciprocity"],
        "q": s["graph"]["modularity_q"],
        "q_z": s["graph"]["q_z"],
        "subnet_size": float(np.mean(sizes)),
        "subnets_beat_random": g0["subnetworks_beating_random"],
        "subnets_specific": g0.get("subnetworks_specific", float("nan")),
        "spec_subnets_heldout": g0.get("specific_subnetworks_heldout", float("nan")),
        "spec_subnet_size": float(np.mean(g0["specific_subnetwork_sizes"])) if "specific_subnetwork_sizes" in g0 else float("nan"),
        "concentration": g0.get("max_block_concentration", float("nan")),
        # specificity-chosen subnetworks that could be tested (non-empty, smaller than all open blocks) and won
        "spec_tested": sum("spec_heldout" in r for r in m["analysis"]["per_goal"][main_goal].get("specific_subnetworks", [])),
        "spec_won": sum(bool(r.get("specific")) for r in m["analysis"]["per_goal"][main_goal].get("specific_subnetworks", [])),
        "spec_margin": float(np.nanmean([r["spec_set"] - r["spec_random_p95"] for r in subs if "spec_set" in r]))
        if any("spec_set" in r for r in subs) else float("nan"),
        "shared_fraction": g0["shared_fraction"],
        "probe_pairs": float(np.mean([g0["probe_best"][f"p{k}"] for k in range(4)])),
        "probe_y": g0["probe_best"]["y"],
        "cka": g0["mean_pairwise_cka"],
        "cross_goal_jaccard": float(np.nanmean(s["cross_goal_jaccard"])) if "cross_goal_jaccard" in s else float("nan"),
        "leak": m["structure"]["mean_leak"],
        # input-permutation block test (power does not depend on the block count)
        "prune_drop": g0.get("prune_drop", float("nan")),
        "n_specialised": g0.get("n_specialised_blocks", float("nan")),
        "division": float(g0["division_of_labour"]) if "division_of_labour" in g0 else float("nan"),
        # pairs 0,1 form one half of the formula and 2,3 the other: are both halves served?
        "both_halves": float(any(k < 2 for k in g0["specialised_pairs"]) and any(k >= 2 for k in g0["specialised_pairs"]))
        if "specialised_pairs" in g0 else float("nan"),
    }


LABELS = {
    "test_acc": "未学習入力の正解率", "train_acc": "学習入力の正解率", "blocks": "残ったブロック",
    "edges_bb": "ブロック間の辺", "self_loops": "自己ループ", "reciprocity": "相互結合の割合",
    "q": "モジュール性 Q", "q_z": "Q の z(対照比)", "subnet_size": "部分ネットの大きさ(平均)",
    "subnets_beat_random": "ランダムに勝つ部分ネット(精度低下、4つ中)",
    "subnets_specific": "ランダムより特異的な部分ネット(4つ中)", "spec_margin": "特異性 − ランダムの95%点(平均)",
    "spec_subnets_heldout": "特異性で選んだ部分ネットが未学習入力でランダムに勝つ数(4つ中)",
    "spec_subnet_size": "特異性で選んだ部分ネットの大きさ", "concentration": "1ブロックの特異性の偏り(最大)", "shared_fraction": "部分ネットの共有率",
    "probe_pairs": "XOR の読み出し(最良ブロック)", "probe_y": "答えの読み出し(最良ブロック)",
    "cka": "ブロック間 CKA", "cross_goal_jaccard": "課題間で同じ部分ネットを使う度合い", "leak": "更新の速さ a",
    "prune_drop": "しきい値未満を 0 にしたときの正解率の低下", "n_specialised": "特化したブロック(入力の並べ替え検定)", "division": "分業あり(担当が 2 組以上)の種の割合",
    "both_halves": "式の左右両方に特化ブロックがある種の割合",
}


def cmd_summary(args):
    root = Path(args.root)
    groups = {}
    for f in sorted(root.glob("*/metrics.json")):
        g = f.parent.name.rsplit("_s", 1)[0]
        groups.setdefault(g, []).append(row_of(json.loads(f.read_text(encoding="utf-8"))))
    if not groups:
        raise SystemExit(f"no runs under {root}")
    keys = list(LABELS)
    order = [g for g in GROUPS if g in groups] + [g for g in groups if g not in GROUPS]
    lines = ["| 指標 | " + " | ".join(f"{g}(n={len(groups[g])})" for g in order) + " |",
             "|---|" + "---|" * len(order)]
    for k in keys:
        cells = []
        for g in order:
            v = np.array([r[k] for r in groups[g]], float)
            cells.append("—" if np.all(np.isnan(v)) else f"{np.nanmean(v):.2f} ± {np.nanstd(v):.2f}")
        lines.append(f"| {LABELS[k]} | " + " | ".join(cells) + " |")
    desc = ["", *[f"- **{g}**: {GROUPS[g][0]}" for g in order if g in GROUPS]]
    text = "\n".join(lines + desc) + "\n"
    (root / "summary.md").write_text(text, encoding="utf-8")
    print(text)


def cmd_reanalyse(args):
    from .train import reanalyse

    dirs = sorted(f.parent for f in Path(args.root).glob("*/model.pt"))

    def one(d):
        reanalyse(d)
        return f"reanalysed {d}"

    with ThreadPoolExecutor(args.jobs) as ex:
        for msg in ex.map(one, dirs):
            print(msg, flush=True)


def _blocktest_one(run_dir):
    """Add the input-permutation block test to a finished run's metrics.json (nothing else is recomputed)."""
    import torch

    from .environments import LogicTask
    from .metrics import block_pair_test
    from .model import RecurrentBlockNet, RecurrentConfig

    torch.set_num_threads(1)
    run_dir = Path(run_dir)
    a = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["args"]
    task = LogicTask(goals=tuple(a["goals"]), context=a["context"], test_frac=a["test_frac"], seed=a["seed"])
    ckpt = torch.load(run_dir / "model.pt", map_location="cpu")
    model = RecurrentBlockNet(RecurrentConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    from .train import accuracy

    cut = copy.deepcopy(model)
    cut.prune(a["threshold"])
    for goal in task.goals:
        rows, info = block_pair_test(model, task, goal, seed=a["seed"], threshold=a["threshold"])
        m["analysis"]["per_goal"][goal].update({"block_pair_test": rows, **info})
        m["analysis"]["summary"][goal].update({
            # accuracy lost when every gate below the threshold is set to zero: 0 means the
            # counted structure is the working one; large means sub-threshold gates still carry signal
            "prune_drop": accuracy(model, task, goal, "all") - accuracy(cut, task, goal, "all"),
            "n_specialised_blocks": info["n_specialised"],
                                               "specialised_pairs": info["specialised_pairs"],
                                               "division_of_labour": info["division_of_labour"]})
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    return run_dir.name


def cmd_blocktest(args):
    from concurrent.futures import ProcessPoolExecutor

    dirs = sorted(f.parent for f in Path(args.root).glob("*/model.pt"))
    with ProcessPoolExecutor(args.jobs) as ex:
        for name in ex.map(_blocktest_one, dirs):
            print(f"block test added: {name}", flush=True)


def cmd_grid(args):
    """Heatmaps of the size x sparsity search (groups named rec_d{dim}_l{lam})."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    import re

    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "DejaVu Sans"]
    cells = {}
    for f in sorted(Path(args.root).glob("rec_d*_l*_s*/metrics.json")):
        mt = re.match(r"rec_d(\d+)_l([\d.e-]+)_s\d+$", f.parent.name)
        if mt:
            cells.setdefault((int(mt[1]), float(mt[2])), []).append(row_of(json.loads(f.read_text(encoding="utf-8"))))
    if not cells:
        raise SystemExit(f"no grid runs under {args.root}")
    dims = sorted({d for d, _ in cells})
    lams = sorted({lam for _, lam in cells})
    keys = [("test_acc", "Greens", (0.5, 1)), ("blocks", "Blues", (0, 16)), ("prune_drop", "Reds", (0, 0.3)),
            ("spec_subnets_heldout", "Purples", (0, 4)), ("n_specialised", "Oranges", (0, None)),
            ("division", "Oranges", (0, 1))]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    from scipy.stats import binomtest

    lines = ["| 状態次元 | λ | 種 | " + " | ".join(LABELS[k] for k, _, _ in keys)
             + " | 勝った / 検定できた部分ネット | 二項検定 p(偶然 5 % に対して) | 1 つ以上勝った種 "
             "| 分業ありの種(並べ替え検定) | その二項検定 p(5 % に対して) | 左右両方に特化ブロックがある種 |",
             "|---|---|---|" + "---|" * (len(keys) + 6)]
    for (d, lam), rs in sorted(cells.items()):
        vals = [f"{np.nanmean([r[k] for r in rs]):.2f} ± {np.nanstd([r[k] for r in rs]):.2f}" for k, _, _ in keys]
        tested, won = sum(r["spec_tested"] for r in rs), sum(r["spec_won"] for r in rs)
        pval = binomtest(won, tested, 0.05, alternative="greater").pvalue if tested else float("nan")
        seeds_won = sum(r["spec_won"] > 0 for r in rs)
        div = [r["division"] for r in rs if np.isfinite(r["division"])]
        n_div = int(sum(div))
        # under no specialisation at all, a network shows division with probability <= 5 % (Bonferroni per block)
        p_div = binomtest(n_div, len(div), 0.05, alternative="greater").pvalue if div else float("nan")
        halves = int(sum(r["both_halves"] for r in rs if np.isfinite(r["both_halves"])))
        lines.append(f"| {d} | {lam:g} | {len(rs)} | " + " | ".join(vals) +
                     f" | {won} / {tested} | {pval:.2g} | {seeds_won} / {len(rs)} | {n_div} / {len(div)} | {p_div:.2g} "
                     f"| {halves} / {len(div)} |")
    for ax, (k, cmap, lim) in zip(axes.flat, keys):
        m = np.full((len(dims), len(lams)), np.nan)
        for (d, lam), rs in cells.items():
            m[dims.index(d), lams.index(lam)] = np.nanmean([r[k] for r in rs])
        if lim == "sym":
            v = np.nanmax(np.abs(m)) or 1
            lim = (-v, v)
        im = ax.imshow(m, cmap=cmap, aspect="auto", vmin=None if lim is None else lim[0],
                       vmax=None if lim is None else lim[1])
        for i in range(len(dims)):
            for j in range(len(lams)):
                if np.isfinite(m[i, j]):
                    dark = im.norm(m[i, j]) > 0.6  # light text on the dark end of the colour map
                    ax.text(j, i, f"{m[i, j]:.2f}" if abs(m[i, j]) < 10 else f"{m[i, j]:.0f}", ha="center", va="center",
                            fontsize=8, color="#ffffff" if dark else "#191919")
        ax.set_xticks(range(len(lams)), [f"{x:g}" for x in lams])
        ax.set_yticks(range(len(dims)), [str(x) for x in dims])
        ax.set_xlabel("λ(疎さのペナルティ)", fontsize=9)
        ax.set_ylabel("ブロックの状態次元", fontsize=9)
        ax.set_title(LABELS[k], fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle("Phase 1: ブロックの大きさ × 疎さ(and_or、種ごとの平均)", fontsize=12)
    fig.tight_layout()
    out = Path(args.fig)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    text = "\n".join(lines) + "\n"
    (Path(args.root) / "grid.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {out}")


def cmd_seeds(args):
    """Per-seed table for one group: what goes with specific subnetworks appearing?"""
    from scipy.stats import spearmanr

    rows = []
    for f in sorted(Path(args.root).glob(f"{args.group}_s*/metrics.json"), key=lambda f: int(f.parent.name.rsplit("_s", 1)[1])):
        m = json.loads(f.read_text(encoding="utf-8"))
        r = row_of(m)
        hist = m["history"]
        first = next((h["iter"] for h in hist if h["and_or/train"] >= 0.99), float("nan"))
        rows.append({"seed": int(f.parent.name.rsplit("_s", 1)[1]), "won": r["spec_won"], "tested": r["spec_tested"],
                     "test_acc": r["test_acc"], "blocks": r["blocks"], "edges_bb": r["edges_bb"],
                     "self_loops": r["self_loops"], "reciprocity": r["reciprocity"], "concentration": r["concentration"],
                     "spec_subnet_size": r["spec_subnet_size"], "cka": r["cka"], "iter_train_099": first,
                     "n_specialised": r["n_specialised"], "division": r["division"]})
    if not rows:
        raise SystemExit(f"no runs for {args.group}")
    keys = [k for k in rows[0] if k != "seed"]
    lines = ["| 種 | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for r in rows:
        lines.append(f"| {r['seed']} | " + " | ".join(f"{r[k]:.3g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + " |")
    won = np.array([r["won"] for r in rows], float)
    corr = []
    for k in keys:
        if k in ("won", "tested"):
            continue
        v = np.array([r[k] for r in rows], float)
        ok = np.isfinite(v)
        if ok.sum() > 3 and np.std(v[ok]) > 0 and np.std(won[ok]) > 0:
            rho, p = spearmanr(won[ok], v[ok])
            corr.append(f"| {k} | {rho:.2f} | {p:.2g} |")
    text = "\n".join(lines + ["", "勝った数との順位相関(Spearman)", "", "| 指標 | ρ | p |", "|---|---|---|", *corr]) + "\n"
    (Path(args.root) / f"seeds_{args.group}.md").write_text(text, encoding="utf-8")
    print(text)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--groups", nargs="+", default=None, choices=list(GROUPS),
                   help="named groups (default: all of them, unless --grid-dims is given)")
    r.add_argument("--grid-dims", type=int, nargs="+", default=None, help="state sizes for the rec_d*_l* grid")
    r.add_argument("--grid-lams", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.05])
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    r.add_argument("--jobs", type=int, default=3)
    r.add_argument("--root", default=str(ROOT))
    s = sub.add_parser("summary")
    s.add_argument("--root", default=str(ROOT))
    ra = sub.add_parser("reanalyse", help="recompute the analysis of every saved run under --root")
    ra.add_argument("--root", default=str(ROOT))
    ra.add_argument("--jobs", type=int, default=4)
    bt = sub.add_parser("blocktest", help="add the input-permutation block test to every saved run under --root")
    bt.add_argument("--root", default=str(ROOT))
    bt.add_argument("--jobs", type=int, default=12)
    gr = sub.add_parser("grid", help="heatmaps of the rec_d*_l* runs")
    gr.add_argument("--root", default=str(ROOT))
    gr.add_argument("--fig", default="experiments/recursive_emergence/results/phase1/grid.png")
    sd = sub.add_parser("seeds", help="per-seed table of one group and what correlates with subnetworks appearing")
    sd.add_argument("group")
    sd.add_argument("--root", default=str(ROOT))
    args = p.parse_args(argv)
    {"run": cmd_run, "summary": cmd_summary, "reanalyse": cmd_reanalyse, "blocktest": cmd_blocktest, "grid": cmd_grid, "seeds": cmd_seeds}[args.cmd](args)


if __name__ == "__main__":
    main()
