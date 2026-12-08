"""Run a grid of training runs (lam x wire cost x seed) and summarise them.

    python -m emergent.sweep run --lams 0 0.03 0.1 0.3 0.5 1 --seeds 0 1 2 3 4 --root runs/e1a
    python -m emergent.sweep summary --root runs/e1a --fig docs/figures/e1a_sweep.png

``run`` skips runs whose metrics.json already exists, so an interrupted sweep
can be resumed. ``summary`` writes summary.csv (one row per run) and
summary.md (mean and std per setting) into the root, and an optional figure.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

# (key in the table, label, how to read it from metrics.json)
METRICS = [
    ("acc", "テスト精度", lambda m: m["test_acc_final"]),
    ("blocks", "残ったブロック", lambda m: m["active_blocks"]),
    ("edges_bb", "ブロック間の辺", lambda m: m["structure"]["edges_bb"]),
    ("edges_out", "読み出しの辺", lambda m: m["structure"]["edges_out"]),
    ("input_spec", "入力の偏り", lambda m: m["input_specialisation"]),
    ("ablation_spec", "除去の偏り(クラス)", lambda m: m["ablation_specialisation"]),
    ("class_var", "クラスで説明できる分散", lambda m: m.get("class_variance_ratio", float("nan"))),
    ("differentiation", "表現の違い (1-CKA)", lambda m: m["differentiation"]),
    ("gini", "重要度のジニ", lambda m: m["importance_gini"]),
    ("max_imp", "止めたときの最大低下", lambda m: m["max_block_importance"]),
    ("q", "モジュール性 Q", lambda m: m["modularity_q"]),
]


def run_name(lam, wire, seed):
    return f"lam{lam:g}_{wire}_s{seed}"


def cmd_run(args):
    from .train import main as train_main

    root = Path(args.root)
    todo = [(lam, wire, seed) for wire in args.wire_costs for lam in args.lams for seed in args.seeds]
    for k, (lam, wire, seed) in enumerate(todo, 1):
        out = root / run_name(lam, wire, seed)
        if (out / "metrics.json").exists():
            print(f"[{k}/{len(todo)}] skip {out}")
            continue
        print(f"[{k}/{len(todo)}] {out}", flush=True)
        train_main(["--lam", str(lam), "--wire-cost", wire, "--seed", str(seed), "--epochs", str(args.epochs),
                    "--out", str(out), *args.extra])


def load(root):
    rows = []
    for f in sorted(Path(root).glob("*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        a = m["args"]
        row = {"run": f.parent.name, "lam": a["lam"], "wire": a["wire_cost"], "seed": a["seed"]}
        row.update({key: float(get(m)) for key, _, get in METRICS})
        rows.append(row)
    return rows


def group(rows):
    out = {}
    for r in rows:
        out.setdefault((r["wire"], r["lam"]), []).append(r)
    return dict(sorted(out.items()))


def fmt(v, key):
    if key in ("blocks", "edges_bb", "edges_out"):
        return f"{v:.1f}"
    if key == "acc":
        return f"{v:.4f}"
    return f"{v:.2f}"


def cmd_summary(args):
    root = Path(args.root)
    rows = load(root)
    if not rows:
        raise SystemExit(f"no runs under {root}")
    with open(root / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    groups = group(rows)
    head = ["配線コスト", "λ", "種"] + [label for _, label, _ in METRICS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for (wire, lam), rs in groups.items():
        cells = [wire, f"{lam:g}", str(len(rs))]
        for key, _, _ in METRICS:
            v = np.array([r[key] for r in rs])
            cells.append(f"{fmt(v.mean(), key)} ± {fmt(v.std(), key)}")
        lines.append("| " + " | ".join(cells) + " |")
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if args.fig:
        plot(groups, args.fig)


def plot(groups, path):
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "DejaVu Sans"]
    wires = sorted({w for w, _ in groups})
    lams = sorted({lam for _, lam in groups})
    xpos = {lam: i for i, lam in enumerate(lams)}  # categorical x: lam=0 sits on the axis too
    colors = {"none": "#257de0", "ring": "#d9822b", "grid": "#2e9e6b"}
    keys = ["acc", "blocks", "edges_bb", "edges_out", "input_spec", "ablation_spec", "differentiation", "gini", "q"]
    labels = {k: lab for k, lab, _ in METRICS}
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.5))
    for ax, key in zip(axes.flat, keys):
        for j, wire in enumerate(wires):
            off = (j - (len(wires) - 1) / 2) * 0.12
            xs, means = [], []
            for lam in lams:
                rs = groups.get((wire, lam))
                if not rs:
                    continue
                v = np.array([r[key] for r in rs])
                ax.scatter(np.full(len(v), xpos[lam] + off), v, s=14, color=colors.get(wire, "#666666"),
                           alpha=0.35, linewidths=0)
                xs.append(xpos[lam] + off)
                means.append(v.mean())
            ax.plot(xs, means, "-o", lw=2, ms=6, color=colors.get(wire, "#666666"),
                    label=f"配線コスト {wire}" if len(wires) > 1 else None)
        ax.set_title(labels[key], fontsize=11, color="#191919")
        ax.set_xticks(range(len(lams)), [f"{lam:g}" for lam in lams])
        ax.set_xlabel("λ(疎さのペナルティ)", fontsize=9, color="#666666")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=9)
    if len(wires) > 1:
        axes.flat[0].legend(frameon=False, fontsize=9)
    fig.suptitle("E1a: 疎さのペナルティ λ と構造の指標(薄い点 = 各種、線 = 平均)", fontsize=12)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"wrote {path}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--lams", type=float, nargs="+", default=[0, 0.03, 0.1, 0.3, 0.5, 1.0])
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    r.add_argument("--wire-costs", nargs="+", default=["none"])
    r.add_argument("--epochs", type=int, default=10)
    r.add_argument("--root", default="runs/e1a")
    r.add_argument("extra", nargs=argparse.REMAINDER, help="passed on to emergent.train after --")
    s = sub.add_parser("summary")
    s.add_argument("--root", default="runs/e1a")
    s.add_argument("--fig", default="")
    args = p.parse_args(argv)
    if args.cmd == "run" and args.extra[:1] == ["--"]:
        args.extra = args.extra[1:]
    return args


def main(argv=None):
    args = parse_args(argv)
    {"run": cmd_run, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
