"""Compare two groups of finished runs on one goal (e.g. alternating goals vs a fixed goal).

Each group is a glob of run folders; both must have been through `run_experiment blocktest`.
Besides the raw counts, specialisation is compared as a share of the open blocks and among the
seeds that generalise, because both groups can differ in how many blocks stay open and in
held-out accuracy, and the input-permutation test sees specialisation better when both are high.

    python -m experiments.recursive_emergence.compare_groups --goal and_or \
        --a "experiments/recursive_emergence/results/phase1_alt/alt_d8_l0.01_s*" \
        --b "experiments/recursive_emergence/results/phase1_fixed_big/rec_d8_l0.01_s*"
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu


def load(pattern, goal):
    out = []
    for f in sorted(glob.glob(pattern + "/metrics.json")):
        m = json.loads(open(f, encoding="utf-8").read())
        s = m["analysis"]["summary"][goal]
        pairs = set(s["specialised_pairs"])
        blocks = m["structure"]["active_blocks"]
        out.append({"test": m["final"][f"{goal}/test"], "blocks": blocks, "edges": m["structure"]["edges_bb"],
                    "spec": s["n_specialised_blocks"], "share": s["n_specialised_blocks"] / blocks if blocks else 0.0,
                    "division": bool(s["division_of_labour"]),
                    "both_halves": bool(pairs & {0, 1}) and bool(pairs & {2, 3}),
                    "prune_drop": s.get("prune_drop", float("nan"))})
    if not out:
        raise SystemExit(f"no runs match {pattern}")
    return out


def compare(a, b, gen=0.95):
    def col(rs, k):
        return np.array([r[k] for r in rs], float)

    def count(rs, k):
        return int(sum(r[k] for r in rs))

    rows = []
    for k, name in (("test", "未学習入力の正解率"), ("blocks", "残ったブロック"), ("edges", "ブロック間の辺"),
                    ("spec", "特化したブロック"), ("share", "特化したブロックの割合")):
        rows.append((name, f"{col(a, k).mean():.2f}", f"{col(b, k).mean():.2f}",
                     f"{mannwhitneyu(col(a, k), col(b, k)).pvalue:.2g}"))
    ga, gb = [r["spec"] for r in a if r["test"] >= gen], [r["spec"] for r in b if r["test"] >= gen]
    rows.append((f"特化したブロック(正解率 {gen} 以上の種だけ)", f"{np.mean(ga):.2f}(n={len(ga)})",
                 f"{np.mean(gb):.2f}(n={len(gb)})", f"{mannwhitneyu(ga, gb).pvalue:.2g}" if ga and gb else "—"))
    for k, name in (("division", "分業あり"), ("both_halves", "左右の両方に特化")):
        tab = [[count(a, k), len(a) - count(a, k)], [count(b, k), len(b) - count(b, k)]]
        rows.append((name, f"{count(a, k)}/{len(a)}", f"{count(b, k)}/{len(b)}", f"{fisher_exact(tab)[1]:.2g}"))
    drop = max(np.nanmax(col(a, "prune_drop")), np.nanmax(col(b, "prune_drop")))
    return rows, drop


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True, help="glob of the first group's run folders")
    p.add_argument("--b", required=True, help="glob of the second group's run folders")
    p.add_argument("--goal", default="and_or")
    p.add_argument("--names", nargs=2, default=["A", "B"])
    args = p.parse_args(argv)
    rows, drop = compare(load(args.a, args.goal), load(args.b, args.goal))
    print(f"| 指標({args.goal}) | {args.names[0]} | {args.names[1]} | p |\n|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print(f"\nしきい値未満を 0 にしたときの正解率の低下(両群の最大): {drop:.3f}")


if __name__ == "__main__":
    main()
