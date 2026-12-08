"""Two switches at two levels (how the pairs are grouped, how the groups are combined): does
each switch get its own blocks, and do they sit at different depths from the boundary (H17)?

For every pair of goals that differ in one factor (environments.goal_factors), every open block
gets goal_selector_test; the two pairs of each factor are averaged. A block is a switch for a
factor when switching it off makes the network ignore that factor's cue (ko_ignored) while it
keeps the inputs where the two goals agree (ko_agree) and still follows the other factor.
Depth is counted on the pruned wiring: hops from the blocks that read the inputs, and hops to
the blocks that are read out.

    python -m experiments.recursive_emergence.nested --root experiments/recursive_emergence/results/phase1_nested --jobs 12
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def hops(adj, start):
    """Shortest number of edges from any block in `start` along adj[i][j] = edge i -> j (BFS)."""
    n = len(adj)
    dist = [np.inf] * n
    frontier = list(start)
    for i in frontier:
        dist[i] = 0
    while frontier:
        nxt = []
        for i in frontier:
            for j in range(n):
                if adj[i][j] and dist[j] == np.inf:
                    dist[j] = dist[i] + 1
                    nxt.append(j)
        frontier = nxt
    return dist


def _one(run_dir, threshold_switch=(0.75, 0.9, 0.25)):
    import torch

    from .environments import LogicTask, goal_factors
    from .metrics import _active, goal_selector_test
    from .model import RecurrentBlockNet, RecurrentConfig
    from .train import accuracy

    torch.set_num_threads(1)
    run_dir = Path(run_dir)
    a = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["args"]
    task = LogicTask.from_args(a)
    ckpt = torch.load(run_dir / "model.pt", map_location="cpu")
    model = RecurrentBlockNet(RecurrentConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    th = a["threshold"]
    acc = {g: accuracy(model, task, g, "all") for g in task.goals}
    factors = {}
    for g0, g1 in itertools.combinations(task.goals, 2):
        f0, f1 = goal_factors(g0), goal_factors(g1)
        diff = [k for k in f0 if f0[k] != f1[k]]
        if len(diff) == 1:
            factors.setdefault(diff[0], []).append((g0, g1))
    active = _active(model, th)
    per = {i: {} for i in active}
    follow = {}
    for f, pairs_ in factors.items():
        rs = [goal_selector_test(model, task, th, goals=p) for p in pairs_]
        follow[f] = float(np.mean([info["follow"] for _, info in rs]))
        for k in ("transfer", "code_transfer", "ko_follow", "ko_agree", "ko_ignored"):
            for idx, i in enumerate(active):
                per[i][f"{f}/{k}"] = float(np.mean([rows[idx][k] for rows, _ in rs]))
    g = model.gates()
    reads = [i for i in active if (g["in"][i] >= th).any()]
    out = [i for i in active if g["out"][i] >= th]
    bb = (g["bb"] >= th).numpy()  # bb[i, j]: block i receives from j
    adj = [[bool(bb[j, i]) and i in active and j in active for j in range(len(bb))] for i in range(len(bb))]
    d_in = hops(adj, reads)
    radj = [[adj[j][i] for j in range(len(adj))] for i in range(len(adj))]
    d_out = hops(radj, out)
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    spec = set()
    for goal in task.goals:
        spec |= {r["block"] for r in m.get("analysis", {}).get("per_goal", {}).get(goal, {}).get("block_pair_test", [])
                 if r["specialised"]}
    ign, agr, other = threshold_switch
    names = sorted(factors)
    rows = []
    for i in active:
        r = {"block": i, "d_in": float(d_in[i]), "d_out": float(d_out[i]), "reads_input": i in reads,
             "read_out": i in out, "pair_specialised": i in spec, **per[i]}
        for f in names:
            o = [h for h in names if h != f]
            r[f"switch/{f}"] = bool(per[i][f"{f}/ko_ignored"] >= ign and per[i][f"{f}/ko_agree"] >= agr
                                    and all(per[i][f"{h}/ko_ignored"] <= other for h in o))
        rows.append(r)
    res = {"run": run_dir.name, "interior": bool(ckpt["config"].get("n_in_blocks")), "acc": acc,
           "follow": follow, "n_active": len(active), "rows": rows}
    m.setdefault("analysis", {})["nested"] = res
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def report(res, min_acc=0.95):
    lines = ["| 基盤 | 種 | 4 目標とも解ける種 | 内部のブロック(平均) | 組の割り当ての切り替え役がある種 "
             "| 組み合わせ方の切り替え役がある種 | 両方が別々のブロックにある種 | 目標の符号の移し替えの最大(割り当て / 組み合わせ方、中央値) |",
             "|---|---|---|---|---|---|---|---|"]
    for interior in (False, True):
        rs = [r for r in res if r["interior"] == interior]
        ok = [r for r in rs if min(r["acc"].values()) >= min_acc]
        if not ok:
            lines.append(f"| {'内部あり' if interior else '全部が境界'} | {len(rs)} | 0 | | | | | |")
            continue
        inner = np.mean([sum(not b["reads_input"] and not b["read_out"] for b in r["rows"]) for r in ok])
        sg = [any(b["switch/grouping"] for b in r["rows"]) for r in ok]
        sr = [any(b["switch/rule"] for b in r["rows"]) for r in ok]
        both = [any(b["switch/grouping"] for b in r["rows"]) and any(b["switch/rule"] for b in r["rows"]) for r in ok]
        cg = np.median([max(b["grouping/code_transfer"] for b in r["rows"]) for r in ok])
        cr = np.median([max(b["rule/code_transfer"] for b in r["rows"]) for r in ok])
        lines.append(f"| {'内部あり' if interior else '全部が境界'} | {len(rs)} | {len(ok)} | {inner:.1f} | {sum(sg)}/{len(ok)} "
                     f"| {sum(sr)}/{len(ok)} | {sum(both)}/{len(ok)} | {cg:.2f} / {cr:.2f} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--min-acc", type=float, default=0.95, help="only networks that solve all goals this well")
    args = p.parse_args(argv)
    dirs = sorted(d.parent for d in Path(args.root).glob("*/model.pt"))
    if args.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.jobs) as ex:
            res = list(ex.map(_one, dirs))
    else:
        res = [_one(d) for d in dirs]
    (Path(args.root) / "nested.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    text = report(res, args.min_acc)
    (Path(args.root) / "nested.md").write_text(text, encoding="utf-8")
    print(text)
    return res


if __name__ == "__main__":
    main()
