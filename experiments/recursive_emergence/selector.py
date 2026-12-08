"""Look for blocks that carry which goal is asked (goal_selector_test) in runs with two goals
and the goal cue, and set them beside the blocks specialised to the XOR pairs (block_pair_test).

    python -m experiments.recursive_emergence.selector --roots experiments/recursive_emergence/results/phase1_altcue \
        experiments/recursive_emergence/results/phase1_mixed --jobs 12
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _one(run_dir):
    import torch

    from .environments import LogicTask
    from .metrics import goal_selector_test
    from .model import RecurrentBlockNet, RecurrentConfig

    torch.set_num_threads(1)
    run_dir = Path(run_dir)
    a = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["args"]
    task = LogicTask.from_args(a)
    ckpt = torch.load(run_dir / "model.pt", map_location="cpu")
    model = RecurrentBlockNet(RecurrentConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    rows, info = goal_selector_test(model, task, threshold=a["threshold"])
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    spec = set()
    for g in task.goals:
        spec |= {r["block"] for r in m["analysis"]["per_goal"][g].get("block_pair_test", []) if r["specialised"]}
    gates = model.gates()
    for r in rows:
        r["pair_specialised"] = r["block"] in spec
    m["analysis"]["goal_selector"] = {"rows": rows, **info}
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"run": run_dir.name, "group": run_dir.name.split("_d")[0], "rows": rows, **info,
            "share_spec_and_or": m["analysis"]["summary"]["and_or"]["n_specialised_blocks"]
            / max(1, m["structure"]["active_blocks"]),
            "bb": (gates["bb"] >= a["threshold"]).float().numpy().tolist()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roots", nargs="+", required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--selector-at", type=float, default=0.8, help="balanced code transfer (0.5 = a constant output) at which a block counts as a selector")
    p.add_argument("--min-follow", type=float, default=0.95, help="only networks that follow the cue this well")
    p.add_argument("--out", default=None, help="write the per-run results as JSON here")
    args = p.parse_args(argv)
    dirs = sorted(d.parent for r in args.roots for d in Path(r).glob("*/model.pt"))
    if args.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.jobs) as ex:
            res = list(ex.map(_one, dirs))
    else:
        res = [_one(d) for d in dirs]
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("| 群 | 種 | 合図に従える種 | 最大の transfer(中央値) | 最大の code_transfer(中央値) | 選択役(code_transfer ≥ "
          f"{args.selector_at})がある種 | 選択役のうち組に特化 | 選択役のうち合図を直接読む | 合図を読むブロック全体の transfer |")
    print("|---|---|---|---|---|---|---|---|---|")
    for grp in sorted({r["group"] for r in res}):
        rs = [r for r in res if r["group"] == grp]
        ok = [r for r in rs if r["follow"] >= args.min_follow]
        mx = [max(b["transfer"] for b in r["rows"]) for r in ok]
        sel = [[b for b in r["rows"] if b["code_transfer"] >= args.selector_at] for r in ok]
        mxc = [max(b["code_transfer"] for b in r["rows"]) for r in ok]
        flat = [b for s in sel for b in s]
        print(f"| {grp} | {len(rs)} | {len(ok)} | {np.median(mx):.2f} | {np.median(mxc):.2f} | {sum(bool(s) for s in sel)}/{len(ok)} | "
              f"{sum(b['pair_specialised'] for b in flat)}/{len(flat)} | {sum(b['reads_cue'] for b in flat)}/{len(flat)} | "
              f"{np.nanmedian([r['transfer_cue_readers'] for r in ok]):.2f} |")
    return res


if __name__ == "__main__":
    main()
