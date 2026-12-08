"""Phase 1 measurements: what each block carries, which blocks each sub-problem
causally needs, and how the wiring compares with a null model.

Correlational:
    probe[i, f]   how well feature f (p_k, the left/right combinations, the
                  answer) can be read linearly from block i's final state
Causal (interventions on all 256 inputs; "soft" = mean probability of the correct answer):
    drop[i, k]    accuracy lost on the inputs where pair k matters when block i
                  is switched off; drop_other[i, k] the same on the inputs where
                  pair k does not matter (specificity)
    subnetwork S_k = blocks with drop[i, k] >= causal_threshold; switching S_k
                  off together is compared with switching off random sets of
                  the same size (the handoff spec makes this comparison required), twice:
                  beats_random  accuracy lost on pair k's inputs (saturates: once any
                                set breaks the network, every set loses ~0.5)
                  specific      specificity = soft loss on pair k's inputs minus soft
                                loss on the other inputs, against the same for random
                                sets of the same size (graded, so it does not stop at chance level)
Structure:
    density, self-loops, reciprocity, strongly connected components, and
    Newman's Q against degree-count-preserving edge shuffles (z-score).

Single-block ablation misses redundancy (two blocks that can stand in for
each other both look unneeded). S_k is therefore also checked as a set.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.sparse.csgraph import connected_components

from emergent.analysis import linear_cka, modularity, spectral_communities

from .environments import N_PAIRS, goal_output, pairs, sensitive_to_pair


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def _acc(model, u, y):
    return (model(u).squeeze(-1) > 0).float().eq(y).float().mean().item() if len(y) else float("nan")


@torch.no_grad()
def _soft(model, u, y):
    """Mean probability given to the correct answer: graded, so it does not stop at chance level."""
    if not len(y):
        return float("nan")
    z = model(u).squeeze(-1)
    return torch.sigmoid((2 * y - 1) * z).mean().item()


def specificity(drop_sensitive, drop_other):
    """How much more a lesion hurts the inputs where pair k matters than the inputs where it does not."""
    return drop_sensitive - drop_other


def _active(model, threshold=0.05):
    """Blocks that are switched on and whose use gate is open (dead blocks are no fair random pick)."""
    use = torch.sigmoid(model.use_logit)
    return [i for i in range(model.cfg.n_blocks) if model.block_keep[i] > 0 and use[i] >= threshold]


class _BlocksOff:
    """Context manager: switch a set of blocks off (zero ablation), then restore."""

    def __init__(self, model, idx):
        self.model, self.idx = model, list(idx)

    def __enter__(self):
        self.saved = self.model.block_keep.clone()
        self.model.block_keep[self.idx] = 0

    def __exit__(self, *exc):
        self.model.block_keep.copy_(self.saved)


def features(x, goal):
    """Environment-side intermediate quantities for probing (never shown to the network)."""
    p = pairs(x)
    a, b, c, d = (0, 2, 1, 3) if goal.endswith("_x") else (0, 1, 2, 3)
    if goal.removesuffix("_x") in ("and_or", "and_and"):
        left, right = p[:, a] * p[:, b], p[:, c] * p[:, d]
    else:
        left, right = torch.maximum(p[:, a], p[:, b]), torch.maximum(p[:, c], p[:, d])
    cols = [p[:, k] for k in range(N_PAIRS)] + [left, right, goal_output(x, goal)]
    names = [f"p{k}" for k in range(N_PAIRS)] + ["left", "right", "y"]
    return torch.stack(cols, 1), names


def probe_score(z_tr, f_tr, z_te, f_te, ridge=1e-2):
    """Ridge linear probe; returns max(0, 2*acc - 1) on held-out inputs (0 = chance, 1 = perfect)."""
    mu, sd = z_tr.mean(0), z_tr.std(0) + 1e-6
    a = np.c_[(z_tr - mu) / sd, np.ones(len(z_tr))]
    b = np.c_[(z_te - mu) / sd, np.ones(len(z_te))]
    w = np.linalg.solve(a.T @ a + ridge * np.eye(a.shape[1]), a.T @ (2 * f_tr - 1))
    acc = ((b @ w > 0).astype(float) == f_te).mean()
    return max(0.0, 2 * acc - 1)


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
@torch.no_grad()
def probe_matrix(model, task, goal):
    model.eval()
    u = task.encode(task.x, goal)
    _, states = model(u, return_states=True)
    h = states[:, -1].numpy()  # (256, n, d)
    f, names = features(task.x, goal)
    f = f.numpy()
    tr, te = task.train_idx.numpy(), task.test_idx.numpy()
    n = h.shape[1]
    out = np.zeros((n, f.shape[1]))
    for i in range(n):
        if model.block_keep[i] == 0:
            continue
        for j in range(f.shape[1]):
            out[i, j] = probe_score(h[tr, i], f[tr, j], h[te, i], f[te, j])
    return out, names, h


@torch.no_grad()
def causal_matrix(model, task, goal):
    """drop[i, k] and drop_other[i, k] for single-block ablations, plus the overall drop."""
    model.eval()
    u, y = task.encode(task.x, goal), goal_output(task.x, goal)
    sens = [sensitive_to_pair(task.x, goal, k) for k in range(N_PAIRS)]
    base = np.array([_acc(model, u[s], y[s]) for s in sens])
    base_other = np.array([_acc(model, u[~s], y[~s]) for s in sens])
    base_all = _acc(model, u, y)
    n = model.cfg.n_blocks
    drop, drop_other, drop_all = np.zeros((n, N_PAIRS)), np.zeros((n, N_PAIRS)), np.zeros(n)
    for i in range(n):
        if model.block_keep[i] == 0:
            continue
        with _BlocksOff(model, [i]):
            drop[i] = base - np.array([_acc(model, u[s], y[s]) for s in sens])
            drop_other[i] = base_other - np.array([_acc(model, u[~s], y[~s]) for s in sens])
            drop_all[i] = base_all - _acc(model, u, y)
    return {"base": base, "drop": drop, "drop_other": drop_other, "drop_all": drop_all, "base_all": base_all}


@torch.no_grad()
def subnetworks(model, task, goal, drop, causal_threshold=0.1, n_random=100, seed=0, threshold=0.05):
    """Causal subnetwork per pair, tested as a set against random sets of the same size."""
    model.eval()
    rng = np.random.default_rng(seed)
    u, y = task.encode(task.x, goal), goal_output(task.x, goal)
    active = _active(model, threshold)
    rows = []
    sets = []
    for k in range(N_PAIRS):
        s = sensitive_to_pair(task.x, goal, k)
        members = [i for i in active if drop[i, k] >= causal_threshold]
        sets.append(set(members))
        row = {"pair": k, "blocks": members, "size": len(members)}
        if members:
            base_k, base_o = _acc(model, u[s], y[s]), _acc(model, u[~s], y[~s])
            soft_k, soft_o = _soft(model, u[s], y[s]), _soft(model, u[~s], y[~s])

            def lesion(idx):
                with _BlocksOff(model, idx):
                    return (base_k - _acc(model, u[s], y[s]), base_o - _acc(model, u[~s], y[~s]),
                            specificity(soft_k - _soft(model, u[s], y[s]), soft_o - _soft(model, u[~s], y[~s])))

            row["drop_set"], row["drop_set_other"], row["spec_set"] = lesion(members)
            rand = np.array([lesion(rng.choice(active, size=len(members), replace=False)) for _ in range(n_random)])
            # (1) does the set hurt pair k more than random sets? (saturates when any set breaks everything)
            row["drop_random_mean"] = float(rand[:, 0].mean())
            row["drop_random_p95"] = float(np.quantile(rand[:, 0], 0.95))
            row["beats_random"] = bool(row["drop_set"] > row["drop_random_p95"])
            # (2) is the damage aimed at pair k more than random damage is? (graded, does not saturate)
            row["spec_random_mean"] = float(rand[:, 2].mean())
            row["spec_random_p95"] = float(np.quantile(rand[:, 2], 0.95))
            row["specific"] = bool(row["spec_set"] > row["spec_random_p95"])
            # the same set's specificity for the other pairs (is it pair k's network, or everyone's?)
            row["spec_set_by_pair"] = []
            for k2 in range(N_PAIRS):
                s2 = sensitive_to_pair(task.x, goal, k2)
                a2, b2 = _soft(model, u[s2], y[s2]), _soft(model, u[~s2], y[~s2])
                with _BlocksOff(model, members):
                    row["spec_set_by_pair"].append(
                        specificity(a2 - _soft(model, u[s2], y[s2]), b2 - _soft(model, u[~s2], y[~s2])))
        rows.append(row)
    union = set().union(*sets)
    shared = {i for i in union if sum(i in s for s in sets) >= 2}
    jac = np.full((N_PAIRS, N_PAIRS), np.nan)
    for a in range(N_PAIRS):
        for b in range(N_PAIRS):
            if sets[a] or sets[b]:
                jac[a, b] = len(sets[a] & sets[b]) / len(sets[a] | sets[b])
    return rows, {"union_size": len(union), "shared_fraction": len(shared) / len(union) if union else float("nan"),
                  "jaccard": jac.tolist()}


@torch.no_grad()
def specific_subnetworks(model, task, goal, spec_threshold=0.05, n_random=200, seed=0, threshold=0.05):
    """Subnetworks chosen by what a block is *for*, not by how much it matters overall.

    spec[i, k] = soft specificity of switching block i off for pair k, measured on
    the training inputs. T_k = blocks with spec[i, k] >= spec_threshold. The set is
    then tested on the held-out inputs only (selection and test use different
    inputs), against random sets of the same size drawn from the open blocks.
    """
    model.eval()
    rng = np.random.default_rng(seed + 7)
    active = _active(model, threshold)
    x_all, n = task.x, model.cfg.n_blocks

    def spec_of(idx_inputs, blocks, k):
        x = x_all[idx_inputs]
        u, y = task.encode(x, goal), goal_output(x, goal)
        s = sensitive_to_pair(x, goal, k)
        if s.sum() == 0 or (~s).sum() == 0:
            return float("nan")
        a0, b0 = _soft(model, u[s], y[s]), _soft(model, u[~s], y[~s])
        with _BlocksOff(model, list(blocks)):
            return specificity(a0 - _soft(model, u[s], y[s]), b0 - _soft(model, u[~s], y[~s]))

    spec = np.zeros((n, N_PAIRS))
    for i in active:
        for k in range(N_PAIRS):
            spec[i, k] = spec_of(task.train_idx, [i], k)
    rows = []
    for k in range(N_PAIRS):
        members = [i for i in active if spec[i, k] >= spec_threshold]
        row = {"pair": k, "blocks": members, "size": len(members)}
        if members and len(members) < len(active):
            row["spec_heldout"] = spec_of(task.test_idx, members, k)
            rand = np.array([spec_of(task.test_idx, rng.choice(active, size=len(members), replace=False), k)
                             for _ in range(n_random)])
            row["spec_random_mean"] = float(np.nanmean(rand))
            row["spec_random_p95"] = float(np.nanquantile(rand, 0.95))
            row["specific"] = bool(row["spec_heldout"] > row["spec_random_p95"])
        rows.append(row)
    conc = [float(spec[i].max() - np.delete(spec[i], spec[i].argmax()).mean()) for i in active]
    return rows, {"block_spec": spec, "max_concentration": max(conc) if conc else float("nan")}


def graph_stats(model, threshold=0.05, n_null=200, seed=0):
    g = {k: v.detach().cpu().numpy() for k, v in model.gates().items()}
    active = np.where(g["use"] >= threshold)[0]
    a = (g["bb"] >= threshold).astype(float)[np.ix_(active, active)]
    w = (g["bb"] * (g["bb"] >= threshold))[np.ix_(active, active)]
    n = len(active)
    off = a.copy()
    np.fill_diagonal(off, 0)
    n_edges = int(off.sum())
    recip = float((off * off.T).sum() / n_edges) if n_edges else float("nan")
    n_scc, labels = connected_components(off, directed=True, connection="strong") if n else (0, [])
    largest_scc = int(np.bincount(labels).max()) if n else 0
    sym = w + w.T
    np.fill_diagonal(sym, 0)
    q = modularity(sym, spectral_communities(sym)) if n > 1 and sym.sum() > 0 else 0.0
    rng = np.random.default_rng(seed)
    null = []
    if n > 2 and n_edges:
        pos = np.argwhere(~np.eye(n, dtype=bool))
        vals = w[off > 0]
        for _ in range(n_null):  # same number of edges and weights, placed at random
            r = np.zeros((n, n))
            pick = pos[rng.choice(len(pos), size=n_edges, replace=False)]
            r[pick[:, 0], pick[:, 1]] = rng.permutation(vals)
            rs = r + r.T
            null.append(modularity(rs, spectral_communities(rs)) if rs.sum() > 0 else 0.0)
    null = np.array(null)
    return {
        "active_blocks": int(n), "edges_bb": n_edges, "self_loops": int(np.trace(a)),
        "density_bb": float(n_edges / max(n * (n - 1), 1)), "reciprocity": recip,
        "n_scc": int(n_scc), "largest_scc": largest_scc,
        "modularity_q": float(q),
        "q_null_mean": float(null.mean()) if len(null) else float("nan"),
        "q_z": float((q - null.mean()) / (null.std() + 1e-9)) if len(null) else float("nan"),
    }


@torch.no_grad()
def block_pair_test(model, task, goal, n_perm=1000, alpha=0.05, seed=0, threshold=0.05):
    """Is a single block specialised to one sub-problem? A test whose power does not depend on the block count.

    The set tests above compare T_k with random sets of the same size. With few
    open blocks there are only a handful of such sets (5 blocks, size 2: 10 sets,
    T_k among them), so the 95th percentile can never be beaten. Here the
    randomisation is over *inputs* instead:

      d_i(x)  = probability of the correct answer lost on input x when block i is off
      pair    = argmax_k spec_i,k on the training inputs (chosen there only)
      stat    = mean d_i on held-out inputs where that pair matters
                - mean d_i on the other held-out inputs
      null    = the same with the "pair matters" labels shuffled over the held-out inputs

    A block counts as specialised if p < alpha / (number of open blocks)
    (Bonferroni within the network). Division of labour = at least two
    specialised blocks whose preferred pairs differ.
    """
    model.eval()
    rng = np.random.default_rng(seed + 11)
    active = _active(model, threshold)

    def per_input_loss(idx, block):
        x = task.x[idx]
        u, y = task.encode(x, goal), goal_output(x, goal)
        sign = 2 * y - 1
        base = torch.sigmoid(sign * model(u).squeeze(-1))
        with _BlocksOff(model, [block]):
            off = torch.sigmoid(sign * model(u).squeeze(-1))
        return (base - off).numpy(), x

    def stat(d, s):
        return d[s].mean() - d[~s].mean() if s.any() and (~s).any() else np.nan

    rows = []
    for i in active:
        d_tr, x_tr = per_input_loss(task.train_idx, i)
        spec_tr = [stat(d_tr, sensitive_to_pair(x_tr, goal, k).numpy()) for k in range(N_PAIRS)]
        k = int(np.nanargmax(spec_tr))
        d_te, x_te = per_input_loss(task.test_idx, i)
        s = sensitive_to_pair(x_te, goal, k).numpy()
        obs = stat(d_te, s)
        null = np.array([stat(d_te, rng.permutation(s)) for _ in range(n_perm)])
        p = (1 + np.sum(null >= obs)) / (1 + n_perm)
        rows.append({"block": i, "pair": k, "spec_train": float(spec_tr[k]), "spec_heldout": float(obs), "p": float(p)})
    cut = alpha / max(len(active), 1)
    for r in rows:
        r["specialised"] = bool(r["p"] < cut)
    pairs_ = sorted({r["pair"] for r in rows if r["specialised"]})
    return rows, {"n_specialised": sum(r["specialised"] for r in rows), "specialised_pairs": pairs_,
                  "division_of_labour": len(pairs_) >= 2}


def analyse(model, task, threshold=0.05, causal_threshold=0.1, seed=0):
    model = model.cpu().eval()
    per_goal, raw = {}, {"goals": {}}
    for goal in task.goals:
        probe, fnames, h = probe_matrix(model, task, goal)
        causal = causal_matrix(model, task, goal)
        subs, overlap = subnetworks(model, task, goal, causal["drop"], causal_threshold, seed=seed, threshold=threshold)
        spec_subs, spec_info = specific_subnetworks(model, task, goal, seed=seed, threshold=threshold)
        bp_rows, bp = block_pair_test(model, task, goal, seed=seed, threshold=threshold)
        active =[i for i in range(model.cfg.n_blocks) if model.block_keep[i] > 0]
        ckas = [linear_cka(h[:, i], h[:, j]) for a_, i in enumerate(active) for j in active[a_ + 1:]]
        per_goal[goal] = {
            "accuracy_all": causal["base_all"],
            "subnetworks": subs, "overlap": overlap,
            "specific_subnetworks": spec_subs, "max_block_concentration": spec_info["max_concentration"],
            "block_pair_test": bp_rows, **bp,
            "max_single_drop": float(causal["drop_all"].max()),
            "mean_pairwise_cka": float(np.mean(ckas)) if ckas else float("nan"),
            "probe_best": {f: float(probe[:, j].max()) for j, f in enumerate(fnames)},
        }
        raw["goals"][goal] = {"probe": probe, "probe_names": fnames, "block_spec": spec_info["block_spec"], **causal}
    graph = graph_stats(model, threshold, seed=seed)
    summary = {"graph": graph}
    for goal, r in per_goal.items():
        summary[goal] = {
            "accuracy_all": round(r["accuracy_all"], 4),
            "subnetwork_sizes": [s["size"] for s in r["subnetworks"]],
            "subnetworks_beating_random": sum(bool(s.get("beats_random")) for s in r["subnetworks"]),
            "subnetworks_specific": sum(bool(s.get("specific")) for s in r["subnetworks"]),
            "specific_subnetwork_sizes": [s["size"] for s in r["specific_subnetworks"]],
            "specific_subnetworks_heldout": sum(bool(s.get("specific")) for s in r["specific_subnetworks"]),
            "max_block_concentration": r["max_block_concentration"],
            "n_specialised_blocks": r["n_specialised"],
            "specialised_pairs": r["specialised_pairs"],
            "division_of_labour": r["division_of_labour"],
            "shared_fraction": r["overlap"]["shared_fraction"],
            "mean_pairwise_cka": r["mean_pairwise_cka"],
            "probe_best": r["probe_best"],
        }
    if len(task.goals) > 1:  # do the goals reuse the same blocks for the same pair?
        g0, g1 = task.goals[:2]
        cross = []
        for k in range(N_PAIRS):
            a = set(per_goal[g0]["subnetworks"][k]["blocks"])
            b = set(per_goal[g1]["subnetworks"][k]["blocks"])
            cross.append(len(a & b) / len(a | b) if a | b else float("nan"))
        summary["cross_goal_jaccard"] = cross
    return {"summary": summary, "per_goal": per_goal}, raw


@torch.no_grad()
def _run_with_override(model, u, override=None):
    """Logits after the usual steps; ``override`` = (block, (b, steps, d) states) replaces that
    block's state at every step with a recorded trajectory. Also returns the (b, steps, n, d) states."""
    g = model.gates()
    src = model.sources(u)
    h = torch.zeros(u.shape[0], model.cfg.n_blocks, model.cfg.dim)
    states = []
    for t in range(model.cfg.steps):
        h = model.step(h, src, g)
        if override is not None:
            h = h.clone()
            h[:, override[0]] = override[1][:, t]
        states.append(h)
    return model.readout(h, g).squeeze(-1), torch.stack(states, 1)


@torch.no_grad()
def goal_selector_test(model, task, threshold=0.05, goals=None):
    """Does one block carry *which* goal is asked, apart from the blocks that compute the pairs?

    Needs two goals and the goal cue (task.context). On the inputs where the two goals give
    different answers (D) the network must follow the cue; on the others (A) it need not.

      transfer_i = run with cue B, but block i's state replaced at every step by its trajectory
                   under cue A; the balanced share of D inputs answered as goal A would (both
                   directions averaged). 0 = block i carries no goal identity, 1 = it alone
                   decides which goal the network computes.
      code_transfer = the same, but adding to block i's state under cue B only the
                   input-averaged difference between its states under A and B: a code for the
                   goal that is the same for every input. A block that holds the answer moves
                   with the input and does not pass this test; a selector does.
      code_purity = share of that difference that is the same for every input (1 = pure code)
      knockout   = block i off: cue-following on D, accuracy on A, and the fraction of D inputs
                   answered the same under both cues (the cue is ignored).

    Nothing here names a block as a selector beforehand; every open block gets the same test.
    """
    goals = tuple(task.goals) if goals is None else tuple(goals)
    if not task.context or len(goals) != 2 or not set(goals) <= set(task.goals):
        raise ValueError("goal_selector_test needs the goal cue and two of the task's goals")
    model.eval()
    g0, g1 = goals
    x = task.x
    y = {g: goal_output(x, g) for g in goals}
    u = {g: task.encode(x, g) for g in goals}
    dis = y[g0] != y[g1]
    agr = ~dis

    def towards(out, src_g):
        """Balanced share of D answered as src_g would: the mean over its two answer classes, so
        an output pushed to a constant scores 0.5 (on D the two goals' answers are 1:2, which would
        otherwise make a constant look like a partial transfer). 0 = untouched, 1 = full transfer."""
        hit = (out[dis] > 0).float().eq(y[src_g][dis]).float()
        cls = y[src_g][dis]
        return float((hit[cls == 1].mean() + hit[cls == 0].mean()) / 2)

    def summary(out):
        pred = {g: (out[g] > 0).float() for g in goals}
        follow = np.mean([pred[g][dis].eq(y[g][dis]).float().mean().item() for g in goals])
        agree = np.mean([pred[g][agr].eq(y[g][agr]).float().mean().item() for g in goals])
        ignored = pred[g0][dis].eq(pred[g1][dis]).float().mean().item()
        return float(follow), float(agree), float(ignored)

    base, states = {}, {}
    for g in goals:
        base[g], states[g] = _run_with_override(model, u[g])
    follow0, agree0, _ = summary(base)
    active = _active(model, threshold)
    gates = model.gates()
    n_bits = task.n_sources - len(task.goals)
    rows = []
    for i in active:
        tr = []
        for src_g, dst_g in ((g0, g1), (g1, g0)):
            out, _ = _run_with_override(model, u[dst_g], (i, states[src_g][:, :, i]))
            tr.append(towards(out, src_g))
        # only the input-independent part of the goal difference: a goal code, not the answer
        code, purity = [], []
        for src_g, dst_g in ((g0, g1), (g1, g0)):
            delta = states[src_g][:, :, i] - states[dst_g][:, :, i]
            shift = delta.mean(0, keepdim=True)
            out, _ = _run_with_override(model, u[dst_g], (i, states[dst_g][:, :, i] + shift))
            code.append(towards(out, src_g))
            purity.append((shift.pow(2).sum() / delta.pow(2).sum(-1).sum(-1).mean().clamp(min=1e-12)).item())
        with _BlocksOff(model, [i]):
            follow, agree, ignored = summary({g: model(u[g]).squeeze(-1) for g in goals})
        rows.append({"block": i, "transfer": float(np.mean(tr)), "code_transfer": float(np.mean(code)),
                     "code_purity": float(np.mean(purity)),
                     "ko_follow": follow, "ko_agree": agree, "ko_ignored": ignored,
                     "reads_cue": bool((gates["in"][i, n_bits:] >= threshold).any())})
    # all cue readers swapped together: does the goal identity pass only through them?
    readers = [r["block"] for r in rows if r["reads_cue"]]
    tr_readers = float("nan")
    if readers:
        tr = []
        for src_g, dst_g in ((g0, g1), (g1, g0)):
            g = model.gates()
            src = model.sources(u[dst_g])
            h = torch.zeros(len(x), model.cfg.n_blocks, model.cfg.dim)
            for t in range(model.cfg.steps):
                h = model.step(h, src, g).clone()
                h[:, readers] = states[src_g][:, t, readers]
            out = model.readout(h, g).squeeze(-1)
            tr.append(towards(out, src_g))
        tr_readers = float(np.mean(tr))
    return rows, {"follow": follow0, "agree": agree0, "n_disagree": int(dis.sum()),
                  "n_cue_readers": len(readers), "transfer_cue_readers": tr_readers}
