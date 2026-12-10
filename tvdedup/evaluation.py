"""Bootstrap evaluation (assignment + Sect. 4 of Hartveld et al. 2018).

Per bootstrap N products are drawn with replacement. The distinct drawn products (about 63%)
are the training set, the products never drawn are the test set. For every LSH setting (b, r),
plus one setting that compares all pairs (MSM without pre-selection, fraction 1):

  train  LSH -> MSM -> clustering; the MSM weights and epsilon with the best F1 are selected
  test   LSH -> MSM -> clustering with those weights, and
           PQ  = duplicates found / comparisons made
           PC  = duplicates found / total duplicates
           F1* = harmonic mean of PQ and PC
           F1  = harmonic mean of precision and recall of the predicted duplicate pairs
           fraction of comparisons = comparisons made / total number of possible comparisons

As in the assignment and in MSMP+ (Sect. 4.3: "the candidate duplicate-pairs found by LSH divided
by the total number of possible comparisons"), a comparison is a candidate pair proposed by LSH,
and the denominator is all N(N-1)/2 pairs of the test set. This measures the LSH step on its own.
The same measures counting only the candidate pairs MSM really scores (different shops, no
conflicting brands), relative to the pairs MSM scores without LSH, are kept in the columns
`fraction_msm`, `pq_msm`, `pc_msm` and `f1_star_msm`.

Every bootstrap uses its own min-hash functions (seed + bootstrap number), so the spread over the
bootstraps includes the randomness of LSH.

A pair is a true duplicate when both products have the same modelID (the gold standard; the
modelID is used nowhere else). TP/FP/FN are counted over pairs of products, as the assignment
defines them.
"""
import itertools
from collections import defaultdict

import numpy as np

from .features import build_binary_representation, preprocess
from .lsh import MinHasher, band_configs, candidate_pairs, grid_configs
from .msm import (ALPHA_GRID, BETA_GRID, COSW_GRID, DELTA_GRID, EPS_GRID, MU_GRID, PairTable,
                  cluster_f1, neighbour_sets)

METRICS = ("fraction", "pq", "pc", "f1_star", "f1", "fraction_msm", "pq_msm", "pc_msm", "f1_star_msm")
PARAM_GRID = list(itertools.product(ALPHA_GRID, BETA_GRID, COSW_GRID, DELTA_GRID, MU_GRID))


def bootstrap_splits(n, n_boot, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        train = np.unique(rng.integers(0, n, n))
        mask = np.ones(n, dtype=bool)
        mask[train] = False
        out.append((train, np.nonzero(mask)[0]))
    return out


def gold_neighbours(products, members):
    """Per local index, the set of local indices with the same modelID."""
    groups = defaultdict(list)
    for local, g in enumerate(members):
        groups[products[g].model_id].append(local)
    nb = [set() for _ in members]
    n_pairs = 0
    for ids in groups.values():
        for a, b in itertools.combinations(ids, 2):
            nb[a].add(b)
            nb[b].add(a)
            n_pairs += 1
    return nb, n_pairs


def all_pairs(n):
    a, b = np.triu_indices(n, 1)
    return a.astype(np.int64), b.astype(np.int64)


def tune(table, members, a, b, gold_nb, n_gold):
    """Grid search of the MSM weights and epsilon on the training split; returns (params, eps, F1)."""
    a, b, rows = table.lookup(members, a, b)
    if len(rows) == 0:
        return PARAM_GRID[0], EPS_GRID[0], 0.0
    finite = neighbour_sets(len(members), a, b)
    best = (-1.0, PARAM_GRID[0], EPS_GRID[0])
    for params in PARAM_GRID:
        f1s = cluster_f1(len(members), a, b, table.distance(rows, *params), finite, gold_nb, n_gold, EPS_GRID)
        k = int(np.argmax(f1s))
        if f1s[k] > best[0]:
            best = (f1s[k], params, EPS_GRID[k])
    return best[1], best[2], best[0]


def hmean(x, y):
    return 2 * x * y / (x + y) if x + y else 0.0


def run_method(name, mode, products, splits, targets, seed, msm_input="cleaned", tmwm_rules="codes",
               lsh_grid="fine", log=print):
    """msm_input: 'cleaned' (MSM sees the cleaned data of this method) or 'raw' (MSM sees the
    lower-cased raw data, as in the MSM paper). tmwm_rules: see msm.TMWM_RULES.
    lsh_grid: 'fine' (grid over r and b, lsh.grid_configs) or 't' (one (b, r) per target t)."""
    docs = preprocess(products, mode)
    vocab, index_lists = build_binary_representation(docs)
    k = int(round(0.5 * len(vocab)))                 # 50% of the binary vector size
    lsh = grid_configs(k) if lsh_grid == "fine" else band_configs(k, targets)
    configs = lsh + [(None, 0, 0, None)]     # last one: all pairs (MSM only)
    log(f"[{name}] |MW| = {len(vocab)}, {k} min-hashes, {len(configs) - 1} (b, r) settings + all pairs")
    msm_docs = docs if msm_input == "cleaned" else preprocess(products, "raw")
    table = PairTable(msm_docs, tmwm_rules=tmwm_rules, log=log)

    rows_out = []
    for bi, (train, test) in enumerate(splits):
        sig = MinHasher(k, len(vocab), seed + bi).signatures(index_lists)   # new hash functions per bootstrap
        gold_tr, n_gold_tr = gold_neighbours(products, train)
        gold_te, n_gold_te = gold_neighbours(products, test)
        total_te = len(test) * (len(test) - 1) // 2
        total_msm_te = int(np.triu(table.idx[np.ix_(test, test)] >= 0, 1).sum())
        for t_target, bands, r, t_act in configs:
            if bands:
                a_tr, b_tr = candidate_pairs(sig[:, train], bands, r)
                a_te, b_te = candidate_pairs(sig[:, test], bands, r)
            else:
                a_tr, b_tr = all_pairs(len(train))
                a_te, b_te = all_pairs(len(test))
            params, eps, f1_train = tune(table, train, a_tr, b_tr, gold_tr, n_gold_tr)

            n_c = len(a_te)
            found_all = sum(1 for x, y in zip(a_te.tolist(), b_te.tolist()) if y in gold_te[x])
            a, b, rws = table.lookup(test, a_te, b_te)
            n_msm = len(rws)
            found = sum(1 for x, y in zip(a.tolist(), b.tolist()) if y in gold_te[x])
            pq = found_all / n_c if n_c else 0.0
            pc = found_all / n_gold_te if n_gold_te else 0.0
            pq_msm = found / n_msm if n_msm else 0.0
            pc_msm = found / n_gold_te if n_gold_te else 0.0
            if len(rws):
                f1 = cluster_f1(len(test), a, b, table.distance(rws, *params),
                                neighbour_sets(len(test), a, b), gold_te, n_gold_te, [eps])[0]
            else:
                f1 = 0.0
            rows_out.append(dict(
                method=name, bootstrap=bi, setting="all pairs" if not bands else f"b={bands},r={r}",
                t_target=t_target if bands else "", bands=bands, rows=r, t_actual=t_act if bands else "",
                alpha=params[0], beta=params[1], cos_w=params[2], delta=params[3], mu=params[4], eps=eps,
                f1_train=f1_train, candidates=n_c, comparisons=n_msm, duplicates=n_gold_te,
                fraction=n_c / total_te, pq=pq, pc=pc, f1_star=hmean(pq, pc), f1=f1,
                fraction_msm=n_msm / total_msm_te, pq_msm=pq_msm, pc_msm=pc_msm,
                f1_star_msm=hmean(pq_msm, pc_msm),
            ))
        log(f"[{name}] bootstrap {bi + 1}/{len(splits)}: train {len(train)}, test {len(test)}, "
            f"test duplicates {n_gold_te}")
    return rows_out


def summarize(rows):
    """Average over the bootstraps for every (method, setting)."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["setting"])].append(r)
    out = []
    for (method, setting), rs in groups.items():
        row = dict(method=method, setting=setting, t_target=rs[0]["t_target"], bands=rs[0]["bands"],
                   rows=rs[0]["rows"], t_actual=rs[0]["t_actual"], n_bootstraps=len(rs))
        for k in METRICS:
            row[k] = float(np.mean([r[k] for r in rs]))
            row[k + "_sd"] = float(np.std([r[k] for r in rs], ddof=1)) if len(rs) > 1 else 0.0
        out.append(row)
    out.sort(key=lambda r: (r["method"], -r["fraction"]))
    return out


def auc(x, y):
    order = np.argsort(x)
    x, y = np.asarray(x)[order], np.asarray(y)[order]
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0))


def auc_table(summary):
    """Area under each curve (trapezoid rule) on the fraction range that all methods cover."""
    methods = sorted({r["method"] for r in summary})
    curves = {m: sorted((r for r in summary if r["method"] == m), key=lambda r: r["fraction"]) for m in methods}
    lo = max(c[0]["fraction"] for c in curves.values())
    hi = min(c[-1]["fraction"] for c in curves.values())
    grid = np.linspace(lo, hi, 1000)
    out = []
    for m in methods:
        xs = np.array([r["fraction"] for r in curves[m]])
        x = np.unique(xs)                       # np.interp needs increasing x: average ties
        row = dict(method=m, fraction_from=lo, fraction_to=hi)
        for k in ("pq", "pc", "f1_star", "f1"):
            ys = np.array([r[k] for r in curves[m]])
            y = np.array([ys[xs == v].mean() for v in x])
            row["auc_" + k] = auc(grid, np.interp(grid, x, y))
        out.append(row)
    return out
