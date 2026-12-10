"""Numbers for the paper, computed from the output of main.py and from the data.

    python analysis.py                      # reads results/, writes results/table_results.csv
    python analysis.py --results my_results --data data/TVs-all-merged.json

Writes
    table_results.csv   PC and F1 at fixed fractions of comparisons for both methods, the paired
                        Wilcoxon p-value over the bootstraps, and the AUC (from auc.csv)
    data_stats.txt      size of the data, duplicates, vocabulary sizes, and how many true
                        duplicate pairs the published TMWM conflict rule labels as different

The LSH settings do not land exactly on 2%, 5%, ... of the comparisons, so in every bootstrap the
value at a fixed fraction is read from the curve by linear interpolation between the two nearest
settings (settings with the same fraction are averaged first).
"""
import argparse
import csv
import itertools
import os
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from tvdedup.data import load_products
from tvdedup.features import build_binary_representation, preprocess

FRACTIONS = (0.02, 0.05, 0.10, 0.20)
METHODS = ("msmp+", "msmp+u")
NAMES = {"msmp+": "MSMP+", "msmp+u": "MSMP+U"}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def value_at(rows, method, bootstrap, fraction, key):
    """Value of `key` at `fraction` of the comparisons in one bootstrap (linear interpolation)."""
    pts = [(float(r["fraction"]), float(r[key])) for r in rows
           if r["method"] == method and int(r["bootstrap"]) == bootstrap and r["setting"] != "all pairs"]
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    xu = np.unique(x)
    yu = np.array([y[x == v].mean() for v in xu])
    return float(np.interp(fraction, xu, yu))


def all_pairs(rows, method, bootstrap, key):
    return next(float(r[key]) for r in rows if r["method"] == method
                and int(r["bootstrap"]) == bootstrap and r["setting"] == "all pairs")


def results_table(results_dir):
    raw = read_csv(os.path.join(results_dir, "results_raw.csv"))
    auc = {r["method"]: r for r in read_csv(os.path.join(results_dir, "auc.csv"))}
    boots = sorted({int(r["bootstrap"]) for r in raw})
    out = []
    for key in ("pc", "f1"):
        cols = {}
        for f in FRACTIONS:
            cols[f"{f:.0%}"] = {m: [value_at(raw, m, b, f, key) for b in boots] for m in METHODS}
        if key == "f1":
            cols["all pairs"] = {m: [all_pairs(raw, m, b, key) for b in boots] for m in METHODS}
        for m in METHODS:
            row = dict(measure=key, row=NAMES[m])
            for c, vals in cols.items():
                row[c] = round(float(np.mean(vals[m])), 3)
            row["AUC"] = round(float(auc[m][f"auc_{key}"]), 3)
            out.append(row)
        row = dict(measure=key, row="Wilcoxon p")
        for c, vals in cols.items():
            a, b = np.array(vals["msmp+u"]), np.array(vals["msmp+"])
            row[c] = round(float(wilcoxon(a, b).pvalue), 3) if np.any(a != b) else 1.0
        row["AUC"] = ""
        out.append(row)
    return out


def data_stats(data_path):
    from tvdedup.msm import _Prepared, _tmwm_components

    products = load_products(data_path)
    lines = [f"products: {len(products)}"]
    groups = defaultdict(list)
    for p in products:
        groups[p.model_id].append(p.idx)
    pairs = [(a, b) for ids in groups.values() for a, b in itertools.combinations(ids, 2)]
    cross = [(a, b) for a, b in pairs if products[a].shop != products[b].shop]
    lines.append(f"duplicate pairs: {len(pairs)} ({len(pairs) - len(cross)} within one shop)")
    for mode in METHODS:
        docs = preprocess(products, mode)
        vocab, _ = build_binary_representation(docs)
        lines.append(f"{NAMES[mode]}: {len(vocab)} model words, {round(0.5 * len(vocab))} hash functions")
    docs = preprocess(products, "msmp+")
    keys = {k: i for i, k in enumerate(sorted({k for d in docs for k in d.kv}))}
    prep = [_Prepared(d, keys) for d in docs]
    conflicts = int(sum(_tmwm_components(prep[a], prep[b], "all")[1] for a, b in cross))
    lines.append(f"cross-shop duplicate pairs that the published TMWM conflict rule labels as "
                 f"different: {conflicts} of {len(cross)}")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="folder with the output of main.py")
    ap.add_argument("--data", default="data/TVs-all-merged.json")
    args = ap.parse_args()

    table = results_table(args.results)
    path = os.path.join(args.results, "table_results.csv")
    cols = ["measure", "row"] + [f"{f:.0%}" for f in FRACTIONS] + ["all pairs", "AUC"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(table)
    print(f"wrote {path}")
    for r in table:
        print("  " + " | ".join(str(r.get(c, "")) for c in cols))

    stats = data_stats(args.data)
    path = os.path.join(args.results, "data_stats.txt")
    with open(path, "w") as f:
        f.write("\n".join(stats) + "\n")
    print(f"wrote {path}")
    for s in stats:
        print("  " + s)


if __name__ == "__main__":
    main()
