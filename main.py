"""Run the experiment: MSMP+ (replication) and MSMP+U, bootstrap evaluation, results and figure.

Examples:
    python main.py                       # both methods, 10 bootstraps, results/ folder
    python main.py --quick               # 3 bootstraps, for a fast check
    python main.py --methods msmp+       # only the MSMP+ replication
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tvdedup.data import load_products
from tvdedup.evaluation import auc_table, bootstrap_splits, run_method, summarize
from tvdedup.plots import plot_metrics

METHODS = ("msmp+", "msmp+u")


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _run(a):
    return run_method(*a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/TVs-all-merged.json", help="TVs-all-merged.json (or the .zip)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--bootstraps", type=int, default=10, help="number of bootstraps (assignment: at least 5)")
    ap.add_argument("--lsh-grid", choices=["fine", "t"], default="fine",
                    help="fine: grid over rows r and bands b (default); t: one (b, r) per threshold t (see --step)")
    ap.add_argument("--step", type=float, default=0.05, help="step of the threshold sweep t in [0, 1] (--lsh-grid t)")
    ap.add_argument("--jobs", type=int, default=min(len(METHODS), os.cpu_count() or 1),
                    help="methods run in parallel processes")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--msm-input", choices=["cleaned", "raw"], default="cleaned",
                    help="data MSM works on: cleaned (MSMP+ pipeline) or raw lower-cased text (as in the MSM paper)")
    ap.add_argument("--tmwm-rules", choices=["all", "codes-conflict", "codes"], default="codes",
                    help="TMWM model-word rules on product codes only (default) or on all title model words (as published)")
    ap.add_argument("--quick", action="store_true", help="3 bootstraps, for a fast check")
    args = ap.parse_args()
    if args.quick:
        args.bootstraps, args.step = 3, 0.1

    os.makedirs(args.out, exist_ok=True)
    products = load_products(args.data)
    print(f"{len(products)} products from {len({p.shop for p in products})} shops")
    splits = bootstrap_splits(len(products), args.bootstraps, args.seed)
    print(f"{len(splits)} bootstraps; mean train / test size "
          f"{np.mean([len(s[0]) for s in splits]):.0f} / {np.mean([len(s[1]) for s in splits]):.0f}")
    targets = np.round(np.arange(0.0, 1.0 + 1e-9, args.step), 4)

    t0 = time.time()
    run_args = [(name, name, products, splits, targets, args.seed, args.msm_input, args.tmwm_rules, args.lsh_grid)
                for name in args.methods]
    rows = []
    if args.jobs > 1 and len(run_args) > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            for out in ex.map(_run, run_args):
                rows += out
    else:
        for a in run_args:
            rows += _run(a)
    print(f"all methods finished in {time.time() - t0:.0f}s")

    summary = summarize(rows)
    write_csv(os.path.join(args.out, "results_raw.csv"), rows)
    write_csv(os.path.join(args.out, "results_summary.csv"), summary)
    plot_metrics(summary, os.path.join(args.out, "metrics_vs_fraction"))
    if len(args.methods) > 1:
        aucs = auc_table(summary)
        write_csv(os.path.join(args.out, "auc.csv"), aucs)
        print("\nArea under the curve (trapezoid rule, common range of fractions):")
        for a in aucs:
            print("  {method:9s} PQ {auc_pq:.4f}  PC {auc_pc:.4f}  F1* {auc_f1_star:.4f}  F1 {auc_f1:.4f}".format(**a))
    print("\nMSM on all pairs (no LSH), mean F1 over bootstraps:")
    for r in summary:
        if r["setting"] == "all pairs":
            print(f"  {r['method']:9s} F1 {r['f1']:.3f}")
    print(f"\nResults written to {args.out}/")


if __name__ == "__main__":
    main()
