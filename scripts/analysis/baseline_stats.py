"""Compare the search baselines with the 20 compared algorithms, paired by run.

Uses analysis/metrics_<inst>.pkl for the algorithms and analysis/baselines_<inst>.json for the
baselines; both were scored with the same normalisation and reference point. The algorithm with the
best mean test hypervolume is the reference, as in the main comparison, and every other algorithm and
the two baselines are compared with it by the Wilcoxon signed-rank test paired by seed, with Holm's
correction over all comparisons.

    python scripts/analysis/baseline_stats.py --inst P1,P2,P3,P4
"""
import argparse
import json
import os
import pickle

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ALPHA = 0.05


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default="P1")
    args = ap.parse_args()
    out = {}
    for inst in args.inst.split(","):
        with open(os.path.join(ROOT, "analysis", f"metrics_{inst}.pkl"), "rb") as fh:
            per_run = pickle.load(fh)["per_run"]
        path = os.path.join(ROOT, "analysis", f"baselines_{inst}.json")
        if not os.path.exists(path):
            print(f"{inst}: no baseline results")
            continue
        with open(path, encoding="utf-8") as fh:
            base = json.load(fh)["runs"]

        hv = {}
        for r in per_run:
            hv.setdefault(r["alg"], {})[r["seed"]] = r["hv_test"]
        for r in base:
            hv.setdefault(r["alg"], {})[r["seed"]] = r["hv"]
        seeds = sorted(set.intersection(*(set(v) for v in hv.values())))
        means = {a: float(np.mean([hv[a][s] for s in seeds])) for a in hv}
        best = max((a for a in means if a not in ("RANDOM", "GRID")), key=means.get)   # best algorithm
        others = [a for a in hv if a != best]
        p = []
        for a in others:
            x = np.array([hv[best][s] for s in seeds])
            y = np.array([hv[a][s] for s in seeds])
            p.append(1.0 if np.allclose(x, y) else wilcoxon(x, y).pvalue)
        padj = holm(p)
        rank = sorted(means, key=means.get, reverse=True)
        res = {"best": best, "n_seeds": len(seeds), "means": means,
               "rank": {a: i + 1 for i, a in enumerate(rank)},
               "p_adjusted": {a: float(q) for a, q in zip(others, padj)}}
        out[inst] = res
        print(f"\n=== {inst}  ({len(seeds)} paired runs, reference {best})")
        for i, a in enumerate(rank, 1):
            sd = float(np.std([hv[a][s] for s in seeds], ddof=1))
            mark = "best" if a == best else ("~" if res["p_adjusted"][a] >= ALPHA else "-")
            star = "  <= baseline" if a in ("RANDOM", "GRID") else ""
            print(f"  {i:2d}. {a:12s} {means[a]:.3f} +- {sd:.3f}  {mark}{star}")
    with open(os.path.join(ROOT, "analysis", "baseline_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
