"""E4 summary: one row per scenario from analysis_e4/<scenario>/e3_P1.pkl, and the efficacy x tolerance heat map.

For every scenario: whether a test-feasible policy found by the runs dominates the standard policy and how many
do; whether the TRADE-like policy is feasible and dominated; the standard policy's objectives; the knee policy
(decision vector, objectives and paired differences from the standard policy with 95% bootstrap CIs).
The base cell is the main experiment restricted to the same three algorithms and seeds (analysis_e4/base).
Usage:  python scripts/analysis/e4_summary.py --e4 analysis_e4 --out paper
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from twin.scenarios import SCENARIOS  # noqa: E402

ORDER = ["base"] + [s for s in SCENARIOS if s != "base"] + ["exposure"]


def row(name, e3):
    k = e3["representatives"]["knee"]
    t = k.get("exposure" if name == "exposure" else "time") or {}   # the scenario's own tolerance structure
    d = t.get("diff_vs_standard", {})
    return {"scenario": name, "n_policies": e3["n_policies"], "n_feasible": e3["n_feasible"], "n_nd": e3["n_nd"],
            "standard_dominated": e3["standard_dominated_by_nd"], "n_dominating_standard": e3["n_dominating_standard"],
            "trade_feasible": e3["trade_feasible"], "trade_dominated": e3["trade_dominated_by_nd"],
            "standard_obj": e3["standard_obj"], "trade_obj": e3["trade_obj"],
            "knee_policy": k["policy"], "knee_obj": k["objectives"],
            "knee_diff_rmst": d.get("rmst"), "knee_diff_anc3": d.get("anc3"), "knee_diff_diar": d.get("diar")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e4", default="analysis_e4")
    ap.add_argument("--out", default="paper")
    args = ap.parse_args()
    rows = []
    for s in ORDER:
        f = os.path.join(args.e4, s, "e3_P1.pkl")
        if not os.path.exists(f):
            raise SystemExit(f"missing {f}")
        with open(f, "rb") as fh:
            rows.append(row(s, pickle.load(fh)))
    os.makedirs(os.path.join(args.out, "tables"), exist_ok=True)
    with open(os.path.join(args.out, "tables", "e4_summary.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    for r in rows:
        print(f"{r['scenario']:20s} dominated {str(r['standard_dominated']):5s} n_dom {r['n_dominating_standard']:4d} "
              f"trade feas {str(r['trade_feasible']):5s} trade dominated {str(r['trade_dominated']):5s} "
              f"knee {np.round(r['knee_policy'], 2).tolist()} dRMST {r['knee_diff_rmst']}")


if __name__ == "__main__":
    main()
