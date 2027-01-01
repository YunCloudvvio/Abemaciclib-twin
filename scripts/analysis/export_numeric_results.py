#!/usr/bin/env python3
"""Export the numeric results of the study as open, self-describing CSV files.

Every file is written from the stored analysis output, so the exported values are the ones the
study reports. Nested results are written in long format, with one column per level of nesting and
one row per value; flat results are written in wide format, one row per run, policy or solution.

usage: python scripts/analysis/export_numeric_results.py [--analysis analysis] [--out data/numeric_results]
"""
import argparse
import csv
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

INSTANCES = ("P1", "P2", "P3", "P4")
OBJ = ("neg_rmst_months", "grade3_neutropenia", "grade2_diarrhea_days")
CON = ("g1_dose_intensity", "g2_grade4_neutropenia", "g3_discontinuation")
POLICY_VARS = ("d0_mg", "d_target_mg", "tau_esc_days", "theta_anc_1e9_per_L", "w_diar_free_days",
               "n_preventive", "tau_re_days", "r_max")


def write(out, name, header, rows):
    path = os.path.join(out, name)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"  {name:38s} {len(rows):7d} rows")


def flatten(obj, prefix=()):
    """Nested dicts and lists to (path, value) pairs."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, prefix + (str(k),))
    elif isinstance(obj, (list, tuple, np.ndarray)):
        arr = list(obj)
        if arr and all(isinstance(x, (int, float, np.floating, np.integer)) for x in arr):
            for i, x in enumerate(arr):
                yield prefix + (f"[{i}]",), x
        else:
            for i, x in enumerate(arr):
                yield from flatten(x, prefix + (f"[{i}]",))
    else:
        yield prefix, obj


def long_csv(out, name, obj, depth=5, note=""):
    rows = []
    for path, value in flatten(obj):
        cells = list(path[:depth]) + [""] * max(0, depth - len(path))
        if len(path) > depth:                      # keep the tail in the last column
            cells[depth - 1] = ".".join(path[depth - 1:])
        rows.append(cells + [value])
    header = [f"level_{i + 1}" for i in range(depth)] + ["value"]
    write(out, name, header, rows)
    return note


def load_pickle(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=os.path.join(ROOT, "analysis"))
    ap.add_argument("--e4", default=os.path.join(ROOT, "analysis_e4"))
    ap.add_argument("--calibration", default=os.path.join(ROOT, "calibration"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "numeric_results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    A, C = a.analysis, a.calibration
    missing = [p for p in (A, C) if not os.path.isdir(p)]
    if missing:
        raise SystemExit(f"missing input folder(s): {missing}")

    # ---------------------------------------------------------------- the model
    print("model")
    for s in ("time", "exposure"):
        f = os.path.join(C, f"stage12_{s}.json")
        if os.path.exists(f):
            d = load_json(f)
            rows = [[s, trial, q, r.get("simulated"), r.get("target"), r.get("used_for_fit")]
                    for trial, qs in d["trials"].items() for q, r in qs.items()]
            write(a.out, f"calibration_targets_{s}.csv",
                  ["tolerance_structure", "trial", "quantity", "simulated", "reference", "used_for_fit"], rows)
        f = os.path.join(C, f"ensemble_{s}.json")
        if os.path.exists(f):
            d = load_json(f)["held_out_ranges"]
            rows = [[s, trial, q, r.get("min"), r.get("median"), r.get("max"), r.get("target")]
                    for trial, qs in d.items() for q, r in qs.items()]
            write(a.out, f"heldout_ranges_over_parameter_sets_{s}.csv",
                  ["tolerance_structure", "trial", "quantity", "minimum", "median", "maximum", "reference"], rows)
        f = os.path.join(C, f"sobol_{s}.json")
        if os.path.exists(f):
            long_csv(a.out, f"sobol_indices_{s}.csv", load_json(f))
        f = os.path.join(C, f"check_submodels_{s}.json")
        if os.path.exists(f):
            long_csv(a.out, f"submodel_checks_{s}.csv", load_json(f))
    f = os.path.join(C, "verify_numerics.json")
    if os.path.exists(f):
        long_csv(a.out, "numerical_verification.csv", load_json(f))
    rows = []
    for s in ("time", "exposure"):
        f = os.path.join(C, f"ensemble_{s}.json")
        if os.path.exists(f):
            for i, m in enumerate(load_json(f)["members"], 1):
                par = m["parameters"] if isinstance(m, dict) and "parameters" in m else m
                for k, v in (par.items() if isinstance(par, dict) else []):
                    rows.append([s, i, k, v])
    if rows:
        write(a.out, "calibrated_parameter_sets.csv",
              ["tolerance_structure", "parameter_set", "parameter", "value"], rows)

    # ---------------------------------------------------------------- algorithms
    print("algorithms")
    summary, runs, curves, fronts = [], [], [], []
    for inst in INSTANCES:
        f = os.path.join(A, f"metrics_{inst}.pkl")
        if not os.path.exists(f):
            continue
        m = load_pickle(f)
        for r in m["table"]:
            summary.append([inst] + [r.get(k) for k in
                           ("alg", "family", "hv_mean", "hv_sd", "hv_mark", "hv_p_holm", "igdp_mean",
                            "igdp_sd", "igdp_mark", "igdp_p_holm", "igdp_undefined_runs", "feas_saa",
                            "feas_test", "gap_mean", "n_nd", "fe_mean", "fe_min", "fe_max",
                            "fe95_median", "runtime_mean_s")])
        for r in m["per_run"]:
            runs.append([inst] + [r.get(k) for k in
                        ("alg", "family", "seed", "fe", "runtime", "n_final", "feas_saa", "feas_test",
                         "hv_test", "hv_saa", "igdp", "n_nd", "fe95")])
            for fe, hv in zip(r["curve_fe"], r["curve"]):
                curves.append([inst, r["alg"], r["seed"], int(fe), float(hv)])
        for row in np.asarray(m["ref_front"]):
            fronts.append([inst] + [float(v) for v in row])
    write(a.out, "algorithm_summary.csv",
          ["instance", "algorithm", "family", "hv_mean", "hv_sd", "hv_significance",
           "hv_p_holm", "igdp_mean", "igdp_sd", "igdp_significance", "igdp_p_holm",
           "igdp_undefined_runs", "feasible_fraction_batch", "feasible_fraction_test",
           "hv_gap_batch_minus_test", "n_nondominated_mean", "fe_mean", "fe_min", "fe_max",
           "fe_to_95pct_hv_median", "runtime_mean_s"], summary)
    write(a.out, "algorithm_runs.csv",
          ["instance", "algorithm", "family", "seed", "evaluations", "runtime_s", "n_final",
           "feasible_fraction_batch", "feasible_fraction_test", "hv_test", "hv_batch", "igdp_test",
           "n_nondominated", "fe_to_95pct_hv"], runs)
    write(a.out, "algorithm_convergence.csv",
          ["instance", "algorithm", "seed", "evaluations", "hv_batch"], curves)
    write(a.out, "reference_fronts.csv", ["instance", *OBJ], fronts)

    # ---------------------------------------------------------------- policies
    print("policies")
    reps, curve_rows = [], []
    for inst in INSTANCES:
        f = os.path.join(A, f"e3_{inst}.pkl")
        if not os.path.exists(f):
            continue
        e3 = load_pickle(f)
        for name, r in e3["representatives"].items():
            base = [inst, name] + list(map(float, r["policy"]))[:len(POLICY_VARS)]
            base += [""] * (len(POLICY_VARS) - (len(base) - 2))
            for struct in ("time", "exposure"):
                s = r.get(struct)
                if not isinstance(s, dict):
                    continue
                reps.append(base + [struct] + [float(v) for v in r["objectives"]] +
                            [float(v) for v in r["constraints"]] +
                            [s.get(k) for k in ("rmst", "median_pfs", "anc3_true", "anc3_detected",
                                                "anc4_true", "diar_days", "diar_incidence",
                                                "median_rdi", "reduced", "discontinued")])
        if inst == "P1":
            for name, c in e3["curves"].items():
                keys = [k for k in c if k != "day"]
                n = len(c[keys[0]])
                for i in range(n):
                    curve_rows.append([name, i + 1] + [float(c[k][i]) for k in keys])
            curve_header = ["policy", "day"] + keys
    write(a.out, "representative_policies.csv",
          ["instance", "policy", *POLICY_VARS, "tolerance_structure", *OBJ, *CON,
           "rmst_months", "median_pfs_months", "grade3_neutropenia", "grade3_neutropenia_detected",
           "grade4_neutropenia", "diarrhea_days", "diarrhea_incidence", "median_rdi",
           "any_dose_reduction", "discontinued"], reps)
    if curve_rows:
        write(a.out, "policy_population_curves_P1.csv", curve_header, curve_rows)

    # ---------------------------------------------------------------- further analyses
    print("further analyses")
    for name, path in (
            ("heldback_population_P1", os.path.join(A, "validation_P1.json")),
            ("parameter_set_differences_P1", os.path.join(A, "e3_members_P1.json")),
            ("ensemble_selection_rules_P1", os.path.join(A, "ensemble_rules_P1.json")),
            ("covariate_correlation_P1", os.path.join(A, "covariate_correlation.json")),
            ("search_baseline_statistics", os.path.join(A, "baseline_stats.json")),
            ("sample_average_approximation_variants_P1", os.path.join(A, "batch1000_P1.json")),
            ("constraint_margin_P1", os.path.join(A, "margin_P1.json")),
            ("fixed_policies_under_scenarios_P1", os.path.join(A, "fixed_policy_P1.json")),
            ("front_structure_and_generalization", os.path.join(A, "extra_results.json")),
            ("instance_summary", os.path.join(A, "summary.json"))):
        if os.path.exists(path):
            long_csv(a.out, f"{name}.csv", load_json(path), depth=6)
    for inst in INSTANCES:
        p = os.path.join(A, f"baselines_{inst}.json")
        if os.path.exists(p):
            long_csv(a.out, f"search_baselines_{inst}.csv", load_json(p), depth=6)
    p = next((q for q in (os.path.join(A, "tables", "e4_summary.json"),
                          os.path.join(a.e4, "e4_summary.json"),
                          os.path.join(A, "e4_summary.json"))
              if os.path.exists(q)), None)
    if p:
        long_csv(a.out, "scenario_analysis_P1.csv", load_json(p), depth=6)
    else:
        print("  note: no scenario summary found")

    print(f"\nwritten to {a.out}")


if __name__ == "__main__":
    main()
