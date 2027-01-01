"""Representative policies evaluated unchanged: no optimization and no recalibration.

A. The knee policy of the main analysis (and the dominating and TRADE-like policies), unchanged, under the main
   analysis and each of the 15 scenarios, against the label regimen on the same 10,000 test patients.
B. The same policies, and the first-line and second-line trial predictions, when the between-patient variability
   of the tumor growth rate is changed within the bootstrap interval of Chigutsa et al. 2026 (Table 1).

Writes analysis/fixed_policy_P1.json.  Run on a compute node: python scripts/analysis/fixed_policy_eval.py
"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, os.path.join(ROOT, "scripts"), HERE):
    sys.path.insert(0, p)

from twin import params as P  # noqa: E402
from twin import problems  # noqa: E402
from twin.scenarios import SCENARIOS  # noqa: E402
from calibrate_stage3 import STRUCTURE, arm, monarch2_arms  # noqa: E402
from e3 import paired_ci, per_patient, summary  # noqa: E402
from test_eval import TEST_SEED  # noqa: E402

N_PER = 500
POLICIES = ("knee", "dominating", "trade")
# (typical value in mm/week, coefficient of variation as a fraction)
GROWTH = {"reported": (0.00715, 114.0), "cv_1710": (0.00715, 17.1), "cv_4580": (0.00715, 45.8),
          "cv_23400": (0.00715, 234.0), "bootstrap_medians": (0.0138, 45.8)}


def cal(name):
    return os.path.join(ROOT, "calibration", name)


def compare(reps, structure="time", scenario="base"):
    inst = problems.Instance(cal(f"ensemble_{structure}.json"), cal(f"stage3_{structure}.json"),
                             TEST_SEED, n_per_member=N_PER, name="P1", scenario=scenario)
    assert inst.n == 10_000 and inst.scenario == scenario
    std = np.array(reps["standard"]["policy"])
    base = per_patient(inst, std)
    f_std = inst.evaluate(std)[0][0]
    rng = np.random.default_rng(20261230)
    res = {"rdi_min": inst.rdi_min, "label": summary(base), "policies": {}}
    for name in POLICIES:
        x = np.array(reps[name]["policy"])
        pp = per_patient(inst, x)
        F, G = (a[0] for a in inst.evaluate(x))
        res["policies"][name] = {
            "policy": x.tolist(), "absolute": summary(pp), "objectives": F.tolist(), "constraints": G.tolist(),
            "feasible": bool(np.all(G <= 0)),
            "dominates_label": bool(np.all(F <= f_std) and np.any(F < f_std)),
            "diff": {k: paired_ci(pp[k], base[k], rng) for k in ("rmst", "anc3", "diar", "anc4", "disc")}}
    return res


def show(name, r):
    k = r["policies"]["knee"]
    d, g = k["diff"], k["constraints"]
    print(f"{name:18s} label {r['label']['rmst']:.2f}/{100*r['label']['anc3_true']:.1f}/{r['label']['diar_days']:.1f} | "
          f"knee dRMST {d['rmst'][0]:+.3f} ({d['rmst'][1]:+.3f},{d['rmst'][2]:+.3f}) dANC3 {100*d['anc3'][0]:+.1f} "
          f"dDiar {d['diar'][0]:+.2f} | RDI {k['absolute']['median_rdi']:.3f} dANC4 {100*g[1]:+.2f} "
          f"dDisc {100*g[2]:+.2f} pp | feasible {k['feasible']}", flush=True)


def main():
    with open(os.path.join(ROOT, "analysis", "e3_P1.pkl"), "rb") as fh:
        reps = pickle.load(fh)["representatives"]
    out = {"n_patients": 20 * N_PER, "test_seed": TEST_SEED, "scenarios": {}, "growth_rate": {}}
    for s in [*SCENARIOS, "exposure"]:
        r = compare(reps, "exposure" if s == "exposure" else "time", "base" if s == "exposure" else s)
        out["scenarios"][s] = r
        show(s, r)
        if s in ("base", "exposure"):     # must reproduce the values already in the paper
            ref = reps["knee"]["time" if s == "base" else "exposure"]
            np.testing.assert_allclose(r["policies"]["knee"]["objectives"], ref["objectives"], rtol=1e-9)
            np.testing.assert_allclose(r["policies"]["knee"]["constraints"], ref["constraints"], atol=1e-9)
    assert len(out["scenarios"]) == 16

    with open(cal("stage12_time.json"), encoding="utf-8") as f:
        tox = json.load(f)["parameters"]
    with open(cal("stage3_time.json"), encoding="utf-8") as f:
        s3 = json.load(f)
    par, struct = s3["parameters"], STRUCTURE["time"]
    assert (P.TS_KGROW, P.TS_CV_KGROW) == GROWTH["reported"]
    for g, (typ, cv) in GROWTH.items():
        P.TS_KGROW, P.TS_CV_KGROW = typ, cv
        r = compare(reps)
        r["typical_mm_per_week"], r["cv_percent"] = typ, 100 * cv
        r["log_sd"] = float(np.sqrt(np.log1p(cv ** 2)))
        r["trials"] = {"monarch3_control": arm(20000, 6201, par["e_ai"], par["hazard_mult"], True)[0],
                       "monarch3": arm(20000, 6301, par["e_ai"], par["hazard_mult"], False, tox, struct)[0],
                       **{k: v["simulated"] for k, v in monarch2_arms(20000, 6401, tox, struct).items()}}
        out["growth_rate"][g] = r
        show(g, r)
        print("    ", {k: (round(v["median_pfs_months"], 2), round(v["orr_confirmed"], 1))
                       for k, v in r["trials"].items()}, flush=True)
        if g == "reported":
            for k, ref in (("monarch3_control", s3["control_fit"]), ("monarch3", s3["abemaciclib_heldout"])):
                assert abs(r["trials"][k]["median_pfs_months"] - ref["simulated"]["median_pfs_months"]) < 1e-9
    with open(os.path.join(ROOT, "analysis", "fixed_policy_P1.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
