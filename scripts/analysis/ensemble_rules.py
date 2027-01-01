"""Does the choice of the 20 parameter sets change the conclusions?

The representative P1 policies of the main analysis are re-evaluated, unchanged, on test populations
built from three ensembles drawn from the same likelihood-ratio region with different rules:
greedy maximin (the main analysis), a uniform random sample, and the 20 sets of lowest loss.

Writes analysis/ensemble_rules_P1.json.  Run on a compute node:
    python scripts/analysis/ensemble_rules.py
"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, HERE)

from twin import problems  # noqa: E402
from e3 import per_patient, summary, paired_ci  # noqa: E402
from test_eval import TEST_SEED  # noqa: E402

N_PER = 500
ENSEMBLES = (("maximin", ""), ("random", "_random"), ("bestloss", "_bestloss"))
POLICIES = ("knee", "dominating", "trade")


def main():
    with open(os.path.join(ROOT, "analysis", "e3_P1.pkl"), "rb") as fh:
        reps = pickle.load(fh)["representatives"]
    rng = np.random.default_rng(20261228)
    out = {"n_per_member": N_PER, "test_seed": TEST_SEED, "ensembles": {}}
    for name, suffix in ENSEMBLES:
        inst = problems.Instance(os.path.join(ROOT, "calibration", f"ensemble_time{suffix}.json"),
                                 os.path.join(ROOT, "calibration", "stage3_time.json"),
                                 TEST_SEED, n_per_member=N_PER, name="P1")
        base = per_patient(inst, np.array(reps["standard"]["policy"]))
        res = {"label": summary(base), "policies": {}}
        for pol in POLICIES:
            pp = per_patient(inst, np.array(reps[pol]["policy"]))
            d = {"absolute": summary(pp)}
            for key, scale in (("rmst", 1.0), ("anc3", 100.0), ("diar", 1.0), ("anc4", 100.0), ("disc", 100.0)):
                a = pp[key] * scale if key != "disc" else (pp[key] > 0).astype(float) * scale
                b = base[key] * scale if key != "disc" else (base[key] > 0).astype(float) * scale
                mean, lo, hi = paired_ci(a, b, rng)
                d[key] = {"diff": mean, "lo": lo, "hi": hi}
            d["feasible"] = bool(d["anc4"]["diff"] <= 0 and d["disc"]["diff"] <= 0
                                 and summary(pp)["median_rdi"] >= problems.RDI_MIN)
            res["policies"][pol] = d
        out["ensembles"][name] = res
        k = res["policies"]["knee"]
        print(f"{name:9s} label RMST {res['label']['rmst']:.2f}, neutropenia {res['label']['anc3_true']*100:.1f}%, "
              f"diarrhea {res['label']['diar_days']:.1f} d | knee: RMST {k['rmst']['diff']:+.2f} "
              f"({k['rmst']['lo']:+.2f},{k['rmst']['hi']:+.2f}), neutropenia {k['anc3']['diff']:+.1f} pp, "
              f"diarrhea {k['diar']['diff']:+.1f} d, feasible {k['feasible']}", flush=True)
    with open(os.path.join(ROOT, "analysis", "ensemble_rules_P1.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
