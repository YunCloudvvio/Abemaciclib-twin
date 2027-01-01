"""Baseline patient characteristics are drawn independently of one another.

The four patient-level quantities that drive exposure and the two dose-limiting toxicities are the
apparent elimination rate (a low rate gives a high exposure), the neutrophil drug-effect slope, the
baseline neutrophil count (a low count is the vulnerable direction) and the diarrhea multiplier.
Here a rank correlation is imposed between them, oriented so that the vulnerable directions occur
together, by reordering the sampled values within each column (Iman--Conover). The marginal
distribution of every quantity is therefore exactly the one used in the main analysis, and only the
dependence between them changes. The label regimen and the representative policies are then
re-evaluated on 10,000 test patients.

Writes analysis/covariate_correlation.json.  Run on a compute node:
    python scripts/analysis/covariate_correlation.py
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

from twin import kernel as K  # noqa: E402
from twin import population as pm  # noqa: E402
from twin import problems  # noqa: E402
from e3 import per_patient, summary, paired_ci  # noqa: E402
from test_eval import TEST_SEED  # noqa: E402

N_PER = 500
RHOS = (0.0, 0.3, 0.6)
POLICIES = ("knee", "dominating", "trade")
# (column, +1 if a large value is the vulnerable direction, -1 if a small value is)
COLS = ((pm.C_KE, -1), (pm.C_SLOPE, +1), (pm.C_ANC_BASE, -1), (pm.C_DI_MULT, +1))


def impose_rank_correlation(pop, rho, rng):
    """Reorder the values of the selected columns so that they carry rank correlation rho,
    oriented along the vulnerable direction. Marginals are unchanged."""
    k = len(COLS)
    n = pop.shape[0]
    C = np.full((k, k), rho)
    np.fill_diagonal(C, 1.0)
    L = np.linalg.cholesky(C)
    Y = rng.standard_normal((n, k)) @ L.T
    for j, (col, sign) in enumerate(COLS):
        rank = np.argsort(np.argsort(Y[:, j]))                # rank of each patient in the latent draw
        vulnerable = np.sort(sign * pop[:, col])              # increasing vulnerability
        pop[:, col] = sign * vulnerable[rank]                 # high latent rank -> most vulnerable value
    return pop


def achieved(pop):
    from scipy.stats import spearmanr
    M = np.column_stack([pop[:, c] * s for c, s in COLS])
    r = spearmanr(M).statistic
    return float(np.mean(r[np.triu_indices(len(COLS), 1)]))


def main():
    with open(os.path.join(ROOT, "analysis", "e3_P1.pkl"), "rb") as fh:
        reps = pickle.load(fh)["representatives"]
    rng_boot = np.random.default_rng(20261228)
    out = {"n_per_member": N_PER, "rhos": list(RHOS), "cases": {}}
    for rho in RHOS:
        inst = problems.Instance(os.path.join(ROOT, "calibration", "ensemble_time.json"),
                                 os.path.join(ROOT, "calibration", "stage3_time.json"),
                                 TEST_SEED, n_per_member=N_PER, name="P1")
        if rho > 0:
            rng = np.random.default_rng([20261228, int(rho * 100)])
            inst.groups = [(impose_rank_correlation(pop.copy(), rho, rng), thr, u, dcon)
                           for pop, thr, u, dcon in inst.groups]
            inst.std = inst._summary(K.standard_policy())
        rank = float(np.mean([achieved(g[0]) for g in inst.groups]))
        base = per_patient(inst, np.array(reps["standard"]["policy"]))
        res = {"mean_rank_correlation": rank, "label": summary(base), "policies": {}}
        for pol in POLICIES:
            pp = per_patient(inst, np.array(reps[pol]["policy"]))
            d = {"absolute": summary(pp)}
            for key, scale in (("rmst", 1.0), ("anc3", 100.0), ("diar", 1.0), ("anc4", 100.0), ("disc", 100.0)):
                a = pp[key] * scale if key != "disc" else (pp[key] > 0).astype(float) * scale
                b = base[key] * scale if key != "disc" else (base[key] > 0).astype(float) * scale
                mean, lo, hi = paired_ci(a, b, rng_boot)
                d[key] = {"diff": mean, "lo": lo, "hi": hi}
            d["feasible"] = bool(d["anc4"]["diff"] <= 0 and d["disc"]["diff"] <= 0
                                 and d["absolute"]["median_rdi"] >= problems.RDI_MIN)
            res["policies"][pol] = d
        out["cases"][f"{rho:.1f}"] = res
        k = res["policies"]["knee"]
        print(f"rho {rho:.1f} (achieved {rank:+.2f}): label neutropenia {res['label']['anc3_true']*100:.1f}%, "
              f"grade 4 {res['label']['anc4_true']*100:.1f}%, diarrhea {res['label']['diar_days']:.1f} d | "
              f"knee: RMST {k['rmst']['diff']:+.2f}, neutropenia {k['anc3']['diff']:+.1f} pp, "
              f"diarrhea {k['diar']['diff']:+.1f} d, feasible {k['feasible']}", flush=True)
    with open(os.path.join(ROOT, "analysis", "covariate_correlation.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
