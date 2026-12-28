"""Simple search baselines: uniform random search and a coarse factorial design.

Both use the same evaluation budget, the same sample average approximation batch and the same
reporting format as the compared evolutionary and swarm intelligence algorithms, so that their
hypervolume is computed by the same analysis.

RANDOM  Uniform sampling in the box of the instance; integer variables are rounded.
GRID    A coarse full-factorial design over the eight policy variables (9720 of the 10000
        evaluations), evaluated in a random order so that the checkpoints are meaningful.
        It is not defined for P3, whose 24 weekly levels give no grid of this size.

The reported set of a run is, as for a population-based algorithm, the non-dominated set under
Deb's constraint-domination rule over everything evaluated so far, truncated to the population
size by crowding distance (NSGA-II). Checkpoints follow the same rule as in twin/si_runner.py (one every max_fes / n_ckpt evaluations).

Run from the project root:
  python -m twin.baselines --alg RANDOM --instance P1 --seed 1 --max-fes 10000 --out run.npz
"""
import argparse
import itertools
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

from twin import problems  # noqa: E402

BASELINES = ["RANDOM", "GRID"]

# Coarse factorial levels of the eight policy variables (problems.LOWER/UPPER order):
# d0, d_tgt, tau_esc, theta_ANC, w_diar, n_pre, tau_re, r_max -> 3*2*5*3*3*4*3*3 = 9720 points.
GRID_LEVELS = [
    [1.0, 2.0, 3.0],
    [2.0, 3.0],
    [7.0, 12.0, 17.0, 22.0, 28.0],
    [1.0, 1.5, 2.0],
    [0.0, 7.0, 14.0],
    [0.0, 1.0, 2.0, 3.0],
    [28.0, 56.0, 84.0],
    [0.0, 1.0, 2.0],
]


def grid_points():
    return np.array(list(itertools.product(*GRID_LEVELS)), dtype=float)


def pareto_front(F):
    """Indices of the non-dominated rows of F (minimisation)."""
    order = np.lexsort(F.T[::-1])
    front = []                                        # indices into F, kept non-dominated
    for i in order:
        f = F[i]
        if front:
            P = F[front]
            if np.any(np.all(P <= f, axis=1) & np.any(P < f, axis=1)):
                continue
            keep = ~(np.all(f <= P, axis=1) & np.any(f < P, axis=1))
            if not keep.all():
                front = [front[k] for k in np.flatnonzero(keep)]
        front.append(int(i))
    return np.sort(np.array(front, dtype=int))


def constrained_rank0(F, G):
    """Indices of the non-dominated set under Deb's constraint-domination rule.

    Every feasible solution dominates every infeasible one, and infeasible solutions are
    ordered by their total violation, so the set is the Pareto front of the feasible
    solutions, or the solutions of least violation when none is feasible.
    """
    cv = np.sum(np.maximum(G, 0.0), axis=1)
    feas = np.flatnonzero(cv == 0.0)
    if len(feas):
        return feas[pareto_front(F[feas])]
    return np.flatnonzero(cv == cv.min())


def crowding_distance(F):
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for k in range(m):
        order = np.argsort(F[:, k], kind="stable")
        fk = F[order, k]
        d[order[0]] = d[order[-1]] = np.inf
        span = fk[-1] - fk[0]
        if span <= 0:
            continue
        d[order[1:-1]] += (fk[2:] - fk[:-2]) / span
    return d


def report_set(X, F, G, pop_size):
    """Non-dominated set under Deb's rule, truncated to pop_size by crowding distance."""
    if len(X) == 0:
        return X, F, G
    idx = constrained_rank0(F, G)
    if len(idx) > pop_size:
        d = crowding_distance(F[idx])                 # the set is either all feasible or all of equal violation
        idx = np.sort(idx[np.argsort(-d, kind="stable")[:pop_size]])
    return X[idx], F[idx], G[idx]


def run(alg, inst, seed, max_fes, pop_size=100, n_ckpt=20):
    lower, upper, enc = problems.bounds(inst.name)
    integer = enc == 2
    rng = np.random.default_rng([seed, 77])
    if alg == "RANDOM":
        X = rng.random((max_fes, len(lower))) * (upper - lower) + lower
    elif alg == "GRID":
        if inst.name == "P3":
            raise ValueError("the factorial design is not defined for P3")
        X = grid_points()
        X = X[rng.permutation(len(X))]
        if len(X) > max_fes:
            X = X[:max_fes]
    else:
        raise ValueError(f"unknown baseline {alg}")
    X = np.clip(X, lower, upper)
    X[:, integer] = np.round(X[:, integer])

    t0 = time.perf_counter()
    F = np.empty((len(X), problems.N_OBJ))
    G = np.empty((len(X), problems.N_CON))
    ckpts = []
    step = max(1, len(X) // (10 * n_ckpt))
    next_ckpt = max_fes / n_ckpt
    for i in range(0, len(X), step):
        j = min(i + step, len(X))
        F[i:j], G[i:j] = inst.evaluate(X[i:j])
        while len(ckpts) < n_ckpt and j >= min(next_ckpt * (len(ckpts) + 1), len(X)):
            ckpts.append((j, report_set(X[:j], F[:j], G[:j], pop_size)))
    runtime = time.perf_counter() - t0
    fes = len(X)
    fX, fF, fG = report_set(X, F, G, pop_size)
    while len(ckpts) < n_ckpt:
        ckpts.append((fes, (fX, fF, fG)))

    cX, cF, cG, cid = [], [], [], []
    for i, (_, (Xi, Fi, Gi)) in enumerate(ckpts):
        cX.append(Xi), cF.append(Fi), cG.append(Gi), cid.append(np.full(len(Xi), i))
    return {"X": fX, "F": fF, "G": fG, "fes": fes, "runtime": runtime, "missing": 0,
            "n_reported": len(fX),
            "ckpt_X": np.concatenate(cX), "ckpt_F": np.concatenate(cF), "ckpt_G": np.concatenate(cG),
            "ckpt_id": np.concatenate(cid).astype(int), "ckpt_fe": np.array([c[0] for c in ckpts]),
            "nonfinite": 0, "n_unique": len(np.unique(X, axis=0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alg", required=True, choices=BASELINES)
    ap.add_argument("--instance", default="P1", choices=problems.INSTANCES)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-fes", type=int, default=10000)
    ap.add_argument("--structure", default="time")
    ap.add_argument("--calibration", default=os.path.join(ROOT, "calibration"))
    ap.add_argument("--n-per-member", type=int, default=10)
    ap.add_argument("--con-margin", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    inst = problems.Instance(os.path.join(args.calibration, f"ensemble_{args.structure}.json"),
                             os.path.join(args.calibration, f"stage3_{args.structure}.json"),
                             args.seed, args.n_per_member, name=args.instance,
                             con_margin=args.con_margin)
    r = run(args.alg, inst, args.seed, args.max_fes)
    np.savez_compressed(args.out, **r, alg=args.alg, instance=args.instance, seed=args.seed)
    feas = np.all(r["G"] <= 0, axis=1)
    print(f"{args.alg} {args.instance} seed {args.seed}: FE {r['fes']}, runtime {r['runtime']:.1f} s, "
          f"output {len(r['X'])}, feasible {int(feas.sum())}, unique evaluated {r['n_unique']}", flush=True)


if __name__ == "__main__":
    main()
