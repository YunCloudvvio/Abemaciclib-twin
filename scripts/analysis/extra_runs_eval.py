"""Evaluate extra runs (the search baselines, or variants of the sample average approximation)
on the test population of the main experiment and score them against its reference front.

The reference front, ideal point and nadir point are those of analysis/metrics_<inst>.pkl, so the
hypervolume of the extra runs is on the same scale as the published table. The script also reports how
many solutions of the extra runs are non-dominated with respect to that reference front: if none is, the
front would not change if the extra runs had been part of the main experiment, and the comparison is exact.

    python scripts/analysis/extra_runs_eval.py --res results_rev_base --label baselines --inst P1,P2,P3,P4
    python scripts/analysis/extra_runs_eval.py --res results_rev_margin --label margin --inst P1

Writes analysis/rev_<label>_<inst>.json.
"""
import argparse
import glob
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
from collect import load_run, unique_rows  # noqa: E402
from test_eval import TEST_SEED  # noqa: E402

N_PER = 500
REF_POINT = 1.1


def nd_mask(F):
    """Boolean mask of the non-dominated rows of F (minimisation)."""
    keep = np.ones(len(F), dtype=bool)
    order = np.lexsort(F.T[::-1])
    front = []
    for i in order:
        f = F[i]
        if front:
            P = F[front]
            if np.any(np.all(P <= f, axis=1) & np.any(P < f, axis=1)):
                keep[i] = False
                continue
            drop = np.all(f <= P, axis=1) & np.any(f < P, axis=1)
            if drop.any():
                for k in np.flatnonzero(drop):
                    keep[front[k]] = False
                front = [front[k] for k in np.flatnonzero(~drop)]
        front.append(int(i))
    return keep


def hv(F, ref=REF_POINT):
    """Exact hypervolume of a set of 3-objective points with respect to (ref, ref, ref).

    Slices along the third objective: inside a slab the dominated region is the union of the
    rectangles [f1, ref] x [f2, ref] of the points already started, whose area is the staircase
    of the points that are non-dominated in the first two objectives.
    """
    if len(F) == 0:
        return 0.0
    P = np.asarray(F, dtype=float)
    P = P[np.all(P < ref, axis=1)]
    if len(P) == 0:
        return 0.0
    zs = np.unique(np.concatenate([P[:, 2], [ref]]))
    total = 0.0
    for z0, z1 in zip(zs[:-1], zs[1:]):
        act = P[P[:, 2] <= z0]
        if not len(act):
            continue
        pts = act[np.lexsort((act[:, 1], act[:, 0]))]      # by f1, then f2
        area, prev_f2 = 0.0, ref
        for x, y in pts[:, :2]:
            if y < prev_f2:                                 # a step of the staircase
                area += (ref - x) * (prev_f2 - y)
                prev_f2 = y
        total += area * (z1 - z0)
    return float(total)


def igd_plus(F, R):
    if len(F) == 0:
        return None
    d = np.maximum(F[None, :, :] - R[:, None, :], 0.0)
    return float(np.mean(np.sqrt((d ** 2).sum(axis=2)).min(axis=1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--inst", default="P1")
    ap.add_argument("--structure", default="time")
    ap.add_argument("--n-per-member", type=int, default=N_PER)
    ap.add_argument("--max-runs", type=int, default=0, help="for a quick check of the pipeline")
    args = ap.parse_args()

    for inst_name in args.inst.split(","):
        with open(os.path.join(ROOT, "analysis", f"metrics_{inst_name}.pkl"), "rb") as fh:
            M = pickle.load(fh)
        ideal, nadir, ref_front = M["ideal"], M["nadir"], M["ref_front"]
        span = np.where(nadir - ideal > 0, nadir - ideal, 1.0)
        R = (ref_front - ideal) / span

        files = sorted(glob.glob(os.path.join(ROOT, args.res, args.structure, inst_name, "*", "seed*.npz"))
                       + glob.glob(os.path.join(ROOT, args.res, args.structure, inst_name, "*", "seed*.mat")))
        files = [f for f in files if ".tmp" not in f and ".failed." not in f]
        if args.max_runs:
            files = files[:args.max_runs]
        if not files:
            print(f"{inst_name}: no runs in {args.res}")
            continue
        # one test instance for all runs of this problem
        tinst = problems.Instance(os.path.join(ROOT, "calibration", f"ensemble_{args.structure}.json"),
                                  os.path.join(ROOT, "calibration", f"stage3_{args.structure}.json"),
                                  TEST_SEED, n_per_member=args.n_per_member, name=inst_name)
        out = {"instance": inst_name, "res": args.res, "n_per_member": args.n_per_member, "runs": []}
        cache = {}
        for f in files:
            alg = os.path.basename(os.path.dirname(f))
            seed = int(os.path.basename(f)[4:].split(".")[0])
            r = load_run(f)
            X = r["X"]
            keys = [x.tobytes() for x in X]
            todo = [i for i, k in enumerate(keys) if k not in cache]
            if todo:
                F, G = tinst.evaluate(X[todo])
                for j, i in enumerate(todo):
                    cache[keys[i]] = (F[j], G[j])
            F = np.array([cache[k][0] for k in keys])
            G = np.array([cache[k][1] for k in keys])
            feas = np.all(G <= 0, axis=1)
            Fn = (F[feas] - ideal) / span
            nd = nd_mask(Fn) if len(Fn) else np.zeros(0, dtype=bool)
            A = Fn[nd]
            A = A[np.all(A < REF_POINT, axis=1)] if len(A) else A
            # would any solution enter the reference front of the main experiment?
            new_front = 0
            if len(Fn):
                for a in Fn[nd]:
                    if not np.any(np.all(R <= a, axis=1) & np.any(R < a, axis=1)):
                        new_front += 1
            out["runs"].append({"alg": alg, "seed": seed, "n_final": int(len(X)),
                                "feasible_fraction": float(feas.mean()) if len(X) else 0.0,
                                "n_nd": int(nd.sum()), "hv": hv(A), "igd_plus": igd_plus(Fn[nd], R),
                                "n_not_dominated_by_reference_front": new_front})
            print(f"  {inst_name} {alg:8s} seed {seed}: feasible {out['runs'][-1]['feasible_fraction']:.3f}, "
                  f"HV {out['runs'][-1]['hv']:.3f}, outside the reference front {new_front}", flush=True)
        path = os.path.join(ROOT, "analysis", f"{args.label}_{inst_name}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        algs = sorted({r["alg"] for r in out["runs"]})
        for a in algs:
            rs = [r for r in out["runs"] if r["alg"] == a]
            print(f"{inst_name} {a}: {len(rs)} runs, HV {np.mean([r['hv'] for r in rs]):.3f} "
                  f"+- {np.std([r['hv'] for r in rs], ddof=1):.3f}, "
                  f"feasible fraction {np.mean([r['feasible_fraction'] for r in rs]):.3f}, "
                  f"outside the reference front {sum(r['n_not_dominated_by_reference_front'] for r in rs)}",
                  flush=True)
        print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
