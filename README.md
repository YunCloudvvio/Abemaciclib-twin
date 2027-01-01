# abemaciclib-dosing

**An in silico trial of abemaciclib, and a multi-objective search for better dosing rules.**

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-informational)](tests/)

Abemaciclib is given at 150 mg twice daily, but diarrhea and neutropenia force interruptions and
dose reductions in a large share of patients. Which starting dose, escalation rule and preventive
reduction give the best balance? A trial cannot compare thousands of rules. A calibrated simulator
can.

This repository contains that simulator and the code that searches it: a virtual patient population
calibrated to published trial summaries, four constrained three-objective optimization problems
defined on it, 20 multi-objective algorithms plus two simple search baselines, and the analysis that
turns the results into dosing policies.

```python
F, G = inst.evaluate([label_regimen, my_policy])
# F -> progression-free survival, severe neutropenia, days with diarrhea
# G -> dose intensity and two safety constraints, feasible when <= 0
```

**What you can do with it**

- Score any dosing policy on three outcomes in a MONARCH-like virtual population, in seconds.
- Reproduce the calibrated parameter sets, or draw your own from the likelihood-ratio region.
- Plug in a new optimizer and compare it against 20 published algorithms on a real-world problem.
- Change an assumption — drug effect, diarrhea tolerance, monitoring, correlated patients — and see
  what survives.

No patient-level data are used anywhere: every input is a published trial summary, coded in
`twin/trials.py` and `twin/params.py`.

## Contents

1. [Quick start](#quick-start)
2. [How the model works](#how-the-model-works)
3. [The optimization problems](#the-optimization-problems)
4. [Algorithms](#algorithms)
5. [Repository layout](#repository-layout)
6. [Where the clinical numbers come from](#where-the-clinical-numbers-come-from)
7. [Reproducing the study](#reproducing-the-study)
8. [Random seeds](#random-seeds)
9. [Third-party code](#third-party-code)
10. [License](#license)

## Quick start

```bash
git clone https://github.com/YunCloudvvio/Abemaciclib-twin.git
cd Abemaciclib-twin
pip install -r requirements.txt
python -m pytest -q tests
```

Python 3.11 or later. The calibrated parameter sets ship with the repository, so you can evaluate a
policy immediately — no calibration run needed.

### Evaluate a dosing policy

Run from the repository root:

```python
import sys
sys.path.insert(0, "scripts")          # twin.problems imports the calibration module from scripts/

from twin.problems import Instance

inst = Instance("calibration/ensemble_time.json", "calibration/stage3_time.json",
                seed=3000001, name="P1")        # 200 virtual patients, first-line setting

label  = [3, 3, 14, 1.0,  0, 0, 28, 0]          # 150 mg twice daily, label rules only
policy = [2, 3, 28, 1.59, 14, 1, 84, 2]         # start at 100 mg, escalate after 28 days if ANC allows

F, G = inst.evaluate([label, policy])
print(F)    # rows: policies; columns: f1, f2, f3
print(G)    # rows: policies; columns: g1, g2, g3  (feasible when all <= 0)
```

`seed` fixes both the virtual patients and their random numbers, so two policies are always compared
on identical patients. Patients are simulated in parallel with Numba, and results do not depend on
the number of threads.

### Run a search

```bash
bash scripts/run_one.sh P1 moea NSGAII     3000001     # an evolutionary algorithm (needs Octave)
bash scripts/run_one.sh P1 mosi M001_MOGWO 3000001     # a swarm intelligence algorithm
bash scripts/run_one.sh P1 base RANDOM     3000001     # uniform random search
bash scripts/run_one.sh P1 base GRID       3000001     # coarse factorial design
```

Each run writes the final solutions and 20 checkpoints to
`results/time/<instance>/<algorithm>/seed<seed>.{mat,npz}`. Finished runs are skipped, so an
interrupted sweep can simply be started again.

## How the model works

Each virtual patient is simulated from the first dose until progression, or for 24 months, on a 6 h
grid, in a closed loop:

| Component | Model |
|---|---|
| Pharmacokinetics | One compartment, first-order absorption, dose-dependent relative bioavailability |
| Neutrophils | Friberg model: proliferating pool, three transit compartments, circulating cells |
| Tumor and progression | Viable and damaged tissue, waning drug effect, hazard driven by tumor change and concentration |
| Diarrhea | Continuous-time Markov chain over grades 0-3 with exposure-dependent worsening and tolerance |
| Other adverse reactions | Two cumulative hazards for dose reduction and discontinuation |
| Dose modification | The label rules: withhold, reduce one level, discontinue |

A **dosing policy** adds rules on top of the label rules, which always remain active. The simulator
is calibrated to published summaries of MONARCH 1, MONARCH 2 and the MONARCH 3 control arm, and kept
as an **ensemble of 20 parameter sets** that the summary data cannot distinguish, so every objective
is an average over that ensemble. It is then compared with settings that were never calibration
targets.

Two structures are provided for how tolerance to diarrhea develops — with time on treatment
(`ensemble_time.json`) and with cumulative exposure (`ensemble_exposure.json`) — because the
available data cannot separate them, and they imply different things for a low starting dose.

## The optimization problems

All four instances are defined in `twin/problems.py`.

| Instance | Setting | Decision variables | Efficacy objective |
|---|---|---|---|
| `P1` | First line, aromatase inhibitor partner | 8 policy variables | Restricted mean survival time |
| `P2` | Second line, fulvestrant partner | 8 policy variables | Restricted mean survival time |
| `P3` | As P1, fixed weekly schedule | 24 integers: dose level of weeks 1-24 (0 = drug holiday, 1-3 = 50/100/150 mg), then 150 mg | Restricted mean survival time |
| `P4` | As P1, risk-averse | 8 policy variables | Mean progression-free survival of the worst 20% of patients |

The eight policy variables, in the order of the decision vector:

| # | Variable | Range | Meaning |
|---|---|---|---|
| 1 | `d0` | 1-3 (int) | Starting dose level: 50, 100 or 150 mg twice daily |
| 2 | `d_tgt` | 2-3 (int) | Target dose level: 100 or 150 mg twice daily |
| 3 | `tau_esc` | 7-28 days (int) | Escalation interval |
| 4 | `theta_ANC` | 1.0-2.0 ×10⁹/L (real) | Minimum neutrophil count for escalation |
| 5 | `w_diar` | 0-14 days (int) | Days without grade ≥ 2 diarrhea required before escalation |
| 6 | `n_pre` | 0-3 (int) | Preventive reduction after this many grade ≥ 2 diarrhea episodes in the first 8 weeks; 0 switches it off |
| 7 | `tau_re` | 28-84 days (int) | Days without grade ≥ 2 toxicity and without a dose change before the ceiling is raised again |
| 8 | `r_max` | 0-2 (int) | Maximum number of such re-escalations |

Objectives, all minimized:

| | Definition |
|---|---|
| `f1` | Negative restricted mean progression-free survival over 24 months, in months (P4: negative mean of the worst 20%) |
| `f2` | Probability of grade ≥ 3 neutropenia |
| `f3` | Mean number of days with grade ≥ 2 diarrhea in the first 6 months |

Constraints, feasible when ≤ 0. The label regimen is evaluated on the same patients with the same
random numbers:

| | Definition |
|---|---|
| `g1` | 0.6 − median relative dose intensity |
| `g2` | Probability of grade 4 neutropenia − that of the label regimen |
| `g3` | Probability of discontinuation − that of the label regimen |

A run evaluates policies on a batch of 200 virtual patients, 10 from each parameter set
(`--n-per-member` changes this). Because the two safety constraints are tied to the label regimen
with no margin, solutions that are barely feasible on the batch often fail on new patients, so the
final solutions of every run are re-evaluated on a test population of 10,000. `--con-margin` adds a
safety margin if you would rather avoid the problem than measure it.

## Algorithms

All algorithms use a population of 100 and a budget of 10,000 evaluations, with the parameter
settings recommended by their authors.

| Family | Algorithms | Implementation |
|---|---|---|
| Evolutionary | SPEA2, NSGA-II, GDE3, MOEA/D-DE, NSGA-III, AGE-MOEA-II, LMPFE, CMOES, APSEA, CMOCEA-DDAP | PlatEMO v4.16 under GNU Octave (`platemo/`) |
| Swarm intelligence | MOGWO, MSSA, MOAVOA, MOCGO, MOEOSMA, MOGNDO, MORIME, MaOMPA, MOSRS, C-MOBRO | Python ports of the authors' MATLAB code (`mosi/`) |
| Baselines | Uniform random search, coarse factorial design | `twin/baselines.py` |

PlatEMO evaluates a whole population per call through two named pipes served by
`twin/platemo_server.py`, so both families run against the same Python implementation of the
problems. Algorithms without constraint handling of their own receive Deb's constraint-domination
rule through the objectives: SPEA2, MOEA/D-DE and LMPFE through `platemo/twin_constraints.m`, the
swarm intelligence algorithms through `twin/si_runner.py`. True objectives and constraints are
stored for every run.

The two baselines are reported the way a population-based algorithm is: the non-dominated set under
Deb's rule over everything evaluated so far, truncated to the population size by crowding distance.

## Repository layout

| Path | Content |
|---|---|
| `twin/params.py`, `twin/trials.py` | Model constants; trial settings and published targets |
| `twin/population.py` | Virtual patients and their random numbers |
| `twin/kernel.py` | Simulation kernel (Numba, 6 h grid) |
| `twin/problems.py`, `twin/scenarios.py` | Instances P1-P4; scenarios of the sensitivity analysis |
| `twin/cmaes.py` | CMA-ES used for the calibration |
| `twin/platemo_server.py`, `twin/true_values.py` | Evaluation server for PlatEMO; recomputation of true values after runs with Deb's rule |
| `twin/si_runner.py` | Runner of the swarm intelligence algorithms |
| `twin/baselines.py` | Random search and the factorial design |
| `scripts/` | Calibration, ensemble selection, verification, sensitivity analysis; task lists and single runs |
| `scripts/analysis/` | Collection of runs, test-population evaluation, metrics and statistics, policy analysis |
| `platemo/` | Problem classes `ABEMA_P1`-`ABEMA_P4`, headless runner `run_twin.m`, Octave support |
| `mosi/codes/<ID>_<Name>/impl.py` | Python ports of the 10 swarm intelligence algorithms |
| `mosi/sicore/` | Evaluation-budget wrapper of the ports |
| `mosi/SOURCES.md` | Paper, repository and commit of each original code |
| `jobs/` | PBS job scripts of the steps below |
| `calibration/` | Calibrated parameters: the search archive, three ensembles of 20 parameter sets, first-line parameters |
| `data/clinical_inputs.csv` | Every published clinical value the model is built on, with its source and how it was extracted |
| `tests/` | Unit tests |

Simulation outputs and the results of the analyses are not distributed; everything needed to
regenerate them is.

## Where the clinical numbers come from

`data/clinical_inputs.csv` has one row per published value the model is built on, 111 of them. Each row
gives the trial or analysis the value comes from, the full reference, the table, figure or section that
carries it, the number of patients it is computed on, the dose and disease setting, the value and its
unit, whether the event was ascertained from laboratory measurements or reported by the investigator,
what the value is used for, and how it was extracted from the source.

```bash
python scripts/check_clinical_inputs.py
# 111 rows in the data file, 97 values checked against the model
# all checked values agree
```

The check compares every listed value with the constant the simulation reads and fails when the two
disagree, so the documented provenance cannot drift away from the code. No individual patient data are
used anywhere: every value is a summary statistic of a published report.

## Reproducing the study

Commands run from the repository root. The scripts in `jobs/` are written for a PBS cluster and
request one 32-core node each:

```bash
qsub -v NAME=value,... jobs/<script>.sh
```

Without PBS, set the same variables and run the script with `bash`.

<details>
<summary><b>Environment variables and the Octave setup</b></summary>

| Variable | Default | Meaning |
|---|---|---|
| `PYTHON` | `python` | Python interpreter |
| `OCTAVE_CLI` | `octave-cli` | Octave executable |
| `PLATEMO_OCT` | `platemo/PlatEMO_oct` | Patched PlatEMO copy |
| `OCTAVE_PKG_LIST` | not set | Local Octave package list |
| `MOSI_ROOT` | `mosi` | Folder of the swarm intelligence algorithms |
| `NPAR` | `32` | Parallel runs per job |
| `FIFO_ROOT` | `/dev/shm` | Folder of the named pipes |
| `TWIN_SCENARIO` | `base` | Scenario of the sensitivity analysis (`twin/scenarios.py`) |

The 10 evolutionary algorithms also need GNU Octave (tested with 10.3) with the Octave Forge
`statistics` package (tested with 1.7.7), and PlatEMO v4.16
(https://github.com/BIMK/PlatEMO, commit `d25e65d`), which is not included. Make an
Octave-compatible copy with

```bash
bash platemo/octave/apply_patches.sh /path/to/PlatEMO/PlatEMO
```

The original clone is not modified; every patch is listed in `platemo/octave/PATCHES.md`.

</details>

### 1. Calibration and credibility checks

Run every line for `STRUCTURE=time` and for `STRUCTURE=exposure`, in this order:

```bash
qsub -v STEP=stage12,STRUCTURE=time   jobs/calibrate.sh   # neutrophils, diarrhea, rule adherence
qsub -v STEP=stage3,STRUCTURE=time    jobs/calibrate.sh   # first-line efficacy
qsub -v STEP=ensemble,STRUCTURE=time  jobs/calibrate.sh   # 20 parameter sets
qsub -v STEP=submodels,STRUCTURE=time jobs/calibrate.sh   # reproduction of published sub-model results
qsub -v STEP=sobol,STRUCTURE=time     jobs/calibrate.sh   # global sensitivity analysis
qsub -v STEP=verify                   jobs/calibrate.sh   # numerical verification of the kernel
```

Everything later reads `calibration/ensemble_<structure>.json` and `stage3_<structure>.json`, which
are already in the repository.

### 2. Algorithm comparison

20 algorithms × 4 instances × 30 runs = 2400 runs, one per line of the task list:

```bash
python scripts/make_tasks.py --out results/tasks.txt
qsub -v TASKS=results/tasks.txt,FIRST=1,LAST=64 jobs/run_tasks.sh    # repeat up to line 2400
```

### 3. Analysis

```bash
qsub -v STAGE=pre,RES=results,OUT=analysis jobs/analysis.sh          # cross-check, collect
qsub -v OUT=analysis,INST=P1,NCHUNKS=8,C0=0,C1=7 jobs/test_eval.sh   # repeat for P2, P3, P4
qsub -v STAGE=post,OUT=analysis,NCHUNKS=8 jobs/analysis.sh           # metrics and policy analysis
python scripts/analysis/e3_robust.py
qsub jobs/e3_members.sh
qsub jobs/validation.sh
```

| Stage | Script | Output |
|---|---|---|
| Cross-check | `scripts/crosscheck_runs.py` | Stored solutions re-evaluated directly in Python |
| Collect | `scripts/analysis/collect.py` | `analysis/runs_<instance>.pkl` |
| Test population | `scripts/analysis/test_eval.py` | `analysis/test_<instance>.pkl` |
| Metrics and statistics | `scripts/analysis/metrics.py` | `analysis/metrics_<instance>.pkl`, `analysis/summary.json` |
| Policy analysis | `scripts/analysis/e3.py`, `e3_robust.py` | `analysis/e3_P1.pkl`, `analysis/e3_robust_P1.json` |
| Parameter uncertainty | `scripts/analysis/e3_members.py` | `analysis/e3_members_P1.json` |
| Held-back population | `scripts/analysis/validation.py` | `analysis/validation_P1.json` |

Metrics are the hypervolume and IGD⁺ on the test population; every algorithm is compared with the
best one by the Wilcoxon signed-rank test paired by seed, with the Holm correction.

### 4. Scenario analysis

The three algorithms with the highest mean hypervolume on P1 are run 10 times in each of 15
scenarios: the 3 × 3 grid of drug efficacy and diarrhea tolerance without its center, neutrophil
sensitivity, the dose-intensity bound, the time window, and cumulative-exposure tolerance.

```bash
bash scripts/prepare_e4.sh CMOCEADDAP CMOES APSEA
qsub -v TASKS=results_e4/tasks.txt,FIRST=1,LAST=64 jobs/run_e4_tasks.sh    # repeat up to line 450
qsub -v SCENS="base exposure eff_low_tol_low eff_low_tol_mid eff_low_tol_high eff_mid_tol_low eff_mid_tol_high eff_high_tol_low eff_high_tol_mid eff_high_tol_high anc_low anc_high rdi_0.5 rdi_0.7 window_18 window_36" jobs/e4_analysis.sh
python scripts/analysis/e4_summary.py --e4 analysis_e4 --out analysis
```

`prepare_e4.sh` links the first 10 runs of the main experiment as the `base` scenario, so every
scenario is compared on the same patients and random numbers.

### 5. Search baselines and batch variants

```bash
for i in P1 P2 P3 P4; do for k in $(seq 3000001 3000030); do echo "$i base RANDOM $k"; done; done > tasks_base.txt
for i in P1 P2 P4;    do for k in $(seq 3000001 3000030); do echo "$i base GRID $k";   done; done >> tasks_base.txt
RES=results_base qsub -v TASKS=tasks_base.txt,FIRST=1,LAST=210 jobs/run_tasks.sh

NPER=50     RES=results_batch1000 qsub -v TASKS=tasks_top3.txt,FIRST=1,LAST=30 jobs/run_tasks.sh
MARGIN=0.01 RES=results_margin    qsub -v TASKS=tasks_top3.txt,FIRST=1,LAST=30 jobs/run_tasks.sh

python scripts/analysis/extra_runs_eval.py --res results_base --label baselines --inst P1,P2,P3,P4
python scripts/analysis/baseline_stats.py --inst P1,P2,P3,P4
python scripts/analysis/extra_runs_eval.py --res results_batch1000 --label batch1000 --inst P1
python scripts/analysis/extra_runs_eval.py --res results_margin --label margin --inst P1
```


### 6. Alternative ensembles and correlated patients

```bash
python scripts/select_ensemble.py --structure time --selection random   --suffix _random
python scripts/select_ensemble.py --structure time --selection bestloss --suffix _bestloss
python scripts/analysis/ensemble_rules.py
python scripts/analysis/covariate_correlation.py
```

`ensemble_rules.py` re-evaluates the representative policies under each ensemble;
`covariate_correlation.py` imposes a rank correlation between the quantities that drive exposure and
the two toxicities, leaving every marginal distribution unchanged.


### 7. Policies evaluated unchanged, and the exported results

The representative policies are also evaluated without any re-optimization, in the main setting and in
every scenario, and with the between-patient variability of the tumor growth rate changed within the
bootstrap interval of its source:

```bash
python scripts/analysis/fixed_policy_eval.py
```

Every numeric result of the steps above can then be written out as comma-separated values:

```bash
python scripts/analysis/export_numeric_results.py
```

## Random seeds

| Use | Seeds |
|---|---|
| Optimization runs, run k = 1-30 | 3,000,001-3,000,030 |
| Scenario analysis, run k = 1-10 | 3,000,001-3,000,010 |
| Search baselines, run k = 1-30 | 3,000,001-3,000,030 |
| Test population | 9,000,001 |
| Held-back population | 9,000,002 |
| Selection of the random ensemble | 20,261,228 |
| Correlated baseline characteristics | 20,261,228 |

The seed of run k fixes both the random numbers of the algorithm and the patient batch, so all
algorithms meet the same patients in run k.

## Third-party code

- The swarm intelligence algorithms in `mosi/codes/` are Python ports of the MATLAB code published
  by the authors of each algorithm. `mosi/SOURCES.md` gives the paper, the repository and the commit
  of each. The docstring of each `impl.py` lists the differences from the original, and the license
  file of the original repository is kept where one exists.
- PlatEMO is developed by the BIMK group and is not redistributed here.
- `platemo/shims/octave_hist_orig.m` is part of GNU Octave.

## License

MIT, see [LICENSE](LICENSE). Third-party code keeps its own license.
