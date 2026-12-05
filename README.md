# BMI-based timing of the first NIPT blood draw: exact optimal partitioning

Code and data that reproduce every number, table and figure of the paper on choosing the gestational week of the first
non-invasive prenatal test (NIPT) blood draw by maternal BMI group (male fetuses, Y-chromosome concentration >= 4%).
One command reruns everything; results are identical on every run (fixed seeds, single-threaded linear algebra).

A Chinese version of this file is `README_zh.md`.

## What the code does

1. **Data** (`nipt/data.py`). Reads `data/nipt_male_fetus.xlsx` (1,081 records of 267 women). Records of the same
   woman on the same day are averaged (1,020 visits). Age and gravidity come from the first record; the BMI used for
   grouping is the BMI at the first visit. All splits are by woman.
2. **Models** (`nipt/model.py`). Revised mixed model for the concentration: square-root scale, cubic gestational-week
   trend, a woman-level random intercept, a woman-level deviation that decays over time (exponential covariance) and
   measurement error; a multi-factor version (week, BMI, age, gravidity) and a BMI-only version. The original mixed-effects
   model (raw scale, random intercept, linear week) is kept for comparison. Other comparators: overall mean,
   linear regression, random forest, previous value carried forward (`nipt/prediction.py`).
3. **Risk** (`nipt/risk.py`). For each woman, the probability that one draw at week t reaches 4%, using first-visit
   information only; her earliest week t_i (first week at which this probability reaches the target q); a continuous,
   monotone time risk of drawing earlier or later than t_i (parameters alpha = 1, beta = 2, d = 2, gamma = 0.3).
4. **Partitioning** (`nipt/partition.py`). Women are sorted by BMI and split into contiguous groups. A group's week is,
   among the weeks (10-22 weeks, grid 0.05) at which the group's mean attainment probability reaches q, the one with the
   least group risk (in all reported schedules this is the first such week); the objective is the total time risk. Constraints: at least ceil(7.5% x n) women per group; weeks non-decreasing in BMI with adjacent
   groups at least Delta = 1 week apart; cuts between distinct BMI values. Dynamic programming finds the exact optimum and
   chooses the number of groups K at the same time (lowest risk, ties -> fewer groups); a fixed-K variant is included.
   A second dynamic programme solves the BMI x age matrix (1-3 age groups, 1-4 BMI groups, shared BMI cuts).
5. **Evaluation** (`nipt/evaluation.py`, `nipt/tables.py`). 10 x 5-fold cross-validation by woman (seeds 100-109):
   groups are chosen on training women and applied to test women. Outcomes on test women use two retrospective
   reconstructions of each woman's concentration curve (individual curve of the revised model; linear interpolation of
   her observed values): actual attainment at the recommended week, actual time risk, mean week, attainment for BMI >= 36.
   Comparators: one common week, five groups without Delta, the preliminary five-group schedule, and published
   schedules (Luo et al. 2026; Ding et al. 2026; Zhou & Li 2026) applied unchanged. Differences: each woman's result is
   averaged over the 10 repeats, then women are resampled 5,000 times. Bootstrap (200 resamples of women, models refitted)
   for the stability of K, cuts and weeks.
6. **Sensitivity** (risk parameters, Delta, minimum group size, earliest week L), thresholds 3% and 5%, and a target
   curve (q = 0.70-0.95).
7. **Solvers** (`nipt/heuristics.py`). DE, SA (dual annealing) and PSO on the same problem with an equal budget of
   30,000 objective evaluations, two settings each, 30 seeds, two encodings (cut points only; cut points and weeks
   together, as in the preliminary study).
8. **Prediction** (`nipt/prediction.py`). R^2, RMSE, MAE, Brier score and AUC on the real visits of unseen women, with
   first-visit information only and with the woman's earlier visits; results by the number of earlier visits; calibration.
9. **First draw plus redraws** (`nipt/redraw.py`). Draws per woman and week of the valid result under single draw,
   redraw every 1 or 2 weeks, and model-timed redraws (p = 0.3, 0.5, 0.7), up to 22 weeks.
10. **Influencing factors** (`nipt/factors.py`) and **model diagnostics** (`nipt/diagnostics.py`).

## Layout

```
data/nipt_male_fetus.xlsx   input data (one sheet; the column names are in Chinese, mapped in nipt/data.py)
nipt/                       package: config, data, model, risk, partition, evaluation, heuristics, prediction,
                            redraw, factors, diagnostics, tables, figures
scripts/run_all.py          command-line entry point
tests/test_partition.py     dynamic programmes versus brute-force enumeration
results/                    raw results (CSV; large detail files as .csv.gz; full_data_probs.npz)
results/tables/             formatted tables for the paper
figures/                    figures (PDF vector + PNG 300 dpi)
```

## Environment

Python 3.13 with the versions in `requirements.txt` (numpy 2.2.6, scipy 1.16.3, scikit-learn 1.7.2, pandas 2.3.3,
joblib 1.5.2, matplotlib 3.10.7, statsmodels 0.14.6, openpyxl 3.1.5). Tested on Windows 11 with an Intel Core Ultra 5
125H (14 cores, 18 threads) and 32 GB of memory.

```
python -m pip install -r requirements.txt
```

## Reproduce

From the repository root:

```
python scripts/run_all.py all                     # all steps, about 19 minutes
python -m pytest tests -p no:cacheprovider        # or: python tests/test_partition.py
```

Selected steps run in the order given, e.g. a quick check (a few seconds plus about 25 s of tests):

```
python scripts/run_all.py partition
python tests/test_partition.py
```

`--n-jobs N` limits the number of parallel workers (default: all cores). The results do not depend on N.
`scripts/run_all.py` sets `OMP_NUM_THREADS=1` so that the linear algebra is single-threaded and the results are
reproduced bit for bit; only the measured run times of the solvers change from run to run.

| Step | What it computes | Main outputs (`results/`) | Time* |
|---|---|---|---|
| `factors` | influencing factors (mixed models), conversion to concentration and attainment | `factors_*.csv` | 1 s |
| `predict` | prediction metrics, by number of earlier visits, calibration | `prediction_metrics.csv`, `prediction_by_history.csv`, `calibration.csv`, `prediction_detail.csv.gz` | 18 s |
| `partition` | models on all women, attainment probabilities, groups on all women | `full_data_probs.npz`, `full_data_plans.csv` | 2 s |
| `cv` | cross-validation of the grouping schemes and comparators | `cv_detail.csv.gz`, `cv_fold_plans.csv` | 13 s |
| `bootstrap` | 200 resamples of women, K and groups chosen again | `bootstrap_plans.csv` | 43 s |
| `sensitivity` | risk parameters, Delta, minimum group size, L | `sensitivity.csv` | 23 s |
| `threshold` | thresholds 3% and 5% (all women and cross-validation) | `threshold_*.csv*` | 51 s |
| `target` | target curve q = 0.70-0.95; published schedules on all women | `target_curve.csv`, `literature_full_data.csv` | 34 s |
| `solvers` | dynamic programming versus DE, SA, PSO | `solvers_dp.csv`, `solvers_heuristics.csv` | 12 min |
| `redraw` | first draw plus redraws | `redraw_detail.csv.gz` | 51 s |
| `agematrix` | BMI x age matrix (all women, cross-validation, bootstrap) | `age_matrix_*.csv*` | 2.8 min |
| `diagnostics` | residual diagnostics, structure comparison (AIC, BIC) | `diagnostics_*.csv` | 2 s |
| `tables` | formatted tables | `tables/*.csv` | 4 s |
| `figures` | figures | `../figures/*.pdf`, `*.png` | 5 s |

\* Wall-clock time of one full run on the machine above with 18 workers. Steps `sensitivity`, `target`, `solvers`,
`agematrix`, `tables` and `figures` need `full_data_probs.npz` from `partition`; `tables` and `figures` need all other steps.

## Where each result appears in the paper

| Paper content | Table (`results/tables/`) | Figure (`figures/`) |
|---|---|---|
| Influencing factors | `factors.csv`, `factors_conversion.csv` | |
| Model diagnostics (original vs revised mixed model) | raw: `diagnostics_metrics.csv`, `diagnostics_structures.csv` | `diagnostics` |
| Prediction under two information conditions | `prediction_metrics.csv`, `prediction_by_history.csv` | `prediction_by_history`, `calibration` |
| Groups and recommended weeks (BMI only, multi-factor) | `groups_bmi.csv`, `groups_multi.csv` | `grouping` |
| How K is determined; stability | `risk_by_K_wide.csv` (`risk_by_K.csv`), `K_stability.csv`, `bootstrap_intervals.csv` | |
| Is the attainment target met on unseen women | `target_met.csv` | |
| Comparison with one common week and published schedules | `grouping_effect_80.csv`, `grouping_effect_differences_80.csv` (90%: `*_90.csv`) | `target_curve` |
| Solvers | `solvers_main.csv` (`solvers_five_groups.csv`, `solvers_other_settings.csv`) | `solver_convergence` |
| Sensitivity, thresholds, target curve | `sensitivity_multi_80.csv` (`sensitivity.csv`), `thresholds_short.csv` (`thresholds.csv`), `target_curve.csv` | |
| First draw plus redraws | `redraw_main.csv` (`redraw.csv`, `redraw_differences.csv`) | `redraw` |
| BMI x age matrix | `age_matrix_80.csv`, `age_matrix_test.csv` (`age_matrix_90.csv`, `age_matrix_risk_by_K.csv`) | |

In the tables, "curve / interp" are the two reconstructions, "pp" means percentage points, and intervals are 95%
percentile intervals from resampling women.

## Seeds

| Use | Seed |
|---|---|
| Cross-validation folds (10 repeats x 5 folds, by woman) | 100-109 |
| Bootstrap resample j (j = 0..199) | 1000 + j |
| Random forests | 0 |
| Reconstructed paths in the redraw simulation (repeat r, fold k) | 1000 r + k |
| Heuristic solvers | 1-30 |
| Resampling intervals in the tables | 1 |

## License

No license file is included yet; it will be chosen by the authors.
