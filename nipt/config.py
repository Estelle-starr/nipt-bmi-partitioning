"""Constants shared by all modules (paths, grids, risk parameters, seeds, comparison schedules)."""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "nipt_male_fetus.xlsx"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = ROOT / "figures"

TH = 0.04                                   # a draw is valid when the Y-chromosome concentration is >= 4%
WG = np.round(np.arange(200, 441) / 20, 2)  # candidate weeks: 10.00 to 22.00 weeks in steps of 0.05
RISK = dict(a=1., b=2., d=2., g=.3)         # time-risk parameters (alpha, beta, d, gamma)
QS = (.80, .90)                             # target attainment rates q
GAP = 1.                                    # Delta: adjacent group weeks must differ by at least this (weeks)
FRAC = .075                                 # minimum group size as a fraction of the women
L0 = 10.                                    # earliest allowed week L
PEN = 100.                                  # penalty per woman when a group cannot reach q by 22 weeks
SEED0, REPS, NFOLD = 100, 10, 5             # cross-validation: 10 repeats (seeds 100..109) x 5 folds
NBOOT = 200                                 # bootstrap resamples of women
FRAC_CELL, FRAC_AGE = .0375, .15            # BMI x age matrix: minimum cell size, minimum age-group size

SOURCES = ("bmi", "multi")                  # probability model: BMI only, or BMI + age + gravidity
SOURCE_LABEL = {"bmi": "BMI only", "multi": "Multi-factor"}

# Published BMI schedules and the preliminary five-group schedule, applied unchanged: cut points, weeks per group, interval side
# ("left": groups are (a, b]; "right": groups are [a, b)).
ORIG_CUT, ORIG_W = np.array([23.07, 29.85, 36.58, 41.22]), np.array([12, 14.28, 15.49, 15.87, 19.78])
LIT = {"original_5": (list(ORIG_CUT), list(ORIG_W.astype(float)), "right"),
       "luo2026": ([29.80, 33.60, 38.50], [13.8, 16.1, 18.8, 21.5], "left"),
       "ding2026": ([25., 29., 31., 39., 45.], [16., 11., 12., 15., 12., 16.], "left"),
       "zhou_li2026": ([24.], [16., 11.], "right")}
LIT_LABEL = {"original_5": "Preliminary five-group schedule", "luo2026": "Luo et al. 2026 (Table 4)",
             "ding2026": "Ding et al. 2026", "zhou_li2026": "Zhou & Li 2026 (Table 6)"}


def n_jobs():
    """Number of parallel workers; set NIPT_N_JOBS or pass --n-jobs to scripts/run_all.py (default: all cores)."""
    return int(os.environ.get("NIPT_N_JOBS", "-1"))
