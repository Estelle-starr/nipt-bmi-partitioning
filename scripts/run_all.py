"""Reproduce the results, tables and figures.

Usage (from the repository root):
    python scripts/run_all.py all                  # everything (about 20 minutes on 18 threads)
    python scripts/run_all.py partition cv         # selected steps, in the order given
    python scripts/run_all.py all --n-jobs 8       # limit parallel workers (default: all cores)

Steps: factors predict partition cv bootstrap sensitivity threshold target solvers redraw agematrix diagnostics
       tables figures
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")          # single-threaded BLAS: results do not depend on thread scheduling
import argparse
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STEPS = ["factors", "predict", "partition", "cv", "bootstrap", "sensitivity", "threshold", "target", "solvers", "redraw", "agematrix",
         "diagnostics", "tables", "figures"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=STEPS + ["all"])
    ap.add_argument("--n-jobs", type=int, default=None, help="parallel workers (default: all cores)")
    args = ap.parse_args()
    if args.n_jobs is not None:
        os.environ["NIPT_N_JOBS"] = str(args.n_jobs)
    steps = STEPS if "all" in args.steps else args.steps

    from nipt import diagnostics, evaluation, factors, figures, heuristics, prediction, redraw, tables
    from nipt.config import RESULTS
    from nipt.data import load, visit_table

    d = load(); v = visit_table(d)
    run = {"factors": lambda: factors.factors(d, v), "predict": lambda: prediction.prediction(d, v),
           "partition": lambda: (evaluation.full_inputs(d, v), evaluation.full_plans()),
           "cv": lambda: evaluation.cv(d, v), "bootstrap": lambda: evaluation.bootstrap(d, v), "sensitivity": evaluation.sensitivity,
           "threshold": lambda: evaluation.thresholds(d, v), "target": evaluation.target, "solvers": heuristics.solvers,
           "redraw": lambda: redraw.redraw(d, v), "agematrix": lambda: evaluation.age_matrix(d, v),
           "diagnostics": lambda: diagnostics.diagnostics(d), "tables": tables.tables, "figures": figures.figures}
    needs_full = {"sensitivity", "target", "solvers", "agematrix", "tables", "figures"}
    RESULTS.mkdir(parents=True, exist_ok=True)
    for s in steps:
        if s in needs_full and not (RESULTS / "full_data_probs.npz").exists():
            sys.exit(f"step '{s}' needs results/full_data_probs.npz: run the 'partition' step first")
        t0 = time.time(); run[s](); dt = time.time() - t0
        msg = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {s:<12s} {dt:8.1f} s"
        print(msg, flush=True)
        with open(RESULTS / "run_log.txt", "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")


if __name__ == "__main__":
    main()
