"""Heuristic solvers (DE, SA, PSO) on the same partitioning problem, with an equal budget of 30,000 objective evaluations.

Two encodings:
  "cuts_only"      search the cut points only; group weeks and risk follow the same rule as the dynamic programme,
                   the remaining constraints (group size, monotone weeks, Delta) enter as penalties;
  "cuts_and_weeks" search cut points and group weeks together, all constraints as penalties (the formulation of the
                   preliminary study, plus Delta). For comparison the cut points are kept and the weeks are re-derived
                   with the same rule as the dynamic programme.
The best solution after 1k, 3k, 10k and 30k evaluations is recorded. Run times are machine dependent.
"""
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import differential_evolution, dual_annealing

from .config import GAP, PEN, QS, RISK, SOURCES, WG, n_jobs
from .evaluation import load_full, save_csv
from .partition import dp_auto, nmin_of
from .risk import at, personal, trisk


class Budget(Exception):
    pass


class Prob:
    """Partitioning problem on all women. evaluate(cuts) -> (risk per woman, penalty, all constraints met)."""

    def __init__(self, b, P, q, K, gap, L=10., budget=30000, marks=(1000, 3000, 10000, 30000)):
        o = np.argsort(b, kind="stable"); self.b, self.P = b[o], P[o]; self.q, self.K, self.gap, self.L = q, K, gap, L
        self.n = len(b); self.nmin = nmin_of(self.n); self.tind = personal(self.P, q, L)
        self.R = trisk(WG[None] - self.tind[:, None], **RISK); self.okL = WG >= L - 1e-9
        self.csP = np.vstack([np.zeros(len(WG)), np.cumsum(self.P, 0)]); self.csR = np.vstack([np.zeros(len(WG)), np.cumsum(self.R, 0)])
        self.budget, self.marks = budget, marks

    def evaluate(self, cuts):
        e = np.r_[0, np.searchsorted(self.b, np.sort(cuts), side="right"), self.n]; risk, pen, W, ok = 0., 0., [], True
        for i, j in zip(e[:-1], e[1:]):
            cnt = j - i
            if cnt < self.nmin:
                pen += 10. * (self.nmin - cnt); ok = False
            if cnt == 0:
                W.append(22.); continue
            sp = (self.csP[j] - self.csP[i]) / cnt; sr = self.csR[j] - self.csR[i]; feas = (sp >= self.q - 1e-12) & self.okL
            if feas.any():
                c = np.where(feas, sr, np.inf); k = c.argmin(); risk += sr[k]; W.append(WG[k])      # same rule as seg_stats
            else:
                risk += sr[-1] + PEN * cnt; W.append(22.); ok = False
        dW = np.diff(W); viol = np.maximum(0, self.gap - dW - 1e-9).sum() if self.gap > 0 else np.maximum(0, -dW).sum()
        if viol > 0:
            pen += PEN * viol; ok = False
        return risk / self.n, pen, ok

    def start(self):
        self.nf, self.best, self.bestx, self.snap = 0, np.inf, None, {}

    def wrap(self, f):
        def g(x):
            if self.nf >= self.budget:
                raise Budget
            v = f(np.asarray(x)); self.nf += 1
            if v < self.best:
                self.best, self.bestx = v, np.array(x)
            if self.nf in self.marks:
                self.snap[self.nf] = self.bestx.copy()
            return v
        return g

    def obj_cuts(self, x):
        r, p, _ = self.evaluate(x); return r + p

    def obj_cuts_weeks(self, x):
        K = self.K; cuts = np.sort(x[:K - 1]); g = np.searchsorted(cuts, self.b); W = x[K - 1:]; sz = np.bincount(g, minlength=K)
        Wi = W[g]; Pi = at(self.P, Wi)
        gp = np.array([max(0., self.q - Pi[g == j].mean()) if (g == j).any() else 0. for j in range(K)])
        dW = np.diff(W); viol = np.maximum(0, self.gap - dW).sum() if self.gap > 0 else np.maximum(0, -dW).sum()
        return trisk(Wi - self.tind, **RISK).mean() + PEN * (gp[g].mean() + viol) + 10. * np.maximum(0, self.nmin - sz).sum()


def pso(func, bounds, seed, swarm=30, w=.5, c1=1.5, c2=1.5):
    """Plain global-best particle swarm; runs until the evaluation budget raises Budget."""
    rng = np.random.default_rng(seed); lb = np.array([x[0] for x in bounds]); ub = np.array([x[1] for x in bounds]); dim = len(bounds)
    pos = rng.uniform(lb, ub, (swarm, dim)); vel = np.zeros((swarm, dim)); pb = pos.copy(); pv = np.array([func(p) for p in pos])
    g = pb[pv.argmin()].copy()
    while True:
        r1, r2 = rng.random((swarm, dim)), rng.random((swarm, dim))
        vel = w * vel + c1 * r1 * (pb - pos) + c2 * r2 * (g - pos); pos = np.clip(pos + vel, lb, ub)
        for i in range(swarm):
            fv = func(pos[i])
            if fv < pv[i]:
                pv[i], pb[i] = fv, pos[i]
        g = pb[pv.argmin()].copy()


# two settings per algorithm; DE runs without early stopping or final polishing
CFG = {("DE", "default"): dict(), ("DE", "rand1bin_pop30"): dict(strategy="rand1bin", popsize=30),
       ("SA", "default"): dict(), ("SA", "no_local_search"): dict(no_local_search=True),
       ("PSO", "original"): dict(), ("PSO", "common"): dict(swarm=50, w=.7298, c1=1.49618, c2=1.49618)}
CFG_JOINT = ("default", "original")          # settings used with the cuts_and_weeks encoding


def solver_run(case, enc, method, cfgname, seed, b, P):
    src, q, K, gap = case; pr = Prob(b, P, q, K, gap); pr.start(); cfg = CFG[(method, cfgname)]
    if enc == "cuts_only":
        f, bounds = pr.wrap(pr.obj_cuts), [(b.min(), b.max())] * (K - 1)
    else:
        f, bounds = pr.wrap(pr.obj_cuts_weeks), [(20, 48)] * (K - 1) + [(10., 22.)] * K
    t0 = time.perf_counter()
    try:
        if method == "DE":
            differential_evolution(f, bounds, seed=seed, tol=0, atol=0, polish=False, maxiter=10 ** 7, **cfg)
        elif method == "SA":
            dual_annealing(f, bounds, seed=seed, maxfun=10 ** 9, maxiter=10 ** 7, **cfg)
        else:
            pso(f, bounds, seed, **cfg)
    except Budget:
        pass
    t = time.perf_counter() - t0
    out = dict(source=src, q=q, K=K, gap=gap, encoding=enc, method=method, setting=cfgname, seed=seed, evaluations=pr.nf, seconds=t)
    for m in pr.marks:
        x = pr.snap.get(m, pr.bestx); r, p, ok = pr.evaluate(np.sort(x[:K - 1]))
        out[f"risk_{m}"], out[f"feasible_{m}"] = r, ok
    out["raw_solution_feasible"] = out["feasible_30000"]
    if enc != "cuts_only":                     # did the solver's own weeks satisfy every constraint?
        x = pr.bestx; cuts = np.sort(x[:K - 1]); g = np.searchsorted(cuts, pr.b); W = x[K - 1:]; sz = np.bincount(g, minlength=K)
        Pi = at(pr.P, W[g]); dW = np.diff(W)
        out["raw_solution_feasible"] = bool((sz >= pr.nmin).all() and all(Pi[g == j].mean() >= q - 1e-9 for j in range(K) if (g == j).any())
                                            and ((dW >= gap - 1e-9).all() if gap > 0 else (dW >= -1e-9).all()))
    out["cuts"] = [float(c) for c in np.round(np.sort(pr.bestx[:K - 1]), 2)]
    return out


def solvers():
    z = load_full(); b = z["b"]; cases, opt = [], []
    for src in SOURCES:
        for q in QS:
            pl = dp_auto(b, z[f"P_{src}"], q); cases.append((src, q, pl["K"], GAP))
    cases += [("multi", .8, 5, 0.), ("multi", .9, 5, 0.)]       # five groups without Delta
    for c in cases:
        t0 = time.perf_counter(); pl = dp_auto(b, z[f"P_{c[0]}"], c[1], gap=c[3], K=c[2]); t = time.perf_counter() - t0
        t1 = time.perf_counter(); dp_auto(b, z[f"P_{c[0]}"], c[1], gap=c[3]); t2 = time.perf_counter() - t1
        opt.append(dict(source=c[0], q=c[1], K=c[2], gap=c[3], optimal_risk=pl["obj"], cuts=[float(x) for x in np.round(pl["cuts"], 2)],
                        weeks=[float(x) for x in pl["weeks"]], seconds_fixed_K=t, seconds_with_K_choice=t2))
    save_csv(pd.DataFrame(opt), "solvers_dp.csv")
    jobs = [(c, "cuts_only", m, cn, s) for c in cases for (m, cn) in CFG for s in range(1, 31)]
    jobs += [(c, "cuts_and_weeks", m, cn, s) for c in cases for (m, cn) in CFG if cn in CFG_JOINT for s in range(1, 31)]
    R = Parallel(n_jobs=n_jobs())(delayed(solver_run)(c, e, m, cn, s, b, z[f"P_{c[0]}"]) for c, e, m, cn, s in jobs)
    save_csv(pd.DataFrame(R), "solvers_heuristics.csv")
