"""First draw at the group week, then redraws if the first draw is below 4% (blood draws versus time to a valid result).

Test women's unobserved draws are reconstructed on a daily grid (11-22 weeks): by linear interpolation of the observed
values, or by 200 sampled paths from the revised model conditioned on all her records (with measurement error).
Reconstructions are used for evaluation only. Redraw policies: none; every week; every 2 weeks; model-timed (the
first day at least one week after the last draw on which the revised model, using her draws so far, predicts
P(valid) >= p). Follow-up ends at D = 22 weeks (valid-by-18 is also reported).
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import ndtr

from .config import NFOLD, QS, REPS, SEED0, SOURCES, TH, n_jobs
from .data import first_bmi, split
from .evaluation import save_csv
from .model import fit_models, inv, prob_curve
from .partition import assign, dp_auto

TT = np.arange(77, 155) / 7                       # 11 to 22 weeks, one point per day
SIMS = 200
POL = [("single", None), ("every_1w", ("S", 1)), ("every_2w", ("S", 2)), ("model_p0.3", ("M", .3)), ("model_p0.5", ("M", .5)),
       ("model_p0.7", ("M", .7))]


def ix(t):
    return int(np.clip(round(t * 7) - 77, 0, len(TT) - 1))


def path_interp(g):
    u = g.groupby("w").y.mean()
    return np.interp(TT, u.index.to_numpy(), u.to_numpy())[None]


def path_curve(Mc, g, rng):
    r = g.iloc[0]; w, y = g.w.to_numpy(), g.y.to_numpy()
    V = Mc.K(w[:, None], w[None]) + Mc.s2 * np.eye(len(w)); k = Mc.K(TT[:, None], w[None]); S = np.linalg.solve(V, k.T)
    mu = Mc.mu(TT, r) + S.T @ (Mc.g(y) - Mc.mu(w, r)); C = Mc.K(TT[:, None], TT[None]) - k @ S
    L = np.linalg.cholesky(C + 1e-9 * np.eye(len(TT)))
    f = mu + rng.standard_normal((SIMS, len(TT))) @ L.T + np.sqrt(Mc.s2) * rng.standard_normal((SIMS, len(TT)))
    return inv(Mc.trans, f)


def run_single(Y, t):
    """Single draw: returns (valid, week of last draw, number of draws, referred)."""
    ok = Y[:, ix(t)] >= TH
    return ok.astype(float), np.full(len(Y), t), np.ones(len(Y)), np.zeros(len(Y))


def run_simple(Y, t1, g, c, D):
    """Redraw every g weeks until valid or D (refer when below c, if c > 0)."""
    n = len(Y); cur, iD = ix(t1), ix(D)
    valid = np.zeros(n, bool); end = np.full(n, t1, float); draws = np.zeros(n); ref = np.zeros(n, bool); act = np.ones(n, bool)
    while cur <= iD and act.any():
        draws[act] += 1; end[act] = TT[cur]
        ok = act & (Y[:, cur] >= TH); valid |= ok; act &= ~ok
        if c > 0:
            r = act & (Y[:, cur] < c); ref |= r; act &= ~r
        cur += int(round(g * 7))
    return valid.astype(float), end, draws, ref.astype(float)


def run_model(Y, t1, p, D, Mc, row):
    """Model-timed redraws for several reconstructed paths of one woman; uses only the draws made so far."""
    n = len(Y); iD = ix(D); thr = Mc.g(np.array(TH))
    valid = np.zeros(n); end = np.full(n, t1, float); draws = np.zeros(n); ref = np.zeros(n)
    queue = [((ix(t1),), np.arange(n))]
    while queue:
        pat, idx = queue.pop(); cur = pat[-1]
        draws[idx] += 1; end[idx] = TT[cur]
        ok = Y[idx, cur] >= TH; valid[idx[ok]] = 1; idx = idx[~ok]
        cand = np.arange(cur + 7, iD + 1)
        if len(idx) == 0 or len(cand) == 0:
            continue
        w = TT[list(pat)]; tc = TT[cand]
        V = Mc.K(w[:, None], w[None]) + Mc.s2 * np.eye(len(w)); kk = Mc.K(tc[:, None], w[None]); S = np.linalg.solve(V, kk.T)
        G = Mc.g(np.maximum(Y[np.ix_(idx, list(pat))], 0.))
        m = Mc.mu(tc, row)[None] + (G - Mc.mu(w, row)[None]) @ S
        var = Mc.K(tc, tc) + Mc.s2 - (kk * S.T).sum(1)
        hit = (1 - ndtr((thr - m) / np.sqrt(var))) >= p; anyh = hit.any(1)
        ref[idx[~anyh]] = 1; first = np.argmax(hit, 1)
        for c_ in np.unique(first[anyh]):
            queue.append((pat + (int(cand[c_]),), idx[anyh & (first == c_)]))
    return valid, end, draws, ref


def run_pol(pol, Y, W, D, Mc, row):
    if W > D + 1e-9:
        n = len(Y); return np.zeros(n), np.full(n, D), np.zeros(n), np.zeros(n)
    if pol is None:
        return run_single(Y, W)
    if pol[0] == "S":
        return run_simple(Y, W, pol[1], 0, D)
    return run_model(Y, W, pol[1], D, Mc, row)


def redraw_fold(rep, k, d, v):
    tr, te = split(v, rep, k); M = fit_models(d[d.id.isin(tr)], SOURCES); Mc = M["multi"]; gd = dict(list(d.groupby("id")))
    b1, b2 = first_bmi(v, tr), first_bmi(v, te)
    P1 = {s: prob_curve(M[s], [gd[i].iloc[0] for i in tr]) for s in SOURCES}
    sch = {}                                          # first-draw schedules chosen on the training women
    for src in SOURCES:
        for q in QS:
            g, W, _ = assign(dp_auto(b1, P1[src], q), b2); sch[f"auto|{src}|{q}"] = W
    for q in QS:
        g, W, _ = assign(dp_auto(b1, P1["multi"], q, K=1), b2); sch[f"one_week|multi|{q}"] = W
    sch["usual_12w"] = np.full(len(te), 12.)
    rng = np.random.default_rng(1000 * rep + k); rows = []
    for x, i in enumerate(te):
        g = gd[i]; row = g.iloc[0]
        for rec, Y in (("interp", path_interp(g)), ("curve", path_curve(Mc, g, rng))):
            for nm, Wv in sch.items():
                W = float(Wv[x])
                for pn, pol in POL:
                    va, en, dr, _ = run_pol(pol, Y, W, 22., Mc, row); en = np.where(va > 0, en, 22.)    # no valid result -> 22
                    v18, _, _, _ = run_pol(pol, Y, W, 18., Mc, row)
                    rows.append((rep, k, i, b2[x], rec, nm, W, pn, va.mean(), en.mean(), dr.mean(), v18.mean()))
    return pd.DataFrame(rows, columns=["rep", "fold", "id", "bmi", "recon", "first_schedule", "first_week", "policy", "valid_by_22",
                                       "result_week", "draws", "valid_by_18"])


def redraw(d, v):
    R = Parallel(n_jobs=n_jobs())(delayed(redraw_fold)(SEED0 + r, k, d, v) for r in range(REPS) for k in range(NFOLD))
    save_csv(pd.concat(R), "redraw_detail.csv.gz")
