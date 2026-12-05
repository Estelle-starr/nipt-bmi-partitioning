"""Concentration and attainment prediction on the real (same-day merged) visits of unseen women.

Two information conditions:
  "nohist": only information known at the first visit (first-visit BMI, age, gravidity) predicts every visit;
  "hist":   the woman's earlier visits predict her next visit (2nd and later visits).
Metrics per repeat (R^2, RMSE and MAE in percentage points, Brier, AUC), averaged over the 10 repeats.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

from .config import NFOLD, REPS, SEED0, TH, n_jobs
from .data import folds
from .evaluation import save_csv
from .model import fit_models, seq_predict

X0 = ["w", "bmi", "age", "g2", "g3"]
H = X0 + ["py", "my", "pw", "gap"]
LMM = {"bmi": "revised_bmi", "multi": "revised_multi", "original": "original_lmm"}
SCOPES = (("nohist_first_draw", "nohist", lambda P, nf: P.k == 0), ("nohist_all_draws", "nohist", lambda P, nf: P.k >= 0),
          ("hist_later_draws", "hist", lambda P, nf: P.k > 0), ("hist_next_after_failed_first", "hist", lambda P, nf: (P.k == 1) & nf),
          ("hist_all_after_failed_first", "hist", lambda P, nf: (P.k > 0) & nf))


def emp_p(resid, mu):
    """P(y >= TH) from the empirical distribution of training residuals."""
    r = np.sort(np.asarray(resid)); return 1 - np.searchsorted(r, TH - np.asarray(mu)) / len(r)


def rf():
    return RandomForestRegressor(300, min_samples_leaf=8, max_features=.67, random_state=0, oob_score=True, n_jobs=1)


def pred_fold(rep, k, d, v):
    ids = np.array(sorted(v.id.unique())); f = folds(ids, rep)
    tr_ids, te_ids = [i for i in ids if f[i] != k], [i for i in ids if f[i] == k]
    a, b = v[v.id.isin(tr_ids)], v[v.id.isin(te_ids)].copy()
    first = b[b.k == 0].set_index("id")
    b0 = b.copy()                                    # no history: covariates replaced by their first-visit values
    for c in ("bmi", "age", "g2", "g3", "height", "weight", "ivf", "grav", "parity"):
        b0[c] = b0.id.map(first[c])
    out = b[["id", "w", "k", "y"]].copy(); out["rep"], out["fold"] = rep, k
    # ---- no history ----
    out["nohist|mean|m"], out["nohist|mean|p"] = a.y.mean(), (a.y >= TH).mean()
    lr = LinearRegression().fit(a[X0], a.y); out["nohist|linear|m"] = lr.predict(b0[X0])
    out["nohist|linear|p"] = emp_p(a.y - lr.predict(a[X0]), out["nohist|linear|m"])
    m0 = rf().fit(a[X0], a.y)
    out["nohist|rf|m"] = m0.predict(b0[X0]); out["nohist|rf|p"] = emp_p(a.y - m0.oob_prediction_, out["nohist|rf|m"])
    M = fit_models(d[d.id.isin(tr_ids)])
    for name, Mc in M.items():
        w = b0.w.to_numpy(); mm = Mc.X(w, b0.bmi, b0.age, b0.g2, b0.g3) @ Mc.b; vv = Mc.K(w, w) + Mc.s2
        out[f"nohist|{LMM[name]}|m"], out[f"nohist|{LMM[name]}|p"] = Mc.back_mean(mm, vv), Mc.p_ok(mm, vv)
    # ---- with history (2nd and later visits only) ----
    m, q = a.k > 0, b.k > 0
    out.loc[q, "hist|last|m"] = b.py[q]
    for name, mod in (("linear", LinearRegression()), ("rf", rf())):
        mod.fit(a.loc[m, H], a.y[m]); p = mod.predict(b.loc[q, H])
        tp = mod.oob_prediction_ if hasattr(mod, "oob_prediction_") else mod.predict(a.loc[m, H])
        out.loc[q, f"hist|{name}|m"] = p; out.loc[q, f"hist|{name}|p"] = emp_p(a.y[m] - tp, p)
    te = d[d.id.isin(te_ids)]; key = list(zip(out.id, out.w))
    for name, Mc in M.items():
        s = seq_predict(Mc, te).set_index(["id", "w"]); c = LMM[name]
        out[f"hist|{c}|m"], out[f"hist|{c}|p"] = s.pred.reindex(key).to_numpy(), s.p.reindex(key).to_numpy()
        out.loc[~q.to_numpy(), [f"hist|{c}|m", f"hist|{c}|p"]] = np.nan
    return out


def _metrics(g, c):
    y = g.y.to_numpy(); e = g[c + "|m"].to_numpy() - y
    res = dict(n=len(g), R2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(), RMSE=np.sqrt((e ** 2).mean()) * 100, MAE=np.abs(e).mean() * 100)
    if c + "|p" in g:
        p = g[c + "|p"].to_numpy(); o = (y >= TH).astype(float)
        res.update(Brier=((p - o) ** 2).mean(), AUC=roc_auc_score(o, p) if 0 < o.mean() < 1 else np.nan)
    return res


def scores(P, cols, mask):
    rows = []
    for c in cols:
        r = []
        for rep, g in P[mask].groupby("rep"):
            g = g[g[c + "|m"].notna()]
            r.append(_metrics(g, c))
        t = pd.DataFrame(r); rows.append(dict(model=c, **{k: t[k].mean() for k in t}))
    return pd.DataFrame(rows)


def by_history(P):
    """Metrics by the number of earlier visits of the same woman (0, 1, 2, 3+)."""
    P = P.assign(earlier=np.minimum(P.k, 3)); rows = []
    cols = [c[:-2] for c in P.columns if c.endswith("|m") and (c.startswith("nohist|") or c.startswith("hist|"))]
    for c in cols:
        for kk, g0 in P.groupby("earlier"):
            g0 = g0[g0[c + "|m"].notna()]
            if g0.empty:
                continue
            t = pd.DataFrame([_metrics(g, c) for rep, g in g0.groupby("rep")])
            rows.append(dict(info=c.split("|")[0], model=c.split("|")[1], earlier_draws=int(kk), **{x: t[x].mean() for x in t}))
    return pd.DataFrame(rows)


def calibration(P, bins=(0, .4, .6, .75, .85, .92, .97, 1)):
    """Calibration of the revised multi-factor model with history on later visits (mean over repeats per bin)."""
    q = P[P.k > 0].copy(); p = q["hist|revised_multi|p"]
    q["bin"] = pd.cut(p, list(bins)); c = q.assign(p=p, ok=q.y >= TH).groupby("bin", observed=True).agg(predicted=("p", "mean"), observed=("ok", "mean"),
                                                                                                         n=("ok", "size"))
    c["n_per_repeat"] = c.n / REPS
    return c.reset_index().assign(bin=lambda t: t.bin.astype(str))


def prediction(d, v):
    res = Parallel(n_jobs=n_jobs())(delayed(pred_fold)(SEED0 + r, k, d, v) for r in range(REPS) for k in range(NFOLD))
    P = pd.concat(res); save_csv(P, "prediction_detail.csv.gz")
    nf = P.id.map(P[P.k == 0].groupby("id").y.first() < TH)
    T = []
    for tag, info, sel in SCOPES:
        cols = [c[:-2] for c in P.columns if c.startswith(info + "|") and c.endswith("|m")]
        s = scores(P, cols, sel(P, nf)); s.insert(0, "scope", tag); s["model"] = s.model.str.split("|").str[1]; T.append(s)
    save_csv(pd.concat(T), "prediction_metrics.csv")
    save_csv(by_history(P), "prediction_by_history.csv")
    save_csv(calibration(P), "calibration.csv")
