"""Diagnostics of the original and revised mixed models (all women) and comparison of covariance/mean structures."""
import numpy as np
import pandas as pd
from scipy import stats

from .evaluation import save_csv
from .model import Mixed

STRUCTURES = (("Random intercept, linear (original)", ("raw", "RI", "lin")), ("+ random slope", ("raw", "RS", "lin")),
              ("+ week^2", ("raw", "RI", "quad")), ("+ week x BMI", ("raw", "RI", "inter")),
              ("Time-decaying deviation, linear", ("raw", "OU", "lin")), ("Time-decaying, cubic week", ("raw", "OU", "cubic")),
              ("Time-decaying, cubic week, square-root scale (revised)", ("sqrt", "OU", "cubic")),
              ("Time-decaying, cubic week, log scale", ("log", "OU", "cubic")))


def whiten(M, d):
    """Standardized marginal residuals (Cholesky whitening), conditional residuals and woman-level predictions."""
    R = []
    for i, g in d.groupby("id"):
        w = g.w.to_numpy()
        X = M.X(w, g[M.bmi], g.age, g.g2, g.g3)
        r = M.g(g.y.to_numpy()) - X @ M.b
        K = M.K(w[:, None], w[None])
        V = K + M.s2 * np.eye(len(w))
        L = np.linalg.cholesky(V)
        f = K @ np.linalg.solve(V, r)
        wh = np.linalg.solve(L, r)
        for j in range(len(w)):
            R.append((i, w[j], (X @ M.b)[j] + f[j], (r - f)[j] / np.sqrt(M.s2), wh[j], f.mean(), (X @ M.b)[j]))
    return pd.DataFrame(R, columns=["id", "w", "fitted", "cond", "white", "u", "marg"])


def desc(x):
    s = stats.shapiro(x)
    return dict(skew=stats.skew(x), exkurt=stats.kurtosis(x), shapiro_W=s.statistic, shapiro_p=s.pvalue)


def diagnostics(d):
    rows = []
    for nm, M in (("original", Mixed("raw", "RI", "lin").fit(d)), ("revised", Mixed("sqrt", "OU", "cubic").fit(d))):
        R = whiten(M, d); save_csv(R, f"diagnostics_residuals_{nm}.csv")
        u = R.groupby("id").u.first()
        sd = R.white.groupby(pd.qcut(R.marg, 4, labels=False)).std()
        sd2 = R.cond.groupby(pd.qcut(R.fitted, 4, labels=False)).std()
        rows.append(dict(model=nm, **{"white_" + q: x for q, x in desc(R.white).items()}, **{"u_" + q: x for q, x in desc(u).items()},
                         SDratio_white=sd.max() / sd.min(), SDratio_cond=sd2.max() / sd2.min(),
                         spearman_absres_fitted=stats.spearmanr(R.white.abs(), R.marg)[0]))
    save_csv(pd.DataFrame(rows).set_index("model").T.rename_axis("statistic").reset_index(), "diagnostics_metrics.csv")
    st = []
    for nm, q in STRUCTURES:
        M = Mixed(*q).fit(d); p = len(M.b) + len(M.th)
        st.append((nm, p, -M.nll, 2 * M.nll + 2 * p, 2 * M.nll + p * np.log(len(d))))
    save_csv(pd.DataFrame(st, columns=["structure", "parameters", "logLik (original scale)", "AIC", "BIC"]), "diagnostics_structures.csv")
