"""Longitudinal mixed models for the Y-chromosome concentration and the derived attainment probabilities.

Model: g(y) = X b + u + OU(w) + e, with g the square root (revised model) or the identity (original model),
u a woman-level random intercept, OU(w) a deviation that decays over time (exponential covariance) and e the
measurement error. The original mixed-effects model is a random-intercept model on the raw scale with a linear
week effect.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from .config import TH, WG

TRANS = {"raw": (lambda y: y, lambda y: np.zeros_like(y)),
         "sqrt": (np.sqrt, lambda y: -np.log(2 * np.sqrt(y))),
         "log": (np.log, lambda y: -np.log(y))}


class Mixed:
    """g(y) = X b + random effects + e. cov: 'RI' (random intercept), 'RS' (random slope), 'OU' (time-decaying).
    mean: 'linear'/'lin', 'quad', 'cubic' or 'inter' (week x BMI)."""

    def __init__(self, trans="sqrt", cov="OU", mean="cubic", bmi="bmi"):
        self.trans, self.cov, self.mean, self.bmi = trans, cov, mean, bmi
        self.g, self.logjac = TRANS[trans]

    def X(self, w, bmi, age, g2, g3):
        w, bmi = np.asarray(w, float) - 16, np.asarray(bmi, float) - 32
        c = [np.ones_like(w), w / 4, bmi / 5, (np.asarray(age, float) - 29) / 5, g2, g3]
        if self.mean in ("quad", "cubic", "inter"):
            c.append((w / 4) ** 2)
        if self.mean == "cubic":
            c.append((w / 4) ** 3)
        if self.mean == "inter":
            c.append(w / 4 * bmi / 5)
        return np.stack(np.broadcast_arrays(*c), -1)

    def K(self, a, b, th=None):
        """Covariance of the latent trajectory (without measurement error); a and b broadcast."""
        th = self.th if th is None else th
        if self.cov == "RI":
            return np.exp(th[0]) * np.ones(np.broadcast(a, b).shape)
        if self.cov == "RS":
            return np.exp(th[0]) + np.exp(th[1]) * (a - 16) * (b - 16)
        return np.exp(th[0]) + np.exp(th[1]) * np.exp(-np.abs(a - b) / np.exp(th[2]))

    def _pad(self, d):
        n = d.groupby("id").size().max()
        gs = list(d.groupby("id"))
        W = np.zeros((len(gs), n)); M = np.zeros((len(gs), n), bool); Y = np.zeros((len(gs), n))
        Xd = np.zeros((len(gs), n, self.X(0, 0, 0, 0, 0).shape[-1]))
        for i, (_, g) in enumerate(gs):
            k = len(g); M[i, :k] = True; W[i, :k] = g.w; Y[i, :k] = self.g(g.y.to_numpy())
            Xd[i, :k] = self.X(g.w, g[self.bmi], g.age, g.g2, g.g3)
        return W, M, Y, Xd

    def fit(self, d, start=None):
        """Maximum likelihood; fixed effects profiled out by generalized least squares."""
        W, M, Y, Xd = self._pad(d)
        A, B = W[:, :, None], W[:, None, :]
        MM = M[:, :, None] & M[:, None, :]
        eye = np.eye(W.shape[1])[None]
        v0 = np.var(Y[M])
        s0 = {"RI": [.7, .3], "RS": [.6, .002, .25], "OU": [.35, .35, None, .05]}[self.cov]
        x0 = np.array([np.log(8.0) if s is None else np.log(s * v0) for s in s0]) if start is None else start
        lo, hi = np.log(v0 * 1e-6), np.log(v0 * 5)
        bounds = [(np.log(.5), np.log(60)) if s is None else (lo, hi) for s in s0]

        def nll(th):
            V = np.where(MM, self.K(A, B, th), 0) + eye * np.where(M, np.exp(th[-1]), 1.0)[:, :, None]
            try:
                L = np.linalg.cholesky(V)
            except np.linalg.LinAlgError:
                return 1e10
            S = np.linalg.solve(V, np.concatenate([Xd, Y[..., None]], -1))
            XX = np.einsum("nip,niq->pq", Xd, S[..., :-1]); Xy = np.einsum("nip,ni->p", Xd, S[..., -1])
            yy = np.einsum("ni,ni->", Y, S[..., -1]); ld = 2 * np.log(np.diagonal(L, axis1=1, axis2=2)).sum()
            self.b = np.linalg.solve(XX, Xy); self.XX = XX
            return .5 * (ld + yy - self.b @ Xy + M.sum() * np.log(2 * np.pi))
        r = minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
        self.th = r.x
        self.nll = nll(r.x) - self.logjac(d.y.to_numpy()).sum()      # on the original scale, comparable across g
        self.s2 = np.exp(r.x[-1])
        return self

    def mu(self, w, row):
        return self.X(w, getattr(row, self.bmi), row.age, row.g2, row.g3) @ self.b

    def cond(self, t, w, y, row):
        """Mean and variance (transformed scale, including measurement error) of one draw at weeks t,
        given the woman's earlier draws (w, y)."""
        t = np.atleast_1d(np.asarray(t, float)); m = self.mu(t, row); v = self.K(t, t) + self.s2
        w = np.asarray(w, float)
        if len(w):
            V = self.K(w[:, None], w[None]) + self.s2 * np.eye(len(w))
            k = self.K(t[:, None], w[None])
            s = np.linalg.solve(V, k.T)
            m = m + s.T @ (self.g(np.asarray(y, float)) - self.mu(w, row)); v = v - (k * s.T).sum(1)
        return m, v

    def back_mean(self, m, v):
        return {"raw": m, "sqrt": m ** 2 + v, "log": np.exp(m + v / 2)}[self.trans]

    def p_ok(self, m, v, th=TH):
        return 1 - norm.cdf((self.g(np.array(th)) - m) / np.sqrt(v))


class MixedB(Mixed):
    """BMI-only version of the revised model: fixed part with gestational week and BMI only."""

    def X(self, w, bmi, age, g2, g3):
        return np.delete(Mixed.X(self, w, bmi, age, g2, g3), [3, 4, 5], axis=-1)


MODELS = {"bmi": lambda: MixedB("sqrt", "OU", "cubic"),          # revised model, BMI only
          "multi": lambda: Mixed("sqrt", "OU", "cubic"),         # revised model, BMI + age + gravidity
          "original": lambda: Mixed("raw", "RI", "linear")}      # original mixed-effects model


def fit_models(d_tr, which=("bmi", "multi", "original")):
    return {k: MODELS[k]().fit(d_tr) for k in which}


def inv(trans, f):
    return {"raw": lambda x: x, "sqrt": lambda x: np.maximum(x, 0) ** 2, "log": np.exp}[trans](f)


def seq_predict(model, te):
    """One-step-ahead prediction: visit k of a woman is predicted from her visits before k only."""
    R = []
    for i, g in te.groupby("id"):
        w, y = g.w.to_numpy(), g.y.to_numpy()
        for wk in np.unique(w):
            h = w < wk; c = g[w == wk].iloc[0]
            m, v = model.cond(wk, w[h], y[h], c)
            R.append((i, wk, model.back_mean(m, v)[0], model.p_ok(m, v)[0], m[0], v[0]))
    return pd.DataFrame(R, columns=["id", "w", "pred", "p", "m", "v"])


# ---------- attainment probability (pre-test information only) and retrospective reconstruction ----------
def prob_curve(Mc, rows, th=TH):
    """Marginal probability that one draw at each week of WG reaches th, from the first-visit row of each woman."""
    v = Mc.K(WG, WG) + Mc.s2
    return np.array([Mc.p_ok(Mc.mu(WG, r), v, th=th) for r in rows])


def curve_ok(Mc, g, th=TH):
    """Individual-curve reconstruction: is the woman's conditional mean (all her records) above th at each week?"""
    m, _ = Mc.cond(WG, g.w.to_numpy(), g.y.to_numpy(), g.iloc[0])
    return (m >= Mc.g(np.array(th))).astype(float)


def interp_ok(g, th=TH):
    """Interpolation reconstruction: linear interpolation of her observed values (constant outside)."""
    u = g.groupby("w").y.mean()
    return (np.interp(WG, u.index.to_numpy(), u.to_numpy()) >= th).astype(float)
