"""Time risk, individual earliest week and grid helpers."""
import numpy as np

from .config import L0, WG


def trisk(dl, a, b, d, g, **_):
    """Time risk of drawing dl = (recommended week - earliest adequate week) weeks late (dl > 0) or early (dl < 0):
    alpha*|dl| when early; beta*dl up to d weeks late; beta*d*exp(gamma*(dl - d)) beyond. Continuous and monotone."""
    return np.where(dl <= 0, a * np.abs(dl), np.where(dl <= d, b * dl, b * d * np.exp(g * np.clip(dl - d, 0, 60))))


def at(M, W):
    """M: one row per woman, columns on WG; W: one week per woman. Linear interpolation of M at W."""
    f = (np.asarray(W, float) - WG[0]) / .05
    i0 = np.clip(np.floor(f).astype(int), 0, len(WG) - 2); fr = np.clip(f - i0, 0, 1)
    r = np.arange(len(M))
    return M[r, i0] * (1 - fr) + M[r, i0 + 1] * fr


def earliest(Pg, q, L=L0):
    """First week on WG (not before L) at which the probability reaches q; NaN if never."""
    Pg = np.atleast_2d(Pg); ok = (Pg >= q - 1e-12) & (WG >= L - 1e-9)[None]
    return np.where(ok.any(1), WG[ok.argmax(1)], np.nan)


def personal(P, q, L):
    """Individual earliest week t_i (22 if q is not reached by 22 weeks)."""
    t = earliest(P, q, L)
    return np.where(np.isnan(t), 22., t)


def act_week(M):
    """First week at which a reconstructed 0/1 curve on WG reaches the threshold; 22 if never."""
    return np.where(M.any(1), WG[M.argmax(1)], 22.)
