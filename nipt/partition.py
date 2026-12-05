"""Exact BMI partitioning by dynamic programming.

Women are sorted by first-visit BMI; a group is a contiguous run. For a group, the recommended week is, among the weeks
(not before L) at which the group's mean attainment probability reaches q, the one with the least group risk (earliest
on ties; in all reported schedules this is the first such week); the group risk is the sum of the members'
time risks relative to their individual earliest weeks. Constraints: at least n_min women per group, recommended
weeks non-decreasing in BMI with adjacent groups at least Delta weeks apart, cuts only between distinct BMI values.
The number of groups K is chosen together with the cuts (minimum total risk; ties -> fewer groups).
"""
import numpy as np
import pandas as pd

from .config import FRAC, FRAC_AGE, FRAC_CELL, GAP, PEN, RISK, WG
from .risk import personal, trisk


def nmin_of(n, frac=FRAC):
    return int(np.ceil(frac * n))


def seg_stats(Po, R, mask, q, L):
    """Po, R sorted by BMI. For every run i..j (counting only women in mask): recommended week T, risk C, size N."""
    n = len(Po); m = mask.astype(float)[:, None]
    csP = np.vstack([np.zeros(len(WG)), np.cumsum(Po * m, 0)]); csR = np.vstack([np.zeros(len(WG)), np.cumsum(R * m, 0)])
    csN = np.r_[0, np.cumsum(mask)]
    T = np.full((n, n), np.nan); C = np.full((n, n), np.inf); N = np.zeros((n, n), int); okL = WG >= L - 1e-9
    for i in range(n):
        cnt = (csN[i + 1:] - csN[i]); N[i, i:] = cnt; c1 = np.maximum(cnt, 1)[:, None]
        sp = (csP[i + 1:] - csP[i]) / c1; sr = csR[i + 1:] - csR[i]
        feas = (sp >= q - 1e-12) & okL[None] & (cnt > 0)[:, None]; c = np.where(feas, sr, np.inf); k = c.argmin(1); any_ = feas.any(1)
        T[i, i:] = np.where(any_, WG[k], np.nan)
        C[i, i:] = np.where(any_, c[np.arange(len(k)), k], sr[:, -1] + PEN * cnt)
    return T, C, N


def dp_core_auto(b, T, C, Kmax, nmin_ok, gap):
    """b sorted. T, C from seg_stats. State (k groups, first j women, week index s of the last group).
    Returns {K: (list of (start, end) runs, total risk)} for every feasible K <= Kmax."""
    n, G = len(b), len(WG); D = int(round(gap / .05))
    S = np.where(np.isnan(T), G - 1, np.rint((np.nan_to_num(T, nan=22.) - WG[0]) / .05)).astype(int)
    cut_ok = np.r_[b[1:] > b[:-1], True]; start_ok = np.r_[True, cut_ok[:-1]]
    f = np.full((Kmax + 1, n + 1, G), np.inf); PM = np.full((Kmax + 1, n + 1, G), np.inf); PA = np.zeros((Kmax + 1, n + 1, G), int)
    arg = {}
    for k in range(1, Kmax + 1):
        for j in range(1, n + 1):
            if not cut_ok[j - 1]:
                continue
            i = np.arange(0, j); i = i[start_ok[i] & nmin_ok[i, j - 1]]
            if k == 1:
                i = i[i == 0]
            if not len(i):
                continue
            s = S[i, j - 1]
            if k == 1:
                sp = np.zeros_like(s); c = C[i, j - 1].copy()
            else:
                sp = s - D; okp = sp >= 0; sp = np.clip(sp, 0, None)
                c = np.where(okp, PM[k - 1, i, sp] + C[i, j - 1], np.inf)
            for s_ in np.unique(s):
                m = np.where(s == s_)[0]; mm = m[c[m].argmin()]
                if c[mm] < f[k, j, s_]:
                    f[k, j, s_] = c[mm]; arg[(k, j, s_)] = (int(i[mm]), int(PA[k - 1, i[mm], sp[mm]]) if k > 1 else 0)
            pm = np.minimum.accumulate(f[k, j]); PM[k, j] = pm          # best risk with last week index <= s
            PA[k, j] = np.maximum.accumulate(np.where(f[k, j] <= pm, np.arange(G), 0))
    out = {}
    for K in range(1, Kmax + 1):
        if not np.isfinite(PM[K, n, G - 1]):
            continue
        ends, j, s_ = [], n, int(PA[K, n, G - 1])
        for k in range(K, 0, -1):
            i, sp = arg[(k, j, s_)]; ends.append((i, j)); j, s_ = i, sp
        out[K] = (ends[::-1], PM[K, n, G - 1])
    return out


def dp_auto(bmi, P, q, L=10., nmin=None, gap=GAP, rg=None, K=None):
    """Optimal BMI groups. K=None chooses the number of groups; an integer K fixes it.
    Returns dict(K, cuts, weeks, sizes, obj = risk per woman, by_K = optimal risk per woman for every feasible K)."""
    rg = RISK if rg is None else rg; n = len(bmi); nmin = nmin_of(n) if nmin is None else nmin
    o = np.argsort(bmi, kind="stable"); b = bmi[o]; Po = P[o]
    R = trisk(WG[None] - personal(Po, q, L)[:, None], **rg)
    T, C, N = seg_stats(Po, R, np.ones(n, bool), q, L)
    res = dp_core_auto(b, T, C, n // nmin if K is None else K, N >= nmin, gap)
    if not res:
        return None
    by = {k: v[1] / n for k, v in res.items()}
    if K is None:
        best = min(by.values()); K = min(k for k, v in by.items() if v <= best * (1 + 1e-12) + 1e-15)
    elif K not in res:
        return None
    ends = res[K][0]
    return dict(K=K, cuts=np.array([(b[j - 1] + b[j]) / 2 for _, j in ends[:-1]]), weeks=np.array([T[i, j - 1] for i, j in ends]),
                sizes=np.array([j - i for i, j in ends]), obj=by[K], by_K=by)


def assign(plan, bmi):
    """Group index, recommended week (22 if the group cannot reach q) and feasibility for each woman."""
    g = np.searchsorted(plan["cuts"], bmi); w = plan["weeks"][g]
    return g, np.where(np.isnan(w), 22., w), ~np.isnan(w)


def fixed_plan(cuts, weeks, side, bmi):
    """Apply a published schedule unchanged."""
    g = np.searchsorted(np.asarray(cuts, float), bmi, side=side); return g, np.asarray(weeks, float)[g]


# ---------- BMI x age matrix: BMI cuts shared by all age groups ----------
def dp_age_bmi(b, ac, Ka, Po, R, q, L, gap, Kbmax, ncell, cache):
    """b sorted; ac: age group of each woman. State: last BMI run [i, j). Every cell needs >= ncell women; within an
    age group weeks increase with BMI by >= gap; within a BMI group adjacent age groups differ by >= gap.
    Returns ({Kb: (runs, total risk)}, week array [i, j-1, age group])."""
    n, G = len(b), len(WG)
    St = []
    for c in range(Ka):
        key = tuple(np.flatnonzero(ac == c))
        if key not in cache:
            cache[key] = seg_stats(Po, R, ac == c, q, L)
        St.append(cache[key])
    Wv = np.stack([np.nan_to_num(s[0], nan=22.) for s in St], -1)
    Cs = sum(s[1] for s in St); ok = np.all([s[2] >= ncell for s in St], 0)
    if Ka > 1:
        ok &= np.all(np.abs(np.diff(Wv, axis=-1)) >= gap - 1e-9, -1)
    cut = np.r_[True, b[1:] > b[:-1], True]                                 # cut[i]: a cut before woman i is allowed
    F = [None, np.full((n + 1, n + 1), np.inf)]; back = [None, None]
    for j in range(1, n + 1):
        if cut[j] and ok[0, j - 1]:
            F[1][0, j] = Cs[0, j - 1]
    res = {1: ([(0, n)], F[1][0, n])} if np.isfinite(F[1][0, n]) else {}
    for k in range(2, Kbmax + 1):
        Fk = np.full((n + 1, n + 1), np.inf); Bk = np.full((n + 1, n + 1), -1, int)
        for i in range(1, n):
            if not cut[i]:
                continue
            fp = F[k - 1][:i, i]; hs = np.flatnonzero(np.isfinite(fp))
            if not len(hs):
                continue
            js = np.arange(i + 1, n + 1); js = js[cut[js] & ok[i, js - 1]]
            if not len(js):
                continue
            Wp = Wv[hs, i - 1]; Wn = Wv[i, js - 1]
            comp = np.all(Wn[None] - Wp[:, None] >= gap - 1e-9, -1)
            cand = np.where(comp, fp[hs][:, None], np.inf); a = cand.argmin(0); best = cand[a, np.arange(len(js))]
            Fk[i, js] = best + Cs[i, js - 1]; Bk[i, js] = hs[a]
        F.append(Fk); back.append(Bk)
        i_end = int(np.argmin(Fk[:, n]))
        if np.isfinite(Fk[i_end, n]):
            ends, i, j = [], i_end, n
            for kk in range(k, 0, -1):
                ends.append((i, j)); h = back[kk][i, j] if kk > 1 else -1; j, i = i, h
            res[k] = (ends[::-1], Fk[i_end, n])
    return res, Wv


def dp_age(bmi, age, P, q, L=10., gap=GAP, Kbmax=4):
    """BMI x age matrix with 1-3 age groups (each >= 15% of women, cuts at midpoints of distinct ages) and 1-Kbmax BMI
    groups; minimum total risk, ties -> fewer cells. Returns (plan, optimal risk per woman for every (age, BMI) count)."""
    n = len(bmi); ncell = nmin_of(n, FRAC_CELL); o = np.argsort(bmi, kind="stable"); b, a, Po = bmi[o], age[o], P[o]
    R = trisk(WG[None] - personal(Po, q, L)[:, None], **RISK)
    ua = np.unique(a); cand = (ua[1:] + ua[:-1]) / 2
    sets = [()] + [(c,) for c in cand] + [(c1, c2) for x, c1 in enumerate(cand) for c2 in cand[x + 1:]]
    best, cache, allres = None, {}, []
    for ca in sets:
        ac = np.searchsorted(np.array(ca), a)
        if np.bincount(ac, minlength=len(ca) + 1).min() < FRAC_AGE * n:
            continue
        res, Wv = dp_age_bmi(b, ac, len(ca) + 1, Po, R, q, L, gap, Kbmax, ncell, cache)
        for Kb, (ends, tot) in res.items():
            cells = Kb * (len(ca) + 1); allres.append(dict(age_groups=len(ca) + 1, bmi_groups=Kb, risk=tot / n))
            if best is None or tot < best[0] - 1e-9 or (abs(tot - best[0]) <= 1e-9 and cells < best[1]):
                W = np.array([Wv[i, j - 1] for i, j in ends])
                best = (tot, cells, dict(cuts=np.array([(b[j - 1] + b[j]) / 2 for _, j in ends[:-1]]), acuts=np.array(ca), weeks=W, obj=tot / n,
                                          Kb=Kb, Ka=len(ca) + 1))
    by = pd.DataFrame(allres).groupby(["age_groups", "bmi_groups"]).risk.min().reset_index()
    return best[2], by


def assign_age(pl, bmi, age):
    gb, ga = np.searchsorted(pl["cuts"], bmi), np.searchsorted(pl["acuts"], age); return gb, ga, pl["weeks"][gb, ga]
