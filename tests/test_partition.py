"""Dynamic programmes versus brute-force enumeration on small random instances.

Run with `python -m pytest tests -p no:cacheprovider` or `python tests/test_partition.py`.
Group weeks and risks in the brute force are computed directly from their definitions, not with seg_stats.
"""
import itertools
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from nipt.config import PEN, RISK, WG  # noqa: E402
from nipt.heuristics import Prob  # noqa: E402
from nipt.partition import dp_age_bmi, dp_auto, dp_core_auto, seg_stats  # noqa: E402
from nipt.risk import personal, trisk  # noqa: E402


def instance(rng, n):
    b = np.sort(rng.normal(32, 4, n).round(1))
    P = np.clip(rng.uniform(.5, .9, (n, 1)) + np.linspace(0, .3, len(WG))[None] - (b[:, None] - 32) * .02, 0, 1)
    return b, P


def group(P, R, idx, q, L=10.):
    """Week and risk of one group from the definitions (22 weeks and a penalty if q is never reached)."""
    sp, sr = P[idx].mean(0), R[idx].sum(0); feas = (sp >= q - 1e-12) & (WG >= L - 1e-9)
    if feas.any():
        k = np.where(feas, sr, np.inf).argmin(); return WG[k], sr[k]
    return 22., sr[-1] + PEN * len(idx)


def brute_1d(b, P, R, q, K, nmin, gap):
    n, best = len(b), np.inf
    for c in itertools.combinations(range(1, n), K - 1):
        e = [0, *c, n]
        if min(np.diff(e)) < nmin or any(b[x - 1] == b[x] for x in c):
            continue
        wr = [group(P, R, np.arange(i, j), q) for i, j in zip(e[:-1], e[1:])]
        if any(wr[t + 1][0] - wr[t][0] < gap - 1e-9 for t in range(K - 1)):
            continue
        best = min(best, sum(r for _, r in wr))
    return best


def test_dp_matches_brute_force():
    rng = np.random.default_rng(0); q, nm = .8, 3
    for r in range(30):
        n, gap = 13, (0., .5, 1.)[r % 3]; b, P = instance(rng, n)
        R = trisk(WG[None] - personal(P, q, 10.)[:, None], **RISK)
        T, C, N = seg_stats(P, R, np.ones(n, bool), q, 10.); res = dp_core_auto(b, T, C, 4, N >= nm, gap)
        for K in range(1, 5):
            best = brute_1d(b, P, R, q, K, nm, gap); got = res[K][1] if K in res else np.inf
            assert np.isclose(got, best) or (np.isinf(got) and np.isinf(best)), (r, K, got, best)


def test_number_of_groups_is_the_risk_minimiser():
    rng = np.random.default_rng(1); q, nm = .8, 3
    for r in range(10):
        b, P = instance(rng, 13); gap = (0., 1.)[r % 2]
        pl = dp_auto(b, P, q, nmin=nm, gap=gap)
        R = trisk(WG[None] - personal(P, q, 10.)[:, None], **RISK)
        risks = {K: brute_1d(b, P, R, q, K, nm, gap) for K in range(1, 13 // nm + 1)}
        best = min(risks.values())
        assert np.isclose(pl["obj"] * len(b), best)
        assert pl["K"] == min(K for K, v in risks.items() if np.isclose(v, best))
        # the returned plan reproduces its own risk and respects the constraints
        wr = [group(P, R, np.flatnonzero(np.searchsorted(pl["cuts"], b) == j), q) for j in range(pl["K"])]
        assert np.isclose(sum(x for _, x in wr), best) and np.all(np.diff([w for w, _ in wr]) >= gap - 1e-9)


def brute_matrix(b, ac, Ka, P, R, q, Kb, ncell, gap):
    n, best = len(b), np.inf
    for c in itertools.combinations(range(1, n), Kb - 1):
        if any(b[x - 1] == b[x] for x in c):
            continue
        e = [0, *c, n]; W = np.zeros((Kb, Ka)); tot, ok = 0., True
        for s, (i, j) in enumerate(zip(e[:-1], e[1:])):
            for a in range(Ka):
                idx = np.arange(i, j)[ac[i:j] == a]
                if len(idx) < ncell:
                    ok = False; break
                W[s, a], r = group(P, R, idx, q); tot += r
            if not ok:
                break
        if not ok:
            continue
        if Ka > 1 and np.any(np.abs(np.diff(W, axis=1)) < gap - 1e-9):          # adjacent age groups within a BMI group
            continue
        if Kb > 1 and np.any(np.diff(W, axis=0) < gap - 1e-9):                 # weeks increase with BMI in every age group
            continue
        best = min(best, tot)
    return best


def test_matrix_dp_matches_brute_force():
    rng = np.random.default_rng(2); q = .8
    for r in range(20):
        n = 12; b, P = instance(rng, n); age = rng.integers(24, 36, n); ac = (age >= np.median(age)).astype(int)
        gap, ncell = (0., 1.)[r % 2], 2
        R = trisk(WG[None] - personal(P, q, 10.)[:, None], **RISK)
        res, _ = dp_age_bmi(b, ac, 2, P, R, q, 10., gap, 3, ncell, {})
        for Kb in (1, 2, 3):
            best = brute_matrix(b, ac, 2, P, R, q, Kb, ncell, gap); got = res[Kb][1] if Kb in res else np.inf
            assert np.isclose(got, best) or (np.isinf(got) and np.isinf(best)), (r, Kb, got, best)


def test_matrix_with_one_age_group_equals_1d():
    rng = np.random.default_rng(3); q = .8
    for r in range(10):
        n = 14; b, P = instance(rng, n); gap, nm = (0., 1.)[r % 2], 3
        R = trisk(WG[None] - personal(P, q, 10.)[:, None], **RISK)
        res, _ = dp_age_bmi(b, np.zeros(n, int), 1, P, R, q, 10., gap, 4, nm, {})
        T, C, N = seg_stats(P, R, np.ones(n, bool), q, 10.); one = dp_core_auto(b, T, C, 4, N >= nm, gap)
        assert set(res) == set(one) and all(np.isclose(res[K][1], one[K][1]) for K in res)


def test_heuristic_objective_matches_dp_at_optimum():
    rng = np.random.default_rng(4)
    for r in range(5):
        b, P = instance(rng, 40); q, gap = (.8, .9)[r % 2], 1.
        pl = dp_auto(b, P, q, gap=gap)
        pr = Prob(b, P, q, pl["K"], gap); risk, pen, ok = pr.evaluate(pl["cuts"])
        assert ok and pen == 0 and np.isclose(risk, pl["obj"])


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("passed", name)
