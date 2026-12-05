"""Full-data partitions, pregnancy-level cross-validation, bootstrap, sensitivity, thresholds, target curve and the
BMI x age matrix.

Cross-validation: 10 repeats (seeds 100-109) x 5 folds, split by woman. Groups are chosen on training women only;
test women are assigned by first-visit BMI. Actual attainment and actual time risk of test women use two
retrospective reconstructions of their concentration curve: the individual curve of the revised model ("curve") and
linear interpolation of the observed values ("interp").
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import FRAC, LIT, NBOOT, NFOLD, QS, REPS, RESULTS, RISK, SEED0, SOURCES, TH, WG, n_jobs
from .data import first_bmi, split
from .model import curve_ok, fit_models, interp_ok, prob_curve
from .partition import assign, assign_age, dp_age, dp_auto, fixed_plan, nmin_of
from .risk import act_week, at, trisk

SCHEMES = (("auto", dict()), ("one_week", dict(K=1)), ("five_no_gap", dict(K=5, gap=0.)))
FULL_NPZ = RESULTS / "full_data_probs.npz"


def lst(x):
    return [float(t) for t in x]


def save_csv(df, name):
    RESULTS.mkdir(parents=True, exist_ok=True); df.to_csv(RESULTS / name, index=False, encoding="utf-8")


# ---------- full data: probabilities and reconstructions for all 267 women ----------
def full_inputs(d, v):
    """Fit the revised models on all women; save attainment probabilities (pre-test information), reconstructions,
    first-visit BMI and age to results/full_data_probs.npz."""
    ids = np.array(sorted(v.id.unique()))
    M = fit_models(d[d.id.isin(ids)], SOURCES); gd = dict(list(d.groupby("id")))
    rows = [gd[i].iloc[0] for i in ids]
    P = {s: prob_curve(M[s], rows) for s in SOURCES}
    C = np.array([curve_ok(M["multi"], gd[i]) for i in ids]); I = np.array([interp_ok(gd[i]) for i in ids])
    b = first_bmi(v, ids); a = np.array([gd[i].age.iloc[0] for i in ids], float)
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez(FULL_NPZ, **{f"P_{s}": P[s] for s in SOURCES}, C=C, I=I, b=b, a=a, WG=WG, ids=ids)


def load_full():
    return np.load(FULL_NPZ)


def plan_rows(pl, src, q, tag, b, P, C, I, extra=None):
    """One row per group plus a summary row (group 0) for a full-data plan."""
    g, W, _ = assign(pl, b); tC, tI = act_week(C > .5), act_week(I > .5); rows = []
    for j in range(len(pl["weeks"])):
        s = g == j
        rows.append(dict(**(extra or {}), setting=tag, source=src, q=q, K=pl["K"], group=j + 1, bmi_lo=np.r_[b.min(), pl["cuts"]][j],
                         bmi_hi=np.r_[pl["cuts"], b.max()][j], n=int(s.sum()), week=pl["weeks"][j], pred=at(P[s], W[s]).mean(),
                         interp=at(I[s], W[s]).mean(), curve=at(C[s], W[s]).mean()))
    rows.append(dict(**(extra or {}), setting=tag, source=src, q=q, K=pl["K"], group=0, n=len(b), week=W.mean(), risk=pl["obj"],
                     pred=at(P, W).mean(), interp=at(I, W).mean(), curve=at(C, W).mean(), actual_risk_curve=trisk(W - tC, **RISK).mean(),
                     actual_risk_interp=trisk(W - tI, **RISK).mean(),
                     risk_by_K=str({int(k): float(round(x, 4)) for k, x in pl["by_K"].items()})))
    return rows


def full_plans():
    z = load_full(); b, C, I = z["b"], z["C"], z["I"]; rows = []
    for src in SOURCES:
        for q in QS:
            P = z[f"P_{src}"]
            for tag, kw in SCHEMES:
                rows += plan_rows(dp_auto(b, P, q, **kw), src, q, tag, b, P, C, I)
    T = pd.DataFrame(rows); save_csv(T, "full_data_plans.csv")
    return T


# ---------- cross-validation ----------
def _probs(d, tr, te, gd, th=TH):
    M = fit_models(d[d.id.isin(tr)], SOURCES)
    P1 = {s: prob_curve(M[s], [gd[i].iloc[0] for i in tr], th) for s in SOURCES}
    P2 = {s: prob_curve(M[s], [gd[i].iloc[0] for i in te], th) for s in SOURCES}
    return M, P1, P2


def cv_fold(rep, k, d, v):
    tr, te = split(v, rep, k); gd = dict(list(d.groupby("id")))
    M, P1, P2 = _probs(d, tr, te, gd)
    b1, b2 = first_bmi(v, tr), first_bmi(v, te)
    C = np.array([curve_ok(M["multi"], gd[i]) for i in te]); I = np.array([interp_ok(gd[i]) for i in te])
    tC, tI = act_week(C > .5), act_week(I > .5); rows, meta = [], []

    def rec(name, src, q, K, g, W, P):
        rows.append(pd.DataFrame(dict(rep=rep, fold=k, id=te, bmi=b2, scheme=name, source=src, q=q, K=K, group=g, week=W,
                                      pred=at(P, W) if P is not None else np.nan, curve=at(C, W), interp=at(I, W),
                                      actual_week_curve=tC, actual_week_interp=tI,
                                      risk_curve=trisk(W - tC, **RISK), risk_interp=trisk(W - tI, **RISK))))
    for src in SOURCES:
        for q in QS:
            for name, kw in SCHEMES:
                pl = dp_auto(b1, P1[src], q, **kw)
                if pl is None:
                    continue
                g, W, _ = assign(pl, b2); rec(name, src, q, pl["K"], g, W, P2[src])
                meta.append(dict(rep=rep, fold=k, scheme=name, source=src, q=q, K=pl["K"], cuts=lst(np.round(pl["cuts"], 2)),
                                 weeks=lst(np.round(pl["weeks"], 2)), sizes=[int(x) for x in pl["sizes"]], train_risk=pl["obj"]))
    for name, (cuts, wks, side) in LIT.items():
        g, W = fixed_plan(cuts, wks, side, b2); rec(name, "fixed", 0., len(wks), g, W, P2["multi"])
    return pd.concat(rows), meta


def cv(d, v):
    res = Parallel(n_jobs=n_jobs())(delayed(cv_fold)(SEED0 + r, k, d, v) for r in range(REPS) for k in range(NFOLD))
    save_csv(pd.concat([x[0] for x in res]), "cv_detail.csv.gz")
    save_csv(pd.DataFrame([m for x in res for m in x[1]]), "cv_fold_plans.csv")


# ---------- bootstrap: resample women with replacement, refit the models, choose the groups again ----------
def _resample(j, d, v, ids):
    rng = np.random.default_rng(1000 + j); n = len(ids); pick = rng.choice(n, n); new = [f"{ids[i]}_{m}" for m, i in enumerate(pick)]
    db = pd.concat([d[d.id == ids[i]].assign(id=x) for x, i in zip(new, pick)])
    vb = pd.concat([v[v.id == ids[i]].assign(id=x) for x, i in zip(new, pick)])
    return new, db, vb


def boot_one(j, d, v, ids):
    new, db, vb = _resample(j, d, v, ids); gd = dict(list(db.groupby("id")))
    M = fit_models(db[db.id.isin(new)], SOURCES); P = {s: prob_curve(M[s], [gd[i].iloc[0] for i in new]) for s in SOURCES}
    bb = first_bmi(vb, new); out = []
    for src in SOURCES:
        for q in QS:
            pl = dp_auto(bb, P[src], q)
            out.append(dict(boot=j, source=src, q=q, K=pl["K"], cuts=lst(pl["cuts"]), weeks=lst(pl["weeks"]), sizes=[int(x) for x in pl["sizes"]]))
    return out


def bootstrap(d, v, nb=NBOOT):
    ids = np.array(sorted(v.id.unique()))
    B = Parallel(n_jobs=n_jobs())(delayed(boot_one)(j, d, v, ids) for j in range(nb))
    save_csv(pd.DataFrame([x for r in B for x in r]), "bootstrap_plans.csv")


# ---------- sensitivity (full data, one setting changed at a time) ----------
def sens_settings(n):
    return [("baseline", {})] + [(f"α={x}", dict(rg={**RISK, "a": x})) for x in (.5, 2.)] + [(f"β={x}", dict(rg={**RISK, "b": x})) for x in (1., 4.)] \
        + [(f"d={x}", dict(rg={**RISK, "d": x})) for x in (1., 3.)] + [(f"γ={x}", dict(rg={**RISK, "g": x})) for x in (.15, .6)] \
        + [(f"Δ={x}", dict(gap=x)) for x in (0., .5, 1.5)] + [(f"min group {int(x * 100)}%", dict(nmin=nmin_of(n, x))) for x in (.05, .10)] \
        + [(f"L={x:g}", dict(L=x)) for x in (11., 12.)]


def sensitivity():
    z = load_full(); b, C, I = z["b"], z["C"], z["I"]; rows = []
    for src in SOURCES:
        for q in QS:
            for tag, kw in sens_settings(len(b)):
                pl = dp_auto(b, z[f"P_{src}"], q, **kw)
                if pl is not None:
                    rows += plan_rows(pl, src, q, tag, b, z[f"P_{src}"], C, I)
    save_csv(pd.DataFrame(rows), "sensitivity.csv")


# ---------- thresholds 3% and 5% ----------
def thr_fold(rep, k, d, v):
    tr, te = split(v, rep, k); gd = dict(list(d.groupby("id"))); M = fit_models(d[d.id.isin(tr)], SOURCES)
    b1, b2 = first_bmi(v, tr), first_bmi(v, te); rows, meta = [], []
    for th in (.03, .05):
        P1 = {s: prob_curve(M[s], [gd[i].iloc[0] for i in tr], th) for s in SOURCES}
        P2 = {s: prob_curve(M[s], [gd[i].iloc[0] for i in te], th) for s in SOURCES}
        C = np.array([curve_ok(M["multi"], gd[i], th) for i in te]); I = np.array([interp_ok(gd[i], th) for i in te])
        tC, tI = act_week(C > .5), act_week(I > .5)
        for src in SOURCES:
            for q in QS:
                for nm, kw in SCHEMES[:2]:
                    pl = dp_auto(b1, P1[src], q, **kw)
                    if pl is None:
                        continue
                    g, W, _ = assign(pl, b2)
                    rows.append(pd.DataFrame(dict(threshold=th, rep=rep, fold=k, id=te, bmi=b2, scheme=nm, source=src, q=q, K=pl["K"], week=W,
                                                  pred=at(P2[src], W), curve=at(C, W), interp=at(I, W), risk_curve=trisk(W - tC, **RISK),
                                                  risk_interp=trisk(W - tI, **RISK))))
                    meta.append(dict(threshold=th, rep=rep, fold=k, scheme=nm, source=src, q=q, K=pl["K"]))
    return pd.concat(rows), meta


def thresholds(d, v):
    R = Parallel(n_jobs=n_jobs())(delayed(thr_fold)(SEED0 + r, k, d, v) for r in range(REPS) for k in range(NFOLD))
    save_csv(pd.concat([x[0] for x in R]), "threshold_cv_detail.csv.gz")
    save_csv(pd.DataFrame([m for x in R for m in x[1]]), "threshold_cv_folds.csv")
    ids = np.array(sorted(v.id.unique())); M = fit_models(d, SOURCES); gd = dict(list(d.groupby("id"))); b = first_bmi(v, ids); rows = []
    for th in (.03, .05):
        P = {s: prob_curve(M[s], [gd[i].iloc[0] for i in ids], th) for s in SOURCES}
        C = np.array([curve_ok(M["multi"], gd[i], th) for i in ids]); I = np.array([interp_ok(gd[i], th) for i in ids])
        for src in SOURCES:
            for q in QS:
                for nm, kw in SCHEMES[:2]:
                    pl = dp_auto(b, P[src], q, **kw)
                    if pl is not None:
                        rows += plan_rows(pl, src, q, nm, b, P[src], C, I, extra=dict(threshold=th))
    save_csv(pd.DataFrame(rows), "threshold_full_data.csv")


# ---------- target curve: q from 0.70 to 0.95 (full data, in-sample reconstruction) ----------
def target():
    z = load_full(); b, C, I = z["b"], z["C"], z["I"]; rows = []
    for src in SOURCES:
        for q in np.round(np.arange(.70, .951, .01), 2):
            for nm, kw in SCHEMES[:2]:
                pl = dp_auto(b, z[f"P_{src}"], q, **kw)
                if pl is None:
                    continue
                g, W, _ = assign(pl, b)
                rows.append(dict(source=src, q=q, scheme=nm, K=pl["K"], mean_week=W.mean(), pred=at(z[f"P_{src}"], W).mean(), curve=at(C, W).mean(),
                                 interp=at(I, W).mean(), bmi36_curve=at(C[b >= 36], W[b >= 36]).mean(), weeks=lst(np.round(pl["weeks"], 2)),
                                 cuts=lst(np.round(pl["cuts"], 1))))
    save_csv(pd.DataFrame(rows), "target_curve.csv")
    hi = b >= 36; rows = []                                   # published schedules applied unchanged to all women
    for name, (cuts, wks, side) in LIT.items():
        g, W = fixed_plan(cuts, wks, side, b); U = np.full(len(W), W.mean())
        rows.append(dict(scheme=name, K=len(wks), mean_week=W.mean(), curve=at(C, W).mean(), interp=at(I, W).mean(),
                         common_week_curve=at(C, U).mean(), common_week_interp=at(I, U).mean(),
                         bmi36_curve=at(C[hi], W[hi]).mean(), bmi36_interp=at(I[hi], W[hi]).mean()))
    save_csv(pd.DataFrame(rows), "literature_full_data.csv")


# ---------- BMI x age matrix ----------
def age_full():
    z = load_full(); b, a, P, C, I = z["b"], z["a"], z["P_multi"], z["C"], z["I"]; rows, bys = [], []
    tC, tI = act_week(C > .5), act_week(I > .5)
    for q in QS:
        pl, by = dp_age(b, a, P, q); gb, ga, W = assign_age(pl, b, a); by["q"] = q; bys.append(by)
        for x in range(pl["Kb"]):
            for y in range(pl["Ka"]):
                s = (gb == x) & (ga == y)
                rows.append(dict(q=q, bmi_group=x + 1, age_group=y + 1, bmi_lo=np.r_[b.min(), pl["cuts"]][x], bmi_hi=np.r_[pl["cuts"], b.max()][x],
                                 age_lo=np.r_[a.min(), pl["acuts"]][y], age_hi=np.r_[pl["acuts"], a.max()][y], n=int(s.sum()), week=pl["weeks"][x, y],
                                 pred=at(P[s], W[s]).mean(), interp=at(I[s], W[s]).mean(), curve=at(C[s], W[s]).mean()))
        rows.append(dict(q=q, bmi_group=0, age_group=0, n=len(b), week=W.mean(), risk=pl["obj"], pred=at(P, W).mean(), interp=at(I, W).mean(),
                         curve=at(C, W).mean(), actual_risk_curve=trisk(W - tC, **RISK).mean(), actual_risk_interp=trisk(W - tI, **RISK).mean()))
    save_csv(pd.DataFrame(rows), "age_matrix_full_data.csv"); save_csv(pd.concat(bys), "age_matrix_by_K.csv")


def age_fold(rep, k, d, v):
    tr, te = split(v, rep, k); gd = dict(list(d.groupby("id"))); M = fit_models(d[d.id.isin(tr)], ("multi",))
    b1, b2 = first_bmi(v, tr), first_bmi(v, te)
    a1 = np.array([gd[i].age.iloc[0] for i in tr], float); a2 = np.array([gd[i].age.iloc[0] for i in te], float)
    P1 = prob_curve(M["multi"], [gd[i].iloc[0] for i in tr]); P2 = prob_curve(M["multi"], [gd[i].iloc[0] for i in te])
    C = np.array([curve_ok(M["multi"], gd[i]) for i in te]); I = np.array([interp_ok(gd[i]) for i in te]); tC, tI = act_week(C > .5), act_week(I > .5)
    rows, meta = [], []
    for q in QS:
        pl, _ = dp_age(b1, a1, P1, q); gb, ga, W = assign_age(pl, b2, a2)
        rows.append(pd.DataFrame(dict(rep=rep, fold=k, id=te, bmi=b2, age=a2, q=q, cell=gb * 10 + ga, week=W, pred=at(P2, W), curve=at(C, W),
                                      interp=at(I, W), risk_curve=trisk(W - tC, **RISK), risk_interp=trisk(W - tI, **RISK))))
        meta.append(dict(rep=rep, fold=k, q=q, age_groups=pl["Ka"], bmi_groups=pl["Kb"], age_cuts=lst(pl["acuts"]), bmi_cuts=lst(np.round(pl["cuts"], 2)),
                         weeks=np.round(pl["weeks"], 2).tolist()))
    return pd.concat(rows), meta


def age_boot_one(j, d, v, ids):
    new, db, vb = _resample(j, d, v, ids)
    M = fit_models(db, ("multi",)); gd = dict(list(db.groupby("id"))); bb = first_bmi(vb, new); ab = np.array([gd[i].age.iloc[0] for i in new], float)
    P = prob_curve(M["multi"], [gd[i].iloc[0] for i in new]); out = []
    for q in QS:
        pl, _ = dp_age(bb, ab, P, q)
        out.append(dict(boot=j, q=q, age_groups=pl["Ka"], bmi_groups=pl["Kb"], age_cuts=lst(pl["acuts"]), weeks=pl["weeks"].tolist()))
    return out


def age_matrix(d, v, nb=NBOOT):
    age_full()
    R = Parallel(n_jobs=n_jobs())(delayed(age_fold)(SEED0 + r, k, d, v) for r in range(REPS) for k in range(NFOLD))
    save_csv(pd.concat([x[0] for x in R]), "age_matrix_cv_detail.csv.gz")
    save_csv(pd.DataFrame([m for x in R for m in x[1]]), "age_matrix_cv_folds.csv")
    ids = np.array(sorted(v.id.unique()))
    B = Parallel(n_jobs=n_jobs())(delayed(age_boot_one)(j, d, v, ids) for j in range(nb))
    save_csv(pd.DataFrame([x for r in B for x in r]), "age_matrix_bootstrap.csv")
