"""Formatted summary tables for the paper (results/tables/*.csv), built from the raw results.

Differences between schemes on unseen women: each woman's outcome is first averaged over the 10 repeats, then women
are resampled 5,000 times (percentile 95% interval). A scheme is called better only when the whole interval of the
actual-time-risk difference is below 0.
"""
import ast

import numpy as np
import pandas as pd

from .config import LIT, LIT_LABEL, QS, RESULTS, SOURCE_LABEL, SOURCES, TABLES
from .evaluation import load_full
from .partition import dp_auto

SCHEME_LABEL = {"auto": "Automatic groups", "one_week": "One common week", "five_no_gap": "Five groups, no Δ", **LIT_LABEL}
MODEL_LABEL = {"mean": "Overall mean (no information)", "linear": "Linear regression", "rf": "Random forest",
               "revised_bmi": "Revised mixed model (BMI only)", "revised_multi": "Revised mixed model (multi-factor)",
               "original_lmm": "Original mixed model", "last": "Previous value carried forward"}
SCOPE_LABEL = {"nohist_first_draw": "Maternal factors only: first draw", "nohist_all_draws": "Maternal factors only: all draws",
               "hist_later_draws": "Earlier draws used: 2nd and later draws", "hist_next_after_failed_first": "Earlier draws used: next draw after a failed first draw",
               "hist_all_after_failed_first": "Earlier draws used: all later draws after a failed first draw"}
POLICY_LABEL = {"single": "Single draw", "every_1w": "Redraw every 1 week", "every_2w": "Redraw every 2 weeks", "model_p0.3": "Model-timed (p=0.3)",
                "model_p0.5": "Model-timed (p=0.5)", "model_p0.7": "Model-timed (p=0.7)"}
FIRST_LABEL = {"auto|multi|0.8": "Automatic groups (multi-factor, 80%)", "auto|bmi|0.8": "Automatic groups (BMI only, 80%)",
               "one_week|multi|0.8": "One common week (80%)", "auto|multi|0.9": "Automatic groups (multi-factor, 90%)",
               "auto|bmi|0.9": "Automatic groups (BMI only, 90%)", "one_week|multi|0.9": "One common week (90%)",
               "usual_12w": "Usual practice: first draw at 12 weeks"}
RECON_LABEL = {"curve": "Individual curve", "interp": "Interpolation"}
SOLVER_SETTING = {"default": "default", "rand1bin_pop30": "rand1bin, population 30", "no_local_search": "no local search",
                  "original": "settings of the preliminary study", "common": "common settings"}
# order in which the two settings of each solver are listed; it also breaks exact ties when picking the better setting
SOLVER_ORDER = {"DE": ("rand1bin_pop30", "default"), "SA": ("no_local_search", "default"), "PSO": ("original", "common")}

pc = lambda x, k=0: f"{x * 100:.{k}f}%"
MARKS = (1000, 3000, 10000, 30000)


def solver_stats(h, optimal, method):
    """Per setting of one solver: share of runs at the optimum after each budget mark, final gaps, feasibility, time.
    Returns (stats in SOLVER_ORDER, better setting = lower median final risk, then higher final hit rate)."""
    stats = {}
    for cfg in SOLVER_ORDER[method]:
        g = h[h.setting == cfg]
        if g.empty:
            continue
        hit = [((g[f"risk_{k}"] <= optimal * (1 + 1e-9)) & g[f"feasible_{k}"]).mean() for k in MARKS]
        gap = (g.risk_30000 / optimal - 1) * 100
        stats[cfg] = dict(hit=hit, med=np.median(g.risk_30000), gm=gap[g.feasible_30000].median() if g.feasible_30000.any() else np.nan,
                          gx=gap[g.feasible_30000].max() if g.feasible_30000.any() else np.nan, feas=g.raw_solution_feasible.mean(), t=g.seconds.median())
    return stats, min(stats, key=lambda k: (stats[k]["med"], -stats[k]["hit"][-1]))


def rd(name):
    return pd.read_csv(RESULTS / name, float_precision="round_trip")


def w(name, df):
    TABLES.mkdir(parents=True, exist_ok=True); df.to_csv(TABLES / name, index=False, encoding="utf-8-sig")


def wd(x):
    w_ = int(x); d = int(round((x - w_) * 7))
    w_, d = (w_ + 1, 0) if d == 7 else (w_, d)
    return f"{x:.2f} ({w_}w {d}d)" if d else f"{x:.2f} ({w_}w)"


def rng_txt(lo, hi, first, last):
    return f"< {hi:.1f}" if first else (f"≥ {lo:.1f}" if last else f"{lo:.1f}–{hi:.1f}")


def counts(s, unit="groups"):
    return "; ".join(f"{k} {unit}: {v}" for k, v in s.items())


def sname(key):
    if "|" not in key:
        return SCHEME_LABEL[key]
    s, src, q = key.split("|"); return f"{SCHEME_LABEL[s]} ({SOURCE_LABEL[src]})"


# ---------------------------------------------------------------- main results
def main_tables():
    full = rd("full_data_plans.csv")
    # 1 groups on all women
    for src in SOURCES:
        rows = []
        for q in QS:
            t = full[(full.setting == "auto") & (full.source == src) & (full.q == q)]; g = t[t.group > 0]
            for j, r in enumerate(g.itertuples()):
                rows.append({"Target": pc(q) if j == 0 else "", "Group": f"Group {r.group}", "BMI range": rng_txt(r.bmi_lo, r.bmi_hi, j == 0, j == len(g) - 1),
                             "n": r.n, "Recommended week": wd(r.week), "Model-estimated attainment": pc(r.pred),
                             "Reconstructed attainment (curve / interp)": f"{pc(r.curve)} / {pc(r.interp)}"})
            a = t[t.group == 0].iloc[0]; u = full[(full.setting == "one_week") & (full.source == src) & (full.q == q) & (full.group == 0)].iloc[0]
            rows.append({"Target": "", "Group": "All women", "BMI range": "–", "n": int(a.n), "Recommended week": f"mean {a.week:.2f}",
                         "Model-estimated attainment": pc(a.pred), "Reconstructed attainment (curve / interp)": f"{pc(a.curve)} / {pc(a.interp)}"})
            rows.append({"Target": "", "Group": "Control: one common week", "BMI range": "–", "n": int(u.n), "Recommended week": wd(u.week),
                         "Model-estimated attainment": pc(u.pred), "Reconstructed attainment (curve / interp)": f"{pc(u.curve)} / {pc(u.interp)}"})
        w(f"groups_{src}.csv", pd.DataFrame(rows))

    # 2 how the number of groups is determined: optimal risk per K (monotone only / adjacent weeks >= 1 week apart)
    z = load_full(); b = z["b"]; rows, wide = [], {}
    cvm = rd("cv_fold_plans.csv"); bt = rd("bootstrap_plans.csv")
    for src in SOURCES:
        for q in QS:
            a0, a1 = dp_auto(b, z[f"P_{src}"], q, gap=0.), dp_auto(b, z[f"P_{src}"], q)
            for K in range(1, 13):
                r0, r1 = a0["by_K"].get(K), a1["by_K"].get(K)
                if r0 is None and r1 is None:
                    continue
                v0 = "infeasible" if r0 is None else f"{r0:.4f}"; v1 = "infeasible" if r1 is None else f"{r1:.4f}" + (" (selected)" if K == a1["K"] else "")
                rows.append({"Model": SOURCE_LABEL[src], "Target": pc(q), "K": K, "Risk (weeks non-decreasing only)": v0, "Risk (adjacent weeks ≥ 1 week apart)": v1})
                wide.setdefault(K, {})[f"{SOURCE_LABEL[src]} {pc(q)}"] = f"{v0} / {v1}"
    w("risk_by_K.csv", pd.DataFrame(rows))
    W = pd.DataFrame.from_dict(wide, orient="index"); W = W[sorted(W.columns)].fillna("–").rename_axis("K").reset_index(); w("risk_by_K_wide.csv", W)
    rows = []
    for src in SOURCES:
        for q in QS:
            c = cvm[(cvm.scheme == "auto") & (cvm.source == src) & (cvm.q == q)].K.value_counts().sort_index()
            bb = bt[(bt.source == src) & (bt.q == q)].K.value_counts().sort_index()
            K0 = int(full[(full.setting == "auto") & (full.source == src) & (full.q == q)].K.iloc[0])
            rows.append({"Model": SOURCE_LABEL[src], "Target": pc(q), "K on all women": K0, "Cross-validation, 50 folds (training women)": counts(c),
                         "Bootstrap, 200 resamples": counts(bb), "Bootstrap resamples with the same K": pc((bt[(bt.source == src) & (bt.q == q)].K == K0).mean())})
    w("K_stability.csv", pd.DataFrame(rows))
    rows = []
    for src in SOURCES:
        for q in QS:
            K0 = int(full[(full.setting == "auto") & (full.source == src) & (full.q == q)].K.iloc[0])
            s = bt[(bt.source == src) & (bt.q == q) & (bt.K == K0)]
            if len(s) < 10:
                continue
            cu = np.array([ast.literal_eval(x) for x in s.cuts]) if K0 > 1 else np.zeros((len(s), 0)); wk = np.array([ast.literal_eval(x) for x in s.weeks])
            f = lambda x: f"{np.median(x):.1f} ({np.quantile(x, .025):.1f}–{np.quantile(x, .975):.1f})"
            rows.append({"Model": SOURCE_LABEL[src], "Target": pc(q), "K": K0, "Resamples": len(s),
                         "Cut points (median, 95% interval)": " / ".join(f(x) for x in cu.T) or "–",
                         "Weeks (median, 95% interval)": " / ".join(f(x) for x in wk.T)})
    w("bootstrap_intervals.csv", pd.DataFrame(rows))

    # 3 effect of grouping on unseen women
    D = pd.read_csv(RESULTS / "cv_detail.csv.gz", float_precision="round_trip")
    D["key"] = np.where(D.source == "fixed", D.scheme, D.scheme + "|" + D.source + "|" + D.q.round(2).astype(str))
    ag = D.groupby(["key", "id"]).agg(bmi=("bmi", "first"), week=("week", "mean"), curve=("curve", "mean"), interp=("interp", "mean"),
                                      risk_curve=("risk_curve", "mean"), risk_interp=("risk_interp", "mean")).reset_index()
    A = {k: g.set_index("id").sort_index() for k, g in ag.groupby("key")}
    ids = next(iter(A.values())).index; hi = next(iter(A.values())).bmi.to_numpy() >= 36
    BI = np.random.default_rng(1).integers(0, len(ids), (5000, len(ids)))

    def ci(x):
        m = x[BI].mean(1); return x.mean(), np.quantile(m, .025), np.quantile(m, .975)

    def lvl(k):
        a = A[k]
        return {"Scheme": sname(k), "Mean recommended week": f"{a.week.mean():.2f}", "Actual attainment (curve / interp)": f"{pc(a.curve.mean(), 1)} / {pc(a.interp.mean(), 1)}",
                "BMI ≥ 36 actual attainment (curve / interp)": f"{pc(a.curve[hi].mean())} / {pc(a.interp[hi].mean())}",
                "Actual time risk (curve / interp)": f"{a.risk_curve.mean():.2f} / {a.risk_interp.mean():.2f}"}

    def diff(k, c):
        a, o = A[k], A[c]; out = {"Comparison": f"{sname(k)} minus {sname(c)}"}
        for col, lab in (("risk_curve", "Actual time risk difference (curve)"), ("risk_interp", "Actual time risk difference (interp)"),
                         ("curve", "Actual attainment difference (curve)"), ("interp", "Actual attainment difference (interp)")):
            m, lo, hi_ = ci((a[col] - o[col]).to_numpy())
            f = 100 if col in ("curve", "interp") else 1; unit = " pp" if f == 100 else ""; tag = ""
            if col.startswith("risk"):
                tag = ", grouping better" if hi_ < 0 else (", grouping worse" if lo > 0 else ", no difference")
            out[lab] = f"{m * f:+.2f} ({lo * f:+.2f} to {hi_ * f:+.2f}){unit}{tag}"
        h = hi.astype(float)                                    # BMI >= 36: resample women, average within this subgroup
        for col, lab in (("curve", "BMI ≥ 36 attainment difference (curve)"), ("interp", "BMI ≥ 36 attainment difference (interp)")):
            x = (a[col] - o[col]).to_numpy(); mm = (x * h)[BI].sum(1) / np.maximum(h[BI].sum(1), 1)
            out[lab] = f"{x[hi].mean() * 100:+.1f} ({np.quantile(mm, .025) * 100:+.1f} to {np.quantile(mm, .975) * 100:+.1f}) pp"
        return out

    for q in QS:
        ks = [f"auto|{s}|{q}" for s in ("multi", "bmi")] + [f"one_week|multi|{q}", f"five_no_gap|multi|{q}"] + (list(LIT) if q == .8 else [])
        w(f"grouping_effect_{int(q * 100)}.csv", pd.DataFrame([lvl(k) for k in ks]))
        cs = [f"one_week|multi|{q}", f"five_no_gap|multi|{q}"] + (list(LIT) if q == .8 else [])
        rows = [diff(f"auto|multi|{q}", c) for c in cs] + [diff(f"auto|bmi|{q}", f"one_week|bmi|{q}")]
        w(f"grouping_effect_differences_{int(q * 100)}.csv", pd.DataFrame(rows))

    # 4 prediction metrics (real visits of unseen women)
    M = rd("prediction_metrics.csv")
    T = pd.DataFrame({"Scope": M.scope.map(SCOPE_LABEL), "Model": M.model.map(MODEL_LABEL), "Draws": M.n.round().astype(int), "R²": M.R2.map(lambda x: f"{x:.3f}"),
                      "RMSE (pp)": M.RMSE.map(lambda x: f"{x:.2f}"), "MAE (pp)": M.MAE.map(lambda x: f"{x:.2f}"),
                      "Brier": M.Brier.map(lambda x: "–" if pd.isna(x) else f"{x:.4f}"), "AUC": M.AUC.map(lambda x: "–" if pd.isna(x) else f"{x:.3f}")})
    T.loc[M.model.isin(["linear", "rf"]).to_numpy() & M.scope.str.startswith("hist").to_numpy(), "Model"] += " + history"
    w("prediction_metrics.csv", T)

    # 5 solvers
    O = rd("solvers_dp.csv"); H = rd("solvers_heuristics.csv"); rows, app = [], []
    for c in O.itertuples():
        sel = (H.source == c.source) & np.isclose(H.q, c.q) & (H.K == c.K) & np.isclose(H.gap, c.gap)
        head = {"Problem": f"{SOURCE_LABEL[c.source]}, {pc(c.q)}, K={c.K}" + ("" if c.gap > 0 else " (five groups, no Δ)")}
        rows.append({**head, "Algorithm": "Dynamic programming (exact)", "Runs reaching the optimum (1k / 3k / 10k / 30k evaluations)": "100% (single run)",
                     "Gap to optimum (median / worst)": "0", "Final solution meets all constraints": "100%", "Time (s, median)": f"{c.seconds_fixed_K:.2f}"})
        for enc in ("cuts_only", "cuts_and_weeks"):
            for m in ("DE", "SA", "PSO"):
                h = H[sel & (H.encoding == enc) & (H.method == m)]
                if h.empty:
                    continue
                stats, best = solver_stats(h, c.optimal_risk, m)
                for cfg, s in stats.items():
                    r = {**head, "Algorithm": f"{m} ({SOLVER_SETTING[cfg]})" + ("" if enc == "cuts_only" else ", cut points and weeks searched"),
                         "Runs reaching the optimum (1k / 3k / 10k / 30k evaluations)": " / ".join(pc(x) for x in s["hit"]),
                         "Gap to optimum (median / worst)": "–" if np.isnan(s["gm"]) else f"{s['gm']:.2f}% / {s['gx']:.2f}%",
                         "Final solution meets all constraints": pc(s["feas"]), "Time (s, median)": f"{s['t']:.1f}"}
                    (rows if cfg == best else app).append(r)
    S = pd.DataFrame(rows); five = S.Problem.str.contains("no Δ")
    w("solvers.csv", S); w("solvers_main.csv", S[~five]); w("solvers_five_groups.csv", S[five]); w("solvers_other_settings.csv", pd.DataFrame(app))

    # 6 sensitivity
    S = rd("sensitivity.csv"); rows = []
    for (src, q, tag), g in S.groupby(["source", "q", "setting"], sort=False):
        a = g[g.group == 0].iloc[0]; gg = g[g.group > 0]
        rows.append({"Model": SOURCE_LABEL[src], "Target": pc(q), "Setting": "Baseline" if tag == "baseline" else tag, "K": int(a.K),
                     "BMI cut points": " / ".join(f"{x:.1f}" for x in gg.bmi_hi.iloc[:-1]) or "–", "Group weeks": " / ".join(f"{x:.2f}" for x in gg.week),
                     "Group sizes": " / ".join(str(int(x)) for x in gg.n), "Mean week": f"{a.week:.2f}",
                     "Reconstructed attainment (curve / interp)": f"{pc(a.curve)} / {pc(a.interp)}"})
    T = pd.DataFrame(rows); w("sensitivity.csv", T)
    w("sensitivity_multi_80.csv", T[(T.Model == SOURCE_LABEL["multi"]) & (T.Target == "80%")].drop(columns=["Model", "Target"]))


# ---------------------------------------------------------------- supplementary analyses
def supplementary_tables():
    rng = np.random.default_rng(1)                    # one stream; intervals are drawn in the order below

    def ci_diff(x, B=5000):
        BI = rng.integers(0, len(x), (B, len(x))); m = x[BI].mean(1); return x.mean(), np.quantile(m, .025), np.quantile(m, .975)

    # A prediction by number of earlier draws
    T = rd("prediction_by_history.csv")
    sel = [("nohist", "revised_multi", "Revised mixed model, maternal factors only"), ("hist", "revised_multi", "Revised mixed model, earlier draws"),
           ("hist", "linear", "Linear regression, earlier draws"), ("hist", "rf", "Random forest, earlier draws"),
           ("hist", "original_lmm", "Original mixed model, earlier draws"), ("hist", "last", "Previous value carried forward")]
    rows = []
    for info, m, lab in sel:
        for r in T[(T["info"] == info) & (T.model == m)].sort_values("earlier_draws").itertuples():
            rows.append({"Model": lab, "Earlier draws": f"{r.earlier_draws}" if r.earlier_draws < 3 else "3+", "Draws": int(round(r.n)), "R²": f"{r.R2:.2f}",
                         "MAE (pp)": f"{r.MAE:.2f}", "AUC": "–" if pd.isna(r.AUC) else f"{r.AUC:.2f}"})
    w("prediction_by_history.csv", pd.DataFrame(rows))

    # C is the attainment target met on unseen women (groups by the full-data cut points)?
    full = rd("full_data_plans.csv"); D = pd.read_csv(RESULTS / "cv_detail.csv.gz", float_precision="round_trip"); rows = []
    met = lambda c, i, q: "yes" if min(c, i) >= q - 1e-9 else ("one reconstruction" if max(c, i) >= q else "no")
    for src in SOURCES:
        for q in QS:
            g = full[(full.setting == "auto") & (full.source == src) & np.isclose(full.q, q) & (full.group > 0)]; cuts = g.bmi_hi.to_numpy()[:-1]
            d = D[(D.scheme == "auto") & (D.source == src) & np.isclose(D.q, q)].groupby("id").agg(bmi=("bmi", "first"), week=("week", "mean"), pred=("pred", "mean"),
                                                                                                curve=("curve", "mean"), interp=("interp", "mean"))
            gi = np.searchsorted(cuts, d.bmi.to_numpy())
            for j in range(len(g)):
                s = d[gi == j]
                rows.append({"Model": SOURCE_LABEL[src], "Target": pc(q),
                             "Group (full-data cut points)": f"Group {j + 1}, BMI {rng_txt(g.bmi_lo.iloc[j], g.bmi_hi.iloc[j], j == 0, j == len(g) - 1)}",
                             "n": len(s), "Mean week (unseen women)": f"{s.week.mean():.2f}", "Model-predicted attainment": pc(s.pred.mean()),
                             "Actual attainment (curve / interp)": f"{pc(s.curve.mean())} / {pc(s.interp.mean())}", "Target met": met(s.curve.mean(), s.interp.mean(), q)})
            rows.append({"Model": SOURCE_LABEL[src], "Target": pc(q), "Group (full-data cut points)": "All", "n": len(d), "Mean week (unseen women)": f"{d.week.mean():.2f}",
                         "Model-predicted attainment": pc(d.pred.mean()), "Actual attainment (curve / interp)": f"{pc(d.curve.mean())} / {pc(d.interp.mean())}",
                         "Target met": met(d.curve.mean(), d.interp.mean(), q)})
    w("target_met.csv", pd.DataFrame(rows))

    # E target attainment curve
    E = rd("target_curve.csv"); E = E[(E.scheme == "auto") & (E.q.round(2).isin([.70, .75, .80, .85, .87, .90, .92, .95]))]
    w("target_curve.csv", pd.DataFrame({"Model": E.source.map(SOURCE_LABEL), "Target": E.q.map(pc), "K": E.K, "Mean recommended week": E.mean_week.map(lambda x: f"{x:.2f}"),
                                        "Actual attainment (curve / interp, in-sample)": [f"{pc(a)} / {pc(b)}" for a, b in zip(E.curve, E.interp)],
                                        "BMI ≥ 36 actual attainment (curve)": E.bmi36_curve.map(pc)}))

    # D thresholds 3% and 5%
    F = rd("threshold_full_data.csv"); C = pd.read_csv(RESULTS / "threshold_cv_detail.csv.gz", float_precision="round_trip"); rows = []
    for th in (.03, .05):
        for src in SOURCES:
            for q in QS:
                t = F[np.isclose(F.threshold, th) & (F.setting == "auto") & (F.source == src) & np.isclose(F.q, q)]; g = t[t.group > 0]; a0 = t[t.group == 0].iloc[0]
                c = C[np.isclose(C.threshold, th) & (C.source == src) & np.isclose(C.q, q)]
                A = {nm: x.groupby("id")[["week", "curve", "interp", "risk_curve", "risk_interp"]].mean().sort_index() for nm, x in c.groupby("scheme")}
                dc = ci_diff((A["auto"].risk_curve - A["one_week"].risk_curve).to_numpy())
                kk = c[c.scheme == "auto"].groupby(["rep", "fold"]).K.first().value_counts().sort_index()
                rows.append({"Threshold": pc(th), "Model": SOURCE_LABEL[src], "Target": pc(q), "K on all women": int(a0.K),
                             "BMI cut points": " / ".join(f"{x:.1f}" for x in g.bmi_hi.iloc[:-1]) or "–", "Group weeks": " / ".join(f"{x:.2f}" for x in g.week),
                             "Group sizes": " / ".join(str(int(x)) for x in g.n), "K chosen in cross-validation": counts(kk),
                             "Unseen women: mean week": f"{A['auto'].week.mean():.2f}",
                             "Unseen women: actual attainment (curve / interp)": f"{pc(A['auto'].curve.mean(), 1)} / {pc(A['auto'].interp.mean(), 1)}",
                             "Risk difference: automatic groups minus one common week (curve)": f"{dc[0]:+.2f} ({dc[1]:+.2f} to {dc[2]:+.2f})"})
    T = pd.DataFrame(rows); w("thresholds.csv", T)
    w("thresholds_short.csv", T.drop(columns=["Group sizes", "K chosen in cross-validation", "BMI cut points"]))

    # F BMI x age matrix
    G = rd("age_matrix_full_data.csv")
    for q in QS:
        t = G[np.isclose(G.q, q) & (G.bmi_group > 0)]; Kb, Ka = int(t.bmi_group.max()), int(t.age_group.max()); rows = []
        for x in range(1, Kb + 1):
            r = t[t.bmi_group == x]; row = {"BMI": rng_txt(r.bmi_lo.iloc[0], r.bmi_hi.iloc[0], x == 1, x == Kb)}
            for y in range(1, Ka + 1):
                c = r[r.age_group == y].iloc[0]
                lab = "All ages" if Ka == 1 else (f"Age < {c.age_hi:.1f}" if y == 1 else (f"Age ≥ {c.age_lo:.1f}" if y == Ka else f"Age {c.age_lo:.1f}–{c.age_hi:.1f}"))
                row[lab] = f"{c.week:.2f} w (n={int(c.n)}; reconstructed {pc(c.curve)} / {pc(c.interp)})"
            rows.append(row)
        w(f"age_matrix_{int(q * 100)}.csv", pd.DataFrame(rows))
    by = rd("age_matrix_by_K.csv"); w("age_matrix_risk_by_K.csv", by.assign(risk=by.risk.round(4)))
    cvm = rd("age_matrix_cv_folds.csv"); bt = rd("age_matrix_bootstrap.csv"); Am = pd.read_csv(RESULTS / "age_matrix_cv_detail.csv.gz", float_precision="round_trip")
    rows = []
    for q in QS:
        k1 = cvm[np.isclose(cvm.q, q)].groupby(["age_groups", "bmi_groups"]).size(); k2 = bt[np.isclose(bt.q, q)].groupby(["age_groups", "bmi_groups"]).size()
        cols = ["week", "curve", "interp", "risk_curve", "risk_interp"]
        am = Am[np.isclose(Am.q, q)].groupby("id")[cols].mean().sort_index()
        bm = D[(D.scheme == "auto") & (D.source == "multi") & np.isclose(D.q, q)].groupby("id")[cols].mean().sort_index()
        dr, da = ci_diff((am.risk_curve - bm.risk_curve).to_numpy()), ci_diff((am.curve - bm.curve).to_numpy())
        rows.append({"Target": pc(q), "Cross-validation, 50 folds (age groups x BMI groups)": "; ".join(f"{a}x{b}: {v}" for (a, b), v in k1.items()),
                     "Bootstrap, 200 resamples": "; ".join(f"{a}x{b}: {v}" for (a, b), v in k2.items()),
                     "Unseen women: mean week (matrix / BMI only)": f"{am.week.mean():.2f} / {bm.week.mean():.2f}",
                     "Actual attainment (curve; matrix / BMI only)": f"{pc(am.curve.mean(), 1)} / {pc(bm.curve.mean(), 1)}",
                     "Actual time risk difference: matrix minus BMI only (curve)": f"{dr[0]:+.2f} ({dr[1]:+.2f} to {dr[2]:+.2f})",
                     "Actual attainment difference (curve)": f"{da[0] * 100:+.1f} ({da[1] * 100:+.1f} to {da[2] * 100:+.1f}) pp"})
    w("age_matrix_test.csv", pd.DataFrame(rows))

    # B first draw plus redraws
    R = pd.read_csv(RESULTS / "redraw_detail.csv.gz", float_precision="round_trip")
    a = R.groupby(["recon", "first_schedule", "policy", "id"])[["first_week", "draws", "result_week", "valid_by_22", "valid_by_18"]].mean() \
        .groupby(level=[0, 1, 2]).mean().reset_index()
    rows = []
    for s in FIRST_LABEL:
        for p in POLICY_LABEL:
            c, i = a[(a.recon == "curve") & (a.first_schedule == s) & (a.policy == p)], a[(a.recon == "interp") & (a.first_schedule == s) & (a.policy == p)]
            if c.empty:
                continue
            c, i = c.iloc[0], i.iloc[0]
            rows.append({"First draw": FIRST_LABEL[s], "Mean first-draw week": f"{c.first_week:.2f}", "After a failed draw": POLICY_LABEL[p],
                         "Draws per woman (curve / interp)": f"{c.draws:.2f} / {i.draws:.2f}", "Mean week of the valid result": f"{c.result_week:.2f} / {i.result_week:.2f}",
                         "Valid result by 18 weeks": f"{pc(c.valid_by_18, 1)} / {pc(i.valid_by_18, 1)}", "Valid result by 22 weeks": f"{pc(c.valid_by_22, 1)} / {pc(i.valid_by_22, 1)}"})
    T = pd.DataFrame(rows); w("redraw.csv", T)
    w("redraw_main.csv", T[T["First draw"].isin([FIRST_LABEL[k] for k in ("auto|multi|0.8", "one_week|multi|0.8", "usual_12w")])
                           & T["After a failed draw"].isin([POLICY_LABEL[k] for k in ("single", "every_1w", "every_2w", "model_p0.5")])])
    rows = []
    for s in ("auto|multi|0.8", "auto|multi|0.9"):
        for rec in ("curve", "interp"):
            pp = R[(R.first_schedule == s) & (R.recon == rec)].groupby(["policy", "id"])[["draws", "result_week"]].mean()
            for base in ("every_1w", "every_2w"):
                dd = (pp.loc["model_p0.5"] - pp.loc[base]).sort_index()
                x1, x2 = ci_diff(dd.draws.to_numpy()), ci_diff(dd.result_week.to_numpy())
                rows.append({"First draw": FIRST_LABEL[s], "Reconstruction": RECON_LABEL[rec], "Comparison": f"Model-timed (p=0.5) minus {POLICY_LABEL[base].lower()}",
                             "Difference in draws": f"{x1[0]:+.3f} ({x1[1]:+.3f} to {x1[2]:+.3f})",
                             "Difference in result week": f"{x2[0]:+.2f} ({x2[1]:+.2f} to {x2[2]:+.2f})"})
    w("redraw_differences.csv", pd.DataFrame(rows))


# ---------------------------------------------------------------- influencing factors
def factor_tables():
    t = rd("factors_candidates.csv")
    order = ["Gestational week (per 4 weeks)", "Gestational week squared", "BMI (per 5 kg/m2)", "Age (per 5 years)", "Height (per 10 cm)", "Gravidity 2 (vs 1)",
             "Gravidity >=3 (vs 1)", "Parity (per 1)", "Conception mode 2 (vs 1)", "Conception mode 3 (vs 1)"]
    t = t.set_index("factor").loc[order].reset_index()
    judge = lambda p: "significant" if p < .05 else ("borderline" if p < .1 else "not significant")
    w("factors.csv", pd.DataFrame({"Factor": t.factor, "Coefficient (95% CI)": [f"{a:+.4f} ({b:+.4f} to {c:+.4f})" for a, b, c in zip(t.coef, t.lower, t.upper)],
                                   "p": [("< 0.001" if p < .001 else f"{p:.3f}") for p in t.p], "Assessment": [judge(p) for p in t.p]}))
    e = rd("factors_conversion.csv")
    w("factors_conversion.csv", pd.DataFrame({"Case (other factors as reference)": e.case, "Mean concentration": [f"{x:.1f}%" for x in e.mean_concentration_pct],
                                              "Single-draw attainment": [pc(x) for x in e.single_draw_attainment]}))


def tables():
    main_tables(); supplementary_tables(); factor_tables()
