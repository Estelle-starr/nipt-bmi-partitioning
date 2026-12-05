"""Figures for the paper (figures/*.pdf vector + *.png at 300 dpi). Designed at 16 cm width; text >= 8 pt at that size."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

from .config import FIGURES, RESULTS, SOURCE_LABEL  # noqa: E402
from .evaluation import load_full  # noqa: E402
from .tables import MARKS, solver_stats  # noqa: E402

C4 = ["#1f5aa6", "#d95f02", "#1b9e77", "#7570b3"]       # categorical order (checked for colour-vision deficiency)
GREY = "#8c8c8c"
CM = 1 / 2.54
WIDTH = 16 * CM
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 9,
                     "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .6,
                     "axes.axisbelow": True, "axes.linewidth": .7, "lines.linewidth": 2, "legend.frameon": False})


def rd(name, **kw):
    return pd.read_csv(RESULTS / name, float_precision="round_trip", **kw)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=300); fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None}); plt.close(fig)


def tag(ax, s):
    ax.set_title(s, loc="left", fontsize=9)


def fig_grouping():
    full = rd("full_data_plans.csv"); b = load_full()["b"]
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 8 * CM), sharey=True, layout="constrained")
    for ax, (src, lab) in zip(axs, (("bmi", "(a) BMI only"), ("multi", "(b) BMI, age and gravidity"))):
        for q, col in ((.8, C4[0]), (.9, C4[1])):
            g = full[(full.setting == "auto") & (full.source == src) & np.isclose(full.q, q) & (full.group > 0)]
            lo, hi = g.bmi_lo.to_numpy(), g.bmi_hi.to_numpy(); lo[0] = b.min(); hi[-1] = b.max()
            for j, r in enumerate(g.itertuples()):
                ax.plot([lo[j], hi[j]], [r.week] * 2, color=col, solid_capstyle="butt")
                if j:
                    ax.plot([lo[j]] * 2, [g.week.iloc[j - 1], r.week], color=col, lw=1, ls=":")
                ax.annotate(f"{r.n}", ((lo[j] + hi[j]) / 2, r.week), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8,
                            color="#333", bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"), zorder=4)
            u = full[(full.setting == "one_week") & (full.source == src) & np.isclose(full.q, q) & (full.group == 0)].week.iloc[0]
            ax.axhline(u, color=col, lw=1, ls="--", alpha=.8)
        ax.plot(b, np.full(len(b), 10.35), "|", color=GREY, ms=6, alpha=.5)
        tag(ax, lab); ax.set_xlabel("BMI at first visit (kg/m$^2$)")
    axs[0].set_ylabel("Recommended gestational week"); axs[0].set_ylim(10, 23)
    h = [plt.Line2D([], [], color=C4[0]), plt.Line2D([], [], color=C4[0], lw=1, ls="--"), plt.Line2D([], [], color=C4[1]),
         plt.Line2D([], [], color=C4[1], lw=1, ls="--")]
    fig.legend(h, ["Target 80%: BMI groups", "Target 80%: one common week", "Target 90%: BMI groups", "Target 90%: one common week"],
               loc="outside lower center", ncol=2)
    save(fig, "grouping")


def fig_prediction_by_history():
    T = rd("prediction_by_history.csv")
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 8 * CM), layout="constrained")
    lines = [("hist", "revised_multi", "Revised mixed model, using earlier draws", C4[0], "-"),
             ("nohist", "revised_multi", "Revised mixed model, maternal factors only", C4[0], "--"),
             ("hist", "linear", "Linear regression, using earlier draws", C4[1], "-"), ("hist", "rf", "Random forest, using earlier draws", C4[2], "-"),
             ("hist", "last", "Previous value carried forward", C4[3], "-")]
    for ax, met, yl, lab in ((axs[0], "R2", "$R^2$ of fetal fraction", "(a)"), (axs[1], "MAE", "Mean absolute error (percentage points)", "(b)")):
        for info, m, name, col, ls in lines:
            t = T[(T["info"] == info) & (T.model == m)].sort_values("earlier_draws")
            if info == "hist" and m in ("revised_multi", "linear", "rf"):      # with no earlier draw, the model uses maternal factors only
                t = pd.concat([T[(T["info"] == "nohist") & (T.model == m) & (T.earlier_draws == 0)], t])
            ax.plot(t.earlier_draws, t[met], ls=ls, color=col, marker="o", ms=4, lw=1.6, label=name)
        ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["0", "1", "2", "3+"]); ax.set_xlabel("Number of earlier draws of the same woman")
        ax.set_ylabel(yl); tag(ax, lab)
    axs[0].axhline(0, color="#555", lw=.8)
    h, l_ = axs[0].get_legend_handles_labels(); fig.legend(h, l_, loc="outside lower center", ncol=2)
    save(fig, "prediction_by_history")


def fig_target_curve():
    T = rd("target_curve.csv"); L = rd("literature_full_data.csv").set_index("scheme")
    fig, ax = plt.subplots(figsize=(WIDTH, 9.5 * CM), layout="constrained")
    for src, col, lab in (("multi", C4[0], "This study, multi-factor, number of groups chosen by the optimizer"),
                          ("bmi", C4[2], "This study, BMI only, number of groups chosen by the optimizer")):
        t = T[(T.source == src) & (T.scheme == "auto") & (T.q <= .94)].sort_values("q"); ax.plot(t.mean_week, t.curve * 100, color=col, lw=1.8, label=lab)
    u = T[(T.source == "multi") & (T.scheme == "one_week") & (T.q <= .94)].sort_values("q")
    ax.plot(u.mean_week, u.curve * 100, color=GREY, ls=":", lw=1.8, label="One common week for all women")
    for q in (.8, .9):
        r = T[(T.source == "multi") & (T.scheme == "auto") & np.isclose(T.q, q)].iloc[0]
        ax.plot(r.mean_week, r.curve * 100, "o", color=C4[0], mec="white", mew=1.5, ms=8, zorder=5)
        ax.annotate(f"target {int(q * 100)}%", (r.mean_week, r.curve * 100), xytext=(-7, 6), textcoords="offset points", ha="right", va="bottom",
                    fontsize=8, color="#333")
    pts = [("luo2026", "Luo et al. 2026", (-12, 8), "right"), ("ding2026", "Ding et al. 2026", (8, -3), "left"),
           ("zhou_li2026", "Zhou & Li 2026", (8, -3), "left"), ("original_5", "Preliminary schedule", (-8, 6), "right")]
    for key, lab, off, ha in pts:
        r = L.loc[key]
        ax.plot(r.mean_week, r.curve * 100, "D", ms=6, color=C4[1], mec="white", mew=1.2, zorder=6)
        ax.annotate(lab, (r.mean_week, r.curve * 100), xytext=off, textcoords="offset points", fontsize=8, color="#333", ha=ha)
    ax.plot([], [], "D", color=C4[1], ms=6, label="Preliminary and published schedules (applied unchanged)")
    ax.set_xlabel("Mean recommended gestational week"); ax.set_ylabel("Women reaching 4% at the recommended week (%)")
    ax.set_xlim(9.8, 22.5); ax.set_ylim(70, 97); ax.legend(loc="lower right")
    save(fig, "target_curve")


def fig_solver_convergence():
    O = rd("solvers_dp.csv"); H = rd("solvers_heuristics.csv"); O = O[O.gap > 0]
    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 13 * CM), sharex=True, sharey=True, layout="constrained")
    for ax, c, lab in zip(axs.ravel(), O.itertuples(), "abcd"):
        s = H[(H.source == c.source) & np.isclose(H.q, c.q) & (H.K == c.K) & np.isclose(H.gap, c.gap)]
        curves = {}
        for m in ("DE", "SA", "PSO"):
            for enc in ("cuts_only", "cuts_and_weeks"):
                h = s[(s.method == m) & (s.encoding == enc)]
                if not h.empty:
                    st, best = solver_stats(h, c.optimal_risk, m); curves[(m, enc)] = np.array(st[best]["hit"]) * 100
        for m, col in zip(("DE", "SA", "PSO"), C4):
            ax.plot(MARKS, curves[(m, "cuts_only")], color=col, marker="o", ms=4, lw=1.6, label=f"{m}, cut points searched")
        joint = [curves[(m, "cuts_and_weeks")] for m in ("DE", "SA", "PSO") if (m, "cuts_and_weeks") in curves]
        if all(np.array_equal(joint[0], x) for x in joint):          # identical curves would hide each other: draw once
            ax.plot(MARKS, joint[0], ls=":", color=GREY, marker="s", ms=4, lw=1.6, label="DE, SA and PSO, cut points and weeks searched")
        else:
            for m, col in zip(("DE", "SA", "PSO"), C4):
                ax.plot(MARKS, curves[(m, "cuts_and_weeks")], ls=":", color=col, marker="s", ms=4, lw=1.6, label=f"{m}, cut points and weeks searched")
        ax.plot([MARKS[0]], [100], "*", color="#111", ms=11, label="Dynamic programming (exact, one run)", zorder=6)
        tag(ax, f"({lab}) {SOURCE_LABEL[c.source]}, target {int(round(c.q * 100))}%, K = {c.K}")
        ax.set_xscale("log"); ax.set_xticks(MARKS); ax.set_xticklabels(["1k", "3k", "10k", "30k"]); ax.minorticks_off()
    for ax in axs[1]:
        ax.set_xlabel("Objective evaluations")
    for ax in axs[:, 0]:
        ax.set_ylabel("Runs reaching the optimum (%)")
    axs[0, 0].set_ylim(-4, 106)
    leg = {}
    for ax in axs.ravel():
        for h, l_ in zip(*ax.get_legend_handles_labels()):
            leg.setdefault(l_, h)
    fig.legend(list(leg.values()), list(leg), loc="outside lower center", ncol=2)
    save(fig, "solver_convergence")


def fig_redraw():
    R = pd.read_csv(RESULTS / "redraw_detail.csv.gz", float_precision="round_trip")
    a = R.groupby(["recon", "first_schedule", "policy", "id"])[["draws", "result_week"]].mean().groupby(level=[0, 1, 2]).mean().reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 8.5 * CM), sharey=True, layout="constrained")
    # drawing order and marker size: the common-week markers sit underneath, larger, so coinciding points stay visible
    sch = [("one_week|multi|0.8", "One common week, target 80%", GREY, 8), ("usual_12w", "Usual practice, first draw at 12 weeks", C4[3], 6),
           ("auto|multi|0.8", "BMI groups (multi-factor), target 80%", C4[0], 5)]
    mk = {"single": "o", "every_1w": "s", "every_2w": "^", "model_p0.5": "D"}
    lab_p = {"single": "Single draw", "every_1w": "Redraw every week", "every_2w": "Redraw every 2 weeks", "model_p0.5": "Model-timed redraw (p = 0.5)"}
    for ax, rec, tt in ((axs[0], "curve", "(a) Individual-curve reconstruction"), (axs[1], "interp", "(b) Interpolation reconstruction")):
        for s, lab, col, ms in sch:
            t = a[(a.recon == rec) & (a.first_schedule == s) & a.policy.isin(list(mk))].sort_values("draws")
            ax.plot(t.result_week, t.draws, color=col, lw=1, alpha=.6)
            for r in t.itertuples():
                ax.plot(r.result_week, r.draws, mk[r.policy], color=col, ms=ms, mec="white", mew=.8)
        tag(ax, tt); ax.set_xlabel("Mean week of the valid result (22 if none)")
    axs[0].set_ylabel("Blood draws per woman")
    order = [sch[2], sch[0], sch[1]]
    h = [plt.Line2D([], [], color=col, lw=1.6) for _, _, col, _ in order] + [plt.Line2D([], [], alpha=0)] \
        + [plt.Line2D([], [], marker=m, color="#444", ls="none", ms=6) for m in mk.values()]
    fig.legend(h, [x[1] for x in order] + [""] + list(lab_p.values()), loc="outside lower center", ncol=2)
    save(fig, "redraw")


def fig_diagnostics():
    fig, ax = plt.subplots(2, 3, figsize=(WIDTH, 11 * CM), layout="constrained")
    for r, (m, ttl, scale) in enumerate((("original", "Original mixed model", "raw"), ("revised", "Revised mixed model", "square-root"))):
        R = rd(f"diagnostics_residuals_{m}.csv"); u = R.groupby("id").u.first()
        for c_, (x, yl) in enumerate(((R.white, "Standardized residual"), (u, "Woman-level effect"))):
            (qq, od), (s, i, _) = stats.probplot(x); ax[r, c_].scatter(qq, od, s=5, color=C4[0], alpha=.6, lw=0)
            ax[r, c_].plot(qq, s * qq + i, color=C4[1], lw=1.2)
            ax[r, c_].set(xlabel="Theoretical normal quantile", ylabel=yl)
        ax[r, 2].scatter(R.marg, R.white, s=5, color=C4[0], alpha=.5, lw=0); ax[r, 2].axhline(0, color=C4[1], lw=1)
        ax[r, 2].set(xlabel=f"Fitted value ({scale} scale)", ylabel="Standardized residual")
        for c_, s in enumerate("abc" if r == 0 else "def"):
            tag(ax[r, c_], f"({s}) {ttl}")
    save(fig, "diagnostics")


def fig_calibration():
    c = rd("calibration.csv"); P = pd.read_csv(RESULTS / "prediction_detail.csv.gz", float_precision="round_trip", usecols=["k", "hist|revised_multi|p"])
    p = P.loc[P.k > 0, "hist|revised_multi|p"].to_numpy(); nrep = 10
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 7.5 * CM), layout="constrained")
    a.plot([0, 1], [0, 1], color=GREY, lw=.8, ls="--"); a.plot(c.predicted, c.observed, "-o", color=C4[0], ms=5, lw=1.5)
    for r in c.itertuples():
        if r.predicted < .9:                     # label on the side away from the diagonal
            up = r.observed > r.predicted
            a.annotate(f"{r.n_per_repeat:.0f}", (r.predicted, r.observed), xytext=(-6, 5) if up else (6, -6), textcoords="offset points", fontsize=8,
                       color="#444", ha="right" if up else "left", va="bottom" if up else "top")
    a.set(xlabel="Predicted probability of reaching 4%", ylabel="Observed proportion reaching 4%", xlim=(0, 1.02), ylim=(0, 1.02)); a.set_aspect("equal")
    tag(a, "(a)")
    edges = np.linspace(0, 1, 21); cnt, _ = np.histogram(p, edges)
    b.bar(edges[:-1], cnt / nrep, width=np.diff(edges), align="edge", color=C4[0], edgecolor="white", lw=.8)
    b.set(xlabel="Predicted probability of reaching 4%", ylabel="Later draws per repeat", xlim=(0, 1.02)); b.grid(axis="x", visible=False)
    tag(b, "(b)")
    save(fig, "calibration")


def figures():
    fig_grouping(); fig_prediction_by_history(); fig_target_curve(); fig_solver_convergence(); fig_redraw(); fig_diagnostics(); fig_calibration()
