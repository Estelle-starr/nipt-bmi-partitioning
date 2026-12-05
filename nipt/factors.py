"""Influencing factors: mixed models on all visits, coefficients and conversion to concentration / attainment."""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

from .evaluation import save_csv
from .model import Mixed


def _table(res, names):
    ci = res.conf_int()
    return pd.DataFrame([dict(factor=names.get(k, k), coef=res.params[k], lower=ci.loc[k, 0], upper=ci.loc[k, 1], p=res.pvalues[k])
                         for k in res.params.index if k in names])


def factors(d, v):
    warnings.filterwarnings("ignore")
    v = v.copy()
    v["sy"] = np.sqrt(v.y); v["w4"] = (v.w - 16) / 4; v["b5"] = (v.bmi - 32) / 5; v["a5"] = (v.age - 29) / 5; v["h10"] = (v.height - 160) / 10
    v["grav3"] = v.grav.clip(upper=3).astype(int)
    # all candidate factors, square-root scale, random intercept per woman
    m1 = smf.mixedlm("sy ~ w4 + I(w4**2) + b5 + a5 + h10 + C(ivf) + C(grav3) + parity", v, groups=v.id).fit(reml=True)
    nm1 = {"w4": "Gestational week (per 4 weeks)", "I(w4 ** 2)": "Gestational week squared", "b5": "BMI (per 5 kg/m2)",
           "a5": "Age (per 5 years)", "h10": "Height (per 10 cm)", "C(ivf)[T.2.0]": "Conception mode 2 (vs 1)",
           "C(ivf)[T.3.0]": "Conception mode 3 (vs 1)", "C(grav3)[T.2]": "Gravidity 2 (vs 1)", "C(grav3)[T.3]": "Gravidity >=3 (vs 1)",
           "parity": "Parity (per 1)"}
    T1 = _table(m1, nm1)
    # formulation of the preliminary study: raw concentration ~ week + BMI + age + gravidity
    m0 = smf.mixedlm("y ~ w + bmi + age + C(grav3)", v, groups=v.id).fit(reml=True)
    T0 = _table(m0, {"w": "Gestational week (per 1 week)", "bmi": "BMI (per 1 kg/m2)", "age": "Age (per 1 year)", "C(grav3)[T.2]": "Gravidity 2",
                     "C(grav3)[T.3]": "Gravidity >=3"})
    # fixed part of the revised multi-factor model (GLS standard errors)
    M = Mixed("sqrt", "OU", "cubic").fit(d)
    se = np.sqrt(np.diag(np.linalg.inv(M.XX))); z = M.b / se
    names = ["Intercept", "Gestational week (per 4 weeks)", "BMI (per 5 kg/m2)", "Age (per 5 years)", "Gravidity 2", "Gravidity >=3",
             "Week squared", "Week cubed"]
    T2 = pd.DataFrame(dict(factor=names, coef=M.b, lower=M.b - 1.96 * se, upper=M.b + 1.96 * se, p=2 * norm.sf(np.abs(z))))
    # conversion: mean concentration and single-draw attainment for a reference woman (12 weeks, BMI 32, age 29, first pregnancy)
    row = d.groupby("id").first().iloc[0].copy()

    def conc(w, bmi, age, g2=0, g3=0):
        r = row.copy(); r["bmi"], r["age"], r["g2"], r["g3"] = bmi, age, g2, g3
        m = M.mu(np.array([w]), r)[0]; vv = M.K(np.array([w]), np.array([w]))[0] + M.s2
        return M.back_mean(m, vv) * 100, M.p_ok(np.array([m]), np.array([vv]))[0]
    eff = []
    for lab, kw in [("Reference (12 weeks, BMI 32, age 29, gravidity 1)", {}), ("BMI 28", dict(bmi=28)), ("BMI 36", dict(bmi=36)),
                    ("BMI 40", dict(bmi=40)), ("Age 24", dict(age=24)), ("Age 34", dict(age=34)), ("Gravidity >=3", dict(g3=1)),
                    ("Week 14", dict(w=14)), ("Week 16", dict(w=16)), ("Week 20", dict(w=20))]:
        a = dict(w=12, bmi=32, age=29); a.update(kw); c, p = conc(**a)
        eff.append(dict(case=lab, mean_concentration_pct=c, single_draw_attainment=p))
    save_csv(T1, "factors_candidates.csv"); save_csv(T0, "factors_original_scale.csv"); save_csv(T2, "factors_revised_model.csv")
    save_csv(pd.DataFrame(eff), "factors_conversion.csv")
    icc = float(m1.cov_re.iloc[0, 0] / (m1.cov_re.iloc[0, 0] + m1.scale))
    save_csv(pd.DataFrame([dict(model="all candidate factors (square-root scale)", between_woman_variance_share=icc)]), "factors_variance_share.csv")
