"""Data loading, cleaning, same-day merging and pregnancy-level splits.

All splits are by woman (pregnancy). A woman's decision-time information is her first visit.
"""
import numpy as np
import pandas as pd

from .config import DATA_FILE

# Original column names in the spreadsheet -> names used in the code
COLUMNS = {"孕妇代码": "id", "检测孕周": "w", "孕妇BMI": "bmi", "Y染色体浓度": "y", "年龄": "age", "怀孕次数": "grav",
           "GC含量": "gc", "身高": "height", "体重": "weight", "IVF妊娠": "ivf", "生产次数": "parity"}
BASE = ["w", "bmi", "age", "height", "weight", "ivf", "grav", "parity"]


def load(path=DATA_FILE):
    """One row per record (1,081 records, 267 women), sorted by woman and week."""
    d = pd.read_excel(path)
    d.columns = d.columns.str.strip()
    d = d.rename(columns=COLUMNS)
    d["id"] = d["id"].astype(str).str.strip()
    d["grav"] = d["grav"].astype(str).str.replace("≥", "").astype(float).astype(int).clip(upper=3)
    d = d.sort_values(["id", "w"], kind="stable").reset_index(drop=True)
    # age and gravidity from the earliest record; BMI is kept as measured at each record
    first = d.groupby("id").first()
    d["age"], d["grav"] = d["id"].map(first["age"]), d["id"].map(first["grav"])
    d["bmi1"] = d["id"].map(first["bmi"])                  # BMI at the first visit (known at decision time)
    d["g2"], d["g3"] = (d.grav == 2) * 1.0, (d.grav == 3) * 1.0
    assert (len(d), d.id.nunique()) == (1081, 267)
    return d


def visits(d):
    """Same-day records merged into one visit (mean concentration); k = index of the visit for that woman."""
    v = d.groupby(["id", "w"], as_index=False).agg(y=("y", "mean"), bmi=("bmi", "mean"), bmi1=("bmi1", "first"),
                                                     age=("age", "first"), grav=("grav", "first"), g2=("g2", "first"),
                                                     g3=("g3", "first"), reps=("y", "size"))
    v["k"] = v.groupby("id").cumcount()
    return v


def visit_table(d):
    """Visits (1,020) with maternal covariates and history columns (previous value, mean of earlier values, gap)."""
    v = visits(d)
    ex = d.groupby(["id", "w"]).agg(height=("height", "first"), weight=("weight", "mean"), ivf=("ivf", "first"),
                                    parity=("parity", "first")).reset_index()
    v = v.merge(ex, on=["id", "w"], how="left")
    for c in ("height", "weight", "ivf", "parity", "grav"):
        v[c] = v[c].astype(float)
    assert v[BASE].notna().all().all()
    g = v.groupby("id")
    v["py"] = g.y.shift(1); v["my"] = g.y.transform(lambda s: s.shift(1).expanding().mean())
    v["pw"] = g.w.shift(1); v["gap"] = v.w - v.pw
    v["fy"] = v.id.map(v[v.k == 0].set_index("id").y)
    return v


def folds(ids, seed, k=5):
    """Assign each woman to one of k folds with a seeded permutation."""
    ids = np.asarray(sorted(ids))
    p = np.random.default_rng(seed).permutation(len(ids))
    return dict(zip(ids[p], np.arange(len(ids)) % k))


def split(v, rep, k):
    """Training and test women for repeat `rep` (the seed) and fold k."""
    ids = np.array(sorted(v.id.unique())); f = folds(ids, rep)
    return [i for i in ids if f[i] != k], [i for i in ids if f[i] == k]


def first_bmi(v, ids):
    """BMI at the first visit for the given women, in the given order."""
    return v[(v.k == 0) & v.id.isin(ids)].set_index("id").loc[ids].bmi.to_numpy()
