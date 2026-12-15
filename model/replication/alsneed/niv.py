"""NIV need events (lung test, orthopnoea, NIV start) and NIV input sets."""
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from . import data as C
from . import cohort as P
from .model import HMAX, crossing
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- from need_niv.py
M = P.M
FVC_CUT, R2_CUT = 50, 2
SETS = {"snapshot": ["age", "vc", "breath"],
        "proposed (no medication)": ["age", "vc", "breath", "vc_pace", "vc_slope", "frs_pace", "frs_slope"],
        "simple": ["vc", "breath", "vc_pace", "frs_pace"]}


def add_r2(T):
    a = C._read("ALSFRS")
    a["t"] = C._num(a.ALSFRS_Delta); a["r2"] = C._num(a.R_2_Orthopnea)
    a = a.dropna(subset=["t"]).sort_values(["subject_id", "t"]).drop_duplicates(["subject_id", "t"], keep="last")
    T["alsfrs"] = T["alsfrs"].merge(a[["subject_id", "t", "r2"]], on=["subject_id", "t"], how="left")
    return T


def need_times(T, ev):
    a, vc = T["alsfrs"], T["vc"]
    g = pd.DataFrame(index=ev.index)
    g["fvc_t"] = vc[vc.vc < FVC_CUT].groupby("subject_id").t.min()
    g["orth_t"] = a[a.r2 <= R2_CUT].groupby("subject_id").t.min()
    g["niv_t"] = ev.niv_t
    need = g.min(axis=1)
    first = g.fillna(np.inf).idxmin(axis=1).where(need.notna())
    last = pd.concat([ev.last_r3, vc.groupby("subject_id").t.max().reindex(ev.index).where(ev.last_r3.notna())], axis=1).max(axis=1)
    e = ev.copy(); e["niv_t"] = need; e["last_r3"] = last
    return e, g, first

