"""Feeding-tube need events (weight loss, BMI, swallowing, tube) and weight inputs."""
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from . import data as C
from . import cohort as P
from .model import HMAX, aj_cif
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- from need_tube.py
M = P.M
BASE = ["bul12", "vc", "bul_pace", "bul_slope", "w_loss"]
SETS = {"base": BASE, "+ weight status": BASE + ["w_lost", "bmi"], "+ question 3": BASE + ["w_lost", "bmi", "q3"]}
for c in ["w_lost", "bmi", "q3"]:
    if c not in P.FLAGGED:
        P.FLAGGED.append(c)          # imputed with a missing flag, like the other inputs


def weights_table(T):
    w, height = C.load_weight()
    w = w.sort_values(["subject_id", "t"])
    w["ref"] = w.groupby("subject_id").w.transform("first")
    w["lost_pct"] = 100 * (1 - w.w / w.ref)
    w["bmi"] = w.w / (w.subject_id.map(height) / 100) ** 2
    return w


def need_times(T, ev, w, wl):
    a = T["alsfrs"]
    g = pd.DataFrame(index=ev.index)
    g["weight_loss"] = w[w.lost_pct >= wl].groupby("subject_id").t.min()
    g["bmi_low"] = w[w.bmi < 18.5].groupby("subject_id").t.min()
    g["swallow_q3"] = a[a.q3 <= 2].groupby("subject_id").t.min()
    g["tube"] = ev.tube_t
    e = ev.copy()
    e["tube_t"] = g.min(axis=1)
    e["last_visit"] = pd.concat([ev.last_visit, w.groupby("subject_id").t.max().reindex(ev.index)], axis=1).max(axis=1)
    first = g.fillna(np.inf).idxmin(axis=1).where(g.notna().any(axis=1))
    return e, g, first


def extra_features(T, w, X, ids, L):
    hi = 7 if L == 0 else L * M + 7
    ww = w[(w.t > hi - P.LAST) & (w.t <= hi)].sort_values("t").drop_duplicates("subject_id", keep="last").set_index("subject_id")
    a = T["alsfrs"]
    snap = a[(a.t > hi - 7 - P.SNAP) & (a.t <= hi)].sort_values("t").drop_duplicates("subject_id", keep="last").set_index("subject_id")
    X["w_lost"] = ww.lost_pct.reindex(ids).values
    X["bmi"] = ww.bmi.reindex(ids).values
    X["q3"] = snap.q3.reindex(ids).values
    return X

