"""Pseudo-trial groups rebuilt from how data was recorded; medication on/off helpers."""
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from . import data as C
from . import cohort as P
from .model import HMAX
from . import niv as N
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- from need_niv_meds.py
BASE = N.SETS["proposed (no medication)"]
MEDS = P.MEDS
OFF = {"riluzole": 1.0, "edaravone": 0.0, "trial_drug": 0.0}
K = 8
N_BOOT = 300


def signatures(ids):
    """One row per patient describing HOW their data was recorded (not their disease)."""
    S = pd.DataFrame(index=ids)
    has = lambda f: ids.isin(C._read(f).subject_id).astype(float)
    for f in ["FVC", "SVC", "RILUZOLE", "TREATMENT", "ELESCORIAL", "FAMILYHISTORY", "DEATHDATA", "CONMEDS",
              "ADVERSEEVENTS", "LABS"]:
        S["has_" + f] = has(f)
    d = C._read("DEMOGRAPHICS").drop_duplicates("subject_id").set_index("subject_id").reindex(ids)
    S["age_recorded"] = C._num(d.Age).notna().astype(float)
    S["dob_recorded"] = d.Date_of_Birth.notna().astype(float)
    S["race_recorded"] = d.filter(like="Race_").notna().any(axis=1).astype(float)
    S["ethnicity_recorded"] = d.Ethnicity.notna().astype(float)
    h = C._read("ALSHISTORY").groupby("subject_id")
    for c in ["Disease_Duration", "Symptom", "Location", "Site_of_Onset___Bulbar"]:
        S["hist_" + c] = h[c].apply(lambda x: x.notna().any()).reindex(ids).fillna(False).astype(float)
    v = C._read("VITALSIGNS").groupby("subject_id")
    for c in ["Respiratory_Rate", "Temperature", "Pulse", "Height"]:
        S["vital_" + c] = v[c].apply(lambda x: x.notna().any()).reindex(ids).fillna(False).astype(float)
    labs = C._read("LABS")
    S["n_lab_tests"] = labs.groupby("subject_id").Test_Name.nunique().reindex(ids).fillna(0)
    a = C._read("ALSFRS"); a["t"] = C._num(a.ALSFRS_Delta); a = a.dropna(subset=["t"]).sort_values(["subject_id", "t"])
    S["visit_gap_days"] = a.groupby("subject_id").t.apply(lambda x: x.diff().median()).reindex(ids)
    S["followup_days"] = a.groupby("subject_id").t.max().reindex(ids)
    S["n_visits"] = a.groupby("subject_id").size().reindex(ids)
    S["q5b_ever"] = a.groupby("subject_id").Q5b_Cutting_with_Gastrostomy.apply(lambda x: x.notna().any()).reindex(ids).astype(float)
    return S.fillna(S.median())


def pseudo_trials(ids):
    S = signatures(ids)
    Z = StandardScaler().fit_transform(np.column_stack([S.values[:, :-3], np.log1p(S.values[:, -3:].clip(0))]))
    g = KMeans(K, n_init=20, random_state=P.SEED).fit_predict(Z)
    return pd.Series(g, index=ids), S


def predict(m, X, off):
    if off:
        X = X.copy()
        for c, v in OFF.items():
            X[c] = v
    return m.cif(X)


def fit_all(X, Y, folds):
    F = {k: np.zeros((len(Y), HMAX)) for k in ["without", "with", "switched off"]}
    for tr, te in folds:
        m0 = P.Model(BASE).fit(X.iloc[tr], Y.iloc[tr]); F["without"][te] = m0.cif(X.iloc[te])
        m1 = P.Model(BASE + MEDS).fit(X.iloc[tr], Y.iloc[tr])
        F["with"][te] = predict(m1, X.iloc[te], False); F["switched off"][te] = predict(m1, X.iloc[te], True)
    return F


def boot_diff(Y, pid, Fa, Fb, rng):
    """Paired patient bootstrap of AUROC 12 m (a - b)."""
    t, s = Y.time.values, Y.status.values
    u = pd.unique(pid); idx = pd.Series(np.arange(len(pid))).groupby(pid).apply(list)
    out = []
    for _ in range(N_BOOT):
        rows = np.concatenate([idx[p] for p in rng.choice(u, len(u))])
        out.append(P.auroc_cr(t[rows], s[rows], Fa[rows, 11], 12) - P.auroc_cr(t[rows], s[rows], Fb[rows, 11], 12))
    d = P.auroc_cr(t, s, Fa[:, 11], 12) - P.auroc_cr(t, s, Fb[:, 11], 12)
    return {"diff": float(d), "ci": [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]}

