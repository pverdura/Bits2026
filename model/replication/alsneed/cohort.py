"""Landmark cohorts, model inputs (features), missing-value handling (Model) and scores."""
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from lifelines.utils import concordance_index
from . import data as C
from .model import DiscreteCR, aj_cif, auroc_cr, calibration, crossing, HMAX, AF
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- from proposed_models.py
SEED = 0
M = C.MONTH
LANDMARKS = [0, 3, 6, 9, 12]
SNAP = 90            # days: the ALSFRS visit used at a landmark must be this recent
LAST = 180           # days: lung capacity / weight: last value this recent; also the slope window
MIN_SPAN = 45        # days between first and last visit for a slope
DEATH_GRACE = 90

MEDS = ["riluzole", "edaravone", "trial_drug"]
SETS = {
    "tube": {"snapshot": ["age", "bul12", "vc"],
             "proposed": ["age", "bul12", "vc", "bul_pace", "bul_slope", "w_loss"] + MEDS,
             "proposed_with_q3": ["age", "bul3", "vc", "bul3_pace", "bul3_slope", "w_loss"] + MEDS},
    "niv": {"snapshot": ["age", "vc", "breath"],
            "proposed": ["age", "vc", "breath", "vc_pace", "vc_slope", "frs_pace", "frs_slope"] + MEDS},
}
PACES = ["bul_pace", "bul_slope", "bul3_pace", "bul3_slope", "vc_pace", "vc_slope", "frs_pace", "frs_slope", "w_loss"]
FLAGGED = ["vc", "breath"] + PACES      # get a missing flag when imputed
CLIP = PACES


# ----------------------------------------------------------------- raw tables
def load_alsfrs_items():
    a = C._read("ALSFRS")
    a["t"] = C._num(a.ALSFRS_Delta)
    a = a.dropna(subset=["t"])
    cols = ["Q1_Speech", "Q2_Salivation", "Q3_Swallowing", "Q4_Handwriting", "Q5a_Cutting_without_Gastrostomy",
            "Q5b_Cutting_with_Gastrostomy", "Q6_Dressing_and_Hygiene", "Q7_Turning_in_Bed", "Q8_Walking",
            "Q9_Climbing_Stairs", "Q10_Respiratory", "R_1_Dyspnea", "R_2_Orthopnea", "R_3_Respiratory_Insufficiency",
            "ALSFRS_Total", "ALSFRS_R_Total"]
    for c in cols:
        a[c] = C._num(a[c])
    q5 = a.Q5a_Cutting_without_Gastrostomy.fillna(a.Q5b_Cutting_with_Gastrostomy)
    motor = a[["Q1_Speech", "Q2_Salivation", "Q3_Swallowing", "Q4_Handwriting"]].sum(axis=1, skipna=False) + q5 + \
        a[["Q6_Dressing_and_Hygiene", "Q7_Turning_in_Bed", "Q8_Walking", "Q9_Climbing_Stairs"]].sum(axis=1, skipna=False)
    r_sum = motor + a.R_1_Dyspnea + a.R_2_Orthopnea + a.R_3_Respiratory_Insufficiency
    orig = a.ALSFRS_Total.fillna(motor + a.Q10_Respiratory)
    out = pd.DataFrame({
        "subject_id": a.subject_id, "t": a.t,
        "bul12": a.Q1_Speech + a.Q2_Salivation,
        "bul3": a.Q1_Speech + a.Q2_Salivation + a.Q3_Swallowing,
        "q3": a.Q3_Swallowing,
        "breath": a.R_1_Dyspnea + a.R_2_Orthopnea,
        "r3": a.R_3_Respiratory_Insufficiency,
        "frs48": a.ALSFRS_R_Total.fillna(r_sum).fillna(orig * 48 / 40),
        "tube_sign": (a.Q3_Swallowing <= 1) | a.Q5b_Cutting_with_Gastrostomy.notna(),
    })
    out["niv_sign"] = out.r3 <= 3
    out = out.sort_values(["subject_id", "t"]).drop_duplicates(["subject_id", "t"], keep="last")
    return out.reset_index(drop=True)


def tube_ae():
    ae = C._read("ADVERSEEVENTS")
    ae["t"] = C._num(ae.Start_Date_Delta)
    txt = (ae.Lowest_Level_Term.fillna("") + " | " + ae.Preferred_Term.fillna("")).str.lower()
    ins = txt.str.contains("gastrostom|feeding tube|peg tube|percutaneous endoscopic") & ~txt.str.contains(
        "complication|reaction|site|infection|leak|removal|pain|malfunction")
    return ae[ins].dropna(subset=["t"]).groupby("subject_id").t.min()


def load_meds():
    r = C._read("RILUZOLE")
    r["t"] = C._num(r.Riluzole_use_Delta)
    ril = r.groupby("subject_id").agg(yes=("Subject_used_Riluzole", lambda x: (x == "Yes").any()), t=("t", "min"))
    tr = C._read("TREATMENT").drop_duplicates("subject_id").set_index("subject_id").Study_Arm
    cm = C._read("CONMEDS")
    cm["start"], cm["stop"] = C._num(cm.Start_Delta), C._num(cm.Stop_Delta)
    eda = cm[cm.Medication_Coded.fillna("").str.lower().str.contains("edaravone|radicava")]
    return ril, tr, eda[["subject_id", "start", "stop"]]


def load_all():
    s = C.load_static()
    w, height = C.load_weight()
    vc, _ = C.load_vc_recovered(s, height, sources=("FVC", "SVC"))
    a = load_alsfrs_items()
    ae = tube_ae()
    death = C.load_death()
    ril, arm, eda = load_meds()
    return {"static": s, "alsfrs": a, "vc": vc, "w": w, "ae": ae, "death": death, "ril": ril, "arm": arm, "eda": eda}


# ----------------------------------------------------------------- outcomes (always from the full data)
def event_times(T):
    a = T["alsfrs"]
    g = pd.DataFrame({"last_visit": a.groupby("subject_id").t.max(),
                      "last_r3": a.dropna(subset=["r3"]).groupby("subject_id").t.max()})
    g["tube_t"] = pd.concat([a[a.tube_sign].groupby("subject_id").t.min(), T["ae"]], axis=1).min(axis=1)
    g["niv_t"] = a[a.niv_sign].groupby("subject_id").t.min()
    g["death"] = T["death"]
    return g


def cohort(T, ev, L, outcome):
    """Patients at risk at landmark L, with their outcome measured from L (months)."""
    Ld = L * M
    lo, hi = (-SNAP, 7) if L == 0 else (Ld - SNAP, Ld + 7)
    a = T["alsfrs"]
    v = a[(a.t > lo) & (a.t <= hi)]
    if outcome == "niv":
        v = v.dropna(subset=["r3"])
    ids = pd.Index(v.subject_id.unique(), name="subject_id")
    flow = {"scored at the landmark": len(ids)}
    age = T["static"].Age.reindex(ids)
    ids = ids[age.notna().values]; flow["age known"] = len(ids)
    e = ev.reindex(ids)
    evt = e.tube_t if outcome == "tube" else e.niv_t
    end = e.last_visit if outcome == "tube" else e.last_r3
    ok = ~(evt <= hi); ids, e, evt, end = ids[ok.values], e[ok], evt[ok], end[ok]; flow["event not yet seen"] = len(ids)
    ok = ~(e.death <= hi); ids, e, evt, end = ids[ok.values], e[ok], evt[ok], end[ok]; flow["alive"] = len(ids)
    ok = end > hi; ids, e, evt, end = ids[ok.values], e[ok], evt[ok], end[ok]; flow["seen again later"] = len(ids)
    hit = evt.notna() & (evt <= end)
    dead = ~hit & e.death.notna() & (e.death <= end + DEATH_GRACE)
    t_end = np.where(hit, evt, np.where(dead, e.death, end))
    d = pd.DataFrame(index=ids)
    d["time"] = np.clip((t_end - Ld) / M, 0.01, None)
    d["status"] = np.where(hit, 1, np.where(dead, 2, 0))
    over = d.time > HMAX
    d.loc[over, "time"], d.loc[over, "status"] = HMAX, 0
    d["landmark"] = L
    return d, flow


# ----------------------------------------------------------------- features (from possibly degraded tables)
def _slope(df, col, lo, hi):
    """Least-squares slope of col per month within (lo, hi], needing >= 2 points spanning MIN_SPAN days."""
    x = df[(df.t > lo) & (df.t <= hi)].dropna(subset=[col])
    g = x.groupby("subject_id").t
    span = g.max() - g.min()
    sl = C.group_slope(x.assign(m=x.t / M), "subject_id", "m", col)
    return sl.where(span >= MIN_SPAN)


def _latest(df, col, lo, hi):
    x = df[(df.t > lo) & (df.t <= hi)].dropna(subset=[col]).sort_values("t").drop_duplicates("subject_id", keep="last")
    return x.set_index("subject_id")[[col, "t"]]


def features(T, ids, L):
    Ld = L * M
    hi = 7 if L == 0 else Ld + 7
    s = T["static"].reindex(ids)
    X = pd.DataFrame(index=ids)
    X["age"] = s.Age + Ld / 365.25
    a = T["alsfrs"][T["alsfrs"].subject_id.isin(ids)]
    snap = a[(a.t > hi - 7 - SNAP) & (a.t <= hi)].sort_values("t").drop_duplicates("subject_id", keep="last").set_index("subject_id")
    for c in ["bul12", "bul3", "breath", "frs48"]:
        X[c] = snap[c].reindex(ids)
    mo = ((snap.t.reindex(ids) - s.onset_delta) / M).where(lambda x: x > 1)      # months since onset at the visit
    # decline in points lost per month: since onset ("pace") and over the last 6 months ("slope")
    for c, top, name in [("bul12", 8, "bul"), ("bul3", 12, "bul3"), ("frs48", 48, "frs")]:
        X[name + "_pace"] = (top - X[c]) / mo
        X[name + "_slope"] = (-_slope(a, c, hi - LAST, hi)).reindex(ids)
    vc = T["vc"][T["vc"].subject_id.isin(ids)]
    lv = _latest(vc, "vc", hi - LAST, hi).reindex(ids)
    X["vc"] = lv.vc
    mo_vc = ((lv.t - s.onset_delta) / M).where(lambda x: x > 1)
    X["vc_pace"] = ((100 - X.vc) / mo_vc).clip(lower=0)
    X["vc_slope"] = (-_slope(vc, "vc", hi - LAST, hi)).reindex(ids)
    # weight trend: % of weight lost per month over the last 6 months
    w = T["w"][T["w"].subject_id.isin(ids)]
    w = w[(w.t > hi - LAST) & (w.t <= hi)].copy()
    w["rel"] = 100 * w.w / w.groupby("subject_id").w.transform("first")
    X["w_loss"] = (-_slope(w, "rel", hi - LAST, hi)).reindex(ids)
    # medication at the landmark
    ril = T["ril"].reindex(ids)
    X["riluzole"] = np.where(ril.yes.isna(), 1.0, (ril.yes == True) & ~(ril.t > hi)).astype(float)   # unknown: standard care
    e = T["eda"]
    X["edaravone"] = ids.isin(e[(e.start <= hi) & ~(e.stop < Ld)].subject_id).astype(float)
    arm = T["arm"].reindex(ids)
    X["trial_drug"] = np.where(arm.isna(), 0.5, (arm == "Active").astype(float))
    # Lizio AF-PM linear predictor (uses question 3: comparison only)
    X["lizio_lp"] = AF["const"] + AF["age"] * X.age + AF["bulbar"] * X.bul3 + AF["vc"] * X.vc
    return X


# ----------------------------------------------------------------- model wrapper with imputation
class Model:
    def __init__(self, cols):
        self.cols = cols

    def prep(self, X, fit=False):
        X = X[self.cols].copy()
        if fit:
            self.lo = {c: X[c].quantile(0.01) for c in CLIP if c in X}
            self.hi = {c: X[c].quantile(0.99) for c in CLIP if c in X}
            self.med = X.median()
            self.flags = [c for c in FLAGGED if c in X]
        for c in self.lo:
            X[c] = X[c].clip(self.lo[c], self.hi[c])
        for c in self.flags:
            X[c + "_missing"] = X[c].isna().astype(float)
        return X.fillna(self.med)

    def fit(self, X, y):
        Z = self.prep(X, fit=True)
        self.feat = list(Z.columns) + ["landmark"]
        d = Z.assign(landmark=X.landmark.values, time=y.time.values, status=y.status.values)
        self.m = DiscreteCR(self.feat).fit(d)
        return self

    def cif(self, X):
        Z = self.prep(X).assign(landmark=X.landmark.values)
        return self.m.cif(Z)[0]


# ----------------------------------------------------------------- evaluation
def scores(y, F1, extra=None):
    t, s = y.time.values, y.status.values
    r6, r12 = F1[:, 5], F1[:, 11]
    out = {"n": int(len(y)), "events": int((s == 1).sum()),
           "auroc_6m": auroc_cr(t, s, r6, 6), "auroc_12m": auroc_cr(t, s, r12, 12),
           "c_index": float(concordance_index(t, -r12, s == 1)),
           "calibration_error_6m": calibration(t, s, r6, 6)["mean_abs_error"],
           "calibration_error_12m": calibration(t, s, r12, 12)["mean_abs_error"],
           "predicted_12m": float(r12.mean()), "observed_12m": float(aj_cif(t, s, 12))}
    return out


# ---------------------------------------------------------------- from need_niv_expanded.py


def fill_age(T):
    d = C._read("DEMOGRAPHICS").drop_duplicates("subject_id").set_index("subject_id")
    age, dob = C._num(d.Age), C._num(d.Date_of_Birth)
    from_dob = -dob / 365.25
    offset = float((age - from_dob).median())          # recorded age runs ~0.7 y below the exact age
    s = T["static"].copy()
    miss = s.Age.isna()
    s.loc[miss, "Age"] = (from_dob + offset).reindex(s.index)[miss]
    T = dict(T); T["static"] = s
    return T, {"offset_years": offset, "filled": int((miss & s.Age.notna()).sum())}

