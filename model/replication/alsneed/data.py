"""Shared PRO-ACT loading and cleaning for the two replications.

All times are in days relative to trial day 0 (the PRO-ACT "delta" convention).
"""
import os
import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(_ROOT, "data", "proact")
RESULTS_DIR = os.path.join(_ROOT, "replication", "results")
MONTH = 30.44


def _read(name, **kw):
    return pd.read_csv(os.path.join(DATA, f"F_PROACT_{name}.csv"), low_memory=False, **kw)


def _num(s):
    return pd.to_numeric(s, errors="coerce")


# ----------------------------------------------------------------- static
def load_static():
    d = _read("DEMOGRAPHICS")[["subject_id", "Age", "Sex"]]
    d["Age"] = _num(d.Age)
    d["male"] = (d.Sex == "Male").astype(float)
    d = d.drop_duplicates("subject_id").set_index("subject_id")

    h = _read("ALSHISTORY")
    h["onset_delta"] = _num(h.Onset_Delta)
    h["diag_delta"] = _num(h.Diagnosis_Delta)
    txt = h.Site_of_Onset.fillna("").str.lower()
    bulbar = h.Site_of_Onset___Bulbar.notna() | txt.str.contains("bulbar")
    limb = h.Site_of_Onset___Limb.notna() | h.Site_of_Onset___Spine.notna() | txt.str.contains("limb|spin")
    both = h.Site_of_Onset___Limb_and_Bulbar.notna() | txt.str.contains("limb and bulbar")
    h["bulbar"], h["limb"], h["both"] = bulbar, limb, both
    g = h.groupby("subject_id").agg(onset_delta=("onset_delta", "min"), diag_delta=("diag_delta", "min"),
                                    bulbar=("bulbar", "max"), limb=("limb", "max"), both=("both", "max"))
    site = pd.Series(np.nan, index=g.index, dtype=object)
    site[g.limb & ~g.bulbar] = "limb"
    site[g.bulbar & ~g.limb] = "bulbar"
    site[g.both | (g.bulbar & g.limb)] = "both"
    g["site"] = site
    # onset must precede trial start; anything else is a data error
    g.loc[g.onset_delta >= 0, "onset_delta"] = np.nan
    g.loc[g.diag_delta > 30, "diag_delta"] = np.nan

    e = _read("ELESCORIAL").drop_duplicates("subject_id").set_index("subject_id")
    rank = {"possible": 1, "probable laboratory supported": 2, "probable": 3, "definite": 4}
    ee = e.el_escorial.str.lower().str.strip().map(rank)

    s = d.join(g[["onset_delta", "diag_delta", "site"]], how="left")
    s["el_escorial"] = ee.reindex(s.index)
    s["age_onset"] = s.Age + s.onset_delta / 365.25
    s["diag_delay_m"] = (s.diag_delta - s.onset_delta) / MONTH
    s.loc[s.diag_delay_m < 0, "diag_delay_m"] = np.nan
    return s


# ----------------------------------------------------------------- ALSFRS
def load_alsfrs():
    a = _read("ALSFRS")
    a["t"] = _num(a.ALSFRS_Delta)
    a = a.dropna(subset=["t"])
    items = ["Q1_Speech", "Q2_Salivation", "Q3_Swallowing", "Q4_Handwriting", "Q5a_Cutting_without_Gastrostomy",
             "Q5b_Cutting_with_Gastrostomy", "Q6_Dressing_and_Hygiene", "Q7_Turning_in_Bed", "Q8_Walking",
             "Q9_Climbing_Stairs", "Q10_Respiratory", "R_1_Dyspnea", "R_2_Orthopnea", "R_3_Respiratory_Insufficiency",
             "ALSFRS_Total", "ALSFRS_R_Total"]
    for c in items:
        a[c] = _num(a[c])
    a["on_gastrostomy"] = a.Q5b_Cutting_with_Gastrostomy.notna()
    a["q5"] = a.Q5a_Cutting_without_Gastrostomy.fillna(a.Q5b_Cutting_with_Gastrostomy)
    a["q3"] = a.Q3_Swallowing
    a["bulbar"] = a.Q1_Speech + a.Q2_Salivation + a.Q3_Swallowing
    motor = a[["Q1_Speech", "Q2_Salivation", "Q3_Swallowing", "Q4_Handwriting", "q5", "Q6_Dressing_and_Hygiene",
               "Q7_Turning_in_Bed", "Q8_Walking", "Q9_Climbing_Stairs"]].sum(axis=1, skipna=False)
    r_sum = motor + a.R_1_Dyspnea + a.R_2_Orthopnea + a.R_3_Respiratory_Insufficiency
    orig = a.ALSFRS_Total.fillna(motor + a.Q10_Respiratory)
    # ALSFRS-R (0-48) where the revised items exist; otherwise the original scale (0-40) rescaled to 48
    a["frs48"] = a.ALSFRS_R_Total.fillna(r_sum).fillna(orig * 48 / 40)
    a["frs_is_revised"] = a.ALSFRS_R_Total.notna() | r_sum.notna()
    a = a[["subject_id", "t", "frs48", "frs_is_revised", "bulbar", "q3", "on_gastrostomy"]]
    return a.sort_values(["subject_id", "t"]).reset_index(drop=True)


def gastrostomy_times(a):
    """Per subject: first/last ALSFRS visit, gastrostomy day (first visit answering item 5b,
    or an adverse-event record of tube insertion, whichever is earlier) and whether it was prevalent."""
    g = a.groupby("subject_id").agg(first_visit=("t", "min"), last_visit=("t", "max"))
    g["gastro_frs"] = a[a.on_gastrostomy].groupby("subject_id").t.min()
    ae = _read("ADVERSEEVENTS")
    ae["t"] = _num(ae.Start_Date_Delta)
    txt = (ae.Lowest_Level_Term.fillna("") + " | " + ae.Preferred_Term.fillna("")).str.lower()
    ins = txt.str.contains("gastrostom|feeding tube|peg tube|percutaneous endoscopic") & ~txt.str.contains(
        "complication|reaction|site|infection|leak|removal|pain|malfunction")
    g["gastro_ae"] = ae[ins].groupby("subject_id").t.min()
    g["gastro_t"] = g[["gastro_frs", "gastro_ae"]].min(axis=1)
    g["prevalent"] = g.gastro_t <= g.first_visit
    return g


# ----------------------------------------------------------------- weight
def load_weight(q=0.95):
    v = _read("VITALSIGNS", usecols=["subject_id", "Weight", "Weight_Units", "Height", "Height_Units", "Vital_Signs_Delta"])
    v["t"] = _num(v.Vital_Signs_Delta)
    v["w"] = _num(v.Weight)
    lb = v.Weight_Units.fillna("").str.lower().str.startswith("pound")
    v.loc[lb, "w"] *= 0.45359
    h = _num(v.Height)
    h = h.where(~v.Height_Units.fillna("").str.lower().str.startswith("inch"), h * 2.54)
    height = h[h.between(120, 220)].groupby(v.subject_id).median()

    w = v.dropna(subset=["t", "w"])
    w = w[w.w.between(30, 200)]
    w = w.groupby(["subject_id", "t"], as_index=False).w.median()  # same-day duplicates
    med = w.groupby("subject_id").w.transform("median")
    w = w[(w.w / med - 1).abs() <= 0.35]  # unit mix-ups and typos
    # Weinreich et al.: drop measurements whose rate of change is above the 95th percentile.
    # Applied to isolated spikes only (fast change both into and out of the point), so that
    # genuine rapid weight loss is not thrown away.
    w = w.sort_values(["subject_id", "t"]).reset_index(drop=True)
    gprev, gnext = w.groupby("subject_id").shift(1), w.groupby("subject_id").shift(-1)
    r_in = (w.w / gprev.w - 1) / (w.t - gprev.t).clip(lower=7)
    r_out = (gnext.w / w.w - 1) / (gnext.t - w.t).clip(lower=7)
    thr = pd.concat([r_in, r_out]).abs().quantile(q)
    spike = (r_in.abs() > thr) & (r_out.abs() > thr) & (np.sign(r_in) != np.sign(r_out))
    return w[~spike].reset_index(drop=True), height


# ----------------------------------------------------------------- vital capacity
def load_vc():
    out = []
    for name, tcol, ncol, l2, l3 in [("FVC", "Forced_Vital_Capacity_Delta", "subject_normal", "Subject_Liters_Trial_2", "Subject_Liters_Trial_3"),
                                     ("SVC", "Slow_vital_Capacity_Delta", "Subject_Normal", "Subject_Liters__Trial_2_", "Subject_Liters__Trial_3_")]:
        f = _read(name)
        f["t"] = _num(f[tcol])
        p = pd.concat([_num(f[c]) for c in ["pct_of_Normal_Trial_1", "pct_of_Normal_Trial_2", "pct_of_Normal_Trial_3"]], axis=1).max(axis=1)
        L = pd.concat([_num(f[c]) for c in ["Subject_Liters_Trial_1", l2, l3]], axis=1).max(axis=1)
        norm = _num(f[ncol])
        f["vc"] = p.fillna(100 * L / norm.where(norm > 0))
        f["src"] = name
        out.append(f.dropna(subset=["t", "vc"])[["subject_id", "t", "vc", "src"]])
    v = pd.concat(out)
    v = v[v.vc.between(5, 200)]
    v = v.groupby(["subject_id", "t"], as_index=False).vc.max()
    return v.sort_values(["subject_id", "t"]).reset_index(drop=True)


def first_at(df, col, by="subject_id"):
    """First non-null value of `col` per subject, with its day."""
    x = df.dropna(subset=[col]).sort_values("t").drop_duplicates(by)
    return x.set_index(by)[[col, "t"]]


# ----------------------------------------------------------------- metrics
def median_time(S, grid):
    """Time at which each survival curve (rows of S over `grid`) crosses 0.5; linear interpolation.
    Curves that never cross return the last grid time."""
    S = np.clip(np.asarray(S, float), 0, 1)
    out = np.full(S.shape[0], grid[-1], float)
    below = S <= 0.5
    has = below.any(axis=1)
    j = below.argmax(axis=1)
    for i in np.where(has)[0]:
        k = j[i]
        if k == 0:
            out[i] = grid[0]
        else:
            s0, s1 = S[i, k - 1], S[i, k]
            out[i] = grid[k - 1] + (grid[k] - grid[k - 1]) * (s0 - 0.5) / max(s0 - s1, 1e-9)
    return out


def auroc_at(time, event, risk, horizon):
    """AUROC for 'event by horizon'. Subjects censored before the horizon are left out."""
    from sklearn.metrics import roc_auc_score
    pos = (event == 1) & (time <= horizon)
    neg = time > horizon
    keep = pos | neg
    if pos.sum() < 5 or neg.sum() < 5:
        return np.nan
    return roc_auc_score(pos[keep], risk[keep])


# ----------------------------------------------------------------- improved model helpers
def load_vc_recovered(static, height, sources=("FVC", "SVC")):
    """Vital capacity as % of predicted, as in load_vc(), but where the percentage is missing and only
    litres were recorded it is computed from height, age and sex (ECSC 1993 reference equations).
    `sources` selects which tables are pooled."""
    out = []
    for name, tcol, ncol, l2, l3 in [x for x in [("FVC", "Forced_Vital_Capacity_Delta", "subject_normal", "Subject_Liters_Trial_2", "Subject_Liters_Trial_3"),
                                     ("SVC", "Slow_vital_Capacity_Delta", "Subject_Normal", "Subject_Liters__Trial_2_", "Subject_Liters__Trial_3_")] if x[0] in sources]:
        f = _read(name)
        f["t"] = _num(f[tcol])
        p = pd.concat([_num(f[c]) for c in ["pct_of_Normal_Trial_1", "pct_of_Normal_Trial_2", "pct_of_Normal_Trial_3"]], axis=1).max(axis=1)
        L = pd.concat([_num(f[c]) for c in ["Subject_Liters_Trial_1", l2, l3]], axis=1).max(axis=1)
        L = L.where(L.between(0.3, 8))
        norm = _num(f[ncol])
        f["given"] = p.fillna(100 * L / norm.where(norm > 0))
        h = f.subject_id.map(height) / 100
        age = f.subject_id.map(static.Age)
        male = f.subject_id.map(static.male)
        pred = np.where(male == 1, 5.76 * h - 0.026 * age - 4.34, 4.43 * h - 0.026 * age - 2.89)
        f["calc"] = 100 * L / pd.Series(pred, index=f.index).where(lambda x: x > 1.5)
        out.append(f.dropna(subset=["t"])[["subject_id", "t", "given", "calc"]])
    v = pd.concat(out)
    both = v.dropna(subset=["given", "calc"])
    both = both[both.given.between(5, 200) & both.calc.between(5, 200)]
    check = {"rows_with_given_pct": int(v.given.notna().sum()), "rows_recovered_from_litres": int((v.given.isna() & v.calc.notna()).sum()),
             "agreement_rows": int(len(both)), "agreement_correlation": float(both.given.corr(both.calc)),
             "median_ratio_calc_over_given": float((both.calc / both.given).median())}
    # the reference equation runs ~6% high against the recorded percentages; rescale so the two sources line up
    v["vc"] = v.given.fillna(v.calc / check["median_ratio_calc_over_given"])
    v = v[v.vc.between(5, 200)].groupby(["subject_id", "t"], as_index=False).vc.max()
    return v.sort_values(["subject_id", "t"]).reset_index(drop=True), check


def load_death():
    d = _read("DEATHDATA")
    d["death"] = _num(d.Death_Days)
    return d[d.Subject_Died == "Yes"].groupby("subject_id").death.min()


def group_slope(d, key, x, y, min_n=2):
    """Least-squares slope of y on x within each group."""
    g = d.assign(_xy=d[x] * d[y], _xx=d[x] ** 2).groupby(key).agg(n=(x, "size"), sx=(x, "sum"), sy=(y, "sum"), sxy=("_xy", "sum"), sxx=("_xx", "sum"))
    den = g.n * g.sxx - g.sx ** 2
    sl = (g.n * g.sxy - g.sx * g.sy) / den.where(den > 1e-6)
    return sl.where(g.n >= min_n)
