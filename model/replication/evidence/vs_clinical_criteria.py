"""A fairer comparison with what doctors do (follow-up of vs_doctor_rule.py).

Guidelines say when to ACT, not when the threshold will be crossed, so two comparisons:

1. Timing, with a fairer straight line. When the recent line is missing or flat, a doctor would not say "never":
   they would fall back on the long-term decline.
     - NIV need (FVC < 50%): recent FVC decline (last 6 months); fallback: decline since first symptoms,
       (100 - FVC) / months since onset.
     - Gastrostomy need (weight 10% below the first weight): recent % weight lost per month; fallback: % lost so far /
       months since the first weight.
   Same model month (conditional median) and same rows as vs_doctor_rule.py.

2. Early warning with guideline criteria, at each prediction visit (months 0, 3, 6, 9, 12):
     - NIV (EFNS 2012 style; we have no SNIP / blood gases / oximetry): any respiratory symptom (ALSFRS-R dyspnoea +
       orthopnoea below 8) or FVC < 80%.
     - Gastrostomy (EAN 2024 items; Weinreich 2025 / ProGas 5% trigger): weight lost >= 5% or swallowing (question 3) <= 2.
   The model warns the SAME number of visits: those with the highest 6-month risk. Compared on:
     a) visits whose need comes within 6 months: share warned (sensitivity), and share of warned visits followed by
        need within 6 months (precision);
     b) per patient whose need was seen: was any earlier visit warned, and how many months before the need was the
        first warning (lead time).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alsneed.data import RESULTS_DIR
import json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from alsneed import cohort as P
from alsneed.model import HMAX
from alsneed import tube as NT
from alsneed import niv as N
from alsneed.final import M, TUBE, NIV, ClockModel, add_clock
from vs_doctor_rule import cond_median_month, errors, boot_saved

warnings.filterwarnings("ignore")


def line_months(gap, recent, longterm):
    rate = np.where(np.isfinite(recent) & (recent > 0), recent, longterm)
    m = np.where(np.isfinite(rate) & (rate > 0), gap / np.where(rate > 0, rate, 1), np.inf)
    m = np.where(np.isnan(gap), np.nan, m)
    return np.clip(m, 0, HMAX)


def warning(Y, pid, lm, alarm, h=6):
    t, s = Y.time.values, Y.status.values
    known = ((s == 1) & (t <= h)) | (t > h) | ((s == 2) & (t <= h))      # 6-month outcome known
    need6 = (s == 1) & (t <= h)
    out = {"visits_warned_pct": float(100 * alarm.mean()),
           "sensitivity_6m_pct": float(100 * alarm[known & need6].mean()),
           "precision_6m_pct": float(100 * need6[known & alarm].mean())}
    # lead time per patient whose need was seen: first warned visit before the need
    d = pd.DataFrame({"pid": pid, "lm": lm, "t": t, "s": s, "alarm": alarm})
    ev = d[d.s == 1].groupby("pid").apply(lambda g: g.lm.max() * 1.0 + g.loc[g.lm.idxmax(), "t"])   # need month (from trial start)
    leads = []
    for p, need_m in ev.items():
        g = d[(d.pid == p) & d.alarm]
        leads.append(need_m - g.lm.min() if len(g) else np.nan)
    leads = np.array(leads)
    out["patients_with_need_seen"] = int(len(leads))
    out["warned_before_need_pct"] = float(100 * np.isfinite(leads).mean())
    out["median_months_of_warning_if_warned"] = float(np.nanmedian(leads))
    out["mean_months_of_warning_all"] = float(np.nan_to_num(leads, nan=0.0).mean())   # never warned = 0 months
    return out


def run(Y, X, pid, cols, rule_m, alarm_rule, label):
    Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
    t, s = Y.time.values, Y.status.values
    folds = list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))
    F = np.zeros((len(Y), HMAX)); typical = np.zeros(len(Y))
    for tr, te in folds:
        F[te] = ClockModel(cols, "since_onset").fit(X.iloc[tr], Y.iloc[tr]).cif(X.iloc[te])
        typical[te] = np.median(t[tr][s[tr] == 1])
    model_m = cond_median_month(F)
    rng = np.random.default_rng(P.SEED)
    ok = ~np.isnan(rule_m); seen = (s == 1) & ok
    res = {"rows": int(len(Y)), "fair_line_applicable_pct": float(100 * ok.mean()),
           "fair_line_says_not_within_24m_pct_of_needs": float(100 * np.mean(rule_m[seen] >= HMAX)),
           "timing": {"model": errors(t[seen], model_m[seen]), "fair straight line": errors(t[seen], rule_m[seen]),
                      "same month for everyone": errors(t[seen], typical[seen]),
                      "model vs fair line": boot_saved(pid[seen], t[seen], model_m[seen], rule_m[seen], rng)}}
    # early warning: model warns the same number of visits as the guideline criteria
    k = int(alarm_rule.sum())
    thr = np.sort(F[:, 5])[::-1][k - 1]
    alarm_model = F[:, 5] >= thr
    lm = X.landmark.values.astype(float)
    res["warning"] = {"guideline criteria": warning(Y, pid, lm, alarm_rule),
                      "model (same number of warnings)": warning(Y, pid, lm, alarm_model),
                      "model 6-month risk threshold used": float(thr)}
    print(f"\n== {label}")
    print(f"   fair line applies to {res['fair_line_applicable_pct']:.0f}% of visits; says 'not within 24 m' for "
          f"{res['fair_line_says_not_within_24m_pct_of_needs']:.0f}% of needs seen")
    for k2, v in res["timing"].items():
        print(f"   {k2:24s} {json.dumps(v, default=float)}")
    for k2, v in res["warning"].items():
        print(f"   {k2:32s} {json.dumps(v, default=float)}")
    return res


def main(path):
    T = P.load_all()
    s = T["static"].copy(); s["Age"] = s.Age.fillna(-1.0); T["static"] = s
    T = N.add_r2(dict(T)); ev = P.event_times(T)
    res = {}

    w = NT.weights_table(T)
    e = ev.copy()
    e["tube_t"] = w[w.lost_pct >= 10].groupby("subject_id").t.min().reindex(ev.index)
    e["last_visit"] = w.groupby("subject_id").t.max().reindex(ev.index)
    first_w_t = w.groupby("subject_id").t.min()
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, e, L, "tube")
        X = P.features(T, y.index, L); X = NT.extra_features(T, w, X, y.index, L); X = add_clock(T, X, y.index, L)
        hi = 7 if L == 0 else L * M + 7
        X["months_since_first_weight"] = ((hi - first_w_t.reindex(y.index)) / M).values
        X["landmark"] = L; rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    longterm = (X.w_lost / X.months_since_first_weight.where(X.months_since_first_weight > 1)).values
    rule_m = line_months((10 - X.w_lost).values, X.w_loss.values, longterm)
    alarm = ((X.w_lost >= 5) | (X.q3 <= 2)).values
    res["gastrostomy need"] = run(Y, X, pid, TUBE, rule_m, alarm, "gastrostomy need (weight -10%)")

    vc = T["vc"]
    e = ev.copy()
    e["niv_t"] = vc[vc.vc < N.FVC_CUT].groupby("subject_id").t.min().reindex(ev.index)
    e["last_r3"] = vc.groupby("subject_id").t.max().reindex(ev.index).where(ev.last_r3.notna())
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, e, L, "niv")
        hi = 7 if L == 0 else L * M + 7
        y = y[~(ev.niv_t.reindex(y.index) <= hi).values]
        X = P.features(T, y.index, L); X = add_clock(T, X, y.index, L); X["landmark"] = L
        rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    rule_m = line_months((X.vc - N.FVC_CUT).values, X.vc_slope.values, X.vc_pace.values)
    alarm = ((X.breath < 8) | (X.vc < 80)).values
    res["NIV need"] = run(Y, X, pid, NIV, rule_m, alarm, "NIV need (FVC < 50%)")
    json.dump(res, open(path, "w"), indent=1, default=float)
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_vs_clinical_criteria.json"))
