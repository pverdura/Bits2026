"""Time to gastrostomy from Lizio et al.'s inputs (BMJ Neurol Open 2026), on PRO-ACT.

Lizio's preferred model (AF-PM) is a logistic regression for "PEG within 6 months of a visit" on three inputs:
age at the visit, ALSFRS-R bulbar subscore (items 1-3, 0-12) and FVC % predicted:
    log-odds = 3.324 + 0.073*age - 0.694*bulbar - 0.032*FVC%
It gives a yes/no risk at one horizon, counts deaths and drop-outs as "no PEG", and gives no date.

Here the same three inputs feed a discrete-time competing-risks model (monthly hazards of gastrostomy and of
death, multinomial logistic regression with a spline in time). That gives, for every patient, the cumulative
incidence of gastrostomy at every month up to 24, from which a predicted month follows.

  1. Landmark 0 (trial start): published AF-PM unchanged vs the refitted time-to-event model (5-fold CV).
  2. Landmarks every 3 months up to month 12 (a "visit"): one model trained on all landmarks stacked,
     folds split by patient, evaluated at each landmark.

Gastrostomy = first ALSFRS visit answering item 5b, or an adverse-event record of tube insertion (common.py).
Deaths are a competing event, not censoring. See README.md for deviations.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from lifelines.utils import concordance_index
from alsneed import data as C
from paper3_ackrivo import respiratory_visits
from alsneed.model import HMAX, AF, DiscreteCR, aj_cif, auroc_cr, calibration, crossing

warnings.filterwarnings("ignore")
SEED = 0
M = C.MONTH
LANDMARKS = [0, 3, 6, 9, 12]    # months since trial start
LOOKBACK = 90                   # days: inputs are the latest values in (L - 90, L + 7]
DEATH_GRACE = 90                # days: a death this soon after the last visit still counts as the competing event
X3 = ["age", "bulbar", "vc"]
AF_CUT = 0.578                  # Lizio's Youden cut-off for AF-PM


# ----------------------------------------------------------------- data
def load():
    s = C.load_static()
    a = C.load_alsfrs()
    g = C.gastrostomy_times(a)
    _, height = C.load_weight()
    vc, _ = C.load_vc_recovered(s, height, sources=("FVC", "SVC"))
    r = respiratory_visits()
    death = C.load_death()
    return s, a, g, vc, r, death


def landmark_set(L, s, a, g, vc, r, death):
    """Patients at risk at landmark L (months) with Lizio's inputs, and their outcome measured from L."""
    Ld = L * M
    lo, hi = (-90, 7) if L == 0 else (Ld - LOOKBACK, Ld + 7)

    def latest(df, col):
        x = df[(df.t > lo) & (df.t <= hi)].dropna(subset=[col]).sort_values("t").drop_duplicates("subject_id", keep="last")
        return x.set_index("subject_id")[col]

    d = pd.DataFrame({"bulbar": latest(a, "bulbar"), "vc": latest(vc, "vc")})
    flow = {"bulbar subscore and lung capacity recorded": int(d.dropna().shape[0])}
    d = d.dropna()
    d["age"] = (s.Age.reindex(d.index) + Ld / 365.25)
    d = d.dropna(); flow["age known"] = len(d)

    gt = g.gastro_t.reindex(d.index)
    last = g.last_visit.reindex(d.index)
    dt = death.reindex(d.index)
    d = d[~(gt <= hi)]; flow["no gastrostomy yet"] = len(d)
    d = d[~(dt.reindex(d.index) <= hi)]; flow["alive"] = len(d)
    inv = r[(r.t > lo) & (r.t <= hi)].groupby("subject_id").invasive.max()
    d = d[~inv.reindex(d.index).fillna(False).astype(bool)]; flow["no invasive ventilation"] = len(d)
    d = d[last.reindex(d.index) > hi]; flow["seen again after the landmark"] = len(d)

    gt, last, dt = gt.reindex(d.index), last.reindex(d.index), dt.reindex(d.index)
    end = last.copy()
    peg = gt.notna() & (gt <= end)
    dead = ~peg & dt.notna() & (dt <= end + DEATH_GRACE)
    t_end = np.where(peg, gt, np.where(dead, dt, end))
    d["time"] = (t_end - Ld) / M
    d["status"] = np.where(peg, 1, np.where(dead, 2, 0))
    over = d.time > HMAX
    d.loc[over, "time"], d.loc[over, "status"] = HMAX, 0
    d["time"] = d.time.clip(lower=0.01)
    d["landmark"] = L
    d["af_lp"] = AF["const"] + sum(AF[k] * d[k] for k in X3)
    return d, flow


def time_metrics(d, F1, train_event_times):
    """Predicted month of gastrostomy. Unconditional: month the cumulative incidence reaches 50%.
    Conditional ('when, if it happens within 24 months'): month the curve reaches half of its 24-month value.
    Error is measured on patients with an observed gastrostomy only (as Weinreich et al.)."""
    t, s = d.time.values, d.status.values
    obs = s == 1
    cond = crossing(F1 / np.maximum(F1[:, -1:], 1e-9), 0.5)
    unc = crossing(F1, 0.5)
    const = float(np.median(train_event_times))
    return {"pct_reaching_50pct_risk_within_24m": float(100 * np.isfinite(unc).mean()),
            "pct_of_observed_cases_reaching_50pct": float(100 * np.isfinite(unc[obs]).mean()),
            "observed_cases": int(obs.sum()),
            "median_abs_error_months_conditional": float(np.median(np.abs(cond[obs] - t[obs]))),
            "median_abs_error_months_same_guess": float(np.median(np.abs(const - t[obs]))),
            "same_guess_months": const,
            "spearman_conditional_vs_observed": float(pd.Series(cond[obs]).corr(pd.Series(t[obs]), method="spearman"))}


def summarise(d, F1, risk_for_rank=None):
    t, s = d.time.values, d.status.values
    r6, r12 = F1[:, 5], F1[:, 11]
    rank = r12 if risk_for_rank is None else risk_for_rank
    return {"n": int(len(d)), "auroc_6m": auroc_cr(t, s, r6, 6), "auroc_12m": auroc_cr(t, s, r12, 12),
            "c_index_cause_specific": float(concordance_index(t, -rank, s == 1)),
            "calibration_6m": calibration(t, s, r6, 6), "calibration_12m": calibration(t, s, r12, 12)}


def cohort_desc(d):
    t, s = d.time.values, d.status.values
    return {"n": int(len(d)), "gastrostomy_events": int((s == 1).sum()), "deaths_first": int((s == 2).sum()),
            "cif_gastrostomy_6m": aj_cif(t, s, 6), "cif_gastrostomy_12m": aj_cif(t, s, 12), "cif_gastrostomy_24m": aj_cif(t, s, 24),
            "median_followup_m": float(np.median(t)),
            "age_median": float(d.age.median()), "bulbar_median": float(d.bulbar.median()), "vc_median": float(d.vc.median()),
            "lizio_dev_cohort": {"bulbar_median": 8, "fvc_median": 64, "peg_6m_pct": 52.5},
            "lizio_ext_cohort": {"bulbar_median": 11, "fvc_median": 90, "peg_6m_pct": 16.4}}


# ----------------------------------------------------------------- analyses
def cv_predict(d, cols, folds=5, extra_fit=None):
    F1 = np.zeros((len(d), HMAX)); F2 = np.zeros((len(d), HMAX))
    groups = d.index.values
    for tr, te in GroupKFold(folds, shuffle=True, random_state=SEED).split(d, groups=groups):
        m = DiscreteCR(cols).fit(d.iloc[tr])
        a, b = m.cif(d.iloc[te])
        F1[te], F2[te] = a, b
    return F1, F2


def landmark0(data):
    d, flow = landmark_set(0, *data)
    res = {"flow": flow, "cohort": cohort_desc(d)}
    t, s = d.time.values, d.status.values

    # 1. published AF-PM, unchanged
    p = 1 / (1 + np.exp(-d.af_lp.values))
    pub = {"auroc_6m": auroc_cr(t, s, p, 6), "auroc_12m": auroc_cr(t, s, p, 12),
           "c_index_cause_specific": float(concordance_index(t, -p, s == 1)),
           "calibration_6m": calibration(t, s, p, 6)}
    flag = p >= AF_CUT
    case6 = (s == 1) & (t <= 6); ctrl6 = (t > 6) | ((s == 2) & (t <= 6)); k = case6 | ctrl6
    pub["at_lizio_cutoff"] = {"flagged_pct": float(100 * flag.mean()),
                              "sensitivity": float((flag & case6).sum() / case6.sum()),
                              "specificity": float((~flag & ctrl6 & ~case6).sum() / (ctrl6 & ~case6).sum())}
    res["published_af_pm"] = pub

    # 2. refitted discrete-time competing-risks model, 3 inputs
    F1, _ = cv_predict(d, X3)
    res["time_to_event_3_inputs"] = summarise(d, F1)
    ev_times = t[s == 1]
    res["time_to_event_3_inputs"]["predicted_month"] = time_metrics(d, F1, ev_times)
    # 3. same model on Lizio's published score only (recalibrated in time)
    F1s, _ = cv_predict(d, ["af_lp"])
    res["time_to_event_lizio_score_only"] = summarise(d, F1s)
    # 4. no inputs: everyone gets the cohort curve
    res["same_curve_for_everyone"] = {"cif_6m": aj_cif(t, s, 6), "cif_12m": aj_cif(t, s, 12)}
    # coefficients of the full-data fit (per SD), for the report
    m = DiscreteCR(X3).fit(d)
    cls = list(m.m.classes_)
    res["log_hazard_odds_per_sd"] = {c: {"gastrostomy": float(m.m.coef_[cls.index(1), i]), "death": float(m.m.coef_[cls.index(2), i])}
                                     for i, c in enumerate(X3)}
    res["sd"] = {c: float(v) for c, v in zip(X3, m.sc.scale_)}
    return res, d, F1


def landmarks(data):
    sets, flows = [], {}
    for L in LANDMARKS:
        d, f = landmark_set(L, *data)
        sets.append(d); flows[L] = f
    D = pd.concat(sets)
    D["pid"] = D.index
    D = D.reset_index(drop=True)
    F1 = np.zeros((len(D), HMAX))
    for tr, te in GroupKFold(5, shuffle=True, random_state=SEED).split(D, groups=D.pid):
        m = DiscreteCR(X3 + ["landmark"]).fit(D.iloc[tr])
        F1[te] = m.cif(D.iloc[te])[0]
    out = {"flow": {str(k): v for k, v in flows.items()}, "per_landmark": {}}
    for L in LANDMARKS:
        i = (D.landmark == L).values
        d = D[i]
        r = summarise(d, F1[i])
        r["cohort"] = cohort_desc(d)
        p = 1 / (1 + np.exp(-d.af_lp.values))
        r["published_af_pm_auroc_6m"] = auroc_cr(d.time.values, d.status.values, p, 6)
        r["predicted_month"] = time_metrics(d, F1[i], D.time.values[(D.status == 1).values & ~i])
        out["per_landmark"][str(L)] = r
    return out


def main(out):
    data = load()
    res = {"lizio_paper": {"af_pm_c_index_dev": 0.906, "af_pm_c_index_external": 0.895}}
    res["landmark_0"], _, _ = landmark0(data)
    res["landmarks_stacked"] = landmarks(data)
    json.dump(res, open(out, "w"), indent=1)

    r = res["landmark_0"]; c = r["cohort"]
    print("flow:", r["flow"])
    print(f"cohort n={c['n']} gastrostomy={c['gastrostomy_events']} deaths first={c['deaths_first']} "
          f"CIF 6/12/24m = {c['cif_gastrostomy_6m']:.3f}/{c['cif_gastrostomy_12m']:.3f}/{c['cif_gastrostomy_24m']:.3f}; "
          f"medians age {c['age_median']:.0f} bulbar {c['bulbar_median']:.0f} VC {c['vc_median']:.0f}")
    p = r["published_af_pm"]
    print(f"published AF-PM: AUROC 6m {p['auroc_6m']:.3f} 12m {p['auroc_12m']:.3f} C {p['c_index_cause_specific']:.3f}; "
          f"predicted 6m {p['calibration_6m']['predicted_overall']:.3f} vs observed {p['calibration_6m']['observed_overall']:.3f}; at cut {p['at_lizio_cutoff']}")
    for k in ["time_to_event_3_inputs", "time_to_event_lizio_score_only"]:
        q = r[k]
        print(f"{k}: AUROC 6m {q['auroc_6m']:.3f} 12m {q['auroc_12m']:.3f} C {q['c_index_cause_specific']:.3f}; "
              f"calib err 6m {q['calibration_6m']['mean_abs_error']:.3f} 12m {q['calibration_12m']['mean_abs_error']:.3f}")
    print("predicted month:", r["time_to_event_3_inputs"]["predicted_month"])
    print("coefs per SD:", r["log_hazard_odds_per_sd"])
    for L, q in res["landmarks_stacked"]["per_landmark"].items():
        c = q["cohort"]
        print(f"landmark {L:>2}m: n={c['n']} events={c['gastrostomy_events']} CIF6 {c['cif_gastrostomy_6m']:.3f} | "
              f"AUROC6 {q['auroc_6m']:.3f} (published {q['published_af_pm_auroc_6m']:.3f}) AUROC12 {q['auroc_12m']:.3f} "
              f"C {q['c_index_cause_specific']:.3f} calib12 {q['calibration_12m']['mean_abs_error']:.3f} | "
              f"MAE {q['predicted_month']['median_abs_error_months_conditional']:.1f} vs same guess {q['predicted_month']['median_abs_error_months_same_guess']:.1f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_paper4.json"))
