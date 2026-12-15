"""Replication of Ackrivo et al., Eur Respir J 2019, on PRO-ACT.

Outcome: respiratory insufficiency within 6 months of the start of observation = non-invasive ventilation
started, FVC below 50% of predicted, tracheostomy, or death. Model: logistic regression on six predictors.

The paper built the model on a clinic cohort (Penn) and tested it on PRO-ACT. Three things are done here:
  1. rebuild the PRO-ACT test cohort and compare it with the paper's Table 5;
  2. apply the published odds ratios unchanged (the intercept is not published, so ranking measures are
     exact but anything that needs a probability uses an intercept estimated on PRO-ACT);
  3. refit the same six predictors on PRO-ACT with 5-fold cross-validation.
See README.md for all deviations.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from alsneed import data as C

warnings.filterwarnings("ignore")
SEED = 0
H = 183                 # outcome window, days
BASE = (-90, 7)         # window for baseline measurements, days
# published multivariable odds ratios (Table 3), as log-odds per unit of the columns in PRED
PRED = ["age_dx_dec", "delay_y", "bulbar", "fvc_dec10", "frs_dec6", "dysp_le2"]
PUB_OR = {"age_dx_dec": 1.13, "delay_y": 0.77, "bulbar": 1.70, "fvc_dec10": 2.36, "frs_dec6": 1.59, "dysp_le2": 1.82}
BETA = np.log([PUB_OR[k] for k in PRED])
CUT = 0.45


# ----------------------------------------------------------------- cohort
def respiratory_visits():
    """ALSFRS visits with ventilation status. Revised scale item 3: 1-3 = BiPAP, 0 = invasive ventilation.
    Original scale item 10 (used only where the revised item is absent): 1 = intermittent ventilatory
    assistance, 0 = ventilator dependent."""
    a = C._read("ALSFRS")
    a["t"] = C._num(a.ALSFRS_Delta)
    for c in ["Q10_Respiratory", "R_1_Dyspnea", "R_2_Orthopnea", "R_3_Respiratory_Insufficiency", "ALSFRS_R_Total"]:
        a[c] = C._num(a[c])
    a = a.dropna(subset=["t"])
    r3, q10 = a.R_3_Respiratory_Insufficiency, a.Q10_Respiratory
    a["niv"] = r3.between(1, 3) | (r3.isna() & (q10 == 1))
    a["invasive"] = (r3 == 0) | (r3.isna() & (q10 == 0))
    a["resp_known"] = r3.notna() | q10.notna()
    return a.sort_values(["subject_id", "t"])


def tracheostomy_events():
    ae = C._read("ADVERSEEVENTS")
    ae["t"] = C._num(ae.Start_Date_Delta)
    txt = (ae.Lowest_Level_Term.fillna("") + " | " + ae.Preferred_Term.fillna("")).str.lower()
    m = txt.str.contains("tracheostomy|intubation|mechanical ventilation") & ~txt.str.contains("infection|bleeding|removal|decannul|noninvasive")
    return ae[m].dropna(subset=["t"]).groupby("subject_id").t.min()


def baseline(df, col):
    """Last non-null value in the baseline window."""
    x = df[df.t.between(*BASE)].dropna(subset=[col]).sort_values("t").drop_duplicates("subject_id", keep="last")
    return x.set_index("subject_id")[col]


def first_time(df, mask, lo=BASE[1]):
    return df[mask & (df.t > lo)].groupby("subject_id").t.min()


def build(vc_sources=("FVC",), window=H):
    s = C.load_static()
    _, height = C.load_weight()
    vc, vc_check = C.load_vc_recovered(s, height, sources=vc_sources)
    a = respiratory_visits()
    frs = C.load_alsfrs()
    death = C.load_death()
    trach = tracheostomy_events()

    ids = sorted(set(a.subject_id) | set(vc.subject_id))
    df = pd.DataFrame(index=pd.Index(ids, name="subject_id"))
    flow = {"subjects with a functional-scale or lung-capacity record": len(df)}

    # --- baseline values
    df["fvc0"] = baseline(vc, "vc")
    df["frs0"] = baseline(frs[frs.frs_is_revised], "frs48")
    df["frs0_any"] = baseline(frs, "frs48")
    df["dysp0"] = baseline(a, "R_1_Dyspnea")
    df["q10_0"] = baseline(a, "Q10_Respiratory")
    df["orth0"] = baseline(a, "R_2_Orthopnea")
    b = a[a.t.between(*BASE)].groupby("subject_id")
    df["prior_vent"] = (b.niv.max() | b.invasive.max()).reindex(df.index).fillna(False).astype(bool)
    df["prior_vent"] |= trach.reindex(df.index).le(BASE[1]).fillna(False)

    # --- outcome components (first day after baseline)
    df["t_niv"] = first_time(a, a.niv)
    df["t_trach"] = pd.concat([first_time(a, a.invasive), trach[trach > BASE[1]]], axis=1).min(axis=1)
    df["t_fvc"] = first_time(vc, vc.vc < 50)
    df["t_death"] = death.reindex(df.index)
    last = pd.concat([a.groupby("subject_id").t.max(), vc.groupby("subject_id").t.max()], axis=1).max(axis=1)
    df["last_seen"] = pd.concat([last, df.t_death], axis=1).max(axis=1)
    comp = ["t_niv", "t_fvc", "t_trach", "t_death"]
    for c in comp:
        df[c.replace("t_", "ev_")] = df[c].le(window)
    df["t_event"] = df[comp].min(axis=1)
    df["y"] = df.t_event.le(window).astype(int)
    df["y_nofvc"] = df[["t_niv", "t_trach", "t_death"]].min(axis=1).le(window).astype(int)
    df["y_death"] = df.ev_death.astype(int)

    # --- exclusions, in the paper's order
    df = df[df.fvc0.notna()]; flow["lung capacity recorded at the start of observation"] = len(df)
    # needed for three predictors and to know whether ventilation was already in use
    df = df[df.frs0_any.notna()]; flow["functional scale recorded at the start of observation"] = len(df)
    short = (df.y == 0) & (df.last_seen < window)
    df = df[~short]; flow["event, or followed for at least 6 months"] = len(df)
    df = df[~df.prior_vent]; flow["no ventilation or tracheostomy at the start"] = len(df)
    df = df[df.fvc0 >= 50]; flow["lung capacity 50% or more at the start"] = len(df)

    # --- predictors
    df = df.join(s[["Age", "male", "site", "onset_delta", "diag_delta"]])
    df["age_dx"] = df.Age + df.diag_delta / 365.25
    df["delay_y_raw"] = ((df.diag_delta - df.onset_delta) / 365.25).where(lambda x: x >= 0)
    df["bulbar_raw"] = (df.site == "bulbar").astype(float).where(df.site.notna())   # mixed onset counted as not bulbar
    df["dysp_raw"] = (df.dysp0 <= 2).astype(float).where(df.dysp0.notna())
    return df, flow, vc_check


def design(df, mode):
    """Predictor matrix in the units of the published odds ratios.
    mode 'strict': only what the paper's definitions allow; rows with anything missing are dropped.
    mode 'filled': gaps are filled so that every patient can be scored (see README)."""
    X = pd.DataFrame(index=df.index)
    age, delay, bulbar, frs, dysp = df.age_dx, df.delay_y_raw, df.bulbar_raw, df.frs0, df.dysp_raw
    if mode == "filled":
        age = age.fillna(df.Age)                                   # age at trial entry
        age = age.fillna(age.median())
        delay = delay.fillna(delay.median())
        bulbar = bulbar.fillna(0.0)
        frs = frs.fillna(df.frs0_any)                              # original 40-point scale rescaled to 48
        dysp = dysp.fillna((df.q10_0 <= 2).astype(float).where(df.q10_0.notna())).fillna(0.0)
    X["age_dx_dec"] = age / 10
    X["delay_y"] = delay
    X["bulbar"] = bulbar
    X["fvc_dec10"] = -df.fvc0 / 10
    X["frs_dec6"] = -frs / 6
    X["dysp_le2"] = dysp
    return X.dropna()


# ----------------------------------------------------------------- statistics
def logit_fit(X, y):
    """Unpenalised logistic regression with Wald standard errors."""
    m = LogisticRegression(C=1e9, max_iter=5000).fit(X, y)
    Z = np.column_stack([np.ones(len(X)), X])
    p = m.predict_proba(X)[:, 1]
    cov = np.linalg.inv((Z * (p * (1 - p))[:, None]).T @ Z)
    return m, np.sqrt(np.diag(cov))


def auc_ci(y, score, n=1000, seed=SEED):
    y, score = np.asarray(y), np.asarray(score)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            out.append(roc_auc_score(y[i], score[i]))
    return [float(roc_auc_score(y, score)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def at_cut(y, p, cut):
    y = np.asarray(y); pos = np.asarray(p) >= cut
    tp, fp, fn, tn = (pos & (y == 1)).sum(), (pos & (y == 0)).sum(), (~pos & (y == 1)).sum(), (~pos & (y == 0)).sum()
    return {"flagged_pct": float(100 * pos.mean()), "sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
            "ppv": float(tp / max(tp + fp, 1)), "npv": float(tn / max(tn + fn, 1))}


def calibration_table(y, p, k=10):
    q = pd.qcut(p, k, labels=False, duplicates="drop")
    g = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "q": q}).groupby("q").agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
    return g.round(4).to_dict("records")


def published_model(X, y):
    """Published odds ratios applied unchanged. The intercept is not published, so it is estimated here
    (slope fixed at 1); the calibration slope is the coefficient of the published score when refitted."""
    lp = X[PRED].values @ BETA
    out = {"auc": auc_ci(y, lp)}
    # intercept only, slope fixed at 1
    lo, hi = -50.0, 50.0
    for _ in range(80):      # bisection: mean predicted risk = observed rate
        b0 = (lo + hi) / 2
        if (1 / (1 + np.exp(-(b0 + lp)))).mean() < y.mean():
            lo = b0
        else:
            hi = b0
    p = 1 / (1 + np.exp(-(b0 + lp)))
    m, se = logit_fit(lp.reshape(-1, 1), y)
    out["estimated_intercept"] = float(b0)
    out["calibration_slope"] = [float(m.coef_[0, 0]), float(m.coef_[0, 0] - 1.96 * se[1]), float(m.coef_[0, 0] + 1.96 * se[1])]
    out["at_cut_0.45"] = at_cut(y, p, CUT)
    out["calibration_deciles"] = calibration_table(y, p)
    # cut-off that reproduces the paper's specificity (82%), which needs no intercept
    thr = np.quantile(lp[y == 0], 0.82)
    out["at_82pct_specificity"] = at_cut(y, lp, thr)
    return out, p


def refit_model(X, y, cols=PRED):
    m, se = logit_fit(X[cols].values, y)
    coef = m.coef_[0]
    ors = {c: [float(np.exp(b)), float(np.exp(b - 1.96 * s)), float(np.exp(b + 1.96 * s))] for c, b, s in zip(cols, coef, se[1:])}
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        mm = LogisticRegression(C=1e9, max_iter=5000).fit(X[cols].values[tr], y[tr])
        p[te] = mm.predict_proba(X[cols].values[te])[:, 1]
    return {"odds_ratios": ors, "cv_auc": auc_ci(y, p), "at_cut_0.45": at_cut(y, p, CUT),
            "at_82pct_specificity": at_cut(y, p, np.quantile(p[y == 0], 0.82)), "calibration_deciles": calibration_table(y, p)}, p


def describe(df, X):
    d = df.loc[X.index]
    dy = d.dysp0.dropna()
    return {"n": int(len(d)), "age_at_diagnosis_mean_sd": [float(d.age_dx.mean()), float(d.age_dx.std())],
            "age_at_entry_mean_sd": [float(d.Age.mean()), float(d.Age.std())],
            "male_pct": float(100 * d.male.mean()), "bulbar_pct": float(100 * d.bulbar_raw.mean()),
            "diagnosis_delay_y_median_iqr": [float(d.delay_y_raw.quantile(q)) for q in (0.5, 0.25, 0.75)],
            "fvc_mean_sd": [float(d.fvc0.mean()), float(d.fvc0.std())],
            "alsfrs_r_mean_sd": [float(d.frs0.mean()), float(d.frs0.std())],
            "dyspnoea_score_pct": {str(int(k)): float(100 * v) for k, v in dy.value_counts(normalize=True).sort_index(ascending=False).items()},
            "outcome_pct": float(100 * d.y.mean()), "events": int(d.y.sum()),
            "niv_pct": float(100 * d.ev_niv.mean()), "fvc_below_50_pct": float(100 * d.ev_fvc.mean()),
            "tracheostomy_pct": float(100 * d.ev_trach.mean()), "death_pct": float(100 * d.ev_death.mean()),
            "missing_pct": {k: float(100 * d[k].isna().mean()) for k in ["age_dx", "delay_y_raw", "bulbar_raw", "frs0", "dysp_raw"]}}


def evaluate(df, mode):
    X = design(df, mode)
    d = df.loc[X.index]
    y = d.y.values
    res = {"cohort": describe(df, X)}
    res["published_coefficients"], p_pub = published_model(X, y)
    res["refit_on_proact"], p_ref = refit_model(X, y)
    res["fvc_alone_auc"] = auc_ci(y, X.fvc_dec10.values)
    # the outcome contains "FVC below 50%" and FVC is a predictor: score the other components alone
    y2 = d.y_nofvc.values
    res["outcome_without_fvc_component"] = {"events": int(y2.sum()), "published_auc": auc_ci(y2, X[PRED].values @ BETA),
                                           "refit_cv_auc": refit_model(X, y2)[0]["cv_auc"], "fvc_alone_auc": auc_ci(y2, X.fvc_dec10.values)}
    y3 = d.y_death.values
    res["death_only"] = {"events": int(y3.sum()), "published_auc": auc_ci(y3, X[PRED].values @ BETA), "refit_cv_auc": refit_model(X, y3)[0]["cv_auc"]}
    # typical time to the event in flagged and unflagged patients (paper: 182 vs 381 days)
    te = d.t_event
    flag = p_pub >= CUT
    res["median_days_to_event"] = {"flagged": float(te[flag].median()), "not_flagged": float(te[~flag].median())}
    return res


def main(out):
    df, flow, vc_check = build()
    res = {"cohort_flow": flow, "fvc_recovery_check": vc_check,
           "paper": {"n": 7083, "outcome_pct": 35, "niv_pct": 5, "fvc_below_50_pct": 20, "death_pct": 16, "tracheostomy_pct": 0,
                     "auc_penn": [0.86, 0.84, 0.89], "auc_proact": [0.74, 0.72, 0.75],
                     "proact_at_cut_0.45": {"sensitivity": 0.53, "specificity": 0.82, "ppv": 0.62, "npv": 0.76},
                     "odds_ratios": PUB_OR, "death_auc_proact": [0.72, 0.71, 0.74]}}
    res["all_patients_before_predictor_filter"] = {"n": int(len(df)), "outcome_pct": float(100 * df.y.mean()),
                                                  "niv_pct": float(100 * df.ev_niv.mean()), "fvc_below_50_pct": float(100 * df.ev_fvc.mean()),
                                                  "tracheostomy_pct": float(100 * df.ev_trach.mean()), "death_pct": float(100 * df.ev_death.mean())}
    res["fvc_only"] = {"strict": evaluate(df, "strict"), "filled": evaluate(df, "filled")}
    d2, f2, _ = build(vc_sources=("FVC", "SVC"))
    res["fvc_and_svc"] = {"cohort_flow": f2, "strict": evaluate(d2, "strict"), "filled": evaluate(d2, "filled")}
    d3, _, _ = build(window=168)
    r = evaluate(d3, "filled")
    res["sensitivity_window_168_days"] = {"n": r["cohort"]["n"], "outcome_pct": r["cohort"]["outcome_pct"],
                                          "published_auc": r["published_coefficients"]["auc"], "refit_cv_auc": r["refit_on_proact"]["cv_auc"]}
    json.dump(res, open(out, "w"), indent=1)

    for src, mode in [(s, m) for s in ("fvc_only", "fvc_and_svc") for m in ("strict", "filled")]:
        r = res[src][mode]; c = r["cohort"]
        print(f"\n== {src} / {mode}: n={c['n']}, outcome {c['outcome_pct']:.1f}% (NIV {c['niv_pct']:.1f}, FVC<50 {c['fvc_below_50_pct']:.1f}, "
              f"trach {c['tracheostomy_pct']:.1f}, death {c['death_pct']:.1f})")
        print("   published ORs  AUC %.3f (%.3f-%.3f), slope %.2f" % (*r["published_coefficients"]["auc"], r["published_coefficients"]["calibration_slope"][0]))
        print("   refit, 5-fold  AUC %.3f (%.3f-%.3f)" % tuple(r["refit_on_proact"]["cv_auc"]))
        print("   FVC alone      AUC %.3f" % r["fvc_alone_auc"][0])
        print("   at 0.45:", {k: round(v, 2) for k, v in r["published_coefficients"]["at_cut_0.45"].items()})
        print("   without FVC component: published %.3f, refit %.3f, FVC alone %.3f" % (
            r["outcome_without_fvc_component"]["published_auc"][0], r["outcome_without_fvc_component"]["refit_cv_auc"][0], r["outcome_without_fvc_component"]["fvc_alone_auc"][0]))
        print("   death only: published %.3f, refit %.3f" % (r["death_only"]["published_auc"][0], r["death_only"]["refit_cv_auc"][0]))
        print("   refit ORs:", {k: round(v[0], 2) for k, v in r["refit_on_proact"]["odds_ratios"].items()})
    print("\nflow:", flow, "\nflow pooled:", f2)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_paper3.json"))
