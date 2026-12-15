"""Proposed models: time to feeding tube and time to NIV in ALS, on PRO-ACT (see reports/proposal.html).

Two simple discrete-time competing-risks models (monthly hazards of the event and of death, multinomial
logistic regression with a spline in month; DiscreteCR from paper4_lizio.py), applied at every visit
(landmarks at months 0, 3, 6, 9, 12 after trial start) with only the data available by then.

Events (first visit where seen):
  feeding tube = ALSFRS question 3 <= 1, or question 5b answered, or an adverse-event record of tube insertion
  NIV          = ALSFRS-R question 12 (R3, respiratory insufficiency) <= 3; revised-scale patients only
Death is a competing event for both (a death up to 90 days after the last visit still counts).

Inputs (questions that define an event are never inputs to that event's model):
  tube: age, speech + saliva (Q1+Q2), lung capacity | speech/saliva decline, weight trend | medication
  NIV:  age, lung capacity, breathlessness (R1 dyspnoea + R2 orthopnoea) | lung decline, ALSFRS-R decline | medication
  Decline, two separate inputs: "pace" = (best score - current score) / months since symptom onset (works from one
  visit), and "slope" = change per month over the last 6 months (needs >= 2 visits at least 45 days apart). Medication: riluzole, edaravone, trial drug vs placebo.
  Missing values: training-fold median + a missing flag.

Comparisons: snapshot inputs only; Lizio's published AF-PM formula (tube); a tube variant with question 3 back in
(Lizio's full bulbar subscore). Messy-data test: models trained on full data, test patients' inputs degraded
(one visit only, visits >= 90 days apart, half the lung tests or weights hidden, 30% of onset dates unknown).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from lifelines.utils import concordance_index
from alsneed import data as C
from alsneed.model import DiscreteCR, aj_cif, auroc_cr, calibration, crossing, HMAX, AF
from alsneed.cohort import SEED, M, LANDMARKS, SNAP, LAST, MIN_SPAN, DEATH_GRACE, MEDS, SETS, PACES, FLAGGED, CLIP, load_alsfrs_items, tube_ae, load_meds, load_all, event_times, cohort, _slope, _latest, features, Model, scores

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------- degradations for the messy-data test
def degrade(T, how, rng):
    T = dict(T)
    if how in ("half_no_lung", "all_messy"):
        pid = T["vc"].subject_id.unique()
        drop = rng.choice(pid, len(pid) // 2, replace=False)
        T["vc"] = T["vc"][~T["vc"].subject_id.isin(drop)]
    if how in ("half_no_weight", "all_messy"):
        pid = T["w"].subject_id.unique()
        drop = rng.choice(pid, len(pid) // 2, replace=False)
        T["w"] = T["w"][~T["w"].subject_id.isin(drop)]
    if how in ("onset_30pct_unknown", "all_messy"):
        s = T["static"].copy()
        pid = s.index[s.onset_delta.notna()]
        drop = rng.choice(pid, int(0.3 * len(pid)), replace=False)
        s.loc[drop, "onset_delta"] = np.nan
        T["static"] = s
    return T


def thin(df, gap, hi):
    """Visits up to the landmark (day hi), keeping only visits at least `gap` days apart,
    counting back from the last visit before the landmark."""
    df = df[df.t <= hi].sort_values(["subject_id", "t"], ascending=[True, False])
    keep = np.zeros(len(df), bool)
    sid, t = df.subject_id.values, df.t.values
    last_id, last_t = None, None
    for i in range(len(df)):
        if sid[i] != last_id:
            keep[i] = True; last_id, last_t = sid[i], t[i]
        elif last_t - t[i] >= gap:
            keep[i] = True; last_t = t[i]
    return df[keep].sort_values(["subject_id", "t"])


def one_visit(T, ids, L):
    """Only the visit used at the landmark: no history, so decline comes from the onset date."""
    Ld = L * M
    hi = 7 if L == 0 else Ld + 7
    T = dict(T)
    a = T["alsfrs"]
    last = a[(a.t > hi - 7 - SNAP) & (a.t <= hi)].sort_values("t").drop_duplicates("subject_id", keep="last")
    T["alsfrs"] = last
    for k in ("vc", "w"):
        x = T[k]
        T[k] = x[(x.t > hi - LAST) & (x.t <= hi)].sort_values("t").drop_duplicates("subject_id", keep="last")
    return features(T, ids, L)


def timing(y, F1, train_event_times):
    t, s = y.time.values, y.status.values
    obs = s == 1
    m30 = crossing(F1, 0.30)
    cond = crossing(F1 / np.maximum(F1[:, -1:], 1e-9), 0.5)
    const = float(np.median(train_event_times))
    return {"pct_reaching_30pct_within_24m": float(100 * np.isfinite(m30).mean()),
            "median_abs_error_conditional_months": float(np.median(np.abs(cond[obs] - t[obs]))),
            "median_abs_error_same_guess_months": float(np.median(np.abs(const - t[obs]))),
            "spearman_vs_observed": float(pd.Series(cond[obs]).corr(pd.Series(t[obs]), method="spearman"))}


def ablation(X, Y, folds, pid, outcome, full_pred, n_boot=300):
    """Refit the proposed model without each input (and without all medication); paired patient-level bootstrap
    of the change in AUROC at 12 months and C-index."""
    cols = SETS[outcome]["proposed"]
    drops = {c: [c] for c in cols}
    drops["all medication"] = MEDS
    t, s = Y.time.values, Y.status.values
    rng = np.random.default_rng(SEED)
    upid = pd.unique(pid)
    rows_of = pd.Series(np.arange(len(pid))).groupby(pid).apply(np.array)
    boots = [np.concatenate(rows_of.loc[rng.choice(upid, len(upid))].values) for _ in range(n_boot)]
    def a12(F, idx):
        return auroc_cr(t[idx], s[idx], F[idx, 11], 12)
    base = scores(Y, full_pred)
    out = {}
    for name, dc in drops.items():
        keep = [c for c in cols if c not in dc]
        F1 = np.zeros((len(Y), HMAX))
        for tr, te in folds:
            F1[te] = Model(keep).fit(X.iloc[tr], Y.iloc[tr]).cif(X.iloc[te])
        r = scores(Y, F1)
        diffs = np.array([a12(full_pred, i) - a12(F1, i) for i in boots])
        out[name] = {"auroc_6m": r["auroc_6m"], "auroc_12m": r["auroc_12m"], "c_index": r["c_index"],
                     "calibration_error_12m": r["calibration_error_12m"],
                     "auroc_12m_loss": base["auroc_12m"] - r["auroc_12m"],
                     "auroc_12m_loss_ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                     "c_index_loss": base["c_index"] - r["c_index"]}
    return out


def per_landmark(D, F1):
    return {str(L): scores(D[D.landmark == L], F1[(D.landmark == L).values]) for L in LANDMARKS}


def run_outcome(T, ev, outcome, messy=True):
    rows, flows = [], {}
    for L in LANDMARKS:
        y, f = cohort(T, ev, L, outcome)
        X = features(T, y.index, L)
        X["landmark"] = L
        rows.append((y, X)); flows[str(L)] = f
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows])
    pid = Y.index.values
    Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
    res = {"flow": flows, "n_rows": int(len(Y)), "patients": int(pd.Series(pid).nunique()),
           "missing_pct": {c: float(100 * X[c].isna().mean()) for c in ["vc", "breath"] + PACES},
           "models": {}}
    folds = list(GroupKFold(5, shuffle=True, random_state=SEED).split(X, groups=pid))
    preds, fitted = {}, {}
    for name, cols in SETS[outcome].items():
        F1 = np.zeros((len(Y), HMAX))
        ms = []
        for tr, te in folds:
            m = Model(cols).fit(X.iloc[tr], Y.iloc[tr])
            F1[te] = m.cif(X.iloc[te]); ms.append(m)
        preds[name], fitted[name] = F1, ms
        r = scores(Y, F1)
        r["per_landmark"] = per_landmark(Y, F1)
        r["timing"] = timing(Y, F1, Y.time.values[Y.status.values == 1])
        res["models"][name] = r
    res["ablation"] = ablation(X, Y, folds, pid, outcome, preds["proposed"])
    # same curve for everyone
    t, s = Y.time.values, Y.status.values
    res["same_curve_for_everyone"] = {"cif_6m": aj_cif(t, s, 6), "cif_12m": aj_cif(t, s, 12)}
    # Lizio's published formula (tube, rows with all its inputs)
    if outcome == "tube":
        k = X.lizio_lp.notna().values
        p = 1 / (1 + np.exp(-X.lizio_lp.values[k]))
        yk = Y[k]
        res["lizio_published"] = {"n": int(k.sum()), "auroc_6m": auroc_cr(yk.time.values, yk.status.values, p, 6),
                                  "auroc_12m": auroc_cr(yk.time.values, yk.status.values, p, 12),
                                  "same_rows_proposed": scores(yk, preds["proposed"][k]),
                                  "same_rows_snapshot": scores(yk, preds["snapshot"][k])}
    # effects (full-data fit, per SD; positive = event sooner)
    m = Model(SETS[outcome]["proposed"]).fit(X, Y)
    cls = list(m.m.m.classes_)
    res["effects_per_sd"] = {c: {"event": float(m.m.m.coef_[cls.index(1), i]), "death": float(m.m.m.coef_[cls.index(2), i])}
                             for i, c in enumerate(m.feat) if not c.endswith("_missing")}
    # messy-data test: models trained on full data, inputs of the test fold degraded
    if messy:
        rng = np.random.default_rng(SEED)
        res["messy"] = {}
        for how in ["one_visit", "sparse", "half_no_lung", "half_no_weight", "onset_30pct_unknown", "all_messy"]:
            Td = degrade(T, how, rng) if how != "one_visit" else T
            Xd = []
            for L in LANDMARKS:
                ids = rows[LANDMARKS.index(L)][0].index
                if how == "one_visit":
                    Xl = one_visit(T, ids, L)
                else:
                    Tl = Td
                    if how in ("sparse", "all_messy"):
                        hi = 7 if L == 0 else L * M + 7
                        Tl = dict(Td, **{k: thin(Td[k], 90, hi) for k in ("alsfrs", "vc", "w")})
                    Xl = features(Tl, ids, L)
                Xl["landmark"] = L
                Xd.append(Xl)
            Xd = pd.concat(Xd).reset_index(drop=True)
            out = {}
            for name in ["snapshot", "proposed"]:
                F1 = np.zeros((len(Y), HMAX))
                for (tr, te), m in zip(folds, fitted[name]):
                    F1[te] = m.cif(Xd.iloc[te])
                out[name] = scores(Y, F1)
            out["missing_pct"] = {c: float(100 * Xd[c].isna().mean()) for c in ["vc"] + PACES}
            res["messy"][how] = out
    return res


def main(out):
    T = load_all()
    ev = event_times(T)
    res = {}
    for outcome in ["tube", "niv"]:
        res[outcome] = run_outcome(T, ev, outcome)
    json.dump(res, open(out, "w"), indent=1, default=float)

    for outcome in ["tube", "niv"]:
        r = res[outcome]
        print(f"\n===== {outcome.upper()}: {r['patients']} patients, {r['n_rows']} landmark rows")
        print("  flow at landmark 0:", r["flow"]["0"])
        print("  missing %:", {k: round(v, 1) for k, v in r["missing_pct"].items()})
        for name, q in r["models"].items():
            print(f"  {name:18s} n={q['n']} ev={q['events']}  AUROC6 {q['auroc_6m']:.3f} AUROC12 {q['auroc_12m']:.3f} C {q['c_index']:.3f} "
                  f"cal6 {q['calibration_error_6m']:.3f} cal12 {q['calibration_error_12m']:.3f} | pred12 {q['predicted_12m']:.3f} obs12 {q['observed_12m']:.3f}")
            print("      timing:", {k: round(v, 2) for k, v in q["timing"].items()})
            print("      by landmark AUROC12:", {L: round(v["auroc_12m"], 3) for L, v in q["per_landmark"].items()},
                  " events:", {L: v["events"] for L, v in q["per_landmark"].items()})
        if "lizio_published" in r:
            z = r["lizio_published"]
            print(f"  Lizio published (n={z['n']}): AUROC6 {z['auroc_6m']:.3f} AUROC12 {z['auroc_12m']:.3f} | same rows: proposed "
                  f"{z['same_rows_proposed']['auroc_6m']:.3f}/{z['same_rows_proposed']['auroc_12m']:.3f}, snapshot "
                  f"{z['same_rows_snapshot']['auroc_6m']:.3f}/{z['same_rows_snapshot']['auroc_12m']:.3f}")
        print("  effects per SD (event / death):", {k: (round(v["event"], 2), round(v["death"], 2)) for k, v in r["effects_per_sd"].items()})
        print("  ablation (AUROC12 lost when removed, 95% CI):")
        for k, v in r["ablation"].items():
            print(f"     - {k:16s} {v['auroc_12m_loss']:+.4f} ({v['auroc_12m_loss_ci'][0]:+.4f} to {v['auroc_12m_loss_ci'][1]:+.4f})  C lost {v['c_index_loss']:+.4f}  cal12 {v['calibration_error_12m']:.3f}")
        for how, q in r["messy"].items():
            print(f"  messy {how:20s} proposed AUROC12 {q['proposed']['auroc_12m']:.3f} cal12 {q['proposed']['calibration_error_12m']:.3f} | "
                  f"snapshot AUROC12 {q['snapshot']['auroc_12m']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_proposed.json"))
