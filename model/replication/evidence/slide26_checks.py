"""Slide 26 checks ("fuites d'informació") on the need models.

1. Time zero: every model so far had "months since trial entry" (the landmark) as an input. A clinic has no trial
   entry. Compare: trial clock (as before) / months since first symptoms at the visit / no clock.
2. The answer among the inputs: each need model uses the measurement that defines its event (weight for tube need,
   lung test for NIV need). Refit without those inputs (with the symptom clock).
Models: tube need = weight loss >= 10%; NIV need = lung test < 50%, patients already on NIV excluded.
No age, no medication; 5-fold patient split; death competing; censoring-weighted accuracy.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from alsneed import cohort as P
from alsneed.model import HMAX, aj_cif, DiscreteCR
from alsneed import censoring as CS
from alsneed import tube as NT
from alsneed import niv as N
from alsneed.final import M, TUBE, TUBE_OWN, NIV, NIV_OWN, ClockModel, add_clock

warnings.filterwarnings("ignore")


def evaluate(T, Y, X, pid, runs, label, gcols):
    Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
    t, s = Y.time.values, Y.status.values
    print(f"\n== {label}: {pd.Series(pid).nunique()} patients, {len(Y)} rows, {(s == 1).sum()} events; "
          f"symptom start unknown in {100 * X.since_onset.isna().mean():.0f}% of rows", flush=True)
    folds = list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))
    Gc, _, _ = CS.G_cov(T, Y, X, pid, gcols)
    out = {"patients": int(pd.Series(pid).nunique()), "rows": int(len(Y)), "events": int((s == 1).sum()), "models": {}}
    lm = X.landmark.values
    for name, (cols, clock) in runs.items():
        F1 = np.zeros((len(Y), HMAX))
        for tr, te in folds:
            F1[te] = ClockModel(cols, clock).fit(X.iloc[tr], Y.iloc[tr]).cif(X.iloc[te])
        q = P.scores(Y, F1)
        r = {"inputs": cols, "clock": clock,
             "auroc_6m": CS.auroc_ipcw(Y, F1[:, 5], 6, Gc), "auroc_12m": CS.auroc_ipcw(Y, F1[:, 11], 12, Gc),
             "c_index_12m": CS.cindex_ipcw(Y, F1[:, 11], Gc), "calibration_error_12m": q["calibration_error_12m"],
             "predicted_12m": q["predicted_12m"], "observed_12m": q["observed_12m"],
             "auroc_12m_by_visit": {str(L): P.scores(Y[lm == L], F1[lm == L])["auroc_12m"] for L in P.LANDMARKS}}
        out["models"][name] = r
        print(f"   {name:42s} AUROC6 {r['auroc_6m']:.3f} AUROC12 {r['auroc_12m']:.3f} C {r['c_index_12m']:.3f} | "
              f"cal12 {r['calibration_error_12m']:.3f} pred/obs12 {r['predicted_12m']:.2f}/{r['observed_12m']:.2f} | by visit "
              f"{[round(v, 3) for v in r['auroc_12m_by_visit'].values()]}", flush=True)
    return out


def main(out):
    T = P.load_all()
    s = T["static"].copy(); s["Age"] = s.Age.fillna(-1.0); T["static"] = s
    ev = P.event_times(T)
    res = {}

    # tube need: weight loss >= 10%
    w = NT.weights_table(T)
    e = ev.copy()
    e["tube_t"] = w[w.lost_pct >= 10].groupby("subject_id").t.min().reindex(ev.index)
    e["last_visit"] = w.groupby("subject_id").t.max().reindex(ev.index)
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, e, L, "tube")
        X = P.features(T, y.index, L); X = NT.extra_features(T, w, X, y.index, L); X = add_clock(T, X, y.index, L)
        X["landmark"] = L; rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    no_own = [c for c in TUBE if c not in TUBE_OWN]
    res["tube need"] = evaluate(T, Y, X, pid, {
        "trial clock (as before)": (TUBE, "landmark"),
        "months since first symptoms": (TUBE, "since_onset"),
        "no clock": (TUBE, None),
        "symptom clock, without weight inputs": (no_own, "since_onset"),
    }, "tube need = weight loss >= 10%", TUBE)

    # NIV need: lung test < 50%, patients already on NIV excluded
    T2 = N.add_r2(dict(T)); ev2 = P.event_times(T2); vc = T2["vc"]
    e = ev2.copy()
    e["niv_t"] = vc[vc.vc < N.FVC_CUT].groupby("subject_id").t.min().reindex(ev2.index)
    e["last_r3"] = vc.groupby("subject_id").t.max().reindex(ev2.index).where(ev2.last_r3.notna())
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T2, e, L, "niv")
        hi = 7 if L == 0 else L * M + 7
        y = y[~(ev2.niv_t.reindex(y.index) <= hi).values]
        X = P.features(T2, y.index, L); X = add_clock(T2, X, y.index, L); X["landmark"] = L
        rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    no_own = [c for c in NIV if c not in NIV_OWN]
    res["niv need"] = evaluate(T2, Y, X, pid, {
        "trial clock (as before)": (NIV, "landmark"),
        "months since first symptoms": (NIV, "since_onset"),
        "no clock": (NIV, None),
        "symptom clock, without lung test inputs": (no_own, "since_onset"),
    }, "NIV need = lung test < 50% (on NIV excluded)", NIV)
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_slide26_checks.json"))
