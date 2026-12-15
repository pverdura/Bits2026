"""Simplest need events, one objective marker each:
  tube need = first weight >= 5% (and, separately, >= 10%) below the first recorded weight
  NIV need  = first lung test (FVC/SVC % of expected) below 50%
Follow-up ends at the last weight (tube) or the last lung test (NIV), since only those can show the event.
NIV keeps revised-scale patients (breathlessness input), as before. No age, no medication; 5-fold patient split;
death competing; censoring-weighted accuracy (censoring.py).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from alsneed import cohort as P
from alsneed.model import HMAX, aj_cif
from alsneed import censoring as CS
from alsneed import tube as NT
from alsneed import niv as N

warnings.filterwarnings("ignore")
M = P.M
NIV_COLS = ["vc", "breath", "vc_pace", "vc_slope", "frs_pace", "frs_slope"]


def evaluate(T, Y, X, pid, sets, label):
    t, s = Y.time.values, Y.status.values
    print(f"\n== {label}: {pd.Series(pid).nunique()} patients, {len(Y)} rows, {(s == 1).sum()} events, "
          f"{(s == 2).sum()} deaths first, observed by 12 m {100 * aj_cif(t, s, 12):.0f}%")
    folds = list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))
    Gc, _, _ = CS.G_cov(T, Y, X, pid, list(sets.values())[0])
    out = {"patients": int(pd.Series(pid).nunique()), "rows": int(len(Y)), "events": int((s == 1).sum()),
           "observed_12m": float(aj_cif(t, s, 12)), "models": {}}
    for name, cols in sets.items():
        F1 = np.zeros((len(Y), HMAX))
        for tr, te in folds:
            F1[te] = P.Model(cols).fit(X.iloc[tr], Y.iloc[tr]).cif(X.iloc[te])
        q = P.scores(Y, F1)
        r = {"auroc_6m": CS.auroc_ipcw(Y, F1[:, 5], 6, Gc), "auroc_12m": CS.auroc_ipcw(Y, F1[:, 11], 12, Gc),
             "c_index_12m": CS.cindex_ipcw(Y, F1[:, 11], Gc), "calibration_error_12m": q["calibration_error_12m"],
             "predicted_12m": q["predicted_12m"], "observed_12m": q["observed_12m"],
             "auroc_12m_by_landmark": {str(L): P.scores(Y[X.landmark.values == L], F1[X.landmark.values == L])["auroc_12m"]
                                       for L in P.LANDMARKS}}
        out["models"][name] = r
        print(f"   {name:16s} weighted AUROC6 {r['auroc_6m']:.3f} AUROC12 {r['auroc_12m']:.3f} C {r['c_index_12m']:.3f} | "
              f"cal12 {r['calibration_error_12m']:.3f} pred/obs12 {r['predicted_12m']:.2f}/{r['observed_12m']:.2f} | by visit "
              f"{[round(v, 3) for v in r['auroc_12m_by_landmark'].values()]}", flush=True)
    return out


def main(out):
    T = P.load_all()
    s = T["static"].copy(); s["Age"] = s.Age.fillna(-1.0); T["static"] = s
    ev = P.event_times(T)
    res = {}

    # tube: weight loss only (5% and 10%)
    w = NT.weights_table(T)
    for wl in [5, 10]:
        e = ev.copy()
        e["tube_t"] = w[w.lost_pct >= wl].groupby("subject_id").t.min().reindex(ev.index)
        e["last_visit"] = w.groupby("subject_id").t.max().reindex(ev.index)
        rows = []
        for L in P.LANDMARKS:
            y, _ = P.cohort(T, e, L, "tube")
            X = P.features(T, y.index, L); X = NT.extra_features(T, w, X, y.index, L); X["landmark"] = L
            rows.append((y, X))
        Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
        res[f"tube: weight loss >= {wl}%"] = evaluate(T, Y.reset_index(drop=True), X.reset_index(drop=True), pid,
                                                       NT.SETS, f"tube need = weight loss >= {wl}% only")

    # NIV: lung test below 50% only
    T2 = N.add_r2(dict(T)); ev2 = P.event_times(T2); vc = T2["vc"]
    e = ev2.copy()
    e["niv_t"] = vc[vc.vc < N.FVC_CUT].groupby("subject_id").t.min().reindex(ev2.index)
    e["last_r3"] = vc.groupby("subject_id").t.max().reindex(ev2.index).where(ev2.last_r3.notna())
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T2, e, L, "niv"); X = P.features(T2, y.index, L); X["landmark"] = L; rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    res["niv: lung test < 50%"] = evaluate(T2, Y.reset_index(drop=True), X.reset_index(drop=True), pid,
                                            {"need inputs": NIV_COLS}, "NIV need = lung test below 50% only")
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_need_simple_events.json"))
