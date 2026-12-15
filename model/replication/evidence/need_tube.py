"""Predict the NEED for a feeding tube instead of its start.

Need = first time any of these is seen:
  - weight loss >= WL% from the first recorded weight (5% and 10% both run)
  - BMI below 18.5
  - swallowing (ALSFRS question 3) at 2 or lower: "dietary consistency changes"
  - tube already started (Q3 <= 1, question 5b answered, or a recorded tube placement)
Lung capacity below 50% is NOT a sign of need here: for the tube it is a safety threshold for the procedure.
Design as the other models: landmarks 0, 3, 6, 9, 12 months; 5-fold patient split; death competing; no age (every
patient kept), no medication. Follow-up ends at the later of the last ALSFRS visit and the last weight.
Accuracy: naive and censoring-weighted (censoring.py). Input sets:
  base            speech + saliva, lung test, speed since symptoms, recent speed, weight trend (= current tube model)
  + weight status base + % weight lost so far + BMI
  + question 3    the above + swallowing score today (3 or 4 by construction)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from alsneed import data as C
from alsneed import cohort as P
from alsneed.model import HMAX, aj_cif
from alsneed import censoring as CS
from alsneed.tube import M, BASE, SETS, weights_table, need_times, extra_features

warnings.filterwarnings("ignore")


def run(T, ev, w, wl):
    e, g, first = need_times(T, ev, w, wl)
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, e, L, "tube")
        X = P.features(T, y.index, L); X = extra_features(T, w, X, y.index, L); X["landmark"] = L
        rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
    t, s = Y.time.values, Y.status.values
    # descriptive (all patients with any follow-up)
    reached = first.notna()
    tube_after = (g.tube - g[["weight_loss", "bmi_low", "swallow_q3"]].min(axis=1)) / M
    res = {"weight_loss_cut_pct": wl, "patients": int(pd.Series(pid).nunique()), "rows": int(len(Y)),
           "need_events": int((s == 1).sum()), "deaths_first": int((s == 2).sum()),
           "observed_need_12m": float(aj_cif(t, s, 12)),
           "first_sign_all_patients": first[reached].value_counts().to_dict(),
           "tube_starters_with_earlier_sign": int((tube_after > 0).sum()),
           "tube_starters": int(g.tube.notna().sum()),
           "months_sign_to_tube_median": float(tube_after[tube_after > 0].median()),
           "months_sign_to_tube_quartiles": [float(tube_after[tube_after > 0].quantile(q)) for q in (0.25, 0.75)],
           "models": {}}
    print(f"\n== tube need, weight loss >= {wl}%: {res['patients']} patients, {res['rows']} rows, "
          f"{res['need_events']} need events, {res['deaths_first']} deaths first, observed need by 12 m "
          f"{100 * res['observed_need_12m']:.0f}%")
    print("   first sign:", res["first_sign_all_patients"], "| tube starters", res["tube_starters"],
          "with an earlier sign", res["tube_starters_with_earlier_sign"],
          f"| sign -> tube median {res['months_sign_to_tube_median']:.1f} m, IQR "
          f"{[round(v, 1) for v in res['months_sign_to_tube_quartiles']]}")
    folds = list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))
    Gc = None
    for name, cols in SETS.items():
        F1 = np.zeros((len(Y), HMAX))
        for tr, te in folds:
            F1[te] = P.Model(cols).fit(X.iloc[tr], Y.iloc[tr]).cif(X.iloc[te])
        if Gc is None:
            Gc, _, _ = CS.G_cov(T, Y, X, pid, BASE)
        q = P.scores(Y, F1)
        r = {"naive": {"auroc_6m": q["auroc_6m"], "auroc_12m": q["auroc_12m"]},
             "weighted": {"auroc_6m": CS.auroc_ipcw(Y, F1[:, 5], 6, Gc), "auroc_12m": CS.auroc_ipcw(Y, F1[:, 11], 12, Gc),
                          "c_index_12m": CS.cindex_ipcw(Y, F1[:, 11], Gc)},
             "calibration_error_12m": q["calibration_error_12m"], "predicted_12m": q["predicted_12m"],
             "observed_12m": q["observed_12m"],
             "auroc_12m_by_landmark": {str(L): P.scores(Y[X.landmark.values == L], F1[X.landmark.values == L])["auroc_12m"]
                                       for L in P.LANDMARKS}}
        res["models"][name] = r
        print(f"   {name:16s} weighted AUROC6 {r['weighted']['auroc_6m']:.3f} AUROC12 {r['weighted']['auroc_12m']:.3f} "
              f"C {r['weighted']['c_index_12m']:.3f} | naive AUROC12 {r['naive']['auroc_12m']:.3f} | cal12 "
              f"{r['calibration_error_12m']:.3f} pred/obs12 {r['predicted_12m']:.2f}/{r['observed_12m']:.2f} | by visit "
              f"{[round(v, 3) for v in r['auroc_12m_by_landmark'].values()]}", flush=True)
    return res


def main(out):
    T = P.load_all()
    s = T["static"].copy(); s["Age"] = s.Age.fillna(-1.0); T["static"] = s      # age never an input: keep everyone
    ev = P.event_times(T)
    w = weights_table(T)
    res = {f"weight_loss_{wl}": run(T, ev, w, wl) for wl in [5, 10]}
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_need_tube.json"))
