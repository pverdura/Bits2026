"""Does a more flexible model beat the simple formula?

Same cohort, landmarks, 5-fold patient split and scoring as proposed_models.py. Compares, for each outcome:
  - linear:  the proposed DiscreteCR (multinomial logistic regression, spline in month)
  - boosted: gradient-boosted trees (XGBoost, multi-class softmax) on the same person-month data:
             each month -> event / death / neither. Missing values handled natively (no imputation), month and
             landmark are ordinary inputs, so the trees can find curves and interactions the formula cannot.
on two input sets: the full proposed inputs and the simpler set suggested by the remove-one-input test.
Boosting rounds are chosen by early stopping on 20% of the training patients (never the test fold).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import sys, json, warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from alsneed import cohort as P
from alsneed.model import HMAX, crossing
from alsneed.flexible import XGB, expand, Boosted

warnings.filterwarnings("ignore")
SIMPLE = {"tube": ["bul12", "vc", "bul_pace", "w_loss"],
          "niv": ["breath", "vc", "vc_pace", "frs_pace"]}


def within(Y, F1, k=6):
    t, s = Y.time.values, Y.status.values; obs = s == 1
    cond = crossing(F1 / np.maximum(F1[:, -1:], 1e-9), 0.5)
    return float(100 * (np.abs(cond[obs] - t[obs]) <= k).mean())


def run(T, ev, outcome):
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, ev, L, outcome); X = P.features(T, y.index, L); X["landmark"] = L; rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
    folds = list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))
    res = {}
    for set_name, cols in [("proposed", P.SETS[outcome]["proposed"]), ("simple", SIMPLE[outcome])]:
        for kind in ["linear", "boosted"]:
            F1 = np.zeros((len(Y), HMAX)); rounds = []
            for tr, te in folds:
                if kind == "linear":
                    m = P.Model(cols).fit(X.iloc[tr], Y.iloc[tr])
                else:
                    m = Boosted(cols).fit(X.iloc[tr], Y.iloc[tr], pid[tr]); rounds.append(m.rounds)
                F1[te] = m.cif(X.iloc[te])
            r = P.scores(Y, F1)
            lm = X.landmark.values
            r["auroc_12m_by_landmark"] = {str(L): P.scores(Y[lm == L], F1[lm == L])["auroc_12m"] for L in P.LANDMARKS}
            r["pct_month_within_6"] = within(Y, F1)
            if rounds:
                r["boosting_rounds"] = rounds
            res[f"{set_name}/{kind}"] = r
            print(f"  {outcome:4s} {set_name:8s} {kind:7s} AUROC6 {r['auroc_6m']:.3f} AUROC12 {r['auroc_12m']:.3f} "
                  f"C {r['c_index']:.3f} cal12 {r['calibration_error_12m']:.3f} pred12 {r['predicted_12m']:.3f} "
                  f"obs12 {r['observed_12m']:.3f} month±6 {r['pct_month_within_6']:.1f}% "
                  f"byLM {[round(v, 3) for v in r['auroc_12m_by_landmark'].values()]} {rounds or ''}", flush=True)
    return res


def main(out):
    T = P.load_all(); ev = P.event_times(T)
    res = {o: run(T, ev, o) for o in ["tube", "niv"]}
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_flexible.json"))
