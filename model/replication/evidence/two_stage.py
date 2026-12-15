"""Two steps: (1) will the event happen? (Lizio-style inputs), then (2) given that it happens, in which month?

Step 2 is trained only on landmark rows with an observed event (status 1) and tested on events from unseen patients
(same landmarks and 5-fold patient split as proposed_models.py). This is the "oracle" setting: we assume we already
know the event will happen and only ask when.

Month models (target = months from the landmark visit to the event):
  same_guess      median month of training events, for everyone
  cr_model        the proposed competing-risks model's own month (median of its event curve), for reference
  linear          median (quantile) regression on step-1 inputs
  linear+speed    the same plus speed inputs
  boosted+speed   gradient-boosted trees (absolute error) on step-1 inputs + speed
Tube step-1 inputs are Lizio's as published (question 3 included); a variant without question 3 is also run.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import sys, json, warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler
from alsneed import cohort as P
from alsneed.model import HMAX, crossing

warnings.filterwarnings("ignore")
INPUTS = {  # (step-1 inputs, speed inputs)
    "tube (Lizio, with Q3)": ("tube", ["age", "bul3", "vc"], ["bul3_pace", "bul3_slope", "w_loss", "vc_pace"]),
    "tube (no Q3)": ("tube", ["age", "bul12", "vc"], ["bul_pace", "bul_slope", "w_loss", "vc_pace"]),
    "niv": ("niv", ["age", "vc", "breath"], ["vc_pace", "vc_slope", "frs_pace", "frs_slope"]),
}
XGB = dict(objective="reg:absoluteerror", max_depth=3, eta=0.03, subsample=0.8, colsample_bytree=0.8,
           min_child_weight=30, nthread=8, seed=P.SEED, tree_method="hist")


class Linear:
    def __init__(self, cols): self.cols = cols

    def prep(self, X, fit=False):
        Z = X[self.cols + ["landmark"]].copy()
        if fit:
            self.lo, self.hi = Z.quantile(0.01), Z.quantile(0.99); self.med = Z.median()
            self.miss = [c for c in self.cols if Z[c].isna().any()]
        Z = Z.clip(self.lo, self.hi, axis=1)
        for c in self.miss:
            Z[c + "_missing"] = Z[c].isna().astype(float)
        Z = Z.fillna(self.med).values
        if fit:
            self.sc = StandardScaler().fit(Z)
        return self.sc.transform(Z)

    def fit(self, X, t):
        self.m = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(self.prep(X, True), t); return self

    def predict(self, X): return np.clip(self.m.predict(self.prep(X)), 0, HMAX)


class Boosted:
    def __init__(self, cols): self.cols = cols + ["landmark"]

    def fit(self, X, t):
        self.m = xgb.train(XGB, xgb.DMatrix(X[self.cols].values, label=t), 300); return self

    def predict(self, X): return np.clip(self.m.predict(xgb.DMatrix(X[self.cols].values)), 0, HMAX)


def summary(err):
    a = np.abs(err)
    return {"within_3": float(100 * (a <= 3).mean()), "within_6": float(100 * (a <= 6).mean()),
            "median_abs_error": float(np.median(a)), "mean_signed_error": float(np.mean(err))}


def run(T, ev, label, outcome, base, speed):
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, ev, L, outcome); X = P.features(T, y.index, L); X["landmark"] = L; rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
    folds = list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))
    obs = (Y.status == 1).values; t = Y.time.values
    pred = {k: np.full(len(Y), np.nan) for k in ["same_guess", "cr_model", "linear", "linear+speed", "boosted+speed"]}
    step1 = np.zeros((len(Y), HMAX))
    for tr, te in folds:
        # step 1: will it happen (competing-risks model on step-1 inputs)
        m1 = P.Model(base).fit(X.iloc[tr], Y.iloc[tr]); step1[te] = m1.cif(X.iloc[te])
        pred["cr_model"][te] = crossing(step1[te] / np.maximum(step1[te][:, -1:], 1e-9), 0.5)
        # step 2: when, trained on events only
        e_tr = tr[obs[tr]]
        pred["same_guess"][te] = np.median(t[e_tr])
        pred["linear"][te] = Linear(base).fit(X.iloc[e_tr], t[e_tr]).predict(X.iloc[te])
        pred["linear+speed"][te] = Linear(base + speed).fit(X.iloc[e_tr], t[e_tr]).predict(X.iloc[te])
        pred["boosted+speed"][te] = Boosted(base + speed).fit(X.iloc[e_tr], t[e_tr]).predict(X.iloc[te])
    s1 = P.scores(Y, step1)
    res = {"events": int(obs.sum()), "rows": int(len(Y)),
           "event_month_quartiles": [float(np.percentile(t[obs], q)) for q in (25, 50, 75)],
           "step1_auroc_6m": s1["auroc_6m"], "step1_auroc_12m": s1["auroc_12m"], "month": {}}
    print(f"\n== {label}: step 1 AUROC 6m {s1['auroc_6m']:.3f}, 12m {s1['auroc_12m']:.3f} | {obs.sum()} events, "
          f"event month quartiles {[round(v, 1) for v in res['event_month_quartiles']]}")
    lm = X.landmark.values
    for k, p in pred.items():
        r = summary(p[obs] - t[obs])
        # by how soon the event really happened
        r["within_6_by_true_month"] = {f"{lo}-{hi}": float(100 * (np.abs(p[m] - t[m]) <= 6).mean())
                                       for lo, hi in [(0, 3), (3, 6), (6, 12), (12, 24)]
                                       for m in [obs & (t > lo) & (t <= hi)]}
        r["spearman"] = float(pd.Series(p[obs]).corr(pd.Series(t[obs]), method="spearman")) if np.nanstd(p[obs]) > 0 else 0.0
        res["month"][k] = r
        print(f"  {k:14s} ±3 {r['within_3']:5.1f}%  ±6 {r['within_6']:5.1f}%  median err {r['median_abs_error']:.2f}  "
              f"bias {r['mean_signed_error']:+.2f}  rank corr {r['spearman']:.2f}  ±6 by true month {[round(v) for v in r['within_6_by_true_month'].values()]}")
    return res


def main(out):
    T = P.load_all(); ev = P.event_times(T)
    res = {lab: run(T, ev, lab, *spec) for lab, spec in INPUTS.items()}
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_two_stage.json"))
