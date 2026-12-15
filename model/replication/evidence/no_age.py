"""What if age is removed entirely, so that no patient is dropped for a missing age?

For NIV need (revised scale, need_niv.py definition) and the feeding tube (start, proposed_models.py), no medication:
  recorded age     patients without a recorded age dropped (as before); model with age
  age from birth   ages filled from date of birth (need_niv_expanded.fill_age); model with age
  no age           age not required, model without age; every patient kept
Each scenario is scored on all its patients, and on the patients common to all three (a like-for-like comparison).
Note: lung capacity recovered from litres needs age, so patients with no age at all keep only recorded percentages.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from alsneed import cohort as P
from alsneed.model import HMAX
from alsneed import niv as N
from alsneed import cohort as NE

warnings.filterwarnings("ignore")
WITH_AGE = {"niv need": N.SETS["proposed (no medication)"],
            "tube": [c for c in P.SETS["tube"]["proposed"] if c not in P.MEDS]}


def build(T, e, outcome):
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, e, L, "niv" if outcome == "niv need" else "tube")
        X = P.features(T, y.index, L); X["landmark"] = L; rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    return Y.reset_index(drop=True), X.reset_index(drop=True), pid


def main(out):
    T0 = P.load_all(); ev = P.event_times(T0)
    T_dob, info = NE.fill_age(T0)
    T_none = dict(T0); s = T0["static"].copy(); s["Age"] = s.Age.fillna(-1.0); T_none["static"] = s   # placeholder, never an input
    res = {"age_fill": info}
    for outcome in ["niv need", "tube"]:
        print(f"\n===== {outcome}")
        data = {}
        for name, T in [("recorded age", T0), ("age from birth", T_dob), ("no age", T_none)]:
            if outcome == "niv need":
                T, ev2 = N.add_r2(dict(T)), None
                ev2, _, _ = N.need_times(T, P.event_times(T))
            else:
                ev2 = ev
            data[name] = build(T, ev2, outcome)
        keys = [set(zip(d[2], d[1].landmark)) for d in data.values()]
        common = set.intersection(*keys)
        res[outcome] = {}
        for name, (Y, X, pid) in data.items():
            cols = WITH_AGE[outcome] if name != "no age" else [c for c in WITH_AGE[outcome] if c != "age"]
            folds = list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))
            F1 = np.zeros((len(Y), HMAX))
            for tr, te in folds:
                F1[te] = P.Model(cols).fit(X.iloc[tr], Y.iloc[tr]).cif(X.iloc[te])
            cm = np.array([(p, l) in common for p, l in zip(pid, X.landmark)])
            r = {"patients": int(pd.Series(pid).nunique()), "events": int((Y.status == 1).sum()),
                 "all": P.scores(Y, F1), "common patients": P.scores(Y[cm], F1[cm])}
            res[outcome][name] = r
            print(f"  {name:15s} patients {r['patients']:5d} events {r['events']:5d} | all: AUROC6 {r['all']['auroc_6m']:.3f} "
                  f"AUROC12 {r['all']['auroc_12m']:.3f} C {r['all']['c_index']:.3f} cal12 {r['all']['calibration_error_12m']:.3f} | "
                  f"common ({int(cm.sum())} rows): AUROC12 {r['common patients']['auroc_12m']:.3f} C {r['common patients']['c_index']:.3f} "
                  f"cal12 {r['common patients']['calibration_error_12m']:.3f}", flush=True)
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_no_age.json"))
