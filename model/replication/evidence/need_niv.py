"""Predict the NEED for NIV instead of its start.

Need = first time any of these is seen:
  - lung capacity (FVC/SVC, % of expected, recovered from litres where needed) below 50%
  - orthopnoea: ALSFRS-R question R2 at 2 or lower (needs extra pillows to sleep, or worse)
  - NIV already started (R3 <= 3): a doctor would not start it without a need
Same landmarks (0, 3, 6, 9, 12 months), 5-fold patient split, competing death and scoring as proposed_models.py.
Medication is left out (it mainly identifies the trial). Patients must be on the revised scale (R2 and R3 exist).
Follow-up ends at the later of the last revised-scale visit and the last lung test.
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
from alsneed.model import HMAX, crossing
from alsneed.flexible import Boosted
from alsneed.niv import M, FVC_CUT, R2_CUT, SETS, add_r2, need_times

warnings.filterwarnings("ignore")


def describe(g, first, ev, revised):
    g, first = g[revised], first[revised]
    reached = first.notna()
    out = {"revised_scale_patients": int(revised.sum()), "reached_need": int(reached.sum()),
           "first_sign": {k: int((first == k).sum()) for k in ["fvc_t", "orth_t", "niv_t"]}}
    both = g.niv_t.notna() & g[["fvc_t", "orth_t"]].min(axis=1).notna()
    lag = (g.niv_t - g[["fvc_t", "orth_t"]].min(axis=1))[both] / M
    out["niv_starters"] = int(g.niv_t.notna().sum())
    out["niv_starters_with_need_sign_before_or_same_visit"] = int((lag >= 0).sum())
    out["months_need_to_niv_median"] = float(lag[lag >= 0].median())
    out["months_need_to_niv_quartiles"] = [float(lag[lag >= 0].quantile(q)) for q in (0.25, 0.75)]
    nn = g[["fvc_t", "orth_t"]].min(axis=1).notna()
    out["need_sign_patients"] = int(nn.sum())
    out["need_sign_patients_who_started_niv_while_followed"] = int((nn & g.niv_t.notna()).sum())
    return out


def run(T, e):
    rows = []
    for L in P.LANDMARKS:
        y, f = P.cohort(T, e, L, "niv"); X = P.features(T, y.index, L); X["landmark"] = L; rows.append((y, X, f))
    flow = {str(L): r[2] for L, r in zip(P.LANDMARKS, rows)}
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
    folds = list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))
    res = {"patients": int(pd.Series(pid).nunique()), "rows": int(len(Y)), "events": int((Y.status == 1).sum()),
           "flow": flow, "models": {}}
    print(f"  {res['patients']} patients, {res['rows']} landmark rows, {res['events']} need events, "
          f"{int((Y.status == 2).sum())} deaths first")
    t, s = Y.time.values, Y.status.values; obs = s == 1; lm = X.landmark.values
    runs = [(n, c, "linear") for n, c in SETS.items()] + [("proposed (no medication)", SETS["proposed (no medication)"], "boosted")]
    for name, cols, kind in runs:
        F1 = np.zeros((len(Y), HMAX))
        for tr, te in folds:
            m = P.Model(cols).fit(X.iloc[tr], Y.iloc[tr]) if kind == "linear" else Boosted(cols).fit(X.iloc[tr], Y.iloc[tr], pid[tr])
            F1[te] = m.cif(X.iloc[te])
        r = P.scores(Y, F1)
        r["auroc_12m_by_landmark"] = {str(L): P.scores(Y[lm == L], F1[lm == L])["auroc_12m"] for L in P.LANDMARKS}
        cond = crossing(F1 / np.maximum(F1[:, -1:], 1e-9), 0.5)
        r["month_within_6_pct"] = float(100 * (np.abs(cond[obs] - t[obs]) <= 6).mean())
        r["month_within_6_same_guess_pct"] = float(100 * (np.abs(np.median(t[obs]) - t[obs]) <= 6).mean())
        res["models"][f"{name} / {kind}"] = r
        print(f"  {name:26s} {kind:7s} AUROC6 {r['auroc_6m']:.3f} AUROC12 {r['auroc_12m']:.3f} C {r['c_index']:.3f} "
              f"cal12 {r['calibration_error_12m']:.3f} pred12 {r['predicted_12m']:.3f} obs12 {r['observed_12m']:.3f} "
              f"byLM {[round(v, 3) for v in r['auroc_12m_by_landmark'].values()]} month±6 {r['month_within_6_pct']:.0f}% "
              f"(same guess {r['month_within_6_same_guess_pct']:.0f}%)", flush=True)
    return res


def main(out):
    T = add_r2(P.load_all()); ev = P.event_times(T)
    e, g, first = need_times(T, ev)
    d = describe(g, first, ev, ev.last_r3.notna())
    print("NIV need, descriptive:", json.dumps(d, indent=1))
    res = {"descriptive": d, "fvc_cut": FVC_CUT, "r2_cut": R2_CUT, "need": run(T, e)}
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_need_niv.json"))
