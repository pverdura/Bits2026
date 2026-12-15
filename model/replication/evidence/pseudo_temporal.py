"""Slide 21 (time drift): pseudo-temporal validation of the tube need model.

PRO-ACT has no real dates. The ALSFRS version marks the era: the original ALSFRS (questions 10 only) was used in
older trials (before about 2000), the revised ALSFRS-R in newer ones. So:
  older -> newer   train on original-scale patients, test on revised-scale patients (the slide's remedy)
  newer -> newer   5-fold patient split within revised-scale patients (same era: the reference)
  newer -> older   train on revised, test on original (the reverse, for symmetry)
Events: weight loss >= 10% (proposed), and weight loss >= 10% OR tube started (in modern care an early tube can stop
the weight loss and mask the event). Symptom clock, proposed inputs, no age, no medication, death competing,
censoring-weighted accuracy. NIV need is not tested: it uses revised-scale patients only.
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
from alsneed import tube as NT
from alsneed import final as S

warnings.filterwarnings("ignore")
M = P.M


def scores(Y, F1, G, mask):
    Ym, Fm, Gm = Y[mask].reset_index(drop=True), F1[mask], G[mask]
    t, s = Ym.time.values, Ym.status.values
    q = P.scores(Ym, Fm)
    return {"rows": int(mask.sum()), "events": int((s == 1).sum()),
            "auroc_6m": CS.auroc_ipcw(Ym, Fm[:, 5], 6, Gm), "auroc_12m": CS.auroc_ipcw(Ym, Fm[:, 11], 12, Gm),
            "c_index_12m": CS.cindex_ipcw(Ym, Fm[:, 11], Gm), "predicted_12m": float(Fm[:, 11].mean()),
            "observed_12m": float(aj_cif(t, s, 12)), "calibration_error_12m": q["calibration_error_12m"]}


def main(out):
    T = P.load_all()
    s = T["static"].copy(); s["Age"] = s.Age.fillna(-1.0); T["static"] = s
    ev = P.event_times(T)
    a = C._read("ALSFRS")
    revised_ids = set(a[C._num(a.R_1_Dyspnea).notna() | C._num(a.R_3_Respiratory_Insufficiency).notna()].subject_id)
    w = NT.weights_table(T)
    res = {}
    for ename, with_tube in [("weight loss >= 10%", False), ("weight loss >= 10% or tube started", True)]:
        e = ev.copy()
        wl = w[w.lost_pct >= 10].groupby("subject_id").t.min().reindex(ev.index)
        e["tube_t"] = pd.concat([wl, ev.tube_t], axis=1).min(axis=1) if with_tube else wl
        e["last_visit"] = w.groupby("subject_id").t.max().reindex(ev.index)
        if with_tube:
            e["last_visit"] = pd.concat([e.last_visit, ev.last_visit], axis=1).max(axis=1)
        rows = []
        for L in P.LANDMARKS:
            y, _ = P.cohort(T, e, L, "tube")
            X = P.features(T, y.index, L); X = NT.extra_features(T, w, X, y.index, L); X = S.add_clock(T, X, y.index, L)
            X["landmark"] = L; rows.append((y, X))
        Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
        Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
        new = np.isin(pid, list(revised_ids)); old = ~new
        G, _, _ = CS.G_cov(T, Y, X, pid, S.TUBE)
        print(f"\n== tube need = {ename}: older (original scale) {pd.Series(pid[old]).nunique()} patients, "
              f"newer (revised) {pd.Series(pid[new]).nunique()} patients; observed by 12 m older "
              f"{100 * aj_cif(Y.time.values[old], Y.status.values[old], 12):.0f}%, newer "
              f"{100 * aj_cif(Y.time.values[new], Y.status.values[new], 12):.0f}%", flush=True)
        r = {}
        # older -> newer
        F = np.zeros((len(Y), HMAX))
        F[new] = S.ClockModel(S.TUBE, "since_onset").fit(X[old], Y[old]).cif(X[new])
        r["older -> newer"] = scores(Y, F, G, new)
        # newer -> newer (5-fold within revised)
        Fn = np.zeros((len(Y), HMAX)); idx = np.where(new)[0]
        for tr, te in GroupKFold(5, shuffle=True, random_state=P.SEED).split(idx, groups=pid[idx]):
            Fn[idx[te]] = S.ClockModel(S.TUBE, "since_onset").fit(X.iloc[idx[tr]], Y.iloc[idx[tr]]).cif(X.iloc[idx[te]])
        r["newer -> newer (same era)"] = scores(Y, Fn, G, new)
        # newer -> older
        Fo = np.zeros((len(Y), HMAX))
        Fo[old] = S.ClockModel(S.TUBE, "since_onset").fit(X[new], Y[new]).cif(X[old])
        r["newer -> older"] = scores(Y, Fo, G, old)
        # older -> older reference
        Foo = np.zeros((len(Y), HMAX)); idx = np.where(old)[0]
        for tr, te in GroupKFold(5, shuffle=True, random_state=P.SEED).split(idx, groups=pid[idx]):
            Foo[idx[te]] = S.ClockModel(S.TUBE, "since_onset").fit(X.iloc[idx[tr]], Y.iloc[idx[tr]]).cif(X.iloc[idx[te]])
        r["older -> older (same era)"] = scores(Y, Foo, G, old)
        for k, q in r.items():
            print(f"   {k:28s} rows {q['rows']:6d} events {q['events']:5d} | AUROC6 {q['auroc_6m']:.3f} AUROC12 "
                  f"{q['auroc_12m']:.3f} C {q['c_index_12m']:.3f} | pred {q['predicted_12m']:.2f} obs {q['observed_12m']:.2f} | "
                  f"cal err {q['calibration_error_12m']:.3f}", flush=True)
        res[ename] = r
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_pseudo_temporal.json"))
