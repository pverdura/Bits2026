"""NIV need with more patients: (1) ages filled from date of birth, (2) patients scored only on the original ALSFRS.

Need (revised scale, as in need_niv.py): FVC < 50%, or orthopnoea R2 <= 2, or NIV started (R3 <= 3).
Need (original scale, visits without R3): FVC < 50%, or Q10 <= Q10_CUT. In visits scored on both versions,
Q10 <= 1 matches NIV use (R3 <= 3) 94% of the time and Q10 = 2 ("short of breath at rest") sits at a median FVC of 51%.
Scenarios (5-fold patient split, competing death, no medication):
  A  revised scale only, recorded ages (= need_niv.py)
  B  A + ages filled from date of birth
  C  B + original-scale patients, Q10 <= 2
  D  B + original-scale patients, Q10 <= 1 (stricter)
Scored overall and separately on revised-scale and original-scale patients.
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
from alsneed.model import HMAX
from alsneed import niv as N
from alsneed.cohort import fill_age

warnings.filterwarnings("ignore")
SETS = {k: N.SETS[k] for k in ["proposed (no medication)", "simple"]}


def add_items(T):
    a = C._read("ALSFRS")
    a["t"] = C._num(a.ALSFRS_Delta); a["r2"] = C._num(a.R_2_Orthopnea); a["q10"] = C._num(a.Q10_Respiratory)
    a = a.dropna(subset=["t"]).sort_values(["subject_id", "t"]).drop_duplicates(["subject_id", "t"], keep="last")
    T = dict(T)
    T["alsfrs"] = T["alsfrs"].merge(a[["subject_id", "t", "r2", "q10"]], on=["subject_id", "t"], how="left")
    return T


def need_events(T, ev, old, q10_cut):
    a, vc = T["alsfrs"].copy(), T["vc"]
    use_old = old & a.r3.isna() & a.q10.notna()
    g = pd.DataFrame(index=ev.index)
    g["fvc_t"] = vc[vc.vc < N.FVC_CUT].groupby("subject_id").t.min()
    g["orth_t"] = a[a.r2 <= N.R2_CUT].groupby("subject_id").t.min()
    g["niv_t"] = a[a.r3 <= 3].groupby("subject_id").t.min()
    g["q10_t"] = a[use_old & (a.q10 <= q10_cut)].groupby("subject_id").t.min()
    scored = a.r3.notna() | use_old
    last_score = a[scored].groupby("subject_id").t.max().reindex(ev.index)
    last = pd.concat([last_score, vc.groupby("subject_id").t.max().reindex(ev.index).where(last_score.notna())], axis=1).max(axis=1)
    e = ev.copy(); e["niv_t"] = g.min(axis=1); e["last_r3"] = last
    # cohort() keeps landmark visits with a breathing score: mark original-scale visits as scored
    a["r3"] = a.r3.where(~use_old, 9.0)
    T = dict(T); T["alsfrs"] = a
    first = g.fillna(np.inf).idxmin(axis=1).where(g.notna().any(axis=1))
    return T, e, first


def run(T, e, label, old_ids):
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, e, L, "niv"); X = P.features(T, y.index, L); X["landmark"] = L; rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
    is_old = np.isin(pid, old_ids)
    folds = list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))
    res = {"patients": int(pd.Series(pid).nunique()), "patients_original_scale": int(pd.Series(pid[is_old]).nunique()),
           "rows": int(len(Y)), "events": int((Y.status == 1).sum()), "models": {}}
    print(f"\n== {label}: {res['patients']} patients ({res['patients_original_scale']} original scale), "
          f"{res['rows']} rows, {res['events']} need events", flush=True)
    for name, cols in SETS.items():
        F1 = np.zeros((len(Y), HMAX))
        for tr, te in folds:
            F1[te] = P.Model(cols).fit(X.iloc[tr], Y.iloc[tr]).cif(X.iloc[te])
        r = {"all": P.scores(Y, F1), "revised scale": P.scores(Y[~is_old], F1[~is_old])}
        if is_old.any():
            r["original scale"] = P.scores(Y[is_old], F1[is_old])
        res["models"][name] = r
        line = "  ".join(f"{k}: n={q['n']} AUROC6 {q['auroc_6m']:.3f} AUROC12 {q['auroc_12m']:.3f} C {q['c_index']:.3f} "
                         f"cal12 {q['calibration_error_12m']:.3f} pred/obs12 {q['predicted_12m']:.2f}/{q['observed_12m']:.2f}"
                         for k, q in r.items())
        print(f"  {name:26s} {line}", flush=True)
    return res


def main(out):
    T0 = add_items(P.load_all()); ev = P.event_times(T0)
    a = T0["alsfrs"]
    old_ids = a.groupby("subject_id").r3.apply(lambda x: x.isna().all())
    old_ids = old_ids[old_ids].index.values
    T_age, age_info = fill_age(T0)
    print("ages filled from date of birth:", age_info)
    res = {"age_fill": age_info}
    for key, label, T, old, cut in [("A", "A revised only, recorded ages", T0, False, None),
                                    ("B", "B + ages from date of birth", T_age, False, None),
                                    ("C", "C + original scale (Q10 <= 2)", T_age, True, 2),
                                    ("D", "D + original scale (Q10 <= 1)", T_age, True, 1)]:
        old_mask = pd.Series(T["alsfrs"].subject_id.isin(old_ids).values & old, index=T["alsfrs"].index)
        Tk, e, first = need_events(T, ev, old_mask, cut if cut is not None else -1)
        res[key] = run(Tk, e, label, old_ids if old else np.array([]))
        res[key]["first_sign"] = first.value_counts().to_dict()
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_need_niv_expanded.json"))
