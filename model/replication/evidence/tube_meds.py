"""Feeding tube (start, as in proposed_models.py): does medication help, and does that survive on unseen trials?

Same design as need_niv_meds.py: without / with / switched off medication, tested on random patients and on
held-out pseudo-trial groups. The tube cohort mixes both ALSFRS versions, so whether the patient was scored on the
revised scale is added to the recording signature.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from alsneed import data as C
from alsneed import cohort as P
from alsneed import trials as NM

warnings.filterwarnings("ignore")
NM.BASE = [c for c in P.SETS["tube"]["proposed"] if c not in P.MEDS]   # age, bul12, vc, bul_pace, bul_slope, w_loss


def pseudo_trials(ids):
    S = NM.signatures(ids)
    a = C._read("ALSFRS")
    S.insert(0, "revised_scale", ids.isin(a[C._num(a.R_1_Dyspnea).notna()].subject_id).astype(float))
    Z = StandardScaler().fit_transform(np.column_stack([S.values[:, :-3], np.log1p(S.values[:, -3:].clip(0))]))
    return pd.Series(KMeans(NM.K, n_init=20, random_state=P.SEED).fit_predict(Z), index=ids), S


def main(out):
    T = P.load_all(); ev = P.event_times(T)
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, ev, L, "tube"); X = P.features(T, y.index, L); X["landmark"] = L; rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
    grp, S = pseudo_trials(pd.Index(pd.unique(pid)))
    g = grp.reindex(pid).values
    arm = C._read("TREATMENT").drop_duplicates("subject_id").set_index("subject_id").Study_Arm.reindex(grp.index)
    ril = T["ril"].reindex(grp.index).yes
    pat = pd.DataFrame({"g": grp}).join(S)
    desc = pd.DataFrame({"patients": grp.value_counts().sort_index(),
                         "revised_scale": pat.groupby("g").revised_scale.mean().round(2),
                         "placebo_pct": (arm == "Placebo").groupby(grp).mean().mul(100).round(0),
                         "arm_missing_pct": arm.isna().groupby(grp).mean().mul(100).round(0),
                         "riluzole_no_pct": (ril == False).groupby(grp).mean().mul(100).round(0),
                         "has_SVC": pat.groupby("g").has_SVC.mean().round(2),
                         "visit_gap_d": pat.groupby("g").visit_gap_days.median().round(0),
                         "followup_d": pat.groupby("g").followup_days.median().round(0),
                         "tube_events": pd.Series(Y.status.values == 1).groupby(g).sum()})
    print("Pseudo-trial groups:\n" + desc.to_string())
    res = {"groups": desc.reset_index().to_dict(orient="records")}
    rng = np.random.default_rng(P.SEED)
    for split_name, folds in [("random patients", list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))),
                              ("unseen trials", list(GroupKFold(NM.K).split(X, groups=g)))]:
        F = NM.fit_all(X, Y, folds)
        r = {}
        print(f"\n== {split_name}")
        for k, F1 in F.items():
            q = P.scores(Y, F1); per = {}
            if split_name == "unseen trials":
                per = {str(gg): P.scores(Y[g == gg], F1[g == gg])["auroc_12m"] for gg in range(NM.K)}
                q["auroc_12m_by_group"] = per; q["auroc_12m_group_mean"] = float(np.nanmean(list(per.values())))
            r[k] = q
            print(f"  {k:13s} AUROC6 {q['auroc_6m']:.3f} AUROC12 {q['auroc_12m']:.3f} C {q['c_index']:.3f} "
                  f"cal12 {q['calibration_error_12m']:.3f} pred12 {q['predicted_12m']:.3f} obs12 {q['observed_12m']:.3f}"
                  + (f"  group mean {q['auroc_12m_group_mean']:.3f} by group {[round(v, 3) for v in per.values()]}" if per else ""), flush=True)
        for a_, b_ in [("with", "without"), ("switched off", "without")]:
            r[f"{a_} - {b_}"] = NM.boot_diff(Y, pid, F[a_], F[b_], rng)
            print(f"  {a_} − {b_}: {r[f'{a_} - {b_}']['diff']:+.4f} {np.round(r[f'{a_} - {b_}']['ci'], 4)}")
        res[split_name] = r
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_tube_meds.json"))
