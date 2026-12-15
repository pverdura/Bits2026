"""NIV need: does medication help, and is that help just the model recognising the trial?

Three ways to use medication (riluzole, edaravone, trial drug vs placebo):
  without      the need model with no medication
  with         medication as inputs
  switched off trained with medication, but every patient is predicted as "placebo, riluzole yes, no edaravone",
               so the prediction no longer depends on medication (the other weights were learned adjusting for it)
Two ways to test:
  random patients   5-fold split by patient (as before)
  unseen trials     PRO-ACT has no trial id, so pseudo-trial groups are rebuilt by clustering how each patient's data
                    was recorded (which tables and fields exist, lung test type, visit spacing, follow-up length...).
                    Each group is held out in turn: the model never saw anyone recorded the same way.
If medication only helps by recognising the trial, its gain should vanish (or turn negative) on unseen trials.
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
from alsneed.model import HMAX
from alsneed import niv as N
from alsneed.trials import BASE, MEDS, OFF, K, N_BOOT, signatures, pseudo_trials, predict, fit_all, boot_diff

warnings.filterwarnings("ignore")


def main(out):
    T = N.add_r2(P.load_all()); ev = P.event_times(T)
    e, _, _ = N.need_times(T, ev)
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, e, L, "niv"); X = P.features(T, y.index, L); X["landmark"] = L; rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
    grp, S = pseudo_trials(pd.Index(pd.unique(pid)))
    g = grp.reindex(pid).values
    # what the groups look like
    pat = pd.DataFrame({"g": grp}).join(S)
    arm = C._read("TREATMENT").drop_duplicates("subject_id").set_index("subject_id").Study_Arm.reindex(grp.index)
    ril = T["ril"].reindex(grp.index).yes
    desc = pd.DataFrame({"patients": grp.value_counts().sort_index(),
                         "placebo_pct": (arm == "Placebo").groupby(grp).mean().mul(100).round(0),
                         "arm_missing_pct": arm.isna().groupby(grp).mean().mul(100).round(0),
                         "riluzole_no_pct": (ril == False).groupby(grp).mean().mul(100).round(0),
                         "has_SVC": pat.groupby("g").has_SVC.mean().round(2),
                         "age_recorded": pat.groupby("g").age_recorded.mean().round(2),
                         "visit_gap_d": pat.groupby("g").visit_gap_days.median().round(0),
                         "followup_d": pat.groupby("g").followup_days.median().round(0),
                         "need_events": pd.Series(Y.status.values == 1).groupby(g).sum()})
    print("Pseudo-trial groups:\n" + desc.to_string())
    res = {"groups": desc.reset_index().to_dict(orient="records")}
    rng = np.random.default_rng(P.SEED)
    for split_name, folds in [("random patients", list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))),
                              ("unseen trials", list(GroupKFold(K).split(X, groups=g)))]:
        F = fit_all(X, Y, folds)
        r = {}
        print(f"\n== {split_name}")
        for k, F1 in F.items():
            q = P.scores(Y, F1)
            per = {}
            if split_name == "unseen trials":
                for gg in range(K):
                    msk = g == gg
                    per[str(gg)] = P.scores(Y[msk], F1[msk])["auroc_12m"]
                q["auroc_12m_by_group"] = per
                q["auroc_12m_group_mean"] = float(np.nanmean(list(per.values())))
            r[k] = q
            print(f"  {k:13s} AUROC6 {q['auroc_6m']:.3f} AUROC12 {q['auroc_12m']:.3f} C {q['c_index']:.3f} "
                  f"cal12 {q['calibration_error_12m']:.3f} pred12 {q['predicted_12m']:.3f} obs12 {q['observed_12m']:.3f}"
                  + (f"  group mean AUROC12 {q['auroc_12m_group_mean']:.3f} by group {[round(v, 3) for v in per.values()]}" if per else ""), flush=True)
        r["with - without"] = boot_diff(Y, pid, F["with"], F["without"], rng)
        r["switched off - without"] = boot_diff(Y, pid, F["switched off"], F["without"], rng)
        print(f"  with − without: {r['with - without']['diff']:+.4f} {np.round(r['with - without']['ci'], 4)}   "
              f"switched off − without: {r['switched off - without']['diff']:+.4f} {np.round(r['switched off - without']['ci'], 4)}")
        res[split_name] = r
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_need_niv_meds.json"))
