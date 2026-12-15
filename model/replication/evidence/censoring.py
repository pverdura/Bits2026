"""Censoring: (1) weighted accuracy measures, (2) is dropping out linked to risk?

Models (as recommended so far): no age, no medication, every patient kept.
  NIV need: revised scale, need_niv.py definition; inputs vc, breath, vc_pace, vc_slope, frs_pace, frs_slope
  tube:     start of tube feeding (proposed_models.py); inputs bul12, vc, bul_pace, bul_slope, w_loss
Censored = followed, then lost without the event or death (status 0). Death is a competing event, never censoring.

1. Accuracy at 6 and 12 months, three ways:
   naive      censored-before-h rows left out (what we reported so far)
   ipcw-km    inverse-probability-of-censoring weights, one censoring curve for everyone (Kaplan-Meier)
   ipcw-cov   weights from a monthly censoring model: inputs + month + landmark + how much the ALSFRS-R total has
              dropped since the landmark and months since the last visit (time-varying: what happened after the visit)
   AUROC: cases = event by h, controls = event-free beyond h or died before h (Blanche et al. 2013, definition 2).
   C-index: competing-risk C truncated at 12 months (Wolbers et al. 2014), death treated as "never has the event".
2. Is censoring informative?
   a. censoring model: which inputs / post-landmark changes predict dropping out, and how well (AUROC)
   b. deaths after dropping out, among patients whose trial recorded deaths
   c. refit the outcome model with the ipcw-cov weights: if censoring were ignorable given the inputs, the predicted
      risks and their ranking should not move.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.metrics import roc_auc_score
from alsneed import data as C
from alsneed import cohort as P
from alsneed.model import HMAX, DiscreteCR
from alsneed import niv as N
from alsneed.censoring import M, COLS, W_CAP, build, expand, time_varying, G_km, G_cov, g_at, w_auc, auroc_ipcw, cindex_ipcw, WModel

warnings.filterwarnings("ignore")


def deaths_after_dropout(T, Y, pid):
    dd = C._read("DEATHDATA"); known = set(dd.subject_id)          # trials that recorded death status
    death = C.load_death()
    t, s = Y.time.values, Y.status.values
    land = Y.landmark.values if "landmark" in Y else None
    out = {}
    k = np.isin(pid, list(known))
    cens = k & (s == 0) & (t <= 12)
    foll = k & (t > 6)
    end_c = Y.landmark.values * M + t * M
    dpat = death.reindex(pid).values
    out["censored_before_12m_rows_with_death_status"] = int(cens.sum())
    out["pct_died_within_6m_after_dropout"] = float(100 * np.mean((dpat[cens] > end_c[cens]) & (dpat[cens] <= end_c[cens] + 182)))
    # comparison: patients still followed and alive at month 6 after the landmark, death in the next 6 months
    t6 = Y.landmark.values * M + 6 * M
    out["followed_at_6m_rows"] = int(foll.sum())
    out["pct_followed_died_months_6_to_12"] = float(100 * np.mean((dpat[foll] > t6[foll]) & (dpat[foll] <= t6[foll] + 182)))
    return out


# ---------------------------------------------------------------- main
def run(outcome):
    T, Y, X, pid = build(outcome)
    cols = COLS[outcome]
    Y["landmark"] = X.landmark.values
    t, s = Y.time.values, Y.status.values
    res = {"patients": int(pd.Series(pid).nunique()), "rows": int(len(Y)), "events": int((s == 1).sum()),
           "pct_censored_before_6m": float(100 * ((s == 0) & (t <= 6)).mean()),
           "pct_censored_before_12m": float(100 * ((s == 0) & (t <= 12)).mean())}
    print(f"\n===== {outcome}: {res['patients']} patients, {res['rows']} rows, {res['events']} events; censored before "
          f"6 m {res['pct_censored_before_6m']:.0f}%, before 12 m {res['pct_censored_before_12m']:.0f}%", flush=True)

    folds = list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))
    F1 = np.zeros((len(Y), HMAX))
    for tr, te in folds:
        F1[te] = P.Model(cols).fit(X.iloc[tr], Y.iloc[tr]).cif(X.iloc[te])

    Gk, _ = G_km(Y)
    Gc, cinfo, (n_all, month_all, _) = G_cov(T, Y, X, pid, cols)
    res["censoring_model"] = cinfo
    print(f"  dropout model: AUROC monthly (inputs + what happened after the visit) {cinfo['auroc_dropout_monthly']:.3f}, "
          f"within 6 m from the visit only {cinfo['auroc_dropout_6m_from_visit']:.3f}")
    print("  dropout odds per SD:", cinfo["coef_per_sd"])

    res["accuracy"] = {}
    for name, G in [("naive", None), ("ipcw-km", Gk), ("ipcw-cov", Gc)]:
        q = {"auroc_6m": auroc_ipcw(Y, F1[:, 5], 6, G), "auroc_12m": auroc_ipcw(Y, F1[:, 11], 12, G),
             "c_index_12m": cindex_ipcw(Y, F1[:, 11], G)}
        res["accuracy"][name] = q
        print(f"  {name:9s} AUROC6 {q['auroc_6m']:.3f} AUROC12 {q['auroc_12m']:.3f} C(12m, competing) {q['c_index_12m']:.3f}", flush=True)

    d = deaths_after_dropout(T, Y, pid)
    res["deaths_after_dropout"] = d
    print(f"  died within 6 months after dropping out: {d['pct_died_within_6m_after_dropout']:.1f}% "
          f"(n={d['censored_before_12m_rows_with_death_status']}) vs still followed at 6 m, died in months 6-12: "
          f"{d['pct_followed_died_months_6_to_12']:.1f}% (n={d['followed_at_6m_rows']})")

    # 2c. refit with weights 1/G(k-1) per person-month (time-varying censoring model)
    Gfull = Gc
    def w_rows_for(rows):
        def f(n, month):
            return 1 / np.maximum(Gfull[rows[n], month - 1], 1 / W_CAP)
        return f
    F1w = np.zeros_like(F1)
    for tr, te in folds:
        F1w[te] = WModel(cols).fit(X.iloc[tr], Y.iloc[tr], w_rows_for(tr)).cif(X.iloc[te])
    from alsneed.model import aj_cif
    res["weighted_training"] = {
        "mean_pred_12m_unweighted": float(F1[:, 11].mean()), "mean_pred_12m_weighted": float(F1w[:, 11].mean()),
        "mean_pred_6m_unweighted": float(F1[:, 5].mean()), "mean_pred_6m_weighted": float(F1w[:, 5].mean()),
        "observed_12m_aalen_johansen": float(aj_cif(t, s, 12)),
        "auroc_12m_ipcw_cov_unweighted": res["accuracy"]["ipcw-cov"]["auroc_12m"],
        "auroc_12m_ipcw_cov_weighted": auroc_ipcw(Y, F1w[:, 11], 12, Gc),
        "rank_corr_12m": float(pd.Series(F1[:, 11]).corr(pd.Series(F1w[:, 11]), method="spearman")),
        "max_abs_change_12m_p99": float(np.percentile(np.abs(F1w[:, 11] - F1[:, 11]), 99)),
    }
    wt = res["weighted_training"]
    print(f"  weighted training: mean risk 12 m {wt['mean_pred_12m_unweighted']:.3f} -> {wt['mean_pred_12m_weighted']:.3f} "
          f"(observed {wt['observed_12m_aalen_johansen']:.3f}); 6 m {wt['mean_pred_6m_unweighted']:.3f} -> {wt['mean_pred_6m_weighted']:.3f}; "
          f"AUROC12 (ipcw-cov) {wt['auroc_12m_ipcw_cov_unweighted']:.3f} -> {wt['auroc_12m_ipcw_cov_weighted']:.3f}; "
          f"rank corr {wt['rank_corr_12m']:.3f}; 99th pct |change| {wt['max_abs_change_12m_p99']:.3f}", flush=True)
    return res


def main(out):
    res = {o: run(o) for o in ["niv need", "tube"]}
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_censoring.json"))
