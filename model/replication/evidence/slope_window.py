"""Slope window: do recent-decline inputs improve with more visit history?

The final models measure recent decline (bul_slope, w_loss for the tube; vc_slope, frs_slope for NIV) over the
last 6 months only. Here the same final models (symptom clock, no age, no medication) are refitted with those
slopes measured over:
  - 6 months (as now)
  - 12 months
  - all visits up to the prediction visit
  - 6 months + all visits (both as inputs)
Everything else is unchanged (latest values, pace since onset, weight lost vs the first weight).
5-fold patient split, death competing, censoring-weighted AUROC and C-index, paired patient bootstrap of the
AUROC 12 m difference against the current model.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from alsneed import cohort as P
from alsneed.model import HMAX
from alsneed import censoring as CS
from alsneed import tube as NT
from alsneed import niv as N
from alsneed.final import M, TUBE, NIV, ClockModel, add_clock
from alsneed.trials import boot_diff

warnings.filterwarnings("ignore")
WINDOWS = {"12m": 365, "all": None}
SLOPES = {"tube": ["bul_slope", "w_loss"], "niv": ["vc_slope", "frs_slope"]}


def slopes(T, ids, L, days):
    """The four slope inputs over the last `days` before the visit (None: all visits up to the visit)."""
    hi = 7 if L == 0 else L * M + 7
    lo = -np.inf if days is None else hi - days
    a = T["alsfrs"][T["alsfrs"].subject_id.isin(ids)]
    vc = T["vc"][T["vc"].subject_id.isin(ids)]
    w = T["w"][T["w"].subject_id.isin(ids)]
    w = w[(w.t > lo) & (w.t <= hi)].copy()
    w["rel"] = 100 * w.w / w.groupby("subject_id").w.transform("first")
    return pd.DataFrame({
        "bul_slope": (-P._slope(a, "bul12", lo, hi)).reindex(ids),
        "frs_slope": (-P._slope(a, "frs48", lo, hi)).reindex(ids),
        "vc_slope": (-P._slope(vc, "vc", lo, hi)).reindex(ids),
        "w_loss": (-P._slope(w, "rel", lo, hi)).reindex(ids),
    }, index=ids)


def add_variants(T, X, ids, L):
    for name, days in WINDOWS.items():
        S = slopes(T, ids, L, days)
        for c in S:
            X[f"{c}_{name}"] = S[c].values
    return X


def runs_for(kind, base):
    sl = SLOPES[kind]
    out = {"6 m (as now)": base}
    for name, label in [("12m", "12 m"), ("all", "all visits")]:
        out[label] = [f"{c}_{name}" if c in sl else c for c in base]
    out["6 m + all visits"] = base + [f"{c}_all" for c in sl]
    return out


def describe(X, kind):
    """How often the longer window changes the slope input."""
    d = {}
    for c in SLOPES[kind]:
        a, b = X[c], X[f"{c}_all"]
        d[c] = {"available_6m_pct": round(100 * a.notna().mean(), 1),
                "available_all_pct": round(100 * b.notna().mean(), 1),
                "differs_pct": round(100 * ((a - b).abs() > 1e-9).mean(), 1),
                "correlation": round(float(a.corr(b)), 3)}
    return d


def evaluate(T, Y, X, pid, runs, gcols, label):
    Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
    print(f"\n== {label}: {pd.Series(pid).nunique()} patients, {len(Y)} rows, {(Y.status == 1).sum()} events", flush=True)
    folds = list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))
    Gc, _, _ = CS.G_cov(T, Y, X, pid, gcols)
    lm = X.landmark.values
    out, F = {}, {}
    for name, cols in runs.items():
        F1 = np.zeros((len(Y), HMAX))
        for tr, te in folds:
            F1[te] = ClockModel(cols, "since_onset").fit(X.iloc[tr], Y.iloc[tr]).cif(X.iloc[te])
        F[name] = F1
        q = P.scores(Y, F1)
        r = {"inputs": cols,
             "auroc_6m": CS.auroc_ipcw(Y, F1[:, 5], 6, Gc), "auroc_12m": CS.auroc_ipcw(Y, F1[:, 11], 12, Gc),
             "c_index_12m": CS.cindex_ipcw(Y, F1[:, 11], Gc), "calibration_error_12m": q["calibration_error_12m"],
             "auroc_12m_by_visit": {str(L): P.scores(Y[lm == L], F1[lm == L])["auroc_12m"] for L in P.LANDMARKS}}
        if name != "6 m (as now)":
            r["auroc_12m_minus_now"] = boot_diff(Y, pid, F1, F["6 m (as now)"], np.random.default_rng(P.SEED))
        out[name] = r
        extra = ""
        if "auroc_12m_minus_now" in r:
            b = r["auroc_12m_minus_now"]
            extra = f" | vs now {b['diff']:+.4f} [{b['ci'][0]:+.4f}, {b['ci'][1]:+.4f}]"
        print(f"   {name:18s} AUROC6 {r['auroc_6m']:.3f} AUROC12 {r['auroc_12m']:.3f} C {r['c_index_12m']:.3f} "
              f"cal12 {r['calibration_error_12m']:.3f} | by visit "
              f"{[round(v, 3) for v in r['auroc_12m_by_visit'].values()]}{extra}", flush=True)
    return out


def main(out):
    new = [f"{c}_{n}" for c in ["bul_slope", "frs_slope", "vc_slope", "w_loss"] for n in WINDOWS]
    P.CLIP.extend(new)            # same clipping and missing flags as the 6-month slopes
    P.FLAGGED.extend(new)

    T = P.load_all()
    s = T["static"].copy(); s["Age"] = s.Age.fillna(-1.0); T["static"] = s
    ev = P.event_times(T)
    res = {}

    w = NT.weights_table(T)
    e = ev.copy()
    e["tube_t"] = w[w.lost_pct >= 10].groupby("subject_id").t.min().reindex(ev.index)
    e["last_visit"] = w.groupby("subject_id").t.max().reindex(ev.index)
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, e, L, "tube")
        X = P.features(T, y.index, L); X = NT.extra_features(T, w, X, y.index, L); X = add_clock(T, X, y.index, L)
        X = add_variants(T, X, y.index, L); X["landmark"] = L; rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    d = describe(X, "tube"); print("tube slope inputs:", d)
    res["tube need"] = {"inputs": d, "models": evaluate(T, Y, X, pid, runs_for("tube", TUBE), TUBE, "tube need")}

    T2 = N.add_r2(dict(T)); ev2 = P.event_times(T2); vc = T2["vc"]
    e = ev2.copy()
    e["niv_t"] = vc[vc.vc < N.FVC_CUT].groupby("subject_id").t.min().reindex(ev2.index)
    e["last_r3"] = vc.groupby("subject_id").t.max().reindex(ev2.index).where(ev2.last_r3.notna())
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T2, e, L, "niv")
        hi = 7 if L == 0 else L * M + 7
        y = y[~(ev2.niv_t.reindex(y.index) <= hi).values]
        X = P.features(T2, y.index, L); X = add_clock(T2, X, y.index, L)
        X = add_variants(T2, X, y.index, L); X["landmark"] = L; rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    d = describe(X, "niv"); print("NIV slope inputs:", d)
    res["niv need"] = {"inputs": d, "models": evaluate(T2, Y, X, pid, runs_for("niv", NIV), NIV, "NIV need")}
    json.dump(res, open(out, "w"), indent=1, default=float)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_slope_window.json"))
