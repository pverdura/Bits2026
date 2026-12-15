"""Two checks on the simple need models (tube: weight loss >= 10%; NIV: lung test < 50%).

Check A (NIV): patients already on NIV (R3 <= 3) at the prediction visit were kept as "not yet in need".
  as is              lung test < 50%, everyone with a lung test >= 50% at the visit
  exclude on NIV     same, without patients already on NIV at the visit
  NIV start counts   event = lung test < 50% OR NIV started (so patients on NIV are never "at risk")
Check B (both): add all ALSFRS-R questions as inputs: for each question, today's value, speed since first symptoms
  ((4 - value) / months since onset) and recent speed (slope over the last 6 months). Original-scale Q10 is used
  where R1-R3 are missing (tube cohort only). Fitted with the simple formula and with boosted trees.
No age, no medication; 5-fold patient split; death competing; censoring-weighted accuracy.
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
from alsneed import niv as N
from alsneed.flexible import Boosted

warnings.filterwarnings("ignore")
M = P.M
ITEMS = {"Q1_Speech": "q1", "Q2_Salivation": "q2", "Q3_Swallowing": "q3i", "Q4_Handwriting": "q4", "Q5": "q5",
         "Q6_Dressing_and_Hygiene": "q6", "Q7_Turning_in_Bed": "q7", "Q8_Walking": "q8", "Q9_Climbing_Stairs": "q9",
         "R_1_Dyspnea": "r1", "R_2_Orthopnea": "r2i", "R_3_Respiratory_Insufficiency": "r3i", "Q10_Respiratory": "q10"}
TUBE_COLS = NT.SETS["+ question 3"]
NIV_COLS = ["vc", "breath", "vc_pace", "vc_slope", "frs_pace", "frs_slope"]


def item_table():
    a = C._read("ALSFRS")
    a["t"] = C._num(a.ALSFRS_Delta)
    a["Q5"] = C._num(a.Q5a_Cutting_without_Gastrostomy).fillna(C._num(a.Q5b_Cutting_with_Gastrostomy))
    for c in ITEMS:
        if c != "Q5":
            a[c] = C._num(a[c])
    a = a.dropna(subset=["t"]).rename(columns=ITEMS)
    a = a.sort_values(["subject_id", "t"]).drop_duplicates(["subject_id", "t"], keep="last")
    return a[["subject_id", "t"] + list(ITEMS.values())]


def item_features(T, it, X, ids, L, names):
    Ld = L * M
    hi = 7 if L == 0 else Ld + 7
    s = T["static"].reindex(ids)
    a = it[it.subject_id.isin(ids)]
    snap = a[(a.t > hi - 7 - P.SNAP) & (a.t <= hi)].sort_values("t").drop_duplicates("subject_id", keep="last").set_index("subject_id")
    mo = ((snap.t.reindex(ids) - s.onset_delta) / M).where(lambda x: x > 1)
    cols = []
    for c in names:
        v = snap[c].reindex(ids)
        X[f"{c}_now"] = v.values
        X[f"{c}_pace"] = ((4 - v) / mo).values
        X[f"{c}_slope"] = (-P._slope(a, c, hi - P.LAST, hi)).reindex(ids).values
        cols += [f"{c}_now", f"{c}_pace", f"{c}_slope"]
    for c in cols:
        if c not in P.FLAGGED:
            P.FLAGGED.append(c)
        if c.endswith(("_pace", "_slope")) and c not in P.CLIP:
            P.CLIP.append(c)
    return X, cols


def evaluate(T, Y, X, pid, sets, label, gcols):
    Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
    t, s = Y.time.values, Y.status.values
    print(f"\n== {label}: {pd.Series(pid).nunique()} patients, {len(Y)} rows, {(s == 1).sum()} events, "
          f"observed by 12 m {100 * aj_cif(t, s, 12):.0f}%", flush=True)
    folds = list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))
    Gc, _, _ = CS.G_cov(T, Y, X, pid, gcols)
    out = {"patients": int(pd.Series(pid).nunique()), "rows": int(len(Y)), "events": int((s == 1).sum()),
           "observed_12m": float(aj_cif(t, s, 12)), "models": {}}
    for name, (cols, kind) in sets.items():
        F1 = np.zeros((len(Y), HMAX))
        for tr, te in folds:
            m = P.Model(cols).fit(X.iloc[tr], Y.iloc[tr]) if kind == "linear" else Boosted(cols).fit(X.iloc[tr], Y.iloc[tr], pid[tr])
            F1[te] = m.cif(X.iloc[te])
        q = P.scores(Y, F1)
        r = {"inputs": len(cols), "auroc_6m": CS.auroc_ipcw(Y, F1[:, 5], 6, Gc), "auroc_12m": CS.auroc_ipcw(Y, F1[:, 11], 12, Gc),
             "c_index_12m": CS.cindex_ipcw(Y, F1[:, 11], Gc), "calibration_error_12m": q["calibration_error_12m"],
             "predicted_12m": q["predicted_12m"], "observed_12m": q["observed_12m"]}
        out["models"][name] = r
        print(f"   {name:34s} ({len(cols):2d} inputs) AUROC6 {r['auroc_6m']:.3f} AUROC12 {r['auroc_12m']:.3f} "
              f"C {r['c_index_12m']:.3f} | cal12 {r['calibration_error_12m']:.3f} pred/obs12 "
              f"{r['predicted_12m']:.2f}/{r['observed_12m']:.2f}", flush=True)
    return out


def main(out):
    T = P.load_all()
    s = T["static"].copy(); s["Age"] = s.Age.fillna(-1.0); T["static"] = s
    ev = P.event_times(T)
    it = item_table()
    res = {}

    # ---------------- tube need: weight loss >= 10%
    w = NT.weights_table(T)
    e = ev.copy()
    e["tube_t"] = w[w.lost_pct >= 10].groupby("subject_id").t.min().reindex(ev.index)
    e["last_visit"] = w.groupby("subject_id").t.max().reindex(ev.index)
    names = ["q1", "q2", "q3i", "q4", "q5", "q6", "q7", "q8", "q9", "r1", "r2i", "r3i", "q10"]
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, e, L, "tube")
        X = P.features(T, y.index, L); X = NT.extra_features(T, w, X, y.index, L)
        X, icols = item_features(T, it, X, y.index, L, names); X["landmark"] = L
        rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    res["tube need (weight loss >= 10%)"] = evaluate(T, Y, X, pid, {
        "proposed inputs, formula": (TUBE_COLS, "linear"),
        "proposed + all questions, formula": (TUBE_COLS + icols, "linear"),
        "proposed inputs, boosted": (TUBE_COLS, "boosted"),
        "proposed + all questions, boosted": (TUBE_COLS + icols, "boosted"),
    }, "tube need = weight loss >= 10%", TUBE_COLS)

    # ---------------- NIV need: lung test < 50%
    T2 = N.add_r2(dict(T)); ev2 = P.event_times(T2); vc = T2["vc"]
    fvc_t = vc[vc.vc < N.FVC_CUT].groupby("subject_id").t.min().reindex(ev2.index)
    last_vc = vc.groupby("subject_id").t.max().reindex(ev2.index).where(ev2.last_r3.notna())
    names_niv = ["q1", "q2", "q3i", "q4", "q5", "q6", "q7", "q8", "q9", "r1", "r2i", "r3i"]
    variants = {}
    e1 = ev2.copy(); e1["niv_t"] = fvc_t; e1["last_r3"] = last_vc
    variants["as is"] = (e1, False)
    variants["exclude patients already on NIV"] = (e1, True)
    e3 = ev2.copy(); e3["niv_t"] = pd.concat([fvc_t, ev2.niv_t], axis=1).min(axis=1)
    e3["last_r3"] = pd.concat([last_vc, ev2.last_r3], axis=1).max(axis=1)
    variants["NIV start also counts as need"] = (e3, False)
    for vname, (e, excl) in variants.items():
        rows = []
        for L in P.LANDMARKS:
            y, _ = P.cohort(T2, e, L, "niv")
            if excl:
                hi = 7 if L == 0 else L * M + 7
                y = y[~(ev2.niv_t.reindex(y.index) <= hi).values]
            X = P.features(T2, y.index, L)
            X, icols = item_features(T2, it, X, y.index, L, names_niv); X["landmark"] = L
            rows.append((y, X))
        Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
        sets = {"proposed inputs, formula": (NIV_COLS, "linear")}
        if vname == "exclude patients already on NIV":
            sets.update({"proposed + all questions, formula": (NIV_COLS + icols, "linear"),
                         "proposed inputs, boosted": (NIV_COLS, "boosted"),
                         "proposed + all questions, boosted": (NIV_COLS + icols, "boosted")})
        res[f"niv need (lung test < 50%): {vname}"] = evaluate(T2, Y, X, pid, sets, f"NIV need = lung test < 50%, {vname}", NIV_COLS)
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_need_all_items.json"))
