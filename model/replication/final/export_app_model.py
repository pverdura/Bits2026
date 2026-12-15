"""Fit the two final need models on all PRO-ACT rows and export them for the app (reports/app/model.js).

Tube need = weight loss >= 10%; NIV need = lung test < 50% (revised scale, not already on NIV). Symptom clock,
final inputs, no age, no medication (slide26_checks.ClockModel with "since_onset").
Exported per model: input columns, clipping limits, medians, missing flags, feature order, scaler, the spline basis
for months 1..24, and the multinomial logistic coefficients (classes 0 = neither, 1 = need, 2 = death).
Also exports the joint "which need comes first" model (evidence/which_first.py) as "first": classes 0 = nothing,
1 = tube need first, 2 = NIV need first, 3 = death first.
Also writes reports/app/check_cases.json: example feature rows with their Python risks, to test the JavaScript port.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import json, os, warnings
import numpy as np
import pandas as pd
from alsneed import cohort as P
from alsneed.model import HMAX
from alsneed import tube as NT
from alsneed import niv as N
from alsneed import final as S

warnings.filterwarnings("ignore")
M = P.M
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "reports", "app")


def export(m, X):
    d = m.m
    months = np.arange(1, HMAX + 1).reshape(-1, 1).astype(float)
    lr = d.m
    return {
        "cols": m.cols,
        "clip": {c: [float(m.lo[c]), float(m.hi[c])] for c in m.lo},
        "median": {c: float(m.med[c]) for c in m.cols},
        "flags": m.flags,
        "feat": m.feat,
        "scaler_mean": d.sc.mean_.tolist(), "scaler_scale": d.sc.scale_.tolist(),
        "spline": d.spl.transform(months).tolist(),
        "classes": [int(c) for c in lr.classes_],
        "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist(),
        "fast_pace_p75": float(X.frs_pace.quantile(0.75)) if "frs_pace" in X else None,
        "train_rows": int(len(X)),
    }


def cases(m, X, n=6):
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), n, replace=False)
    out = []
    for i in idx:
        row = X.iloc[[i]]
        F1 = m.cif(row)[0]
        out.append({"x": {c: (None if pd.isna(row[c].iloc[0]) else float(row[c].iloc[0])) for c in m.cols},
                    "risk_3_6_12": [float(F1[2]), float(F1[5]), float(F1[11])]})
    return out


def main():
    T = P.load_all()
    s = T["static"].copy(); s["Age"] = s.Age.fillna(-1.0); T["static"] = s
    ev = P.event_times(T)
    models, checks = {}, {}

    w = NT.weights_table(T)
    e = ev.copy()
    e["tube_t"] = w[w.lost_pct >= 10].groupby("subject_id").t.min().reindex(ev.index)
    e["last_visit"] = w.groupby("subject_id").t.max().reindex(ev.index)
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, e, L, "tube")
        X = P.features(T, y.index, L); X = NT.extra_features(T, w, X, y.index, L); X = S.add_clock(T, X, y.index, L)
        X["landmark"] = L; rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]).reset_index(drop=True); X = pd.concat([r[1] for r in rows]).reset_index(drop=True)
    m = S.ClockModel(S.TUBE, "since_onset").fit(X, Y)
    models["tube"] = export(m, X); checks["tube"] = cases(m, X)

    T2 = N.add_r2(dict(T)); ev2 = P.event_times(T2); vc = T2["vc"]
    e = ev2.copy()
    e["niv_t"] = vc[vc.vc < N.FVC_CUT].groupby("subject_id").t.min().reindex(ev2.index)
    e["last_r3"] = vc.groupby("subject_id").t.max().reindex(ev2.index).where(ev2.last_r3.notna())
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T2, e, L, "niv")
        hi = 7 if L == 0 else L * M + 7
        y = y[~(ev2.niv_t.reindex(y.index) <= hi).values]
        X = P.features(T2, y.index, L); X = S.add_clock(T2, X, y.index, L); X["landmark"] = L
        rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]).reset_index(drop=True); X = pd.concat([r[1] for r in rows]).reset_index(drop=True)
    m = S.ClockModel(S.NIV, "since_onset").fit(X, Y)
    models["niv"] = export(m, X); checks["niv"] = cases(m, X)

    # which need comes first (evidence/which_first.py): tube need first, NIV need first, death first
    from evidence import which_first as WF
    Yj, Xj, _ = WF.build()
    Yj, Xj = Yj.reset_index(drop=True), Xj.reset_index(drop=True)
    m = WF.JointModel(WF.JOINT + ["since_onset"]).fit(Xj, Yj)
    models["first"] = export(m, Xj)
    rng = np.random.default_rng(0)
    checks["first"] = [{"x": {c: (None if pd.isna(Xj[c].iloc[i]) else float(Xj[c].iloc[i])) for c in m.cols},
                        "cif_12m_tube_niv_death": [float(v) for v in m.cif(Xj.iloc[[i]])[0, 11]]}
                       for i in rng.choice(len(Xj), 6, replace=False)]

    os.makedirs(OUT, exist_ok=True)
    meta = {"month_days": M, "snap_days": P.SNAP, "last_days": P.LAST, "min_span_days": P.MIN_SPAN,
            "fvc_cut": N.FVC_CUT, "weight_loss_cut": 10}
    with open(os.path.join(OUT, "model.js"), "w") as f:
        f.write("// Generated by replication/final/export_app_model.py. Do not edit by hand.\n")
        f.write("window.ALS_MODELS = " + json.dumps({"meta": meta, **models}) + ";\n")
    json.dump(checks, open(os.path.join(OUT, "check_cases.json"), "w"), indent=1)
    print("wrote", os.path.join(OUT, "model.js"), {k: (len(v["feat"]), v["train_rows"]) for k, v in models.items()})


if __name__ == "__main__":
    main()
