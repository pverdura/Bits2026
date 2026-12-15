"""Can the need events (and the final need models) warn the doctor that a procedure is due?

Need events (final models): tube need = weight 10% or more below the first weight; NIV need = lung test < 50%
(revised scale). Procedures: tube start (Q3 <= 1, question 5b, or recorded tube placement); NIV start (Q12 <= 3).

A. Timing: for patients who started the procedure, was the need sign seen before, at the same visit, after, or never?
   For patients who reached the sign, how many started the procedure (while followed / within 6 months)?
B. The final need model's risk (cross-validated, 5 folds split by patient, symptom clock) scored against the real
   procedure start from the same visit (death competing; rows where the procedure was already done are left out).
   Reference: the same inputs trained directly on the procedure start (the best this design can do).
C. The app's warning ("likely in the next 6 months" = need risk at 6 months >= 40%) as an alarm for the procedure:
   rows with a known 6-month status only (procedure by 6 months, death by 6 months, or followed past 6 months).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from alsneed import cohort as P
from alsneed.model import HMAX, auroc_cr
from alsneed import tube as NT
from alsneed import niv as N
from alsneed import final as S

warnings.filterwarnings("ignore")
M = P.M
ALARM = 0.40


def timing(sign, proc, ids, last):
    s, p, lf = sign.reindex(ids), proc.reindex(ids), last.reindex(ids)
    st = p.notna(); d = (p - s) / M
    f6 = s.notna() & (lf - s >= 6 * M)
    return {"patients_with_measurements": int(len(ids)), "procedure_starters": int(st.sum()),
            "sign_before": int((st & (d > 0)).sum()), "sign_same_visit": int((st & (d == 0)).sum()),
            "sign_after": int((st & (d < 0)).sum()), "sign_never": int((st & s.isna()).sum()),
            "months_sign_to_procedure_median": float(d[d > 0].median()),
            "months_sign_to_procedure_iqr": [float(d[d > 0].quantile(q)) for q in (.25, .75)],
            "sign_reached": int(s.notna().sum()),
            "sign_then_procedure_while_followed": int((s.notna() & st & (d >= 0)).sum()),
            "sign_with_6m_followup": int(f6.sum()),
            "sign_then_procedure_within_6m": int((f6 & (d >= 0) & (d <= 6)).sum())}


def proc_outcome(T, ev, Y, pid, proc_col, end_col):
    """Time from each row's landmark to the real procedure start, death competing; NaN if already done."""
    e = ev.reindex(pid)
    L = Y.landmark.values; Ld = L * M; hi = np.where(L == 0, 7, Ld + 7)
    evt, end, dth = e[proc_col].values, e[end_col].values, e.death.values
    done = evt <= hi
    hit = ~np.isnan(evt) & (evt <= end)
    dead = ~hit & ~np.isnan(dth) & (dth <= end + P.DEATH_GRACE)
    t_end = np.where(hit, evt, np.where(dead, dth, end))
    out = pd.DataFrame({"time": np.clip((t_end - Ld) / M, 0.01, None), "status": np.where(hit, 1, np.where(dead, 2, 0)),
                        "landmark": L})
    over = out.time > HMAX
    out.loc[over, "time"], out.loc[over, "status"] = HMAX, 0
    return out[~done].reset_index(drop=True), ~done


def cv_risk(cols, X, Y, pid):
    F = np.zeros((len(Y), HMAX))
    for tr, te in GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid):
        F[te] = S.ClockModel(cols, "since_onset").fit(X.iloc[tr], Y.iloc[tr]).cif(X.iloc[te])
    return F


def alarm(Yp, r6):
    t, s = Yp.time.values, Yp.status.values
    case = (s == 1) & (t <= 6)
    known = case | (t > 6) | ((s == 2) & (t <= 6))
    flag = r6 >= ALARM
    c, f, k = case[known], flag[known], known.sum()
    return {"rows_known_6m": int(k), "flagged_pct": float(f.mean()), "procedure_6m_pct": float(c.mean()),
            "ppv": float(c[f].mean()), "procedure_6m_if_not_flagged": float(c[~f].mean()),
            "sensitivity": float(f[c].mean()), "specificity": float((~f[~c]).mean())}


def evaluate(name, T, ev, e_need, outcome, cols, proc_col, end_col, w=None, drop_on_niv=False):
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, e_need, L, outcome)
        if drop_on_niv:
            hi = 7 if L == 0 else L * M + 7
            y = y[~(ev.niv_t.reindex(y.index) <= hi).values]
        X = P.features(T, y.index, L)
        if outcome == "tube":
            X = NT.extra_features(T, w, X, y.index, L)
        X = S.add_clock(T, X, y.index, L); X["landmark"] = L
        rows.append((y, X))
    pid = np.concatenate([r[0].index.values for r in rows])
    Y = pd.concat([r[0] for r in rows]).reset_index(drop=True); X = pd.concat([r[1] for r in rows]).reset_index(drop=True)
    F_need = cv_risk(cols, X, Y, pid)
    Yp, keep = proc_outcome(T, ev, Y, pid, proc_col, end_col)
    Xp, pidp, Fn = X[keep].reset_index(drop=True), pid[keep], F_need[keep]
    F_proc = cv_risk(cols, Xp, Yp, pidp)
    t, s = Yp.time.values, Yp.status.values
    res = {"rows": int(len(Yp)), "patients": int(pd.Series(pidp).nunique()), "procedure_events": int((s == 1).sum()),
           "need_model_vs_need": {"auroc_6m": auroc_cr(Y.time.values, Y.status.values, F_need[:, 5], 6),
                                  "auroc_12m": auroc_cr(Y.time.values, Y.status.values, F_need[:, 11], 12)},
           "need_model_vs_procedure": {"auroc_6m": auroc_cr(t, s, Fn[:, 5], 6), "auroc_12m": auroc_cr(t, s, Fn[:, 11], 12)},
           "procedure_model_vs_procedure": {"auroc_6m": auroc_cr(t, s, F_proc[:, 5], 6),
                                            "auroc_12m": auroc_cr(t, s, F_proc[:, 11], 12)},
           "alarm_need_risk6_ge_40": alarm(Yp, Fn[:, 5])}
    print(f"\n== {name}: {res['rows']} rows, {res['patients']} patients, {res['procedure_events']} procedures")
    for k, v in res.items():
        if isinstance(v, dict):
            print("  ", k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
    return res


def main(out):
    T = P.load_all()
    s = T["static"].copy(); s["Age"] = s.Age.fillna(-1.0); T["static"] = s
    ev = P.event_times(T)
    w = NT.weights_table(T)
    res = {"timing": {}, "models": {}}

    last_w = pd.concat([ev.last_visit, w.groupby("subject_id").t.max().reindex(ev.index)], axis=1).max(axis=1)
    for wl in (5, 10):
        res["timing"][f"tube start vs weight loss >= {wl}%"] = timing(
            w[w.lost_pct >= wl].groupby("subject_id").t.min(), ev.tube_t, w.subject_id.unique(), last_w)

    e = ev.copy()
    e["tube_t"] = w[w.lost_pct >= 10].groupby("subject_id").t.min().reindex(ev.index)
    e["last_visit"] = w.groupby("subject_id").t.max().reindex(ev.index)
    res["models"]["tube"] = evaluate("tube: need model vs tube start", T, ev, e, "tube", S.TUBE, "tube_t", "last_visit", w=w)

    T2 = N.add_r2(dict(T)); ev2 = P.event_times(T2); vc = T2["vc"]
    idv = np.intersect1d(vc.subject_id.unique(), ev2.index[ev2.last_r3.notna()])
    last_v = pd.concat([ev2.last_r3, vc.groupby("subject_id").t.max().reindex(ev2.index)], axis=1).max(axis=1)
    res["timing"]["NIV start vs lung test < 50%"] = timing(
        vc[vc.vc < N.FVC_CUT].groupby("subject_id").t.min(), ev2.niv_t, idv, last_v)
    e = ev2.copy()
    e["niv_t"] = vc[vc.vc < N.FVC_CUT].groupby("subject_id").t.min().reindex(ev2.index)
    e["last_r3"] = vc.groupby("subject_id").t.max().reindex(ev2.index).where(ev2.last_r3.notna())
    res["models"]["niv"] = evaluate("NIV: need model vs NIV start", T2, ev2, e, "niv", S.NIV, "niv_t", "last_r3",
                                    drop_on_niv=True)
    for k, v in res["timing"].items():
        print("\n==", k); print("  ", {a: round(b, 2) if isinstance(b, float) else b for a, b in v.items()})
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_need_vs_procedure.json"))
