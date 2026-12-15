"""How much does the model improve on a simple rule a doctor could use? (talk slide 27: "does it change any decision?")

Doctor's rule: draw a straight line through the measurement that defines the need and see when it crosses the
threshold.
  - NIV need (lung test < 50%): months = (FVC today - 50) / FVC decline per month. Decline from the lung tests of
    the last 6 months (2+ tests, 45+ days apart); with only one test, from the decline since first symptoms
    ((100 - FVC) / months since onset), as a doctor would.
  - Gastrostomy need (weight 10% below the first weight): months = (10 - % lost so far) / % lost per month over the
    last 6 months (2+ weights, 45+ days apart).
  If the line is flat or going up, the rule says "not within 24 months".
Compared with the final models (same rows, 5-fold patient split, symptom clock) and with "the same month for
everyone" (median time to need among training-fold events).

Model month: the conditional median, i.e. the first month where the risk curve reaches half of its 24-month value
("if it happens, most likely by month X").

Metrics:
  1. Timing, on rows whose need was seen: absolute error in months (median, mean), % within 3 and 6 months.
     Predictions are capped at 24 months. Paired patient bootstrap of the mean error saved.
  2. Ranking, on all rows: censoring-weighted AUROC at 6 and 12 months (rule score = -months to threshold).
  3. Timing again, only on visits where the line gives a date within 24 months (fairer to the rule).
Rows where the rule cannot be applied (no recent measurement / no slope) are reported; the comparison is made on
rows where it can.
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

warnings.filterwarnings("ignore")
N_BOOT = 300


def cond_median_month(F):
    """First month (interpolated) where the cumulative incidence reaches half of its 24-month value."""
    half = F[:, -1:] / 2
    c = np.hstack([np.zeros((len(F), 1)), F])
    out = np.full(len(F), float(HMAX))
    for i in range(len(F)):
        j = int(np.argmax(c[i] >= half[i]))
        if j == 0:
            out[i] = 0.0; continue
        c0, c1 = c[i, j - 1], c[i, j]
        out[i] = (j - 1) + (half[i, 0] - c0) / max(c1 - c0, 1e-9)
    return out


def rule_months(level, threshold_gap, rate):
    """Months until a straight line reaches the threshold; NaN if the rule cannot be applied."""
    m = np.where(rate > 0, threshold_gap / np.where(rate > 0, rate, 1), np.inf)
    m = np.where(np.isnan(level) | np.isnan(rate), np.nan, m)
    return np.clip(m, 0, HMAX)


def errors(t, pred):
    e = np.abs(pred - t)
    return {"median_abs_error_months": float(np.median(e)), "mean_abs_error_months": float(np.mean(e)),
            "within_3_months_pct": float(100 * np.mean(e <= 3)), "within_6_months_pct": float(100 * np.mean(e <= 6))}


def boot_saved(pid, t, a, b, rng):
    """Mean absolute error of b minus a (months saved by a), paired patient bootstrap."""
    u = pd.unique(pid); idx = pd.Series(np.arange(len(pid))).groupby(pid).apply(np.array)
    ea, eb = np.abs(a - t), np.abs(b - t)
    out = []
    for _ in range(N_BOOT):
        r = np.concatenate(idx.loc[rng.choice(u, len(u))].values)
        out.append(eb[r].mean() - ea[r].mean())
    return {"months_saved": float(eb.mean() - ea.mean()), "ci": [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]}


def evaluate(T, Y, X, pid, cols, rule, gcols, label):
    Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
    t, s = Y.time.values, Y.status.values
    folds = list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))
    F = np.zeros((len(Y), HMAX)); typical = np.zeros(len(Y))
    for tr, te in folds:
        F[te] = ClockModel(cols, "since_onset").fit(X.iloc[tr], Y.iloc[tr]).cif(X.iloc[te])
        ev = (s[tr] == 1)
        typical[te] = np.median(t[tr][ev])
    model_m = cond_median_month(F)
    ok = ~np.isnan(rule)
    seen = (s == 1) & ok
    rng = np.random.default_rng(P.SEED)
    Gc, _, _ = CS.G_cov(T, Y, X, pid, gcols)
    out = {"rows": int(len(Y)), "rule_applicable_pct": float(100 * ok.mean()),
           "need_seen_rows_where_rule_applies": int(seen.sum()),
           "rule_says_not_within_24m_pct_of_those": float(100 * np.mean(rule[seen] >= HMAX)),
           "timing": {
               "model": errors(t[seen], model_m[seen]),
               "doctor's straight line": errors(t[seen], rule[seen]),
               "same month for everyone": errors(t[seen], typical[seen]),
               "model vs straight line": boot_saved(pid[seen], t[seen], model_m[seen], rule[seen], rng),
               "model vs same month": boot_saved(pid[seen], t[seen], model_m[seen], typical[seen], rng)},
           "timing_only_where_line_gives_a_date": {},
           "ranking_auroc": {}}
    dated = seen & (rule < HMAX)            # fairer to the rule: only visits where the line crosses within 24 months
    out["timing_only_where_line_gives_a_date"] = {
        "rows": int(dated.sum()), "model": errors(t[dated], model_m[dated]),
        "doctor's straight line": errors(t[dated], rule[dated]),
        "same month for everyone": errors(t[dated], typical[dated]),
        "model vs straight line": boot_saved(pid[dated], t[dated], model_m[dated], rule[dated], rng)}
    sub = Y[ok].reset_index(drop=True); G = Gc[ok]
    for h in (6, 12):
        out["ranking_auroc"][f"{h}m"] = {
            "model": CS.auroc_ipcw(sub, F[ok, h - 1], h, G),
            "doctor's straight line": CS.auroc_ipcw(sub, -rule[ok], h, G)}
    print(f"\n== {label}: {out['rows']} rows, rule applies to {out['rule_applicable_pct']:.0f}%, "
          f"{out['need_seen_rows_where_rule_applies']} rows with need seen")
    for k, v in out["timing"].items():
        print(f"   {k:28s} {json.dumps(v, default=float)}")
    print(f"   only where the line gives a date: {json.dumps(out['timing_only_where_line_gives_a_date'], default=float)}")
    print(f"   rule says 'not within 24 m' for {out['rule_says_not_within_24m_pct_of_those']:.0f}% of rows that did reach need")
    print(f"   ranking AUROC: {json.dumps(out['ranking_auroc'], default=float)}", flush=True)
    return out


def main(path):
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
        X["landmark"] = L; rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    rule = rule_months(X.w_lost.values, 10 - X.w_lost.values, X.w_loss.values)
    res["gastrostomy need"] = evaluate(T, Y, X, pid, TUBE, rule, TUBE, "gastrostomy need (weight -10%)")

    T2 = N.add_r2(dict(T)); ev2 = P.event_times(T2); vc = T2["vc"]
    e = ev2.copy()
    e["niv_t"] = vc[vc.vc < N.FVC_CUT].groupby("subject_id").t.min().reindex(ev2.index)
    e["last_r3"] = vc.groupby("subject_id").t.max().reindex(ev2.index).where(ev2.last_r3.notna())
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T2, e, L, "niv")
        hi = 7 if L == 0 else L * M + 7
        y = y[~(ev2.niv_t.reindex(y.index) <= hi).values]
        X = P.features(T2, y.index, L); X = add_clock(T2, X, y.index, L); X["landmark"] = L
        rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    rate = X.vc_slope.fillna(X.vc_pace).values
    rule = rule_months(X.vc.values, X.vc.values - N.FVC_CUT, rate)
    res["NIV need"] = evaluate(T2, Y, X, pid, NIV, rule, NIV, "NIV need (FVC < 50%)")
    json.dump(res, open(path, "w"), indent=1, default=float)
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_vs_doctor_rule.json"))
