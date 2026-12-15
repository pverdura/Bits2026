"""Which need comes first: feeding tube or NIV? (talk slides 9 and 24)

The talk: the tube should be placed before breathing becomes too weak, and "will breathing get worse first?" is a
competing-risks question. Our two final models are separate. Here one joint model has four monthly outcomes:
tube need first (weight 10% below the first weight), NIV need first (lung test < 50%), death first, or nothing yet.

Patients: at risk of both needs at the prediction visit (intersection of the two final cohorts: revised score,
not on NIV, neither need reached yet, alive, seen again). Follow-up: while both weight and lung test are still
being measured (min of last weight and last lung test), so "which first" can be seen. Ties (both needs first seen on
the same day) count as "NIV need first": by then the lung test is already below 50%, past the safe window for the
tube. A sensitivity run drops ties.

Compared, on the same rows and the same patient folds:
  - joint model (union of both final input lists + months since first symptoms)
  - the two separate final models, each trained on its own cohort, combined: tube share = F_tube / (F_tube + F_niv)
  - lung test alone (higher FVC -> tube first more likely), what a doctor might use without a model
Metrics (patients censored before the horizon left out): AUROC for "tube need first by 12 m" and "NIV need first by
12 m"; "which first" AUROC among rows whose first need was seen within 24 months; calibration against an
Aalen-Johansen estimate with 3 causes; paired patient bootstrap for differences.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import json, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from alsneed import cohort as P
from alsneed.model import HMAX, DiscreteCR
from alsneed import tube as NT
from alsneed import niv as N
from alsneed.final import M, TUBE, NIV, ClockModel, add_clock

warnings.filterwarnings("ignore")
JOINT = list(dict.fromkeys(TUBE + NIV))
N_BOOT = 300
CAUSES = {1: "tube need first", 2: "NIV need first", 3: "death first"}


# ----------------------------------------------------------------- joint model (3 causes)
class JointCR(DiscreteCR):
    def cif(self, d):
        n = np.repeat(np.arange(len(d)), HMAX)
        month = np.tile(np.arange(1, HMAX + 1), len(d))
        p = self.m.predict_proba(self._design(d, n, month))
        cls = list(self.m.classes_)
        h = np.stack([p[:, cls.index(k)].reshape(len(d), HMAX) if k in cls else np.zeros((len(d), HMAX))
                      for k in (1, 2, 3)], axis=2)
        S = np.cumprod(1 - h.sum(axis=2), axis=1)
        Sprev = np.hstack([np.ones((len(d), 1)), S[:, :-1]])
        return np.cumsum(Sprev[:, :, None] * h, axis=1)          # (patients, months, causes 1..3)


class JointModel(P.Model):
    def fit(self, X, y):
        Z = self.prep(X, fit=True)
        self.feat = list(Z.columns)
        self.m = JointCR(self.feat).fit(Z.assign(time=y.time.values, status=y.status.values))
        return self

    def cif(self, X):
        return self.m.cif(self.prep(X))


# ----------------------------------------------------------------- metrics
def aj(time, status, h, k):
    """Aalen-Johansen cumulative incidence of cause k by h months, any number of causes."""
    S, F = 1.0, 0.0
    for u in np.unique(time[(status > 0) & (time <= h)]):
        at = (time >= u).sum()
        dk, dall = ((time == u) & (status == k)).sum(), ((time == u) & (status > 0)).sum()
        F += S * dk / at
        S *= 1 - dall / at
    return F


def auc_cause(t, s, risk, k, h=12):
    case = (s == k) & (t <= h)
    ctrl = ((t > h) | ((s > 0) & (s != k) & (t <= h))) & ~case
    keep = case | ctrl
    return float(roc_auc_score(case[keep], risk[keep]))


def auc_first(t, s, score, h=HMAX):
    """Among rows whose first need (tube or NIV) was seen within h: does score rank tube-first above NIV-first?"""
    keep = np.isin(s, [1, 2]) & (t <= h)
    return float(roc_auc_score(s[keep] == 1, score[keep]))


def boot(pid, fn, a, b, rng):
    u = pd.unique(pid); idx = pd.Series(np.arange(len(pid))).groupby(pid).apply(np.array)
    out = []
    for _ in range(N_BOOT):
        r = np.concatenate(idx.loc[rng.choice(u, len(u))].values)
        out.append(fn(r, a) - fn(r, b))
    d = fn(np.arange(len(pid)), a) - fn(np.arange(len(pid)), b)
    return {"diff": float(d), "ci": [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]}


def calib(t, s, F, k, h=12, q=10):
    pred = F[:, h - 1, k - 1] if F.ndim == 3 else F
    g = pd.qcut(pd.Series(pred).rank(method="first"), q, labels=False).values
    err = np.mean([abs(pred[g == i].mean() - aj(t[g == i], s[g == i], h, k)) for i in range(q)])
    return {"predicted": float(pred.mean()), "observed": float(aj(t, s, h, k)), "mean_abs_error_deciles": float(err)}


# ----------------------------------------------------------------- data
def build():
    T = P.load_all()
    s = T["static"].copy(); s["Age"] = s.Age.fillna(-1.0); T["static"] = s
    T = N.add_r2(dict(T)); ev = P.event_times(T)
    w = NT.weights_table(T); vc = T["vc"]
    tube_t = w[w.lost_pct >= 10].groupby("subject_id").t.min().reindex(ev.index)
    tube_end = w.groupby("subject_id").t.max().reindex(ev.index)
    niv_t = vc[vc.vc < N.FVC_CUT].groupby("subject_id").t.min().reindex(ev.index)
    niv_end = vc.groupby("subject_id").t.max().reindex(ev.index).where(ev.last_r3.notna())
    et = ev.copy(); et["tube_t"], et["last_visit"] = tube_t, tube_end
    en = ev.copy(); en["niv_t"], en["last_r3"] = niv_t, niv_end

    rows, sep = [], {"tube": [], "niv": []}
    for L in P.LANDMARKS:
        hi = 7 if L == 0 else L * M + 7
        yt, _ = P.cohort(T, et, L, "tube")
        yn, _ = P.cohort(T, en, L, "niv")
        yn = yn[~(ev.niv_t.reindex(yn.index) <= hi).values]                 # already on NIV
        for k, y in [("tube", yt), ("niv", yn)]:                           # separate final models' training rows
            X = P.features(T, y.index, L); X = NT.extra_features(T, w, X, y.index, L); X = add_clock(T, X, y.index, L)
            X["landmark"] = L; sep[k].append((y, X))
        ids = yt.index.intersection(yn.index)
        end = np.fmin(tube_end.reindex(ids), niv_end.reindex(ids))
        tt, nt, d = tube_t.reindex(ids), niv_t.reindex(ids), ev.death.reindex(ids)
        tt = tt.where(tt <= end); nt = nt.where(nt <= end)
        first = np.fmin(tt, nt)
        hit = first.notna()
        cause = np.where(hit, np.where(tt.notna() & ((nt.isna()) | (tt < nt)), 1, 2), 0)
        tie = (hit & tt.notna() & nt.notna() & (tt == nt)).values
        dead = ~hit & d.notna() & (d <= end + P.DEATH_GRACE)
        t_end = np.where(hit, first, np.where(dead, d, end))
        y = pd.DataFrame(index=ids)
        y["time"] = np.clip((t_end - L * M) / M, 0.01, None)
        y["status"] = np.where(hit, cause, np.where(dead, 3, 0))
        y["tie"] = tie
        y["gap_months"] = ((nt - tt).abs() / M).values                   # both seen: months between the two needs
        over = y.time > HMAX
        y.loc[over, "time"], y.loc[over, "status"] = HMAX, 0
        X = P.features(T, ids, L); X = NT.extra_features(T, w, X, ids, L); X = add_clock(T, X, ids, L)
        X["landmark"] = L
        rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows])
    sep = {k: (pd.concat([r[0] for r in v]), pd.concat([r[1] for r in v])) for k, v in sep.items()}
    return Y, X, sep


# ----------------------------------------------------------------- run
def run(Y, X, sep, label):
    pid = Y.index.values
    Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
    t, s = Y.time.values, Y.status.values
    upid = pd.unique(np.r_[pid, sep["tube"][0].index.values, sep["niv"][0].index.values])
    fold_of = pd.Series(np.random.default_rng(P.SEED).permutation(np.arange(len(upid)) % 5), index=upid)  # patient -> fold
    fj = fold_of.reindex(pid).values
    FJ = np.zeros((len(Y), HMAX, 3)); FT = np.zeros((len(Y), HMAX)); FN = np.zeros((len(Y), HMAX))
    for f in range(5):
        tr, te = fj != f, fj == f
        FJ[te] = JointModel(JOINT + ["since_onset"]).fit(X[tr], Y[tr]).cif(X[te])
        for k, cols, F in [("tube", TUBE, FT), ("niv", NIV, FN)]:
            ys, xs = sep[k]
            str_ = fold_of.reindex(ys.index.values).values != f
            m = ClockModel(cols, "since_onset").fit(xs[str_].reset_index(drop=True), ys[str_].reset_index(drop=True))
            F[te] = m.cif(X[te])
    rng = np.random.default_rng(P.SEED)
    share_j = FJ[:, -1, 0] / np.clip(FJ[:, -1, 0] + FJ[:, -1, 1], 1e-9, None)
    share_s = FT[:, -1] / np.clip(FT[:, -1] + FN[:, -1], 1e-9, None)
    fvc = X.vc.fillna(X.vc.median()).values
    first_fn = lambda r, sc: auc_first(t[r], s[r], sc[r])
    obs = (s > 0) & (t <= HMAX)
    out = {
        "rows": int(len(Y)), "patients": int(pd.Series(pid).nunique()),
        "first_seen_within_24m": {CAUSES[k]: int(((s == k) & obs).sum()) for k in (1, 2, 3)},
        "censored": int((s == 0).sum()), "ties_counted_as_niv_first": int(Y.tie.sum()),
        "observed_by_12m": {CAUSES[k]: aj(t, s, 12, k) for k in (1, 2, 3)},
        "months_between_needs_when_both_seen": Y.gap_months.describe()[["count", "25%", "50%", "75%"]].to_dict(),
        "which_first_auroc": {
            "joint": first_fn(np.arange(len(Y)), share_j),
            "separate models combined": first_fn(np.arange(len(Y)), share_s),
            "lung test alone": first_fn(np.arange(len(Y)), fvc),
            "joint - separate": boot(pid, first_fn, share_j, share_s, rng),
            "joint - lung test alone": boot(pid, first_fn, share_j, fvc, rng)},
        "first_by_12m_auroc": {
            "tube need first: joint": auc_cause(t, s, FJ[:, 11, 0], 1),
            "tube need first: separate tube model": auc_cause(t, s, FT[:, 11], 1),
            "NIV need first: joint": auc_cause(t, s, FJ[:, 11, 1], 2),
            "NIV need first: separate NIV model": auc_cause(t, s, FN[:, 11], 2),
            "death first: joint": auc_cause(t, s, FJ[:, 11, 2], 3)},
        "calibration_12m": {
            "tube need first: joint": calib(t, s, FJ, 1), "NIV need first: joint": calib(t, s, FJ, 2),
            "death first: joint": calib(t, s, FJ, 3),
            "tube need first: separate tube model": calib(t, s, FT[:, 11], 1),
            "NIV need first: separate NIV model": calib(t, s, FN[:, 11], 2)},
        "which_first_auroc_by_visit": {str(L): auc_first(t[X.landmark.values == L], s[X.landmark.values == L],
                                                         share_j[X.landmark.values == L]) for L in P.LANDMARKS},
    }
    # the doctor's question at the visit: predicted chance that NIV need comes before tube need
    p_niv_first = 1 - share_j
    out["predicted_niv_before_tube"] = {"mean": float(p_niv_first.mean()),
                                        "share_of_visits_over_50pct": float((p_niv_first > 0.5).mean())}
    print(f"\n== {label}: {out['patients']} patients, {out['rows']} rows")
    for k, v in out.items():
        if k not in ("rows", "patients"):
            print(f"  {k}: {json.dumps(v, default=float)}", flush=True)
    return out


def main(path):
    Y, X, sep = build()
    res = {"main (ties = NIV first)": run(Y, X, sep, "main")}
    keep = ~Y.tie.values
    res["sensitivity: ties dropped"] = run(Y[keep], X[keep], sep, "ties dropped")
    json.dump(res, open(path, "w"), indent=1, default=float)
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_which_first.json"))
