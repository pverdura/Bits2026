"""Slide 20 (trial patients are not clinic patients): subgroup checks and reweighting to a registry-like mix.

Models (final need models, symptom clock, proposed inputs, out-of-fold predictions, 5-fold patient split):
  tube need = weight loss >= 10%;  NIV need = lung test < 50% (patients already on NIV excluded).
1. Subgroups trials under-represent: bulbar onset, age > 65, women, fast progressors (top quarter of ALSFRS-R speed
   since first symptoms), short diagnostic delay (< 12 months). Weighted AUROC 12 m, C-index, predicted vs observed.
2. Reweighting (raking) PRO-ACT rows to an assumed registry mix, then re-scoring, and refitting with those weights:
   registry  bulbar onset 33%, age > 65 50%, men 55%        (approximate population-registry figures; assumptions)
   + fast    the same, plus fast progressors 40% (instead of 25%)
Run with --site to add site of onset (bulbar / limb) as an input.
Ages: recorded, else from date of birth (need_niv_expanded.fill_age); patients with no age form an "unknown" group.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from alsneed import cohort as P
from alsneed.model import HMAX
from alsneed import censoring as CS
from alsneed import tube as NT
from alsneed import niv as N
from alsneed import cohort as NE
from alsneed import final as S

warnings.filterwarnings("ignore")
M = P.M
W_CAP = CS.W_CAP
TARGETS = {"registry": {"bulbar": 0.33, "old": 0.50, "male": 0.55},
           "registry + fast": {"bulbar": 0.33, "old": 0.50, "male": 0.55, "fast": 0.40}}


# ---------------------------------------------------------------- weighted metrics
def ipcw_case_ctrl(Y, G, h):
    t, s = Y.time.values, Y.status.values
    idx = np.arange(len(Y))
    w = np.zeros(len(Y))
    case = (s == 1) & (t <= h); dctl = (s == 2) & (t <= h); fctl = t > h
    w[case] = 1 / np.maximum(CS.g_at(G, idx[case], t[case], True), 1 / W_CAP)
    w[dctl] = 1 / np.maximum(CS.g_at(G, idx[dctl], t[dctl], True), 1 / W_CAP)
    w[fctl] = 1 / np.maximum(G[idx[fctl], h], 1 / W_CAP)
    return case, dctl | fctl, w


def auroc_w(Y, risk, G, pw, h=12):
    case, ctrl, w = ipcw_case_ctrl(Y, G, h)
    w = w * pw
    return CS.w_auc(risk[case], w[case], risk[ctrl], w[ctrl])


def observed_w(Y, G, pw, h=12):
    """Weighted cumulative incidence at h: IPCW-weighted share of rows with the event by h (death = no event)."""
    case, ctrl, w = ipcw_case_ctrl(Y, G, h)
    w = w * pw
    return float(w[case].sum() / (w[case].sum() + w[ctrl].sum()))


def calib_w(Y, risk, G, pw, h=12, k=5):
    """Mean |predicted - observed| over k risk groups, with weights."""
    q = pd.qcut(pd.Series(risk).rank(method="first"), k, labels=False).values
    errs = []
    for g in range(k):
        m = q == g
        pred = np.average(risk[m], weights=pw[m])
        errs.append(abs(pred - observed_w(Y[m], G[m], pw[m], h)))
    return float(np.mean(errs))


class WClock(S.ClockModel):
    """Symptom-clock model fitted with row weights (population reweighting)."""

    def fit(self, X, y, w_rows):
        from sklearn.preprocessing import StandardScaler, SplineTransformer
        from sklearn.linear_model import LogisticRegression
        from alsneed.model import DiscreteCR
        Z = self.prep(X, fit=True)
        self.feat = list(Z.columns)
        d = Z.assign(landmark=X.landmark.values, time=y.time.values, status=y.status.values)
        m = DiscreteCR(self.feat)
        m.sc = StandardScaler().fit(d[self.feat].values)
        m.spl = SplineTransformer(n_knots=5, degree=3, include_bias=False).fit(np.arange(1, HMAX + 1).reshape(-1, 1).astype(float))
        n, month, yy = m._expand(d)
        m.m = LogisticRegression(C=m.C_reg, max_iter=3000).fit(m._design(d, n, month), yy, sample_weight=w_rows(n, month))
        self.m = m
        return self


# ---------------------------------------------------------------- raking
def rake(groups, targets, iters=50):
    w = np.ones(len(groups))
    for _ in range(iters):
        for k, p in targets.items():
            x = groups[k].values.astype(bool)
            cur = w[x].sum() / w.sum()
            w[x] *= p / cur
            w[~x] *= (1 - p) / (1 - cur)
    return w / w.mean()


def describe(G_):
    return {k: float(G_[k].mean()) for k in ["bulbar", "old", "male", "fast", "short_delay"]}


# ---------------------------------------------------------------- main per model
def run(T, Y, X, pid, cols, label, ages):
    Y, X = Y.reset_index(drop=True), X.reset_index(drop=True)
    st = T["static"].reindex(pid)
    age = ages.reindex(pid).values + X.landmark.values * M / 365.25
    delay = ((st.diag_delta - st.onset_delta) / M).values
    groups = pd.DataFrame({
        "bulbar": (st.site == "bulbar").values, "spinal": (st.site == "limb").values,
        "old": age > 65, "young": age <= 65, "age unknown": np.isnan(age),
        "male": (st.male == 1).values, "female": (st.male == 0).values,
        "fast": (X.frs_pace > X.frs_pace.quantile(0.75)).values, "not fast": (X.frs_pace <= X.frs_pace.quantile(0.75)).values,
        "short_delay": delay < 12, "long_delay": delay >= 12})
    folds = list(GroupKFold(5, shuffle=True, random_state=P.SEED).split(X, groups=pid))
    F1 = np.zeros((len(Y), HMAX))
    for tr, te in folds:
        F1[te] = S.ClockModel(cols, "since_onset").fit(X.iloc[tr], Y.iloc[tr]).cif(X.iloc[te])
    Gc, _, _ = CS.G_cov(T, Y, X, pid, cols)
    r12 = F1[:, 11]
    one = np.ones(len(Y))
    res = {"mix_in_pro_act": describe(groups), "subgroups": {}, "reweighted": {}}
    print(f"\n== {label}: {pd.Series(pid).nunique()} patients, {len(Y)} rows | PRO-ACT mix:",
          {k: round(v, 2) for k, v in res["mix_in_pro_act"].items()})

    def score(mask, pw=None):
        pw = one[mask] if pw is None else pw[mask]
        Ym, rm, Gm = Y[mask], r12[mask], Gc[mask]
        return {"rows": int(mask.sum()), "events": int((Ym.status == 1).sum()),
                "auroc_12m": auroc_w(Ym, rm, Gm, pw), "c_index_12m": CS.cindex_ipcw(Ym, rm, Gm) if pw is None or np.allclose(pw, 1) else None,
                "predicted_12m": float(np.average(rm, weights=pw)), "observed_12m": observed_w(Ym, Gm, pw),
                "calibration_error_12m": calib_w(Ym, rm, Gm, pw)}

    allm = np.ones(len(Y), bool)
    rows = [("all", allm)] + [(g, groups[g].values) for g in
            ["spinal", "bulbar", "young", "old", "age unknown", "male", "female", "not fast", "fast", "long_delay", "short_delay"]]
    for g, m in rows:
        if m.sum() < 200:
            continue
        q = score(m)
        res["subgroups"][g] = q
        print(f"   {g:12s} rows {q['rows']:6d} events {q['events']:5d} | AUROC12 {q['auroc_12m']:.3f} C {q['c_index_12m']:.3f} | "
              f"pred {q['predicted_12m']:.2f} obs {q['observed_12m']:.2f} | cal err {q['calibration_error_12m']:.3f}", flush=True)

    known = ~groups["age unknown"].values & ~st.site.isna().values & ~st.male.isna().values & ~np.isnan(X.frs_pace.values)
    for name, tg in TARGETS.items():
        pw = np.zeros(len(Y))
        pw[known] = rake(groups[known].reset_index(drop=True), tg)
        q = score(known, pw)
        # refit with the population weights (and censoring weights not needed: censoring handled in the likelihood)
        F1w = np.zeros_like(F1)
        for tr, te in folds:
            trk = tr[known[tr]]
            Xt, Yt = X.iloc[trk], Y.iloc[trk]
            wt = pw[trk]
            m = WClock(cols, "since_onset").fit(Xt, Yt, lambda n, month, wt=wt: wt[n])
            F1w[te] = m.cif(X.iloc[te])
        rw = F1w[:, 11]
        q_refit = {"auroc_12m": auroc_w(Y[known], rw[known], Gc[known], pw[known]),
                   "predicted_12m": float(np.average(rw[known], weights=pw[known])),
                   "calibration_error_12m": calib_w(Y[known], rw[known], Gc[known], pw[known])}
        mix = {k: float(np.average(groups[k].values[known], weights=pw[known])) for k in ["bulbar", "old", "male", "fast"]}
        res["reweighted"][name] = {"targets": tg, "achieved_mix": mix, "max_weight": float(pw.max()),
                                   "scored": q, "refit_with_weights": q_refit,
                                   "unweighted_same_rows": score(known)}
        u = res["reweighted"][name]["unweighted_same_rows"]
        print(f"   reweighted to {name:16s} (max weight {pw.max():.1f}): AUROC12 {q['auroc_12m']:.3f} (unweighted {u['auroc_12m']:.3f}) | "
              f"pred {q['predicted_12m']:.2f} obs {q['observed_12m']:.2f} | cal err {q['calibration_error_12m']:.3f} "
              f"(unweighted {u['calibration_error_12m']:.3f}) || refit: AUROC12 {q_refit['auroc_12m']:.3f} pred "
              f"{q_refit['predicted_12m']:.2f} cal err {q_refit['calibration_error_12m']:.3f}", flush=True)
    return res


def add_site(T, X, pid):
    """Site of onset as an input: 1 bulbar, 0 limb, 0.5 both, missing if unknown (gets a missing flag)."""
    site = T["static"].site.reindex(pid)
    X["bulbar_site"] = site.map({"bulbar": 1.0, "limb": 0.0, "both": 0.5}).values
    return X


def main(out, with_site=False):
    T = P.load_all()
    T_age, _ = NE.fill_age(T)
    ages = T_age["static"].Age
    s = T["static"].copy(); s["Age"] = s.Age.fillna(-1.0); T["static"] = s
    ev = P.event_times(T)
    res = {}
    # tube need
    w = NT.weights_table(T)
    e = ev.copy()
    e["tube_t"] = w[w.lost_pct >= 10].groupby("subject_id").t.min().reindex(ev.index)
    e["last_visit"] = w.groupby("subject_id").t.max().reindex(ev.index)
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, e, L, "tube")
        X = P.features(T, y.index, L); X = NT.extra_features(T, w, X, y.index, L); X = S.add_clock(T, X, y.index, L)
        X["landmark"] = L; rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    if with_site:
        X = add_site(T, X.reset_index(drop=True), pid)
    cols = S.TUBE + (["bulbar_site"] if with_site else [])
    res["tube need"] = run(T, Y, X, pid, cols, "tube need = weight loss >= 10%" + (" + site of onset" if with_site else ""), ages)
    # NIV need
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
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    if with_site:
        X = add_site(T2, X.reset_index(drop=True), pid)
    cols = S.NIV + (["bulbar_site"] if with_site else [])
    res["niv need"] = run(T2, Y, X, pid, cols, "NIV need = lung test < 50%" + (" + site of onset" if with_site else ""), ages)
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    if "bulbar_site" not in P.FLAGGED:
        P.FLAGGED.append("bulbar_site")
    site = "--site" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--site"]
    main(args[0] if args else (os.path.join(RESULTS_DIR, "results_representativeness_site.json") if site else os.path.join(RESULTS_DIR, "results_representativeness.json")), site)
