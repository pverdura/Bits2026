"""Improved version of the Weinreich-style model (paper 1), compared like-for-like on PRO-ACT.

Same cohort, same clock (first trial weight) and, in the main comparison, the same outcome
(first weight 5% or more below the reference). What changes:
  1. Updated at every visit: one model, applied at any month since trial entry ("landmark").
  2. Predicts the chance of the event within 3, 6 and 12 months of the landmark.
  3. Adds bulbar and swallowing scores, and time since symptom onset.
  4. Lung capacity recovered from litres where the percentage was not recorded.
  5. Gradient-boosted trees (missing values handled natively) on a discrete-time hazard.
  6. Scored against a trivial baseline, with calibration.
A second run changes the outcome (loss confirmed at the next weighing; death and gastrostomy
treated as competing events).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import sys, json, warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
from alsneed import data as C
import paper1_weinreich as P1

warnings.filterwarnings("ignore")
M, HOR, TOL = C.MONTH, 24, 7 / C.MONTH
LANDMARKS_TRAIN = range(0, 13)
LANDMARKS_EVAL = (0, 3, 6)
HORIZONS = (3, 6, 12)
XGB = dict(objective="binary:logistic", max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8,
           min_child_weight=20, nthread=6, seed=0, tree_method="hist")
ROUNDS = 400


# ----------------------------------------------------------------- data
def prepare():
    df, flow = P1.build()                                   # identical cohort and outcome to the replication
    s = C.load_static(); a = C.load_alsfrs(); g = C.gastrostomy_times(a); w, height = C.load_weight()
    vc, vc_check = C.load_vc_recovered(s, height); death = C.load_death()
    ids = df.index
    df["onset_m0"] = (df.t0 - df.onset_delta) / M           # months from symptom onset to trial entry
    df["bmi0"] = df.weight0 / (height.reindex(ids) / 100) ** 2
    df["gastro_m"] = (g.gastro_t.reindex(ids) - df.t0) / M
    df["death_m"] = (death.reindex(ids) - df.t0) / M

    def rel(x):
        x = x[x.subject_id.isin(ids)].merge(df[["t0", "onset_delta"]], left_on="subject_id", right_index=True)
        x["m"] = (x.t - x.t0) / M; x["m_on"] = (x.t - x.onset_delta) / M
        return x[x.m >= -1].sort_values(["subject_id", "m"])
    W = rel(w.merge(g[["gastro_t"]], left_on="subject_id", right_index=True, how="left"))
    W = W[W.gastro_t.isna() | (W.t < W.gastro_t)]
    W = W[W.m >= -1e-9]
    W["pct"] = 100 * (W.w / W.subject_id.map(df.weight0) - 1)
    A, V = rel(a), rel(vc)

    # ---- alternative outcome: loss confirmed at the next weighing; competing events
    F = W[W.m > 0].copy()
    F["low"] = F.pct <= -5
    F["next_low"] = F.groupby("subject_id").low.shift(-1)
    conf = F[F.low & (F.next_low == True)].groupby("subject_id").m.min()   # noqa: E712
    last = F.groupby("subject_id").m.max().reindex(ids)
    df["time2"] = conf.reindex(ids).fillna(last); df["status2"] = conf.reindex(ids).notna().astype(int)
    comp_t = df.gastro_m.where(df.gastro_m > 0).fillna(df.death_m.where((df.death_m > 0) & (df.death_m <= last + 3)))
    is_comp = (df.status2 == 0) & comp_t.notna()
    df.loc[is_comp, "time2"] = np.maximum(comp_t[is_comp], df.time2[is_comp]); df.loc[is_comp, "status2"] = 2
    over = df.time2 > HOR
    df.loc[over, "time2"] = HOR; df.loc[over, "status2"] = 0
    return df, W, A, V, vc_check, flow


def features_at(df, W, A, V, s):
    """Everything known about each patient s months after trial entry (nothing later is used)."""
    cut = s + TOL
    f = pd.DataFrame(index=df.index)
    w = W[W.m <= cut]; lw = w.drop_duplicates("subject_id", keep="last").set_index("subject_id")
    f["w_pct"] = lw.pct; f["w_since"] = (s - lw.m).clip(lower=0); f["w_min"] = w.groupby("subject_id").pct.min()
    f["w_n"] = w.groupby("subject_id").size()
    f["w_slope"] = C.group_slope(w, "subject_id", "m", "pct")
    f["w_slope_recent"] = C.group_slope(w[w.m >= s - 3.5], "subject_id", "m", "pct")
    a = A[A.m <= cut]; la = a.drop_duplicates("subject_id", keep="last").set_index("subject_id")
    f["frs"] = la.frs48; f["bulbar"] = la.bulbar; f["q3"] = la.q3; f["a_since"] = (s - la.m).clip(lower=0)
    mo = la.m_on.where(la.m_on > 0)
    f["frs_onset_slope"] = (48 - la.frs48) / mo; f["bulbar_onset_slope"] = (12 - la.bulbar) / mo
    f["frs_slope"] = C.group_slope(a, "subject_id", "m", "frs48"); f["bulbar_slope"] = C.group_slope(a, "subject_id", "m", "bulbar")
    f["q3_slope"] = C.group_slope(a, "subject_id", "m", "q3")
    v = V[V.m <= cut]; lv = v.drop_duplicates("subject_id", keep="last").set_index("subject_id")
    f["vc"] = lv.vc; f["v_since"] = (s - lv.m).clip(lower=0); f["vc_slope"] = C.group_slope(v, "subject_id", "m", "vc")
    return f.reindex(df.index)


STATIC_P1 = ["age_onset", "male", "weight0", "site_bulbar", "site_both", "diag_delay_m", "frs_slope_p1", "vc0_p1"]
STATIC_PLUS = ["age_onset", "male", "weight0", "site_bulbar", "site_both", "diag_delay_m", "bmi0", "onset_m0",
               "b_frs", "b_bulbar", "b_q3", "b_frs_onset_slope", "b_bulbar_onset_slope", "b_vc"]
DYNAMIC = ["w_pct", "w_since", "w_min", "w_n", "w_slope", "w_slope_recent", "frs", "bulbar", "q3", "a_since",
           "frs_onset_slope", "bulbar_onset_slope", "frs_slope", "bulbar_slope", "q3_slope", "vc", "v_since", "vc_slope"]
SETS = {"trees_same_inputs": STATIC_P1, "trees_more_inputs": STATIC_PLUS, "trees_updated_each_visit": STATIC_PLUS + DYNAMIC}


def hazard_rows(X, time, status, s, cause=1):
    """Person-period rows: one per patient and month-ahead k, while still at risk."""
    K = HOR - s
    kk = np.arange(1, K + 1)[None, :]
    T, st = time[:, None], status[:, None]
    inc = (T > s + kk - 1) & ((T >= s + kk) | (st > 0))
    ev = (st > 0) & (T <= s + kk) & (T > s + kk - 1)
    i, j = np.where(inc)
    rows = np.column_stack([X[i], np.full(len(i), s), kk[0, j]])
    return rows, (ev & (st == cause))[i, j].astype(float)


def train(feats, cols, time, status, tr, cause=1):
    Xs, ys = [], []
    for s in LANDMARKS_TRAIN:
        at = tr[time[tr] > s]
        if len(at) == 0: continue
        r, y = hazard_rows(feats[s][cols].values[at].astype(float), time[at], status[at], s, cause)
        Xs.append(r); ys.append(y)
    return xgb.train(XGB, xgb.DMatrix(np.vstack(Xs), label=np.concatenate(ys)), ROUNDS)


def hazards(model, feats, cols, te, s):
    K = HOR - s
    X = feats[s][cols].values[te].astype(float)
    rows = np.column_stack([np.repeat(X, K, axis=0), np.full(len(te) * K, s), np.tile(np.arange(1, K + 1), len(te))])
    return model.predict(xgb.DMatrix(rows)).reshape(len(te), K)


def to_surv(h, s):
    S = np.ones((h.shape[0], HOR + 1)); S[:, s + 1:] = np.cumprod(1 - h, axis=1)
    return S


# ----------------------------------------------------------------- scoring
def score(p, time, status, s, h, mask, competing_as_no=False):
    at = mask & (time > s)
    yes = at & (status == 1) & (time <= s + h)
    no = at & (time >= s + h) & ~yes
    if competing_as_no: no |= at & (status == 2) & (time <= s + h)
    keep = yes | no
    y, q = yes[keep].astype(float), np.clip(p[keep], 1e-6, 1 - 1e-6)
    if y.sum() < 10 or (1 - y).sum() < 10: return None
    ref = np.mean((y - y.mean()) ** 2)
    bins = np.array_split(np.argsort(q), 10)
    cal = float(sum(len(b) * abs(y[b].mean() - q[b].mean()) for b in bins) / len(q))
    return {"n": int(keep.sum()), "events": int(y.sum()), "AUROC": float(roc_auc_score(y, q)),
            "Brier_skill": float(1 - np.mean((y - q) ** 2) / ref), "observed_rate": float(y.mean()),
            "mean_predicted": float(q.mean()), "calibration_error": cal}


def table(preds, time, status, mask, competing_as_no=False):
    out = []
    for s in LANDMARKS_EVAL:
        for h in HORIZONS:
            for name, S in preds.items():
                if s not in S: continue
                r = score(1 - S[s][:, s + h], time, status, s, h, mask, competing_as_no)
                if r: out.append({"landmark_m": s, "horizon_m": h, "model": name, **r})
    return out


if __name__ == "__main__":
    df, W, A, V, vc_check, flow = prepare()
    df["frs_slope_p1"], df["vc0_p1"] = df.frs_slope, df.vc0
    n = len(df); time, status = df.time.values, df.event.values
    print("cohort", n, "events", int(status.sum()), "| lung-capacity recovery:", json.dumps(vc_check), flush=True)
    base = features_at(df, W, A, V, 0)
    for c in ("frs", "bulbar", "q3", "frs_onset_slope", "bulbar_onset_slope", "vc"): df["b_" + c] = base[c]
    feats = {s: pd.concat([df[STATIC_P1 + [c for c in STATIC_PLUS if c not in STATIC_P1]], features_at(df, W, A, V, s)], axis=1)
             for s in LANDMARKS_TRAIN}
    miss = {"lung capacity at entry, original": float(df.vc0_p1.isna().mean()), "lung capacity at entry, recovered": float(df.b_vc.isna().mean())}

    # out-of-fold survival curves, conditional on being event-free at each landmark
    P = {k: {s: np.ones((n, HOR + 1)) for s in LANDMARKS_EVAL} for k in SETS}
    P["original_network"] = {s: np.ones((n, HOR + 1)) for s in LANDMARKS_EVAL}
    six = np.where(df.w_time6.notna().values & (time > 6))[0]
    S6 = np.ones((n, HOR + 1))
    P2 = {k: {s: np.ones((n, HOR + 1)) for s in LANDMARKS_EVAL} for k in ("ignoring_competing", "with_competing")}
    time2, status2 = df.time2.values, df.status2.values
    for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(df)):
        # original model (paper 1 replication): network on inputs at entry, never updated
        Xtr, Xte = P1.impute(df[P1.COVS].values[tr].astype(float), df[P1.COVS].values[te].astype(float), f)
        S0 = P1.fit_lh(Xtr, time[tr], status[tr], Xte, seed=f)
        for s in LANDMARKS_EVAL:
            c = S0 / np.clip(S0[:, [s]], 1e-6, None); c[:, :s] = 1
            P["original_network"][s][te] = np.clip(c, 0, 1)
        # original 6-month update model, trained on its own cohort within the training fold
        tr6, te6 = np.intersect1d(tr, six), np.intersect1d(te, six)
        Xtr, Xte = P1.impute(df[P1.COVS6].values[tr6].astype(float), df[P1.COVS6].values[te6].astype(float), f)
        c = P1.fit_lh(Xtr, time[tr6], status[tr6], Xte, seed=f)
        c = c / np.clip(c[:, [6]], 1e-6, None); c[:, :6] = 1
        S6[te6] = np.clip(c, 0, 1)
        # improved models
        for name, cols in SETS.items():
            m = train(feats, cols, time, status, tr)
            for s in LANDMARKS_EVAL: P[name][s][te] = to_surv(hazards(m, feats, cols, te, s), s)
        # alternative outcome with competing events
        cols = SETS["trees_updated_each_visit"]
        m1, m2 = train(feats, cols, time2, status2, tr, 1), train(feats, cols, time2, status2, tr, 2)
        for s in LANDMARKS_EVAL:
            h1, h2 = hazards(m1, feats, cols, te, s), hazards(m2, feats, cols, te, s)
            P2["ignoring_competing"][s][te] = to_surv(h1, s)
            free = np.cumprod(1 - np.clip(h1 + h2, 0, 1), axis=1)
            free = np.column_stack([np.ones(len(te)), free[:, :-1]])
            cif = np.cumsum(h1 * free, axis=1)
            c = np.ones((len(te), HOR + 1)); c[:, s + 1:] = 1 - cif
            P2["with_competing"][s][te] = c
        print(f"  fold {f + 1}/5 done", flush=True)

    allm = np.ones(n, bool); m6 = np.zeros(n, bool); m6[six] = True
    out = {"n": n, "events": int(status.sum()), "cohort_flow": flow, "lung_capacity_recovery": vc_check, "missing_share": miss}
    out["main"] = table(P, time, status, allm)
    # like-for-like at month 6 on the original 6-month cohort (patients with a weight in months 4-6)
    P6 = {k: {6: v[6]} for k, v in P.items()}; P6["original_network_6m_update"] = {6: S6}
    out["month6_same_patients"] = table(P6, time, status, m6)
    # the paper's own three measures, from entry and from month 6
    out["paper_measures"] = {}
    for name, v in P.items():
        out["paper_measures"][name + " | from entry"] = P1.evaluate(v[0], time, status)
        out["paper_measures"][name + " | from month 6"] = P1.evaluate(v[6], time, status, m6)
    out["paper_measures"]["original_network_6m_update | from month 6"] = P1.evaluate(S6, time, status, m6)
    unc = status == 1
    out["paper_measures"]["same guess for everyone | from entry"] = {"MAE_months": float(np.median(np.abs(np.median(time[unc]) - time[unc])))}
    u6 = unc & m6
    out["paper_measures"]["same guess for everyone | from month 6"] = {"MAE_months": float(np.median(np.abs(np.median(time[u6]) - time[u6])))}
    # alternative outcome
    out["alt_outcome"] = {"confirmed_events": int((status2 == 1).sum()), "competing_events": int((status2 == 2).sum()),
                          "unconfirmed_single_low_weights": int(status.sum() - (status2 == 1).sum()),
                          "results": table(P2, time2, status2, allm, competing_as_no=True)}
    imp = train(feats, SETS["trees_updated_each_visit"], time, status, np.arange(n)).get_score(importance_type="total_gain")
    names = SETS["trees_updated_each_visit"] + ["landmark", "months_ahead"]
    tot = sum(imp.values())
    out["importance_share"] = {names[int(k[1:])]: round(v / tot, 4) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])}
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_improved.json"), "w"), indent=1)

    pd.set_option("display.width", 250)
    show = ["landmark_m", "horizon_m", "model", "n", "events", "AUROC", "Brier_skill", "observed_rate", "mean_predicted", "calibration_error"]
    for k in ("main", "month6_same_patients"):
        print("\n==", k); print(pd.DataFrame(out[k])[show].round(3).to_string(index=False))
    print("\n== paper measures"); print(pd.DataFrame(out["paper_measures"]).T.round(3).to_string())
    print("\n== alternative outcome", {k: v for k, v in out["alt_outcome"].items() if k != "results"})
    print(pd.DataFrame(out["alt_outcome"]["results"])[show].round(3).to_string(index=False))
    print("\n== importance", out["importance_share"]); print(miss)
