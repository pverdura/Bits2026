"""Censoring weights (IPCW), weighted AUROC and competing-risk C-index."""
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.metrics import roc_auc_score
from . import data as C
from . import cohort as P
from .model import HMAX, DiscreteCR
from . import niv as N
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- from censoring.py
M = P.M
COLS = {"niv need": ["vc", "breath", "vc_pace", "vc_slope", "frs_pace", "frs_slope"],
        "tube": ["bul12", "vc", "bul_pace", "bul_slope", "w_loss"]}
W_CAP = 20.0


# ---------------------------------------------------------------- data
def build(outcome):
    T = P.load_all()
    s = T["static"].copy(); s["Age"] = s.Age.fillna(-1.0); T["static"] = s        # age never an input: keep everyone
    if outcome == "niv need":
        T = N.add_r2(T); e, _, _ = N.need_times(T, P.event_times(T)); kind = "niv"
    else:
        e = P.event_times(T); kind = "tube"
    rows = []
    for L in P.LANDMARKS:
        y, _ = P.cohort(T, e, L, kind); X = P.features(T, y.index, L); X["landmark"] = L; rows.append((y, X))
    Y = pd.concat([r[0] for r in rows]); X = pd.concat([r[1] for r in rows]); pid = Y.index.values
    return T, Y.reset_index(drop=True), X.reset_index(drop=True), pid


def expand(Y):
    """Person-months: row index n, month k (1..), and whether the row ends in month k with status s."""
    k = np.ceil(Y.time.values).astype(int).clip(1, HMAX)
    n = np.repeat(np.arange(len(Y)), k)
    month = np.concatenate([np.arange(1, kk + 1) for kk in k])
    last = np.r_[np.diff(n) != 0, True]
    st = np.where(last, Y.status.values[n], -1)          # -1: still at risk after this month
    return n, month, st


def time_varying(T, X, pid, n, month):
    """At the start of month k after the landmark: ALSFRS-R total drop since the landmark, months since last visit."""
    a = T["alsfrs"][["subject_id", "t", "frs48"]].dropna().sort_values("t")
    start = (X.landmark.values[n] * M + 7 + (month - 1) * M).astype(float)   # landmark window ends at Ld + 7
    q = pd.DataFrame({"subject_id": pid[n], "t": start, "i": np.arange(len(n))}).sort_values("t")
    m = pd.merge_asof(q, a.rename(columns={"t": "t_vis"}).assign(t=lambda d: d.t_vis), on="t", by="subject_id",
                      direction="backward").sort_values("i")
    base = X.frs48.values[n]
    drop = (base - m.frs48.values)
    since = (start - m.t_vis.values) / M
    return np.nan_to_num(drop, nan=0.0), np.nan_to_num(since, nan=0.0)


# ---------------------------------------------------------------- censoring models -> G[i, k] = P(still followed through month k)
def G_km(Y):
    n, month, st = expand(Y)
    at = np.bincount(month, minlength=HMAX + 1)[1:]
    ce = np.bincount(month[st == 0], minlength=HMAX + 1)[1:]
    h = np.where(at > 0, ce / np.maximum(at, 1), 0)
    g = np.r_[1.0, np.cumprod(1 - h)]
    return np.tile(g, (len(Y), 1)), {}


def G_cov(T, Y, X, pid, cols):
    n, month, st = expand(Y)
    prep = P.Model(cols); Z = prep.prep(X, fit=True)
    drop, since = time_varying(T, X, pid, n, month)
    spl = SplineTransformer(n_knots=5, degree=3, include_bias=False).fit(np.arange(1, HMAX + 1).reshape(-1, 1).astype(float))
    feat_names = list(Z.columns) + ["landmark", "frs_drop_since_landmark", "months_since_last_visit"]
    F = np.column_stack([Z.values[n], X.landmark.values[n], drop, since])
    sc = StandardScaler().fit(F)
    D = np.hstack([sc.transform(F), spl.transform(month.reshape(-1, 1).astype(float))])
    y = (st == 0).astype(int)
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(D, y)
    hc = lr.predict_proba(D)[:, 1]
    # survival of censoring through month k, using covariates observed up to that month
    G = np.ones((len(Y), HMAX + 1))
    for i0 in range(1, HMAX + 1):
        sel = month == i0
        G[n[sel], i0] = 1 - hc[sel]
    G = np.cumprod(G, axis=1)                         # months past a row's follow-up keep the last value
    coef = dict(zip(feat_names, np.round(lr.coef_[0][:len(feat_names)], 3)))
    # how well does it predict dropping out?
    # (a) month by month, on observed person-months (uses what happened after the visit)
    info = {"coef_per_sd": coef, "auroc_dropout_monthly": float(roc_auc_score(y, hc))}
    # (b) within 6 months, from the visit only: baseline inputs, hazards for every month 1..6 (no follow-up leakage)
    nb = len(cols) + len(prep.flags) + 1
    lr0 = LogisticRegression(C=1.0, max_iter=3000).fit(np.hstack([sc.transform(F)[:, :nb], D[:, F.shape[1]:]]), y)
    Fb = np.column_stack([Z.values, X.landmark.values])
    S6 = np.ones(len(Y))
    for k6 in range(1, 7):
        Dk = np.hstack([(Fb - sc.mean_[:nb]) / sc.scale_[:nb], spl.transform(np.full((len(Y), 1), float(k6)))])
        S6 *= 1 - lr0.predict_proba(Dk)[:, 1]
    t, s = Y.time.values, Y.status.values
    y6 = (s == 0) & (t <= 6); keep = y6 | (t > 6)
    info["auroc_dropout_6m_from_visit"] = float(roc_auc_score(y6[keep], (1 - S6)[keep]))
    return G, info, (n, month, G)


# ---------------------------------------------------------------- weighted metrics
def g_at(G, rows, t, minus):
    k = np.ceil(t).astype(int) - (1 if minus else 0)
    return G[rows, np.clip(k, 0, HMAX)]


def w_auc(case_r, case_w, ctrl_r, ctrl_w):
    o = np.argsort(ctrl_r); r, w = ctrl_r[o], ctrl_w[o]
    cw = np.r_[0, np.cumsum(w)]
    lo = np.searchsorted(r, case_r, "left"); hi = np.searchsorted(r, case_r, "right")
    num = np.sum(case_w * (cw[lo] + 0.5 * (cw[hi] - cw[lo])))
    return float(num / (case_w.sum() * w.sum()))


def auroc_ipcw(Y, risk, h, G):
    t, s = Y.time.values, Y.status.values
    idx = np.arange(len(Y))
    case = (s == 1) & (t <= h); dctl = (s == 2) & (t <= h); fctl = t > h
    if G is None:
        wc, wd, wf = np.ones(case.sum()), np.ones(dctl.sum()), np.ones(fctl.sum())
    else:
        wc = 1 / np.maximum(g_at(G, idx[case], t[case], True), 1 / W_CAP)
        wd = 1 / np.maximum(g_at(G, idx[dctl], t[dctl], True), 1 / W_CAP)
        wf = 1 / np.maximum(G[idx[fctl], h], 1 / W_CAP)
    ctrl_r = np.r_[risk[dctl], risk[fctl]]; ctrl_w = np.r_[wd, wf]
    return w_auc(risk[case], wc, ctrl_r, ctrl_w)


def cindex_ipcw(Y, risk, G, tau=12, chunk=400):
    """Wolbers competing-risk C truncated at tau. G None = unweighted (censored pairs simply not comparable)."""
    t, s = Y.time.values, Y.status.values
    idx = np.arange(len(Y))
    cases = idx[(s == 1) & (t <= tau)]
    gi_minus = np.ones(len(Y)) if G is None else np.maximum(g_at(G, idx, t, True), 1 / W_CAP)
    num = den = 0.0
    for c0 in range(0, len(cases), chunk):
        ci = cases[c0:c0 + chunk]
        Ti = t[ci][:, None]
        A = t[None, :] > Ti                                      # j still event-free after T_i
        B = (s[None, :] == 2) & (t[None, :] <= Ti)               # j died first: never gets the event
        if G is None:
            wA = np.ones_like(A, dtype=float); wB = wA
        else:
            k = np.clip(np.ceil(t[ci]).astype(int), 0, HMAX)
            gjT = np.maximum(G[:, k].T, 1 / W_CAP)                # G_j(T_i)
            wA = 1 / (gi_minus[ci][:, None] * gjT)
            wB = 1 / (gi_minus[ci][:, None] * gi_minus[None, :])
        W = A * wA + B * wB
        conc = (risk[ci][:, None] > risk[None, :]) + 0.5 * (risk[ci][:, None] == risk[None, :])
        num += float(np.sum(W * conc)); den += float(np.sum(W))
    return num / den


# ---------------------------------------------------------------- weighted outcome model (for check 2c)
class WModel(P.Model):
    def fit(self, X, y, w_rows):
        Z = self.prep(X, fit=True)
        self.feat = list(Z.columns) + ["landmark"]
        d = Z.assign(landmark=X.landmark.values, time=y.time.values, status=y.status.values)
        m = DiscreteCR(self.feat)
        m.sc = StandardScaler().fit(d[self.feat].values)
        m.spl = SplineTransformer(n_knots=5, degree=3, include_bias=False).fit(np.arange(1, HMAX + 1).reshape(-1, 1).astype(float))
        n, month, yy = m._expand(d)
        m.m = LogisticRegression(C=m.C_reg, max_iter=3000).fit(m._design(d, n, month), yy, sample_weight=w_rows(n, month))
        self.m = m
        return self

