"""Discrete-time competing-risks model (DiscreteCR) and its metrics."""
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from lifelines.utils import concordance_index
from . import data as C
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- from paper4_lizio.py
HMAX = 24                       # months of follow-up modelled after each landmark
AF = {"const": 3.324, "age": 0.073, "bulbar": -0.694, "vc": -0.032}


# ----------------------------------------------------------------- model
class DiscreteCR:
    """Monthly hazards of gastrostomy (1) and death (2), multinomial logistic regression on
    covariates + a cubic spline in month (+ optional extra columns such as the landmark)."""

    def __init__(self, cols, C_reg=1.0):
        self.cols, self.C_reg = cols, C_reg

    def _expand(self, d):
        k = np.ceil(d.time.values).astype(int).clip(1, HMAX)
        n = np.repeat(np.arange(len(d)), k)
        month = np.concatenate([np.arange(1, kk + 1) for kk in k])
        last = np.r_[np.diff(n) != 0, True]
        y = np.where(last, d.status.values[n], 0)
        return n, month, y

    def _design(self, d, n, month):
        X = self.sc.transform(d[self.cols].values)[n]
        T = self.spl.transform(month.reshape(-1, 1).astype(float))
        return np.hstack([X, T])

    def fit(self, d):
        self.sc = StandardScaler().fit(d[self.cols].values)
        self.spl = SplineTransformer(n_knots=5, degree=3, include_bias=False).fit(np.arange(1, HMAX + 1).reshape(-1, 1).astype(float))
        n, month, y = self._expand(d)
        self.m = LogisticRegression(C=self.C_reg, max_iter=3000).fit(self._design(d, n, month), y)
        return self

    def cif(self, d):
        """Cumulative incidence of gastrostomy and of death at months 1..HMAX, one row per patient."""
        n = np.repeat(np.arange(len(d)), HMAX)
        month = np.tile(np.arange(1, HMAX + 1), len(d))
        p = self.m.predict_proba(self._design(d, n, month))
        cls = list(self.m.classes_)
        h1 = p[:, cls.index(1)].reshape(len(d), HMAX)
        h2 = p[:, cls.index(2)].reshape(len(d), HMAX) if 2 in cls else np.zeros_like(h1)
        S = np.cumprod(1 - h1 - h2, axis=1)
        Sprev = np.hstack([np.ones((len(d), 1)), S[:, :-1]])
        return np.cumsum(Sprev * h1, axis=1), np.cumsum(Sprev * h2, axis=1)


# ----------------------------------------------------------------- metrics
def aj_cif(time, status, h):
    """Aalen-Johansen cumulative incidence of cause 1 at h (months)."""
    t, s = np.asarray(time), np.asarray(status)
    S, F = 1.0, 0.0
    for u in np.unique(t[(s > 0) & (t <= h)]):
        at = (t >= u).sum()
        d1, d2 = ((t == u) & (s == 1)).sum(), ((t == u) & (s == 2)).sum()
        F += S * d1 / at
        S *= 1 - (d1 + d2) / at
    return F


def auroc_cr(time, status, risk, h):
    """Cases: gastrostomy by h. Controls: event-free beyond h, or died before h without gastrostomy.
    Censored before h: left out."""
    case = (status == 1) & (time <= h)
    ctrl = (time > h) | ((status == 2) & (time <= h))
    keep = case | ctrl
    if case.sum() < 5 or (ctrl & ~case).sum() < 5:
        return np.nan
    return float(roc_auc_score(case[keep], risk[keep]))


def calibration(time, status, pred, h, k=10):
    """Predicted mean vs Aalen-Johansen observed cumulative incidence at h, by risk decile."""
    q = pd.qcut(pd.Series(pred).rank(method="first"), k, labels=False)
    rows = []
    for g in range(k):
        i = (q == g).values
        rows.append({"n": int(i.sum()), "predicted": float(pred[i].mean()), "observed": float(aj_cif(time[i], status[i], h))})
    err = float(np.mean([abs(r["predicted"] - r["observed"]) for r in rows]))
    return {"deciles": rows, "mean_abs_error": err, "predicted_overall": float(pred.mean()), "observed_overall": float(aj_cif(time, status, h))}


def crossing(cif, level):
    """First month where the curve reaches `level` (linear interpolation); NaN if never within HMAX."""
    out = np.full(len(cif), np.nan)
    c = np.hstack([np.zeros((len(cif), 1)), cif])
    grid = np.arange(0, HMAX + 1)
    hit = c >= level
    for i in np.where(hit.any(axis=1))[0]:
        j = hit[i].argmax()
        c0, c1 = c[i, j - 1], c[i, j]
        out[i] = grid[j - 1] + (level - c0) / max(c1 - c0, 1e-9)
    return out

