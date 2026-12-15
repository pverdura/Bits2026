"""Boosted-trees version of the competing-risks model."""
import sys, json, warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from . import cohort as P
from .model import HMAX, crossing
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- from flexible_model.py
XGB = dict(objective="multi:softprob", num_class=3, max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8,
           min_child_weight=50, reg_lambda=5, nthread=8, seed=P.SEED, tree_method="hist", eval_metric="mlogloss")


def expand(X, y):
    """One row per patient-month at risk: inputs + month, label 0 = neither, 1 = event, 2 = death."""
    k = np.ceil(y.time.values).astype(int).clip(1, HMAX)
    n = np.repeat(np.arange(len(y)), k)
    month = np.concatenate([np.arange(1, kk + 1) for kk in k])
    last = np.r_[np.diff(n) != 0, True]
    lab = np.where(last, y.status.values[n], 0)
    Z = X.values[n]
    return np.column_stack([Z, month]), lab


class Boosted:
    def __init__(self, cols):
        self.cols = cols + ["landmark"]

    def fit(self, X, y, groups):
        X = X[self.cols].reset_index(drop=True); y = y.reset_index(drop=True)
        tr, va = next(GroupShuffleSplit(1, test_size=0.2, random_state=P.SEED).split(X, groups=groups))
        dtr = xgb.DMatrix(*expand(X.iloc[tr], y.iloc[tr])); dva = xgb.DMatrix(*expand(X.iloc[va], y.iloc[va]))
        m = xgb.train(XGB, dtr, 3000, evals=[(dva, "va")], early_stopping_rounds=50, verbose_eval=False)
        self.rounds = m.best_iteration + 1
        self.m = xgb.train(XGB, xgb.DMatrix(*expand(X, y)), self.rounds)    # refit on all training patients
        return self

    def cif(self, X):
        X = X[self.cols]
        n = np.repeat(np.arange(len(X)), HMAX)
        month = np.tile(np.arange(1, HMAX + 1), len(X))
        p = self.m.predict(xgb.DMatrix(np.column_stack([X.values[n], month])))
        h1, h2 = p[:, 1].reshape(len(X), HMAX), p[:, 2].reshape(len(X), HMAX)
        S = np.cumprod(1 - h1 - h2, axis=1)
        Sprev = np.hstack([np.ones((len(X), 1)), S[:, :-1]])
        return np.cumsum(Sprev * h1, axis=1)

