"""Who drops out? Monthly dropout model, adding information step by step (AUROC on observed person-months):
month only -> + clinical values at the visit -> + decline after the visit -> + prediction visit and missing-value flags.
Models and cohorts as in censoring.py."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.metrics import roc_auc_score
from alsneed import cohort as P
from alsneed import censoring as CS

warnings.filterwarnings("ignore")
for outcome in ["niv need", "tube"]:
    T, Y, X, pid = CS.build(outcome); cols = CS.COLS[outcome]
    n, month, st = CS.expand(Y); y = (st == 0).astype(int)
    Z = P.Model(cols).prep(X, fit=True)
    drop, since = CS.time_varying(T, X, pid, n, month)
    Ms = SplineTransformer(n_knots=5, degree=3, include_bias=False).fit(
        np.arange(1, 25).reshape(-1, 1).astype(float)).transform(month.reshape(-1, 1).astype(float))

    def auc(F=None):
        D = Ms if F is None else np.hstack([StandardScaler().fit_transform(F), Ms])
        return roc_auc_score(y, LogisticRegression(max_iter=3000).fit(D, y).predict_proba(D)[:, 1])

    clin = Z[cols].values[n]
    print(f"{outcome}: month only {auc():.3f} | + clinical values {auc(clin):.3f} | "
          f"+ decline after the visit {auc(np.column_stack([clin, drop, since])):.3f} | "
          f"+ prediction visit & missing flags {auc(np.column_stack([Z.values[n], X.landmark.values[n], drop, since])):.3f}")
