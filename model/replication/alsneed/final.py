"""The final need models: inputs, months-since-symptoms clock (ClockModel)."""
import sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from . import cohort as P
from .model import HMAX, aj_cif, DiscreteCR
from . import tube as NT
from . import niv as N
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- from slide26_checks.py
M = P.M
TUBE = NT.SETS["+ question 3"]                     # bul12, vc, bul_pace, bul_slope, w_loss, w_lost, bmi, q3
TUBE_OWN = ["w_loss", "w_lost", "bmi"]
NIV = ["vc", "breath", "vc_pace", "vc_slope", "frs_pace", "frs_slope"]
NIV_OWN = ["vc", "vc_pace", "vc_slope"]
if "since_onset" not in P.FLAGGED:
    P.FLAGGED.append("since_onset")


class ClockModel(P.Model):
    """P.Model with the time input chosen: 'landmark' (trial clock), 'since_onset' (an ordinary input) or None."""

    def __init__(self, cols, clock):
        super().__init__(cols + (["since_onset"] if clock == "since_onset" else []))
        self.clock = clock

    def fit(self, X, y):
        Z = self.prep(X, fit=True)
        self.feat = list(Z.columns) + (["landmark"] if self.clock == "landmark" else [])
        d = Z.assign(landmark=X.landmark.values, time=y.time.values, status=y.status.values)
        self.m = DiscreteCR(self.feat).fit(d)
        return self

    def cif(self, X):
        return self.m.cif(self.prep(X).assign(landmark=X.landmark.values))[0]


def add_clock(T, X, ids, L):
    X["since_onset"] = ((L * M - T["static"].onset_delta.reindex(ids)) / M).values
    return X

