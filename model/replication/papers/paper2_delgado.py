"""Replication of Delgado-SanMartin et al. (2025 preprint) on PRO-ACT.

Outcome: time from symptom onset to gastrostomy insertion (3-year window).
Feature sets: "baseline" (static) vs "longitudinal" (decline classes, 5% weight-loss class, initial slopes).
Models: linear Cox, XGBoost Cox, XGBoost regression on pseudo-observations ("MAEPO").

Two variants are run:
  A "paper-like": longitudinal features use every visit up to the event / end of follow-up.
  B "landmark":   longitudinal features use only the first 90 days in the trial, and only patients
                  still gastrostomy-free at day 90 are predicted. This is the leakage-free version.
See README.md for deviations (no Mplus latent classes, PRO-ACT only, no Optuna search).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import sys, json, warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sksurv.metrics import concordance_index_ipcw
from sksurv.util import Surv
from alsneed import data as C

warnings.filterwarnings("ignore")
TMAX = 1080
GRID = np.arange(0, TMAX + 1, 30)
SEED = 0
MARKERS = {"frs48": (48, 4), "bulbar": (12, 4), "q3": (4, 3), "vc": (100, 3)}   # (value at onset, n classes)
BASE = ["male", "age_onset", "site_bulbar", "site_both", "el_escorial", "vc0", "diag_delay_m"]
LONG = ["cls_frs48", "cls_bulbar", "cls_q3", "cls_vc", "wl5", "wl5_time", "frs_slope0", "bulbar_slope0"]
KS = np.concatenate([[0], np.logspace(-4, 0, 80)])  # candidate decay rates per month


def decay_rates(obs, col, ymax):
    """Per-patient rate k of y = ymax * exp(-k * months since onset), by least squares over a grid."""
    o = obs.dropna(subset=[col])
    o = o[o.m_on > 0]
    pred = ymax * np.exp(-np.outer(o.m_on.values, KS))
    sse = pd.DataFrame((pred - o[col].values[:, None]) ** 2).groupby(o.subject_id.values).sum()
    return pd.Series(KS[sse.values.argmin(axis=1)], index=sse.index)


def build(variant):
    s = C.load_static(); a = C.load_alsfrs(); g = C.gastrostomy_times(a); w, _ = C.load_weight(); vc = C.load_vc()
    df = g.join(s, how="inner")
    flow = {"subjects with ALSFRS": len(df)}
    df = df[df.onset_delta.notna()]; flow["symptom onset date known"] = len(df)
    df = df[~df.prevalent]; flow["not on gastrostomy at first visit"] = len(df)
    df["entry"] = df.first_visit - df.onset_delta
    df["event"] = df.gastro_t.notna().astype(int)
    df["time"] = df.gastro_t.fillna(df.last_visit) - df.onset_delta
    df.loc[df.time > TMAX, ["event", "time"]] = [0, TMAX]
    # observation window for the longitudinal features (trial days)
    if variant == "A":
        df["obs_end"] = df.gastro_t.fillna(df.last_visit) - np.where(df.gastro_t.notna(), 1, 0)
        df = df[(df.time > df.entry) & (df.entry < TMAX)]
        df["pred_time"] = df.entry
    else:
        df["obs_end"] = df.first_visit + 90
        df["pred_time"] = df.entry + 90
        df = df[(df.time > df.pred_time) & (df.pred_time < TMAX)]
    flow["at risk inside the 3-year window" + (" at day 90" if variant == "B" else "")] = len(df)

    def window(x):
        x = x[x.subject_id.isin(df.index)].merge(df[["onset_delta", "obs_end", "first_visit"]], left_on="subject_id", right_index=True)
        x = x[x.t <= x.obs_end].copy()
        x["m_on"] = (x.t - x.onset_delta) / C.MONTH
        return x[x.m_on * C.MONTH <= TMAX]

    aw, vw, ww = window(a), window(vc), window(w)
    rates = pd.DataFrame({m: decay_rates(vw if m == "vc" else aw, m, y) for m, (y, _) in MARKERS.items()}).reindex(df.index)
    f0 = aw.sort_values("t").drop_duplicates("subject_id").set_index("subject_id")
    df["frs_slope0"] = ((48 - f0.frs48) / f0.m_on.where(f0.m_on > 0)).reindex(df.index)
    df["bulbar_slope0"] = ((12 - f0.bulbar) / f0.m_on.where(f0.m_on > 0)).reindex(df.index)
    v0 = vw[(vw.t - vw.first_visit).abs() <= 30].drop_duplicates("subject_id").set_index("subject_id")
    df["vc0"] = v0.vc.reindex(df.index)
    ww["rel"] = ww.w / ww.groupby("subject_id").w.transform("first")
    has_w = ww.groupby("subject_id").size()
    loss = ww[ww.rel <= 0.95].groupby("subject_id").m_on.min() * C.MONTH
    df["wl5"] = loss.notna().reindex(df.index).fillna(False).astype(float).where(has_w.reindex(df.index).notna())
    df["wl5_time"] = loss.reindex(df.index)
    df["site_bulbar"] = (df.site == "bulbar").astype(float).where(df.site.notna())
    df["site_both"] = (df.site == "both").astype(float).where(df.site.notna())
    return df, rates, flow


def add_classes(rates, tr, te):
    """Decline classes: 1-D k-means on the log decay rate, fitted on the training fold, ordered slow -> fast."""
    out = {}
    for m, (_, n) in MARKERS.items():
        z = np.log(rates[m].values + 1e-4)
        ok = ~np.isnan(z)
        km = KMeans(n, n_init=5, random_state=SEED).fit(z[tr][ok[tr]].reshape(-1, 1))
        order = np.argsort(np.argsort(km.cluster_centers_.ravel()))
        c = np.full(len(z), np.nan)
        c[ok] = order[km.predict(z[ok].reshape(-1, 1))]
        out["cls_" + m] = c
    return pd.DataFrame(out, index=rates.index)


def pseudo_times(t, e):
    """Censored times are replaced by t + expected residual time given survival to t (Kaplan-Meier 'margin')."""
    km = KaplanMeierFitter().fit(t, e)
    S = np.clip(km.survival_function_at_times(GRID).values, 1e-6, 1)
    area = np.concatenate([np.cumsum((S[:-1] + S[1:]) / 2 * 30)[::-1], [0]])  # integral of S from grid[i] to TMAX
    resid = np.interp(t, GRID, area) / np.interp(t, GRID, S)
    return np.where(e == 1, t, np.minimum(t + resid, TMAX))


def surv_from_risk(m_tr, t_tr, e_tr, m_te):
    """Breslow baseline hazard on the training fold -> survival curves on GRID for the test fold."""
    order = np.argsort(t_tr); t, e, r = t_tr[order], e_tr[order], np.exp(m_tr[order])
    at_risk = np.cumsum(r[::-1])[::-1]
    H = np.cumsum(e / at_risk)
    H0 = np.interp(GRID, t, H, left=0)
    return np.exp(-np.outer(np.exp(m_te), H0))


XGB = dict(max_depth=3, eta=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, nthread=4, seed=SEED)


def fit_predict(model, Xtr, ttr, etr, Xte):
    """Returns (predicted time in days, risk score) for the test fold."""
    if model == "cox_linear":
        med = np.nanmedian(Xtr, axis=0); med = np.where(np.isnan(med), 0, med)
        A, B = np.where(np.isnan(Xtr), med, Xtr), np.where(np.isnan(Xte), med, Xte)
        mu, sd = A.mean(0), A.std(0) + 1e-9
        d = pd.DataFrame((A - mu) / sd); d["T"], d["E"] = ttr, etr
        cph = CoxPHFitter(penalizer=0.05).fit(d, "T", "E")
        S = cph.predict_survival_function(pd.DataFrame((B - mu) / sd), times=GRID).T.values
        return C.median_time(S, GRID), -np.trapezoid(S, GRID, axis=1)
    dtr, dte = xgb.DMatrix(Xtr), xgb.DMatrix(Xte)
    if model == "xgb_cox":
        dtr.set_label(np.where(etr == 1, ttr, -ttr))
        b = xgb.train({**XGB, "objective": "survival:cox"}, dtr, 300)
        mtr, mte = b.predict(dtr, output_margin=True), b.predict(dte, output_margin=True)
        S = surv_from_risk(mtr, ttr, etr, mte)
        return C.median_time(S, GRID), mte
    if model == "xgb_maepo":
        dtr.set_label(pseudo_times(ttr, etr))
        dtr.set_weight(2 / (1 + np.exp((ttr - 365) / (365 * 3))))   # penalise errors at early times more
        b = xgb.train({**XGB, "objective": "reg:squarederror", "base_score": float(np.median(ttr))}, dtr, 300)
        p = np.clip(b.predict(dte), 0, TMAX)
        return p, -p
    raise ValueError(model)


def metrics(t_tr, e_tr, t, e, pred, risk):
    unc = e == 1
    try:
        tau = min(t_tr.max(), t.max()) - 1
        c = concordance_index_ipcw(Surv.from_arrays(e_tr.astype(bool), t_tr), Surv.from_arrays(e.astype(bool), t), risk, tau=tau)[0]
    except Exception:
        c = concordance_index(t, -risk, e)
    return {"MedianAE_days": float(np.median(np.abs(pred[unc] - t[unc]))), "Uno_C": float(c)}


def run(variant):
    df, rates, flow = build(variant)
    t, e = df.time.values.astype(float), df.event.values
    info = {"cohort_flow": flow, "n": len(df), "events": int(e.sum()), "event_rate": float(e.mean()),
            "median_event_time_days": float(np.median(t[e == 1])),
            "median_onset_to_prediction_days": float(df.pred_time.median())}
    sets = {"baseline": BASE, "longitudinal": LONG, "combined": BASE + LONG}
    rows, perm = [], []
    for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(df)):
        X = df.join(add_classes(rates, tr, te))
        for sname, cols in sets.items():
            Xtr, Xte = X[cols].values[tr].astype(float), X[cols].values[te].astype(float)
            for model in ("cox_linear", "xgb_cox", "xgb_maepo"):
                pred, risk = fit_predict(model, Xtr, t[tr], e[tr], Xte)
                rows.append({"set": sname, "model": model, "fold": f, **metrics(t[tr], e[tr], t[te], e[te], pred, risk)})
                if model == "xgb_maepo" and sname == "longitudinal":
                    base = rows[-1]
                    rng = np.random.default_rng(f)
                    for j, cname in enumerate(cols):
                        Xp = Xte.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
                        dtr = xgb.DMatrix(Xtr, label=pseudo_times(t[tr], e[tr]), weight=2 / (1 + np.exp((t[tr] - 365) / 1095)))
                        b = xgb.train({**XGB, "objective": "reg:squarederror", "base_score": float(np.median(t[tr]))}, dtr, 300)
                        p = np.clip(b.predict(xgb.DMatrix(Xp)), 0, TMAX)
                        mm = metrics(t[tr], e[tr], t[te], e[te], p, -p)
                        perm.append({"feature": cname, "C_drop": base["Uno_C"] - mm["Uno_C"], "MedianAE_rise": mm["MedianAE_days"] - base["MedianAE_days"]})
        # reference: time already elapsed at prediction + the typical remaining time among training events
        pt = df.pred_time.values
        rem = np.median((t - pt)[tr][e[tr] == 1])
        rows.append({"set": "none", "model": "elapsed_time_only", "fold": f, **metrics(t[tr], e[tr], t[te], e[te], pt[te] + rem, -pt[te])})
        print(f"  [variant {variant}] fold {f + 1}/5 done", flush=True)
    r = pd.DataFrame(rows).groupby(["set", "model"])[["MedianAE_days", "Uno_C"]].agg(["mean", "std"]).round(3)
    r.columns = ["_".join(c) for c in r.columns]
    info["results"] = r.reset_index().to_dict("records")
    info["permutation_importance_xgb_maepo_longitudinal"] = (pd.DataFrame(perm).groupby("feature").mean().round(4)
                                                             .sort_values("C_drop", ascending=False).reset_index().to_dict("records"))
    info["missing_pct"] = (100 * df[BASE + LONG[4:]].isna().mean()).round(1).to_dict()
    print(r.to_string())
    return info


if __name__ == "__main__":
    out = {"A_paper_like": run("A"), "B_landmark_90d": run("B")}
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_paper2.json"), "w"), indent=1)
    for k, v in out.items():
        print(k, json.dumps({x: v[x] for x in ("cohort_flow", "n", "events", "event_rate", "median_event_time_days", "median_onset_to_prediction_days")}))
        print(pd.DataFrame(v["permutation_importance_xgb_maepo_longitudinal"]).to_string())
