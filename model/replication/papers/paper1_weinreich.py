"""Replication of Weinreich et al., eBioMedicine 2025, on PRO-ACT.

Outcome: time to gastrostomy *requirement*, defined as the first weight 5% or more below the
reference weight. Models: logistic-hazard neural network vs a spline survival model.

PRO-ACT has no weight at diagnosis, so the reference is the first trial weight and the clock
starts there (the paper starts at diagnosis). See README.md for all deviations.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alsneed.data import RESULTS_DIR
import sys, json, warnings
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from alsneed import data as C

warnings.filterwarnings("ignore")
M = C.MONTH
HORIZON = 24            # months; later events are censored here
GRID = np.arange(0, HORIZON + 1)  # monthly bins
SEED = 0
COVS = ["age_onset", "male", "weight0", "site_bulbar", "site_both", "diag_delay_m", "frs_slope", "vc0"]
COVS6 = COVS + ["w_slope6", "w_time6"]


# ----------------------------------------------------------------- cohort
def build():
    s = C.load_static(); a = C.load_alsfrs(); g = C.gastrostomy_times(a); w, _ = C.load_weight(); vc = C.load_vc()
    flow = {"subjects with a dated weight": w.subject_id.nunique()}
    w = w.merge(g[["gastro_t"]], left_on="subject_id", right_index=True, how="left")
    first = w.drop_duplicates("subject_id").set_index("subject_id")
    ok = first.index[first.t.between(-30, 30)]
    flow["first weight at trial start (+-30 d)"] = len(ok)
    # the paper drops patients with gastrostomy within 30 days of the origin
    early = first.gastro_t.notna() & (first.gastro_t <= first.t + 30)
    ok = ok.difference(first.index[early]); flow["no gastrostomy within 30 d of origin"] = len(ok)
    w = w[w.subject_id.isin(ok)]
    w = w[w.gastro_t.isna() | (w.t < w.gastro_t)]          # weights after gastrostomy removed
    w["t0"] = w.groupby("subject_id").t.transform("first"); w["w0"] = w.groupby("subject_id").w.transform("first")
    w["m"] = (w.t - w.t0) / M; w["rel"] = w.w / w.w0
    fu = w[w.m > 0]
    df = pd.DataFrame({"last": fu.groupby("subject_id").m.max(), "ev": fu[fu.rel <= 0.95].groupby("subject_id").m.min()})
    df = df[df["last"].notna()]; flow["at least one follow-up weight"] = len(df)
    df["event"] = df.ev.notna().astype(int); df["time"] = df.ev.fillna(df["last"])
    df.loc[df.time > HORIZON, ["event", "time"]] = [0, HORIZON]
    b = first.loc[df.index]; df["t0"] = b.t; df["weight0"] = b.w

    df = df.join(s[["age_onset", "male", "site", "diag_delay_m", "onset_delta", "diag_delta"]])
    df["site_bulbar"] = (df.site == "bulbar").astype(float).where(df.site.notna())
    df["site_both"] = (df.site == "both").astype(float).where(df.site.notna())
    # ALSFRS-R slope: linear decline from 48 at symptom onset to the baseline score (paper's definition)
    fa = a[a.subject_id.isin(df.index)].merge(df[["t0"]], left_on="subject_id", right_index=True)
    fa = C.first_at(fa[(fa.t - fa.t0).abs() <= 30], "frs48")
    mo = (fa.t - df.onset_delta.reindex(fa.index)) / M
    df["frs_slope"] = ((48 - fa.frs48) / mo.where(mo > 0)).reindex(df.index)
    fv = vc[vc.subject_id.isin(df.index)].merge(df[["t0"]], left_on="subject_id", right_index=True)
    df["vc0"] = C.first_at(fv[(fv.t - fv.t0).abs() <= 30], "vc").vc.reindex(df.index)
    # 6-month update: last weight between 4 and 6 months (the paper allows 4-8; capped at 6 here so
    # that no information from after the prediction time is used)
    x = w[(w.m >= 4) & (w.m <= 6)].drop_duplicates("subject_id", keep="last").set_index("subject_id")
    df["w_slope6"] = (100 * (x.rel - 1) / x.m).reindex(df.index); df["w_time6"] = x.m.reindex(df.index)
    df["strict"] = (df.t0 - df.diag_delta).abs() <= 91   # paper's rule: weight within 3 months of diagnosis
    return df, flow


# ----------------------------------------------------------------- models
def impute(Xtr, Xte, seed):
    """Random-forest iterative imputation (MissForest-style), fitted on training data only, outcome not used."""
    imp = IterativeImputer(RandomForestRegressor(n_estimators=40, min_samples_leaf=5, n_jobs=-1, random_state=seed),
                           max_iter=4, random_state=seed, tol=1e-2)
    return imp.fit_transform(Xtr), imp.transform(Xte)


class Net(nn.Module):
    def __init__(self, d, k, h=32, p=0.1):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(p),
                               nn.Linear(h, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(p), nn.Linear(h, k))

    def forward(self, x):
        return self.f(x)


def lh_loss(logits, idx, ev):
    """Logistic-hazard (discrete-time) negative log-likelihood."""
    y = torch.zeros_like(logits).scatter(1, idx.view(-1, 1), ev.view(-1, 1))
    bce = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return bce.cumsum(1).gather(1, idx.view(-1, 1)).mean()


def fit_lh(Xtr, ttr, etr, Xte, n_models=10, seed=0):
    """Ensemble of 10 logistic-hazard networks, each on a random 80/20 split with early stopping;
    the prediction is the median across the 10 (as in the paper)."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    k = len(GRID) - 1
    idx = np.clip(np.ceil(ttr).astype(int) - 1, 0, k - 1)
    Xt, It, Et = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(idx), torch.tensor(etr, dtype=torch.float32)
    surv = []
    for m in range(n_models):
        rng = np.random.default_rng(seed * 100 + m); torch.manual_seed(seed * 100 + m)
        perm = rng.permutation(len(Xtr)); nv = len(perm) // 5; va, tr = perm[:nv], perm[nv:]
        net = Net(Xtr.shape[1], k); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
        best, state, bad = 1e9, None, 0
        for ep in range(200):
            net.train(); p = torch.tensor(rng.permutation(tr))
            for i in range(0, len(p), 128):
                bi = p[i:i + 128]
                if len(bi) < 2: continue
                opt.zero_grad(); lh_loss(net(Xt[bi]), It[bi], Et[bi]).backward(); opt.step()
            net.eval()
            with torch.no_grad(): l = lh_loss(net(Xt[va]), It[va], Et[va]).item()
            if l < best - 1e-4: best, state, bad = l, {a: b.clone() for a, b in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 12: break
        net.load_state_dict(state); net.eval()
        with torch.no_grad(): hz = torch.sigmoid(net(torch.tensor(Xte, dtype=torch.float32))).numpy()
        surv.append(np.concatenate([np.ones((len(Xte), 1)), np.cumprod(1 - hz, axis=1)], axis=1))
    return np.median(surv, axis=0)


def fit_spline(Xtr, ttr, etr, Xte, cols):
    """Flexible parametric (spline baseline hazard) proportional-hazards model, lifelines."""
    d = pd.DataFrame(Xtr, columns=cols); d["T"] = np.maximum(ttr, 0.05); d["E"] = etr
    mu, sd = d[cols].mean(), d[cols].std() + 1e-9
    d[cols] = (d[cols] - mu) / sd
    te = (pd.DataFrame(Xte, columns=cols) - mu) / sd
    try:
        m = CoxPHFitter(baseline_estimation_method="spline", n_baseline_knots=4, penalizer=0.01).fit(d, "T", "E")
        name = "spline"
    except Exception:
        m = CoxPHFitter(penalizer=0.01).fit(d, "T", "E"); name = "cox"
    S = np.array(m.predict_survival_function(te, times=GRID).T.values, dtype=float)
    S[:, 0] = 1.0
    return S, name


def evaluate(S, t, e, mask=None):
    if mask is not None: S, t, e = S[mask], t[mask], e[mask]
    pred = C.median_time(S, GRID)
    rmst = np.trapezoid(S, GRID, axis=1)
    unc = e == 1
    return {"n": int(len(t)), "events": int(unc.sum()),
            "MAE_months": float(np.median(np.abs(pred[unc] - t[unc]))),
            "AUROC_12m": float(C.auroc_at(t, e, 1 - S[:, 12], 12)),
            "C_index": float(concordance_index(t, rmst, e))}


def run(df, cols, label, landmark=None):
    d = df.copy()
    if landmark:  # patients still event-free and under follow-up at the landmark
        d = d[(d.time > landmark) & d.w_time6.notna()]
    X, t, e = d[cols].values.astype(float), d.time.values, d.event.values
    S_lh, S_sp = np.zeros((len(d), len(GRID))), np.zeros((len(d), len(GRID)))
    folds = np.zeros(len(d), int)
    for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X)):
        Xtr, Xte = impute(X[tr], X[te], SEED + f)
        S_lh[te] = fit_lh(Xtr, t[tr], e[tr], Xte, seed=f)
        S_sp[te], spname = fit_spline(Xtr, t[tr], e[tr], Xte, cols)
        folds[te] = f
        print(f"  [{label}] fold {f + 1}/5 done", flush=True)
    if landmark:  # condition on being event-free at the landmark
        for S in (S_lh, S_sp):
            S /= np.clip(S[:, [landmark]], 1e-6, None); S[:, :landmark] = 1; np.clip(S, 0, 1, out=S)
    res = {}
    for name, S in [("logistic_hazard_NN", S_lh), (f"{spname}_PH", S_sp)]:
        r = evaluate(S, t, e)
        per = [evaluate(S, t, e, folds == f) for f in range(5)]
        for k in ("MAE_months", "AUROC_12m", "C_index"):
            r[k + "_fold_sd"] = float(np.std([p[k] for p in per]))
        r["strict_subset"] = evaluate(S, t, e, d.strict.values) if d.strict.sum() > 100 else None
        # the paper's "modal group": events between 5 and 10 months
        mid = (e == 1) & (t >= 5) & (t <= 10)
        r["MAE_events_5_10m"] = float(np.median(np.abs(C.median_time(S, GRID)[mid] - t[mid])))
        res[name] = r
    # reference: predict the same (training-median) event time for everyone
    unc = e == 1
    res["constant_median_baseline"] = {"MAE_months": float(np.median(np.abs(np.median(t[unc]) - t[unc])))}
    return res, d


if __name__ == "__main__":
    df, flow = build()
    out = {"cohort_flow": flow, "n": len(df), "events": int(df.event.sum()), "event_rate": float(df.event.mean()),
           "median_followup_m": float(df.time.median()), "median_event_time_m": float(df[df.event == 1].time.median()),
           "strict_n": int(df.strict.sum()), "missing_pct": (100 * df[COVS6].isna().mean()).round(1).to_dict()}
    print(json.dumps(out, indent=1))
    out["baseline_model"], _ = run(df, COVS, "baseline")
    out["six_month_model"], d6 = run(df, COVS6, "6-month", landmark=6)
    out["six_month_n"] = len(d6)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS_DIR, "results_paper1.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("baseline_model", "six_month_model", "six_month_n")}, indent=1))
