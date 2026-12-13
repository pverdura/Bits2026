"""Representative PRO-ACT patients, one per clinically important type, as JSON for the app and for demos.

For each type, the patient closest to the type's typical values (speed of decline, first lung test, first ALSFRS-R
total) is chosen among patients with good data (revised ALSFRS-R, 4+ complete questionnaires, 3+ weights, onset date
and height known; the "sparse data" type relaxes this). Each record has:
  baseline   what is collected once: first symptoms (month), site of onset, height, sex, age at the first visit
  visits     every ALSFRS-R visit: 12 answers, weight and lung test measured within 14 days, tube / NIV in place
  prediction at every visit, both final models, computed with the app's own engine (reports/app/engine.js via Node)
  observed   what really happened: need reached, NIV / tube start, death, end of follow-up
PRO-ACT has no calendar dates: dates are days from trial entry added to 2025-01-01.
Output: replication/results/patient_types.json and reports/app/patients.js (loaded by the app). PRO-ACT data: keep within the team (data use agreement).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json, subprocess, datetime as dt, warnings
import numpy as np
import pandas as pd
from alsneed import data as C
from alsneed import cohort as P
from alsneed.data import RESULTS_DIR

warnings.filterwarnings("ignore")
M = C.MONTH
BASE = dt.date(2025, 1, 1)
APP = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "reports", "app")
ITEMS = ["Q1_Speech", "Q2_Salivation", "Q3_Swallowing", "Q4_Handwriting", "Q5", "Q6_Dressing_and_Hygiene",
         "Q7_Turning_in_Bed", "Q8_Walking", "Q9_Climbing_Stairs", "R_1_Dyspnea", "R_2_Orthopnea",
         "R_3_Respiratory_Insufficiency"]
iso = lambda d: (BASE + dt.timedelta(days=float(d))).isoformat()


def visits_table():
    a = C._read("ALSFRS")
    a["t"] = C._num(a.ALSFRS_Delta)
    a["Q5"] = C._num(a.Q5a_Cutting_without_Gastrostomy).fillna(C._num(a.Q5b_Cutting_with_Gastrostomy))
    a["q5b"] = C._num(a.Q5b_Cutting_with_Gastrostomy).notna()
    for c in ITEMS:
        if c != "Q5":
            a[c] = C._num(a[c])
    a = a.dropna(subset=["t"]).sort_values(["subject_id", "t"]).drop_duplicates(["subject_id", "t"], keep="last")
    a = a.rename(columns={c: f"q{i}" for i, c in enumerate(ITEMS, 1)})
    a["complete"] = a[[f"q{i}" for i in range(1, 13)]].notna().all(axis=1)
    return a[["subject_id", "t", "complete", "q5b"] + [f"q{i}" for i in range(1, 13)]]


def nearest(df, t, col, tol=14):
    if df is None or df.empty:
        return None
    d = (df.t - t).abs()
    i = d.idxmin()
    return float(df.loc[i, col]) if d[i] <= tol else None


def main():
    T = P.load_all()
    w, height = C.load_weight()
    vis = visits_table()
    vc, ae, death, st = T["vc"], T["ae"], T["death"], T["static"]
    wg, vg, ag = dict(tuple(w.groupby("subject_id"))), dict(tuple(vc.groupby("subject_id"))), dict(tuple(vis.groupby("subject_id")))

    # one summary row per patient with good data
    rows = []
    for p, a in ag.items():
        full = a[a.complete]
        if len(full) < 3:
            continue
        ws, vs = wg.get(p), vg.get(p)
        on = st.onset_delta.get(p) if p in st.index else np.nan
        first = full.iloc[0]
        mo = (first.t - on) / M if not pd.isna(on) else np.nan
        total0 = float(first[[f"q{i}" for i in range(1, 13)]].sum())
        tot_last = float(full.iloc[-1][[f"q{i}" for i in range(1, 13)]].sum())
        ref = ws.w.iloc[0] if ws is not None else np.nan
        ae_t = ae.get(p) if p in ae.index else np.inf
        tube_flag = (a.q5b | (a.t >= ae_t) | (a.q3 == 0)).values          # same rule as the visits below
        niv_flag = (a.q12 <= 3).values
        lost = 100 * (1 - ws.w / ref) if ws is not None else pd.Series(dtype=float)
        rows.append({
            "p": p, "n_full": len(full), "n_w": 0 if ws is None else len(ws), "n_fvc": 0 if vs is None else len(vs),
            "onset": on, "height": height.get(p, np.nan), "site": st.site.get(p) if p in st.index else None,
            "pace": (48 - total0) / mo if mo and mo > 1 else np.nan, "total0": total0, "total_drop": total0 - tot_last,
            "fvc0": np.nan if vs is None else vs.vc.iloc[0],
            "tube_need_later": bool((lost.iloc[1:] >= 10).any()) if len(lost) > 1 else False,
            "fvc_low_later": bool(vs is not None and vs.vc.iloc[0] >= 60 and (vs.vc < 50).any()),
            "niv_start_later": bool(not niv_flag[0] and niv_flag.any()),
            "tube_placed_later": bool(not tube_flag[0] and tube_flag.any()),
            "clear_at_start": bool(not tube_flag[0] and not niv_flag[0]),
            "died": p in death.index, "follow_up_m": (a.t.max() - a.t.min()) / M,
        })
    S = pd.DataFrame(rows).set_index("p")
    S = S[S.clear_at_start]            # every example starts with no tube and no NIV
    good = S[(S.n_full >= 4) & (S.n_w >= 3) & (S.n_fvc >= 3) & S.onset.notna() & S.height.notna()]
    q = good.pace.quantile([0.25, 0.5, 0.75])
    none_ = ~good.tube_need_later & ~good.fvc_low_later & ~good.niv_start_later & ~good.tube_placed_later
    TYPES = [
        ("slow_limb", "Slow progressor, limb onset: no need reached during follow-up",
         good[(good.site == "limb") & (good.pace <= q[0.25]) & none_]),
        ("typical", "Typical progressor, limb onset", good[(good.site == "limb") & good.pace.between(q[0.25], q[0.75]) & none_]),
        ("fast", "Fast progressor (top quarter of decline since first symptoms)", good[good.pace >= q[0.75]]),
        ("bulbar_tube_need", "Bulbar onset, loses 10% of weight during follow-up (feeding tube need)",
         good[(good.site == "bulbar") & good.tube_need_later]),
        ("breathing_niv_need", "Breathing decline: lung test falls below 50% during follow-up (NIV need)",
         good[good.fvc_low_later & ~good.tube_need_later]),
        ("starts_niv", "Starts NIV during follow-up (question 12 falls to 3 or lower)", good[good.niv_start_later]),
        ("tube_placed", "Feeding tube placed during follow-up", good[good.tube_placed_later]),
        ("dies_first", "Dies during follow-up without reaching either need", good[good.died & none_]),
        ("sparse_data", "Sparse data: few visits and at most one lung test",
         S[(S.n_full.between(3, 4)) & (S.n_fvc <= 1) & S.onset.notna() & S.height.notna() & (S.n_w >= 2)]),
    ]
    chosen = []
    for key, desc, g in TYPES:
        g = g.dropna(subset=["pace", "total0"])
        if g.empty:
            print("no patient for", key); continue
        z = lambda c: (g[c] - g[c].median()) / (g[c].std() or 1)
        dist = z("pace") ** 2 + z("total0") ** 2 + (z("fvc0") ** 2).fillna(0)
        chosen.append((key, desc, dist.idxmin(), len(g)))

    patients = []
    for key, desc, p, n in chosen:
        a, ws, vs = ag[p], wg.get(p), vg.get(p)
        s = st.loc[p]
        first_t = a.t.min()
        tube_ae = ae.get(p) if p in ae.index else None
        visits = []
        for _, r in a.iterrows():
            v = {"date": iso(r.t), "days_from_trial_entry": float(r.t)}
            for i in range(1, 13):
                v[f"q{i}"] = None if pd.isna(r[f"q{i}"]) else float(r[f"q{i}"])
            v["weight"] = nearest(ws, r.t, "w")
            v["fvc"] = nearest(vs, r.t, "vc")
            v["tube"] = bool(r.q5b or (tube_ae is not None and r.t >= tube_ae) or v["q3"] == 0)
            v["niv"] = bool(v["q12"] is not None and v["q12"] <= 3)
            visits.append(v)
        lost = 100 * (1 - ws.w / ws.w.iloc[0])
        need_tube = ws.t[lost >= 10]
        need_niv = vs.t[vs.vc < 50] if vs is not None else pd.Series(dtype=float)
        age = s.Age if not pd.isna(s.Age) else np.nan
        patients.append({
            "type": key, "description": desc, "patients_of_this_type": int(n),
            "source": {"proact_subject_id": int(p), "date_note": "dates = days from trial entry added to 2025-01-01"},
            "baseline": {"onset": iso(s.onset_delta)[:7], "site_of_onset": {"limb": "spinal"}.get(s.site, s.site) if isinstance(s.site, str) else "unknown",
                         "height_cm": round(float(height[p]), 1), "sex": None if pd.isna(s.male) else ("male" if s.male == 1 else "female"),
                         "age_at_first_visit": None if pd.isna(age) else round(float(age + first_t / 365.25), 1),
                         "alsfrs_version": "revised"},
            "visits": visits,
            "observed": {
                "tube_need_reached": None if need_tube.empty else iso(need_tube.iloc[0]),
                "niv_need_reached": None if need_niv.empty else iso(need_niv.iloc[0]),
                "niv_started": next((v["date"] for v in visits if v["niv"]), None),
                "tube_placed": next((v["date"] for v in visits if v["tube"]), None),
                "death": None if p not in death.index else iso(death[p]),
                "last_follow_up": iso(max(a.t.max(), ws.t.max() if ws is not None else -1e9, vs.t.max() if vs is not None else -1e9)),
                "all_weights": [{"date": iso(t), "kg": round(float(x), 1)} for t, x in zip(ws.t, ws.w)],
                "all_lung_tests": [{"date": iso(t), "fvc": round(float(x), 1)} for t, x in zip(vs.t, vs.vc)] if vs is not None else [],
            },
        })

    # predictions at every visit with the app's engine (same numbers the app shows)
    tmp = os.path.join(RESULTS_DIR, "_patient_types_tmp.json")
    json.dump(patients, open(tmp, "w"))
    js = r"""
      global.window = {}; require(process.argv[1] + "/model.js"); const M = window.ALS_MODELS;
      const E = require(process.argv[1] + "/engine.js"); const fs = require("fs");
      const pts = JSON.parse(fs.readFileSync(process.argv[2]));
      const r3 = v => Math.round(v * 1000) / 1000;
      for (const p of pts) {
        const rec = { onset: p.baseline.onset, height: p.baseline.height_cm, visits: [] };
        for (const v of p.visits) {
          const app = { date: v.date, weight: v.weight ?? undefined, fvc: v.fvc ?? undefined, tube: v.tube, niv: v.niv };
          for (let i = 1; i <= 12; i++) if (v["q" + i] !== null) app["q" + i] = v["q" + i];
          rec.visits.push(app);
          const a = E.assess(M, rec, v.date);
          v.prediction = {};
          for (const k of ["tube", "niv"]) {
            const o = { status: a[k].status };
            if (a[k].status === "predict") {
              o.risk_3m = r3(a[k].cif[2]); o.risk_6m = r3(a[k].cif[5]); o.risk_12m = r3(a[k].cif[11]);
              o.missing_inputs = a[k].missing;
            }
            v.prediction[k + "_need"] = o;
          }
          if (a.first) {
            const o = { status: a.first.status };
            if (a.first.status === "predict") {
              for (const [h, i] of [["3m", 2], ["6m", 5], ["12m", 11]]) {
                o["tube_first_" + h] = r3(a.first.tube[i]); o["niv_first_" + h] = r3(a.first.niv[i]);
              }
              o.death_first_12m = r3(a.first.death[11]); o.niv_before_tube = r3(a.first.nivBeforeTube);
            }
            v.prediction.first_need = o;
          }
        }
      }
      fs.writeFileSync(process.argv[2], JSON.stringify(pts));
    """
    subprocess.run(["node", "-e", js, APP, tmp], check=True)
    patients = json.load(open(tmp)); os.remove(tmp)
    out = {"description": "Representative PRO-ACT patients by type: data collected at the start and at each visit, the "
                          "final models' prediction at each visit (status: predict / reached / has; risks of reaching "
                          "need by 3, 6, 12 months), and what really happened.",
           "models": {"tube_need": "weight 10% or more below the first recorded weight",
                      "niv_need": "lung test (FVC) below 50% of expected; not predicted once on NIV",
                      "first_need": "which need comes first (joint model): chance that tube need / NIV need comes first by 3, 6, "
                                    "12 months; niv_before_tube = share of NIV first among the two needs by 24 months; "
                                    "only while neither need is reached"},
           "patients": patients}
    path = os.path.join(RESULTS_DIR, "patient_types.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)
    # same data for the app (browsers cannot read a local .json file directly)
    with open(os.path.join(APP, "patients.js"), "w") as f:
        f.write("// Generated by replication/final/patient_types.py. Real PRO-ACT patients (dates shifted): keep within the team.\n")
        f.write("window.ALS_PATIENTS = " + json.dumps(out) + ";\n")
    print("wrote", os.path.join(APP, "patients.js"))
    for p in patients:
        last = p["visits"][-1]["prediction"]
        print(f"  {p['type']:20s} ({p['patients_of_this_type']:4d} like it) visits {len(p['visits']):2d} | first visit: "
              + " | ".join(f"{k} {v['status']}" + (f" {v['risk_12m']:.2f}" if 'risk_12m' in v else "") for k, v in p["visits"][0]["prediction"].items())
              + f" || observed: tube need {p['observed']['tube_need_reached']}, NIV need {p['observed']['niv_need_reached']}, "
              f"NIV start {p['observed']['niv_started']}, tube {p['observed']['tube_placed']}, death {p['observed']['death']}")


if __name__ == "__main__":
    main()
