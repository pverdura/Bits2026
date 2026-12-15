// ALS need prediction engine: computes model inputs from a patient's visits and runs the exported models.
// Mirrors replication/alsneed: cohort.py (features), tube.py (weight inputs), final.py (ClockModel)
// and model.py (DiscreteCR). Works in the browser (window.ALSEngine) and in Node (module.exports).
(function (root) {
  "use strict";
  const DAY = 86400000;

  function days(a, b) { return (new Date(b) - new Date(a)) / DAY; }
  const isNum = v => typeof v === "number" && isFinite(v);

  // Least-squares slope per month of (t, y), needing >= 2 points spanning >= minSpan days (as in _slope).
  function slope(points, monthDays, minSpan) {
    if (points.length < 2) return NaN;
    const ts = points.map(p => p.t), span = Math.max(...ts) - Math.min(...ts);
    if (span < minSpan) return NaN;
    const xs = ts.map(t => t / monthDays), ys = points.map(p => p.y), n = xs.length;
    const sx = xs.reduce((a, b) => a + b, 0), sy = ys.reduce((a, b) => a + b, 0);
    const sxy = xs.reduce((a, x, i) => a + x * ys[i], 0), sxx = xs.reduce((a, x) => a + x * x, 0);
    const den = n * sxx - sx * sx;
    return den > 1e-6 ? (n * sxy - sx * sy) / den : NaN;
  }

  const total = v => [1,2,3,4,5,6,7,8,9,10,11,12].reduce((a, i) => a + v["q" + i], 0);

  // Inputs at the visit `at` (ISO date). Only data up to that date is used.
  function features(patient, at, meta) {
    const M = meta.month_days, LAST = meta.last_days, SNAP = meta.snap_days, SPAN = meta.min_span_days;
    const visits = patient.visits.filter(v => v.date <= at).sort((a, b) => a.date < b.date ? -1 : 1);
    const x = {};
    const onset = patient.onset ? patient.onset + (patient.onset.length === 7 ? "-15" : "") : null;
    const monthsSince = d => onset ? days(onset, d) / M : NaN;
    // ALSFRS-R: latest complete visit within SNAP days
    const scored = visits.filter(v => [1,2,3,4,5,6,7,8,9,10,11,12].every(i => isNum(v["q" + i])) && days(v.date, at) < SNAP);
    const snap = scored[scored.length - 1];
    const inWin = (v) => days(v.date, at) < LAST;
    x.since_onset = monthsSince(at);
    if (snap) {
      x.bul12 = snap.q1 + snap.q2;
      x.q3 = snap.q3;
      x.breath = snap.q10 + snap.q11;
      const mo = monthsSince(snap.date);
      x.bul_pace = mo > 1 ? (8 - x.bul12) / mo : NaN;
      x.frs_pace = mo > 1 ? (48 - total(snap)) / mo : NaN;
      x.total = total(snap);
    } else {
      x.bul12 = x.q3 = x.breath = x.bul_pace = x.frs_pace = x.total = NaN;
    }
    const recentScored = visits.filter(v => inWin(v) && [1,2,3,4,5,6,7,8,9,10,11,12].every(i => isNum(v["q" + i])));
    const t0 = d => days(at, d);
    x.bul_slope = -slope(recentScored.map(v => ({ t: t0(v.date), y: v.q1 + v.q2 })), M, SPAN);
    x.frs_slope = -slope(recentScored.map(v => ({ t: t0(v.date), y: total(v) })), M, SPAN);
    // lung test: last value within LAST days
    const fvcs = visits.filter(v => isNum(v.fvc) && inWin(v));
    if (fvcs.length) {
      const last = fvcs[fvcs.length - 1];
      x.vc = last.fvc;
      const mo = monthsSince(last.date);
      x.vc_pace = mo > 1 ? Math.max(0, (100 - last.fvc) / mo) : NaN;
      x.fvc_date = last.date;
    } else { x.vc = x.vc_pace = NaN; }
    x.vc_slope = -slope(fvcs.map(v => ({ t: t0(v.date), y: v.fvc })), M, SPAN);
    // weight
    const ws = visits.filter(v => isNum(v.weight));
    const wWin = ws.filter(inWin);
    if (wWin.length) {
      const ref = wWin[0].weight;
      x.w_loss = -slope(wWin.map(v => ({ t: t0(v.date), y: 100 * v.weight / ref })), M, SPAN);
      const lastW = wWin[wWin.length - 1].weight;
      x.w_lost = 100 * (1 - lastW / ws[0].weight);
      x.bmi = isNum(patient.height) ? lastW / Math.pow(patient.height / 100, 2) : NaN;
      x.weight = lastW;
    } else { x.w_loss = x.w_lost = x.bmi = x.weight = NaN; }
    x.first_weight = ws.length ? ws[0].weight : NaN;
    x.n_visits = visits.length;
    x.last_visit = visits.length ? visits[visits.length - 1].date : null;
    x.snap_date = snap ? snap.date : null;
    return x;
  }

  // Run one exported model on a feature object. Returns cumulative incidence of need (months 1..24) and drivers.
  function predict(model, x) {
    const vals = {};
    for (const c of model.cols) {
      let v = isNum(x[c]) ? x[c] : NaN;
      if (model.clip[c] && isNum(v)) v = Math.min(Math.max(v, model.clip[c][0]), model.clip[c][1]);
      vals[c] = v;
    }
    for (const c of model.flags) vals[c + "_missing"] = isNum(vals[c]) ? 0 : 1;
    for (const c of model.cols) if (!isNum(vals[c])) vals[c] = model.median[c];
    const z = model.feat.map((f, j) => (vals[f] - model.scaler_mean[j]) / model.scaler_scale[j]);
    const iN = model.classes.indexOf(0), i1 = model.classes.indexOf(1), i2 = model.classes.indexOf(2);
    const cif = [], death = [];
    let S = 1, F1 = 0, F2 = 0;
    for (let k = 0; k < model.spline.length; k++) {
      const design = z.concat(model.spline[k]);
      const logits = model.coef.map((w, c) => model.intercept[c] + w.reduce((a, wj, j) => a + wj * design[j], 0));
      const mx = Math.max(...logits), ex = logits.map(l => Math.exp(l - mx)), sum = ex.reduce((a, b) => a + b, 0);
      const h1 = ex[i1] / sum, h2 = i2 >= 0 ? ex[i2] / sum : 0;
      F1 += S * h1; F2 += S * h2; S *= 1 - h1 - h2;
      cif.push(F1); death.push(F2);
    }
    // contribution of each input (with its missing flag) to the need-vs-neither score, relative to an average patient
    const contrib = {};
    model.feat.forEach((f, j) => {
      const base = f.replace(/_missing$/, "");
      contrib[base] = (contrib[base] || 0) + (model.coef[i1][j] - model.coef[iN][j]) * z[j];
    });
    const missing = model.cols.filter(c => !isNum(x[c]));
    return { cif, death, contrib, missing };
  }

  // Joint model: which need comes first. Cumulative incidence (months 1..24) of tube need first, NIV need first and
  // death first; nivBeforeTube = share of NIV-first among the two needs by month 24 (evidence/which_first.py).
  function predictFirst(model, x) {
    const vals = {};
    for (const c of model.cols) {
      let v = isNum(x[c]) ? x[c] : NaN;
      if (model.clip[c] && isNum(v)) v = Math.min(Math.max(v, model.clip[c][0]), model.clip[c][1]);
      vals[c] = v;
    }
    for (const c of model.flags) vals[c + "_missing"] = isNum(vals[c]) ? 0 : 1;
    for (const c of model.cols) if (!isNum(vals[c])) vals[c] = model.median[c];
    const z = model.feat.map((f, j) => (vals[f] - model.scaler_mean[j]) / model.scaler_scale[j]);
    const idx = [1, 2, 3].map(k => model.classes.indexOf(k));
    const tube = [], niv = [], death = [];
    let S = 1; const F = [0, 0, 0];
    for (let k = 0; k < model.spline.length; k++) {
      const design = z.concat(model.spline[k]);
      const logits = model.coef.map((w, c) => model.intercept[c] + w.reduce((a, wj, j) => a + wj * design[j], 0));
      const mx = Math.max(...logits), ex = logits.map(l => Math.exp(l - mx)), sum = ex.reduce((a, b) => a + b, 0);
      const h = idx.map(i => i >= 0 ? ex[i] / sum : 0);
      for (let c = 0; c < 3; c++) F[c] += S * h[c];
      S *= 1 - h[0] - h[1] - h[2];
      tube.push(F[0]); niv.push(F[1]); death.push(F[2]);
    }
    const last = tube.length - 1, both = tube[last] + niv[last];
    return { tube, niv, death, nivBeforeTube: both > 0 ? niv[last] / both : NaN, missing: model.cols.filter(c => !isNum(x[c])) };
  }

  // Status of one intervention at the visit: "predict", "has" (already started) or "reached" (need already reached).
  function status(kind, patient, x, meta, at) {
    const visits = patient.visits.filter(v => v.date <= at);
    if (kind === "tube") {
      if (visits.some(v => v.tube)) return "has";
      const ws = visits.filter(v => isNum(v.weight));
      if (ws.length && ws.some(v => 100 * (1 - v.weight / ws[0].weight) >= meta.weight_loss_cut)) return "reached";
      return "predict";
    }
    if (visits.some(v => v.niv || (isNum(v.q12) && v.q12 <= 3))) return "has";
    if (visits.some(v => isNum(v.fvc) && v.fvc < meta.fvc_cut)) return "reached";
    return "predict";
  }

  function assess(models, patient, at) {
    const meta = models.meta;
    const x = features(patient, at, meta);
    const out = { x, at };
    for (const kind of ["tube", "niv"]) {
      const st = status(kind, patient, x, meta, at);
      out[kind] = { status: st };
      if (st === "predict") Object.assign(out[kind], predict(models[kind], x));
    }
    // which comes first: only while neither need has been reached (and the patient is on neither)
    if (models.first) {
      out.first = { status: out.tube.status === "predict" && out.niv.status === "predict" ? "predict" : "not_applicable" };
      if (out.first.status === "predict") Object.assign(out.first, predictFirst(models.first, x));
    }
    return out;
  }

  const api = { features, predict, predictFirst, status, assess, slope };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.ALSEngine = api;
})(typeof window !== "undefined" ? window : globalThis);
