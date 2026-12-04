// Undervisited Radar: Roblox breakout forecaster.
//
// Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
// /input/<id>.in, or from MAKEFUN_INPUT_DIR when set, and writes
// {"ranked": [...]} to <id>.out in MAKEFUN_OUTPUT_DIR when set, else /output.
// Node standard library only, no network, fully deterministic.
//
// Method: two OLS regressions fitted on the 12 public practice snapshots
// predict log(future 30 day visits + 50) from snapshot features. Old games
// (at least 5 nonzero days) use level, recent level, growth slopes, favorite
// share, session length, age, week drift, spike size and last day surge.
// Young games (at most 4 nonzero days) use recent level, favorite share,
// session length, week drift, age, number of nonzero days and their own
// slope, because a slope measured over two or three days is not the same
// signal as one measured over fourteen. Their recent level is shrunk
// toward the young mean, since a level measured over two days is noisy,
// and session length is capped at about 25 minutes, beyond which a longer
// session adds no more staying power signal. Daily counts are winsorized at 2.5
// times the nonzero median so a single spike day cannot inflate the level
// or the slope. Each game is ranked by its z score, (predicted log future
// minus log visits still needed to reach 100,000) divided by the residual
// spread, so a game ranks by how far its predicted future clears the bar
// relative to the prediction noise. The week type is read from the
// established games (25,000 visits or more): their median log slope is
// near +0.026 in a viral week, near 0 in a normal week, near -0.01 in a
// quiet week and near -0.023 in a week where nothing broke out. A week at
// -0.016 or below answers with an empty list. Otherwise the list length
// follows the week: 10 in a viral week, 5 in a normal week, 3 in a quiet
// week, because a short list of the surest picks scores better than a long
// list when only a few games break out.

import * as fs from "node:fs";
import * as path from "node:path";

type Game = {
  id: string;
  name: string;
  creator: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// Fitted on the 12 public practice snapshots (fit.ts, deleted before commit).
// Feature order, old model: logL, logL3, r, r7, fav, sess, nz, logAge, week,
// spike, lastratio. Young model: logL3, fav, sess, week, logAge, nz, rY.
const OLD_COEF = [0.839407, 0.161547, 0.645341, -0.093028, 0.065532, 0.050154, 0.149926, -0.044953, 0.098214, -0.469441, 0.404501];
const OLD_MEAN = [4.976502, 4.986942, 0.020294, 0.022389, -0.104051, 0.102424, 13.130909, 3.682529, -0.001125, 0.812563, 0.125346];
const OLD_SD = [1.05797, 1.057291, 0.063823, 0.074828, 0.578536, 1.11579, 2.176698, 1.166801, 0.018608, 0.889139, 0.677916];
const OLD_INTERCEPT = 8.408986;
const OLD_RESID_SD = 0.574639;
const YOUNG_COEF = [0.782156, 0.153305, 0.223253, 0.272516, -0.94548, 0.858149, 0.295086];
const YOUNG_MEAN = [5.823902, -0.107724, -0.028773, -0.00206, 0.869318, 2.631757, 0.03154];
const YOUNG_SD = [0.474853, 0.549532, 1.074081, 0.0177, 0.473311, 1.041149, 0.08499];
const YOUNG_INTERCEPT = 9.238687;
const YOUNG_RESID_SD = 0.894751;

function med(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

function logslope(xs: number[]): number {
  const m = xs.length;
  if (m < 2) return 0;
  const ys = xs.map((x) => Math.log(x + 1));
  const mx = (m - 1) / 2;
  const my = ys.reduce((a, b) => a + b, 0) / m;
  let num = 0;
  let den = 0;
  for (let i = 0; i < m; i++) {
    num += (i - mx) * (ys[i] - my);
    den += (i - mx) * (i - mx);
  }
  return den === 0 ? 0 : num / den;
}

function slopeIdx(pairs: Array<[number, number]>): number {
  if (pairs.length < 2) return 0;
  const ys = pairs.map((p) => Math.log(p[1]));
  const xs = pairs.map((p) => p[0]);
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let num = 0;
  let den = 0;
  for (let i = 0; i < xs.length; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    den += (xs[i] - mx) * (xs[i] - mx);
  }
  return den === 0 ? 0 : num / den;
}

function clip(x: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, x));
}

function predict(feats: number[], coef: number[], mean: number[], sd: number[], intercept: number): number {
  let out = intercept;
  for (let i = 0; i < feats.length; i++) out += coef[i] * ((feats[i] - mean[i]) / sd[i]);
  return out;
}

function idNum(id: string): number {
  const n = parseInt(id.slice(1), 10);
  return Number.isFinite(n) ? n : 0;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
  const files = fs.readdirSync(inputDir).filter((f) => f.endsWith(".in")).sort();
  if (files.length === 0) return;
  const inFile = files[0];
  const id = inFile.slice(0, -3);
  const snap = JSON.parse(fs.readFileSync(path.join(inputDir, inFile), "utf8"));
  const games: Game[] = Array.isArray(snap.games) ? snap.games : [];

  const established = games.filter((g) => g.visits >= 25000);
  const week = established.length > 0 ? med(established.map((g) => logslope(g.daily_visits || []))) : 0;

  const scored: Array<{ id: string; z: number }> = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const d: number[] = Array.isArray(g.daily_visits) ? g.daily_visits : [];
    const n = d.length;
    const nzRaw = d.filter((v) => v > 0);
    const m14 = med(nzRaw);
    const cap = 2.5 * Math.max(1, m14);
    const dw = d.map((v) => Math.min(v, cap));
    const nzp: Array<[number, number]> = [];
    for (let i = 0; i < n; i++) if (dw[i] > 0) nzp.push([i, dw[i]]);
    const nz = nzp.length;
    const nz7vals = nzp.filter((p) => p[0] >= n - 7).map((p) => p[1]);
    const L = nz7vals.length > 0 ? med(nz7vals) : nzp.length > 0 ? med(nzp.map((p) => p[1])) : 0;
    const nz3vals = nzp.filter((p) => p[0] >= n - 3).map((p) => p[1]);
    const L3 = nz3vals.length > 0 ? med(nz3vals) : L;
    const rRaw = nz >= 3 ? slopeIdx(nzp) : 0;
    const r7pairs = nzp.filter((p) => p[0] >= n - 7);
    const r7Raw = r7pairs.length >= 3 ? slopeIdx(r7pairs) : rRaw;
    const favr = (g.favorites + 45 * 0.05) / (g.visits + 45);
    const last = n > 0 ? d[n - 1] : 0;
    const logL = Math.log(Math.max(1, L));
    const logL3 = Math.log(Math.max(1, L3));
    const r = clip(rRaw, -0.05, 0.18);
    const r7 = clip(r7Raw, -0.05, 0.18);
    const rY = clip(nz >= 2 ? slopeIdx(nzp) : 0, -0.05, 0.18);
    const fav = Math.log(Math.max(0.005, favr) / 0.05);
    // Session length is capped at about 25 minutes: beyond that a longer
    // session adds no more staying power signal.
    const sess = Math.min((g.avg_session_min - 13) / 6, 2.0);
    const logAge = Math.log(Math.max(1, g.days_since_release));
    const spike = Math.log(Math.max(...d, 0) / Math.max(1, m14));
    const lastratio = L > 0 ? Math.log(Math.max(1, last) / Math.max(1, L)) : 0;
    const logNeed = Math.log(Math.max(1, 100000 - g.visits));
    let z: number;
    if (L < 20) {
      z = -100;
    } else if (nz >= 5) {
      const mu = predict([logL, logL3, r, r7, fav, sess, nz, logAge, week, spike, lastratio], OLD_COEF, OLD_MEAN, OLD_SD, OLD_INTERCEPT);
      z = (mu - logNeed) / OLD_RESID_SD;
    } else {
      // Young games: shrink the recent level toward the young mean (5.8),
      // since a level measured over two days is a noisy estimate.
      const logL3s = 5.8 + (logL3 - 5.8) * (nz / (nz + 3));
      const mu = predict([logL3s, fav, sess, week, logAge, nz, rY], YOUNG_COEF, YOUNG_MEAN, YOUNG_SD, YOUNG_INTERCEPT);
      z = (mu - logNeed) / YOUNG_RESID_SD;
    }
    scored.push({ id: g.id, z });
  }

  scored.sort((a, b) => (b.z - a.z) || (idNum(a.id) - idNum(b.id)) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  let k: number;
  if (week <= -0.016) k = 0;
  else if (week > 0.015) k = 10;
  else if (week > -0.005) k = 5;
  else k = 3;
  const ranked = scored.slice(0, Math.min(k, scored.length)).map((s) => s.id);

  fs.mkdirSync(outputDir, { recursive: true });
  fs.writeFileSync(path.join(outputDir, `${id}.out`), JSON.stringify({ ranked }) + "\n", "utf8");
}

main();
