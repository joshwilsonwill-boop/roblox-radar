// Undervisited Radar: rank the next Roblox breakout.
//
// A per-game logistic model over robust trajectory features, fitted on the
// 12 public practice snapshots. It scores every eligible game (under 25,000
// visits) with a breakout probability, then chooses the list length that
// maximises the expected checker score, with a week-type gate that outputs
// an empty list on no-breakout weeks and a fill-to-10 rule on viral weeks.
//
// Run: node main.ts
// Input: the single .in file in MAKEFUN_INPUT_DIR (default /input, fallback
// ./input). Output: <id>.out in MAKEFUN_OUTPUT_DIR (default ./out).
// Only the Node standard library is used. No network, no randomness, so two
// runs over the same input write identical bytes.

import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";

// ---------------------------------------------------------------------------
// Fitted model: logistic regression on 43 standardised features.
// Fitted on the 12 public practice snapshots (p01-p12) with L2 0.5, features
// winsorised to [-4, 4] standard deviations before scoring.
// ---------------------------------------------------------------------------

const WEIGHTS: number[] = [
  0.50113, 0.50113, 0.446728, -0.074471, -0.323771, -0.128208,
  -0.074471, 0.64563, 0.500992, -0.256875, 0.664926, -1.230226,
  -0.494023, 0.148994, 0.356519, -0.211415, -0.007539, -0.415692,
  -0.376406, 0.532068, -0.066445, -0.284996, 1.016729, -0.032609,
  0.280167, -0.008578, 0.564492, -0.666379, 1.276797, 0.093157,
  -0.36973, -0.077919, 0.415692, 0.199819, -0.04949, -0.04858,
  0.48477, -0.436858, 0.582419, 0.544002, -0.379044, 0.346245,
  -0.655009,
];
const INTERCEPT = -6.404494;
const MU: number[] = [
  4.669168, 4.669168, 4.053651, 0.160475, 0.108465, 0.071249, 0.160475,
  -0.017056, 0.081182, 0.103638, 0.75936, 0.810494, 0.796363, 0.052467,
  1.387996, 3.572775, 8.059432, 3.376617, 0.852258, 1.309306,
  0.008408, 0.21554, 0.461144, 0.095484, 0.551368, 0.00508,
  0.131527, 1.085661, 0.008036, 0.001444, 0.089782, -3.637116,
  -3.376617, 0.16914, 1.049465, 2.903656, 0.738581, 0.222112,
  1.082062, 0.050789, 0.001678, 0.029408, 0.202925,
];
const SD: number[] = [
  1.575245, 1.575245, 1.953109, 0.378666, 0.194797, 0.267268, 0.378666,
  0.075618, 0.115102, 0.270146, 0.240608, 1.055874, 0.175375, 0.029847,
  0.767515, 1.581743, 1.316321, 1.604982, 0.287697, 0.742184,
  0.022872, 0.58416, 0.706304, 0.293882, 1.728146, 0.018622,
  0.476425, 0.160719, 0.018643, 0.008035, 0.127902, 1.693892,
  1.604982, 0.449058, 2.983126, 2.22328, 0.243095, 0.793912,
  0.439439, 0.025648, 0.008236, 0.108914, 1.0138,
];

// Week gate thresholds, from the practice snapshots. A no-breakout week is
// one where the established games are shrinking: few of them growing, a
// negative median slope, a negative platform slope. Two of the three signals
// firing means output an empty list.
const GATE_FRAC = 0.21;
const GATE_MED_SLOPE = -0.017;
const GATE_ESLOPE = -0.008;

// Viral week rule: many credible growers and most established games rising,
// or a very large platform drift. In a viral week more than 10 games break
// out, so the score denominator is capped at 10 picks and filling the list
// costs nothing.
const VIRAL_GROWERS = 24;
const VIRAL_FRAC = 0.75;
const VIRAL_DRIFT = 1.28;

const W: number[] = [];
for (let i = 0; i < 10; i++) W.push(1 / Math.log2(i + 2));

// ---------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = xs.slice().sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function mean(xs: number[]): number {
  if (xs.length === 0) return 0;
  let t = 0;
  for (const x of xs) t += x;
  return t / xs.length;
}

// Trailing 3-day rolling median, matching the fitting code.
function rollMed(d: number[]): number[] {
  const out: number[] = [];
  for (let i = 0; i < d.length; i++) {
    const lo = Math.max(0, i - 2);
    out.push(median(d.slice(lo, i + 1)));
  }
  return out;
}

// Least-squares slope of y against x = 0..m-1. Returns 0 for short input.
function logSlope(y: number[]): number {
  const m = y.length;
  if (m < 2) return 0;
  const xm = (m - 1) / 2;
  let ym = 0;
  for (const v of y) ym += v;
  ym /= m;
  let num = 0;
  let den = 0;
  for (let i = 0; i < m; i++) {
    num += (i - xm) * (y[i] - ym);
    den += (i - xm) * (i - xm);
  }
  return den === 0 ? 0 : num / den;
}

function argmax(xs: number[]): number {
  let best = 0;
  for (let i = 1; i < xs.length; i++) if (xs[i] > xs[best]) best = i;
  return best;
}

// Expected 30-day persistence multiplier for a given smoothed daily log
// slope: steady growth around 0.05-0.25/day persists, faster slopes are
// usually one-day spikes that fade, very fast slopes are new launches.
function persist(s: number): number {
  if (s < 0) return 0.5;
  if (s < 0.05) return 1.0;
  if (s < 0.15) return 1.7;
  if (s < 0.25) return 2.3;
  if (s < 0.35) return 0.35;
  return 0.7;
}

// ---------------------------------------------------------------------------
// Game type and features
// ---------------------------------------------------------------------------

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avgSessionMin: number;
  age: number;
  daily: number[];
};

function features(g: Game, drift: number, eslope: number): number[] {
  const d = g.daily;
  const n = d.length;
  const V = g.visits;
  const fav = g.favorites / Math.max(1, V);
  const sm = rollMed(d);
  const y = sm.map((v) => Math.log(Math.max(1, v)));
  const split = Math.max(1, Math.floor(n / 2));
  const s7 = logSlope(y.slice(-7));
  const s14 = logSlope(y);
  const se = logSlope(y.slice(0, split));
  const sl = logSlope(y.slice(split));
  const lvl = n > 0 ? sm[n - 1] : 0;
  const last7 = d.slice(-7);
  const last3 = d.slice(-3);
  const m7 = median(last7);
  const mean3 = mean(last3);
  const min3 = last3.length > 0 ? Math.min(...last3) : 0;
  const med3 = median(last3);
  const sus = min3 / Math.max(1, mean3);
  const spike = (last7.length > 0 ? Math.max(...last7) : 0) / Math.max(1, m7);
  const peakPos = last7.length > 0 ? argmax(last7) : 0;
  const decay =
    last7.length > 0 && peakPos < last7.length - 1
      ? last7[peakPos + 1] / Math.max(1, last7[peakPos])
      : 1.0;
  const nz = d.filter((v) => v > 0).length;
  const need = (100000 - V) / 30;
  const age = g.age;
  const young = age <= 3 ? 1 : 0;
  const nz7 = last7.filter((v) => v > 0);
  const launchLvl = nz7.length > 0 ? mean(nz7) : 0;
  const lvlEff = young === 1 ? launchLvl : lvl;
  const med3Eff = young === 1 ? launchLvl : med3;
  const sess = Math.min(g.avgSessionMin, 40) / 10;
  const spos = Math.min(Math.max(s7, 0), 0.3);
  const proj = lvlEff * 30 * persist(s7);
  const peakAge = (last7.length > 0 ? last7.length - 1 : 0) - peakPos;
  const last1OverMax =
    (n > 0 ? d[n - 1] : 0) / Math.max(1, last7.length > 0 ? Math.max(...last7) : 0);
  const sLast3 = logSlope(y.slice(-3).map((v) => v));
  const last1OverMed3 = (n > 0 ? d[n - 1] : 0) / Math.max(1, med3);
  const logLvl = Math.log(Math.max(1, lvlEff));

  return [
    logLvl,
    Math.log(Math.max(1, med3Eff)),
    Math.log(Math.max(1, m7)),
    s7,
    s14,
    se,
    sl,
    Math.min(se, sl),
    spos,
    Math.max(0, s7 - 0.3),
    sus,
    Math.log(Math.max(1, Math.min(spike, 30))),
    decay,
    fav,
    sess,
    Math.log(Math.max(1, age)),
    Math.log(Math.max(1, V)),
    Math.log(Math.max(0.05, need / Math.max(1, lvlEff))),
    nz / 14,
    Math.min(3, (n > 0 ? d[n - 1] : 0) / Math.max(1, m7)),
    s7 * fav,
    s7 * sess,
    logLvl * spos,
    young,
    young * Math.log(Math.max(1, launchLvl)),
    young * fav,
    young * sess,
    drift,
    eslope,
    eslope * s7,
    drift * spos,
    Math.log(Math.max(1, proj) / Math.max(1, need * 30)),
    Math.log(Math.max(1, lvlEff * 30) / Math.max(1, need * 30)),
    s7 * s7,
    s7 * s7 * logLvl,
    peakAge,
    last1OverMax,
    sLast3,
    Math.min(3, last1OverMed3),
    Math.min(fav, 0.1),
    Math.max(0, fav - 0.1),
    young * Math.log(Math.max(1, launchLvl)) * fav,
    peakAge * s7,
  ];
}

function breakoutProbability(f: number[]): number {
  let z = INTERCEPT;
  for (let i = 0; i < WEIGHTS.length; i++) {
    let x = (f[i] - MU[i]) / SD[i];
    if (x > 4) x = 4;
    if (x < -4) x = -4;
    z += WEIGHTS[i] * x;
  }
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

// ---------------------------------------------------------------------------
// Week-level signals, from the established games (25,000 visits or more)
// ---------------------------------------------------------------------------

type WeekInfo = {
  dead: boolean;
  viral: boolean;
  drift: number;
  eslope: number;
};

function weekInfo(all: Game[], eligible: Game[]): WeekInfo {
  const est = all.filter((g) => g.visits >= 25000);
  const n = Math.min(...all.map((g) => g.daily.length));
  const half = Math.max(1, Math.floor(n / 2));
  let drift = 1;
  let eslope = 0;
  let frac = 0.5;
  let med = 0;
  if (est.length > 0 && n > 0) {
    const tot: number[] = new Array(n).fill(0);
    for (const g of est) {
      for (let j = 0; j < n; j++) tot[j] += g.daily[j] || 0;
    }
    let first = 0;
    let second = 0;
    for (let j = 0; j < half; j++) first += tot[j];
    for (let j = half; j < n; j++) second += tot[j];
    drift = second / Math.max(1, first);
    eslope = logSlope(tot.map((v) => Math.log(Math.max(1, v))));
    const slopes = est.map((g) =>
      logSlope(g.daily.map((v) => Math.log(Math.max(1, v))))
    );
    frac = slopes.filter((s) => s > 0).length / slopes.length;
    med = median(slopes);
  }
  let growers = 0;
  for (const g of eligible) {
    const sm = rollMed(g.daily);
    const y = sm.map((v) => Math.log(Math.max(1, v)));
    const s7 = logSlope(y.slice(-7));
    const lvl = sm.length > 0 ? sm[sm.length - 1] : 0;
    if (s7 >= 0.03 && s7 <= 0.25 && lvl > 200) growers++;
  }
  const votes =
    (frac < GATE_FRAC ? 1 : 0) +
    (med < GATE_MED_SLOPE ? 1 : 0) +
    (eslope < GATE_ESLOPE ? 1 : 0);
  const viral = (growers >= VIRAL_GROWERS && frac >= VIRAL_FRAC) || drift >= VIRAL_DRIFT;
  return { dead: votes >= 2, viral, drift, eslope };
}

// ---------------------------------------------------------------------------
// List-length choice: maximise the expected checker score.
// |T| (number of breakouts) is modelled by a Poisson-binomial over the
// per-game probabilities; the denominator for a list of length k is the
// expected sum of 1/log2(i+1) over ranks 1..max(k, min(|T|, 10)).
// ---------------------------------------------------------------------------

function chooseList(p: number[], ids: string[]): string[] {
  const order = ids
    .map((id, i) => i)
    .sort((a, b) => {
      if (p[b] !== p[a]) return p[b] - p[a];
      return ids[a] < ids[b] ? -1 : ids[a] > ids[b] ? 1 : 0;
    });
  const ps = order.map((i) => p[i]);
  const sortedIds = order.map((i) => ids[i]);
  const m = ps.length;
  const dist = new Array(m + 1).fill(0);
  dist[0] = 1;
  for (const pi of ps) {
    for (let t = m; t >= 1; t--) {
      dist[t] = dist[t] * (1 - pi) + dist[t - 1] * pi;
    }
    dist[0] *= 1 - pi;
  }
  const expectedIdeal: number[] = [];
  for (let k = 0; k <= 10; k++) {
    let e = 0;
    for (let t = 0; t <= m; t++) {
      if (dist[t] === 0) continue;
      const nn = Math.max(k, Math.min(t, 10));
      let s = 0;
      for (let i = 0; i < nn; i++) s += W[i];
      e += dist[t] * s;
    }
    expectedIdeal.push(e);
  }
  const pEmpty = dist[0];
  let bestK = 0;
  let bestScore = pEmpty;
  for (let k = 1; k <= 10; k++) {
    let gain = 0;
    for (let i = 0; i < k && i < m; i++) gain += W[i] * ps[i];
    const s = expectedIdeal[k] > 0 ? gain / expectedIdeal[k] : 0;
    if (s > bestScore) {
      bestScore = s;
      bestK = k;
    }
  }
  return sortedIds.slice(0, bestK);
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

function main(): void {
  const inputCandidates: string[] = [];
  if (process.env.MAKEFUN_INPUT_DIR) inputCandidates.push(process.env.MAKEFUN_INPUT_DIR);
  inputCandidates.push("/input", "./input");
  let inputPath = "";
  let inputId = "";
  for (const dir of inputCandidates) {
    if (!existsSync(dir)) continue;
    const files = readdirSync(dir)
      .filter((f) => f.endsWith(".in"))
      .sort();
    if (files.length > 0) {
      inputPath = join(dir, files[0]);
      inputId = basename(files[0]).slice(0, -3);
      break;
    }
  }
  if (!inputPath) {
    throw new Error("no .in file found in " + inputCandidates.join(", "));
  }
  const snap = JSON.parse(readFileSync(inputPath, "utf8"));
  const rawGames = Array.isArray(snap.games) ? snap.games : [];
  const all: Game[] = rawGames.map((g: any) => ({
    id: String(g.id),
    visits: Number(g.visits) || 0,
    favorites: Number(g.favorites) || 0,
    avgSessionMin: Number(g.avg_session_min) || 0,
    age: Number(g.days_since_release) || 1,
    daily: Array.isArray(g.daily_visits) ? g.daily_visits.map((v: any) => Number(v) || 0) : [],
  }));
  const eligible = all.filter((g) => g.visits < 25000);

  let ranked: string[] = [];
  if (eligible.length > 0) {
    const wi = weekInfo(all, eligible);
    if (!wi.dead) {
      const probs = eligible.map((g) => breakoutProbability(features(g, wi.drift, wi.eslope)));
      const ids = eligible.map((g) => g.id);
      if (wi.viral) {
        const order = ids
          .map((id, i) => i)
          .sort((a, b) => {
            if (probs[b] !== probs[a]) return probs[b] - probs[a];
            return ids[a] < ids[b] ? -1 : ids[a] > ids[b] ? 1 : 0;
          });
        ranked = order.slice(0, 10).map((i) => ids[i]);
      } else {
        ranked = chooseList(probs, ids);
      }
    }
  }

  const outDir = process.env.MAKEFUN_OUTPUT_DIR || "./out";
  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, inputId + ".out"), JSON.stringify({ ranked }) + "\n", "utf8");
}

main();
