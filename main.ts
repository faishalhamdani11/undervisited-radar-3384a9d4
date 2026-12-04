// Undervisited Radar: rank Roblox games (visits < 25,000) most likely to pass
// 100,000 visits within 30 days after the snapshot.
//
// Model: logistic regression fitted offline on the 12 public practice
// snapshots (features from the 14-day daily-visits curve, growth trend,
// exponential projections, favorites share and session length as staying
// power, plus within-snapshot percentiles). The kind of week is estimated
// from the median recent growth of established games (>= 25k visits):
// viral weeks get 10 picks, normal 5, quiet 3, and a week where nothing is
// growing gets an empty list. Deterministic, Node stdlib only.

import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { join } from 'node:path';

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

const MU = [8.060291, 0.052467, 13.89871, 3.572775, 4.712229, 1.081104, 0.123526, 0.179148, 0.201506, 0.408314, 0.409214, 8.99259, 9.358574, 10.189322, 0.102693, 0.056473, 0.740038, 0.409529, 0.351745, 2.068387, 11.931613, -3.333877, 0.987962, 0.497417, 0.496833, 0.497419, 0.497346];
const SD = [1.31499, 0.029847, 7.748136, 1.581743, 1.546112, 1.931331, 0.204319, 0.414739, 0.545763, 0.30356, 0.299962, 1.233577, 1.784078, 2.656948, 0.596039, 0.473129, 0.791649, 0.173186, 0.266428, 4.02776, 4.02776, 1.578948, 0.498182, 0.288673, 0.288262, 0.288671, 0.288698];
const W = [0.025322, 0.27438, 0.16015, -0.723168, 0.160155, 0.150594, -0.510167, 0.079567, -0.270923, 0.210122, 0.31414, 0.265019, 0.67012, -0.226035, 0.359457, 0.273145, -0.368633, 0.895042, 0.270192, 0.54944, -0.54944, 0.111003, 0.247413, -0.004226, 0.720713, -0.266304, -0.086561];
const B0 = -5.604085;

const avg = (a: number[]) => a.reduce((s, x) => s + x, 0) / Math.max(1, a.length);

// Normalize a daily-visits history to the 14-day window the model was
// trained on: pad leading zeros for short histories (games released less
// than 14 days before the snapshot), keep the last 14 for longer ones.
function norm14(d: number[]): number[] {
  if (d.length >= 14) return d.slice(-14);
  return [...Array(14 - d.length).fill(0), ...d];
}

function fitLogLin(d: number[]) {
  const n = d.length;
  const ys = d.map((x) => Math.log(x + 1));
  const mx = (n - 1) / 2;
  const my = ys.reduce((s, x) => s + x, 0) / n;
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) { num += (i - mx) * (ys[i] - my); den += (i - mx) ** 2; }
  const b = den ? num / den : 0;
  const a = my - b * mx;
  let ssr = 0, sst = 0;
  for (let i = 0; i < n; i++) { ssr += (ys[i] - (a + b * i)) ** 2; sst += (ys[i] - my) ** 2; }
  return { a, b, r2: sst ? 1 - ssr / sst : 0 };
}

function features(g: Game): number[] {
  const d = g.daily_visits, n = d.length;
  const last = d[n - 1];
  const last3 = avg(d.slice(-3)), last5 = avg(d.slice(-5)), last7 = avg(d.slice(-7));
  const first7 = avg(d.slice(0, Math.min(7, n)));
  const sum = d.reduce((s, x) => s + x, 0);
  const fAll = fitLogLin(d), f7 = fitLogLin(d.slice(-7)), f5 = fitLogLin(d.slice(-5));
  const proj = (fit: { a: number; b: number }, startIdx: number, cap: number, damp = 1) => {
    const b = Math.max(-0.1, Math.min(cap, fit.b)) * damp;
    let s = 0;
    for (let t = 1; t <= 30; t++) s += Math.exp(fit.a + b * (startIdx + t)) - 1;
    return s;
  };
  const favRatio = g.visits ? g.favorites / g.visits : 0;
  const stay = favRatio * 10 + g.avg_session_min / 30;
  const mean = avg(d);
  const sd = Math.sqrt(avg(d.map((x) => (x - mean) ** 2)));
  const ups = d.slice(1).filter((x, i) => x > d[i]).length;
  const firstNz = d.findIndex((x) => x > 0);
  return [
    Math.log(g.visits + 1),
    favRatio,
    g.avg_session_min,
    Math.log(g.days_since_release),
    Math.log(last3 + 1),
    Math.log((last7 + 1) / (first7 + 1)),
    fAll.b, f7.b, f5.b,
    f7.r2, fAll.r2,
    Math.log(g.visits + last3 * 30 + 1),
    Math.log(g.visits + proj(f7, 6, 0.2) + 1),
    Math.log(g.visits + proj(f7, 6, 0.35, Math.min(1, 0.4 + stay)) + 1),
    Math.log((last + 1) / (last7 + 1)),
    Math.log((last + 1) / (last5 + 1)),
    mean ? sd / mean : 0,
    n > 1 ? ups / (n - 1) : 0,
    sum ? d.slice(-3).reduce((s, x) => s + x, 0) / sum : 0,
    d.filter((x) => x === 0).length,
    firstNz === -1 ? 0 : n - firstNz,
    Math.log((last3 + 1) / ((100000 - g.visits) / 30 + 1)),
    stay,
  ];
}

const PCT_IDX = [7, 4, 13, 5]; // slope7, logLast3, logProjStay, growth7

function median(a: number[]) {
  const s = [...a].sort((x, y) => x - y);
  return s[Math.floor(s.length / 2)] ?? 0;
}

function rankSnapshot(games: Game[]): string[] {
  games = games.map((g) => ({ ...g, daily_visits: norm14(g.daily_visits) }));
  const eligible = games.filter((g) => g.visits < 25000);
  if (eligible.length === 0) return [];
  // Week kind from established games' median recent growth
  const est = games.filter((g) => g.visits >= 25000);
  const slopePool = (est.length >= 10 ? est : games).map((g) => fitLogLin(g.daily_visits.slice(-7)).b);
  const medSlopeEst = median(slopePool);
  let k: number;
  if (games.length >= 100 && medSlopeEst <= -0.019) k = 0;
  else if (medSlopeEst >= 0.012) k = 10;
  else if (medSlopeEst >= -0.002) k = 5;
  else k = 3;
  if (k === 0) return [];

  const rows = eligible.map((g) => ({ id: g.id, f: features(g) }));
  for (const idx of PCT_IDX) {
    const vals = rows.map((r) => r.f[idx]).sort((a, b) => a - b);
    for (const r of rows) r.f.push(vals.filter((v) => v < r.f[idx]).length / vals.length);
  }
  const scored = rows.map((r) => {
    let z = B0;
    for (let j = 0; j < W.length; j++) z += ((r.f[j] - MU[j]) / SD[j]) * W[j];
    return { id: r.id, z };
  });
  scored.sort((a, b) => (b.z - a.z) || (a.id < b.id ? -1 : 1));
  return scored.slice(0, Math.min(k, 10)).map((s) => s.id);
}

function main() {
  const inDir = process.env.MAKEFUN_INPUT_DIR || (existsSync('/input') ? '/input' : './input');
  const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  mkdirSync(outDir, { recursive: true });
  let files: string[] = [];
  try { files = readdirSync(inDir).filter((f) => f.endsWith('.in')).sort(); } catch { files = []; }
  for (const file of files) {
    let ranked: string[] = [];
    try {
      const snap = JSON.parse(readFileSync(join(inDir, file), 'utf8'));
      ranked = rankSnapshot(snap.games as Game[]);
    } catch {
      ranked = [];
    }
    writeFileSync(join(outDir, file.replace(/\.in$/, '.out')), JSON.stringify({ ranked }));
  }
}

main();
