// Build, aggregate and select tracks in datashader-wasm (Node, one thread) at 1e7 points and
// 1e4 tracks, the data of benchmarks/cpu/bench_tracks.py (same shape, JS random numbers):
//   scripts/check-mem.sh 8 && scripts/browser-lock.sh --exclusive \
//     pixi run node benchmarks/browser/bench_tracks_wasm.mjs [tracks] [points]
import { readFileSync } from 'node:fs';

const pkg = new URL('../../crates/datashader-wasm/pkg/', import.meta.url);
const ds = await import(new URL('datashader_wasm.js', pkg));
ds.initSync({ module: readFileSync(new URL('datashader_wasm_bg.wasm', pkg)) });

const T = Number(process.argv[2] ?? 10_000);
const P = Number(process.argv[3] ?? 1_000);
const SIZE = 1e6;
const [W, H] = [1920, 1080];
const REPEAT = 5;

let s = 12345;
const rnd = () => ((s = (s * 1103515245 + 12345) >>> 0) / 2 ** 32);
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());

const n = T * P;
const x = new Float64Array(n), y = new Float64Array(n), ids = new BigInt64Array(n), t = new BigInt64Array(n);
for (let k = 0; k < T; k++) {
  let px = rnd() * SIZE, py = rnd() * SIZE, time = rnd() * 3600, heading = rnd() * 2 * Math.PI;
  const speed = 2 + 8 * rnd();
  const quiet = rnd() < 0.1;
  for (let i = 0; i < P; i++) {
    const dt = -30 * Math.log(rnd() + 1e-12) + 2;
    heading += 0.05 * gauss();
    px += speed * dt * Math.cos(heading);
    py += speed * dt * Math.sin(heading);
    time += dt + (quiet && i === P >> 1 ? 7200 : 0);
    const r = k * P + i;
    x[r] = px;
    y[r] = py;
    ids[r] = BigInt(200_000_000 + 7 * k);
    t[r] = BigInt(Math.round(time * 1e9));
  }
}
// The fleet's time order, as a feed delivers it.
const order = Uint32Array.from({ length: n }, (_, i) => i).sort((a, b) => (t[a] < t[b] ? -1 : t[a] > t[b] ? 1 : 0));
const pick = (a) => {
  const out = new a.constructor(n);
  for (let i = 0; i < n; i++) out[i] = a[order[i]];
  return out;
};
const feed = { x: pick(x), y: pick(y), ids: pick(ids), t: pick(t) };

function best(fn) {
  let ms = Infinity, out;
  for (let r = 0; r < REPEAT; r++) {
    if (out?.free) out.free();
    const t0 = performance.now();
    out = fn();
    ms = Math.min(ms, performance.now() - t0);
  }
  return [ms, out];
}
const row = (name, ms, note = '') => console.log(`${name.padEnd(44)} ${ms.toFixed(1).padStart(9)} ms  ${note}`);

console.log(`${n.toLocaleString()} points, ${T.toLocaleString()} tracks, ${W}x${H}, datashader-wasm in Node`);
const GAP = 30 * 60 * 1e9, JUMP = 50_000;
// byteLength includes the float64 copies of x and y (16 bytes per row).
const [groupedMs, grouped] = best(() => new ds.Tracks(x, y, ids, t, GAP, JUMP, 'mercator'));
row('build (grouped, sorted)', groupedMs, `${grouped.numParts.toLocaleString()} parts, ${(grouped.byteLength / 2 ** 20).toFixed(0)} MB`);
const [feedMs, tracks] = best(() => new ds.Tracks(feed.x, feed.y, feed.ids, feed.t, GAP, JUMP, 'mercator'));
row('build (feed order)', feedMs, `${(tracks.byteLength / 2 ** 20).toFixed(0)} MB`);

let lo = [Infinity, Infinity], hi = [-Infinity, -Infinity];
for (let i = 0; i < n; i++) {
  lo = [Math.min(lo[0], x[i]), Math.min(lo[1], y[i])];
  hi = [Math.max(hi[0], x[i]), Math.max(hi[1], y[i])];
}
const view = [lo[0], hi[0], lo[1], hi[1], W, H];
for (const [label, index] of [['grouped, sorted', grouped], ['feed order', tracks]]) {
  for (const agg of ['count', 'count_tracks']) row(`aggregate ${agg} (${label})`, best(() => index.aggregate(agg, ...view))[0]);
}
grouped.free();

const lasso = new Float64Array(128);
for (let i = 0; i < 64; i++) {
  const a = (2 * Math.PI * i) / 64, r = SIZE * 0.08 * (1 + 0.3 * Math.sin(5 * a));
  lasso[2 * i] = SIZE / 2 + r * Math.cos(a);
  lasso[2 * i + 1] = SIZE / 2 + r * Math.sin(a);
}
const [lassoMs, sel] = best(() => tracks.selectPolygon(lasso));
const rows = tracks.rows(sel);
row('select lasso', lassoMs, `${sel.count().toLocaleString()} tracks, ${rows.count().toLocaleString()} rows`);
rows.free();
const [boxMs, box] = best(() => tracks.selectBox(SIZE * 0.2, SIZE * 0.3, SIZE * 0.2, SIZE * 0.3));
row('select box', boxMs, `${box.count().toLocaleString()} tracks`);
box.free();
row('select rows (expand, then rows)', best(() => {
  const r = tracks.rows(sel);
  const e = tracks.expand(r);
  r.free();
  return e;
})[0]);
row('highlight: aggregate selected tracks', best(() => tracks.aggregateSelected(sel, 'count', ...view))[0]);
row('nearest track (hover)', best(() => tracks.nearest(SIZE / 2, SIZE / 2, 2000))[0]);
sel.free();
tracks.free();
