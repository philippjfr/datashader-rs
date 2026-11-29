// Resident aggregation, WASM vs datashader.js's CPU loop, in Node:
// `node tests/node/bench.mjs [maxPoints] [--json]`. Run scripts/check-mem.sh 8 first for
// more than 1e6 points.
import { dsjs, upload } from './load.mjs';

const maxN = Number(process.argv[2] ?? 5e6);
if (maxN > 5e6) throw new Error('at most 5e6 points');
const sizes = [1e5, 1e6, 5e6].filter((n) => n <= maxN);
const aggs = ['count', 'sum', 'mean', 'max', 'count_cat'];
const [W, H] = [800, 600];
const REPS = 5;

function data(n) {
  // Deterministic normal-ish clusters, so the cache behaviour resembles real scatter data.
  let s = 12345;
  const rnd = () => ((s = (s * 1103515245 + 12345) >>> 0) / 2 ** 32);
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  const v = new Float64Array(n);
  const c = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const k = i % 5;
    x[i] = k + gauss() * 0.5;
    y[i] = (k % 3) + gauss() * 0.5;
    v[i] = gauss();
    c[i] = k;
  }
  return { x, y, v, c };
}

function median(fn) {
  const t = [];
  for (let r = 0; r < REPS; r++) {
    const t0 = performance.now();
    fn();
    t.push(performance.now() - t0);
  }
  return t.sort((a, b) => a - b)[REPS >> 1];
}

const rows = [];
for (const n of sizes) {
  const d = data(n);
  const range = [-2, 6, -2, 4];
  let t0 = performance.now();
  const pts = upload(d.x, d.y, { values: d.v, categories: d.c, ncat: 5 });
  const wasmUpload = performance.now() - t0;
  let jsPts = null;
  let jsUpload = NaN;
  if (dsjs) {
    t0 = performance.now();
    jsPts = await dsjs.upload(d.x, d.y, d.v, { backend: 'cpu', categories: d.c, ncat: 5 });
    jsUpload = performance.now() - t0;
  }
  rows.push({ n, agg: 'upload', wasm_ms: wasmUpload, js_ms: jsUpload });
  for (const agg of aggs) {
    pts.aggregate(agg, ...range, W, H);
    const wasm = median(() => pts.aggregate(agg, ...range, W, H));
    let js = NaN;
    if (jsPts) {
      const canvas = new dsjs.Canvas({ width: W, height: H, xRange: range.slice(0, 2), yRange: range.slice(2), backend: 'cpu' });
      await canvas.points(jsPts, null, { agg });
      const t = [];
      for (let r = 0; r < REPS; r++) {
        const s = performance.now();
        await canvas.points(jsPts, null, { agg });
        t.push(performance.now() - s);
      }
      js = t.sort((a, b) => a - b)[REPS >> 1];
    }
    rows.push({ n, agg, wasm_ms: wasm, js_ms: js });
  }
  pts.free();
}

if (process.argv.includes('--json')) console.log(JSON.stringify(rows));
else {
  console.log(`canvas ${W}x${H}, float32 resident points, median of ${REPS}, Node ${process.version}`);
  console.log('points    agg        wasm ms   js cpu ms   js/wasm');
  for (const r of rows) {
    const ratio = (r.js_ms / r.wasm_ms).toFixed(2);
    console.log(`${String(r.n).padEnd(9)} ${r.agg.padEnd(10)} ${r.wasm_ms.toFixed(1).padStart(8)} ${r.js_ms.toFixed(1).padStart(11)} ${ratio.padStart(9)}`);
  }
}
