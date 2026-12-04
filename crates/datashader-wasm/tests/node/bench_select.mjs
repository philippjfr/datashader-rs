// Spatial selection in WASM vs a plain JavaScript scan, in Node:
// `node tests/node/bench_select.mjs [maxPoints]`. Run scripts/check-mem.sh 8 first for more
// than 1e6 points.
import { upload } from './load.mjs';

const maxN = Number(process.argv[2] ?? 5e6);
if (maxN > 5e6) throw new Error('at most 5e6 points');
const sizes = [1e6, 5e6].filter((n) => n <= maxN);

function data(n) {
  let s = 12345;
  const rnd = () => (s = (s * 1103515245 + 12345) >>> 0) / 2 ** 32;
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
  const cx = Array.from({ length: 20 }, () => rnd() * 20 - 10);
  const cy = Array.from({ length: 20 }, () => rnd() * 20 - 10);
  const sd = Array.from({ length: 20 }, () => 0.05 + rnd() * 1.45);
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const k = Math.floor(rnd() * 20);
    x[i] = cx[k] + sd[k] * gauss();
    y[i] = cy[k] + sd[k] * gauss();
  }
  return { x, y };
}

function lasso(nv, scale) {
  const c = new Float64Array(2 * nv);
  for (let i = 0; i < nv; i++) {
    const t = (2 * Math.PI * i) / nv;
    const r = scale * (1 + 0.3 * Math.sin(3 * t));
    c[2 * i] = r * Math.cos(t);
    c[2 * i + 1] = 0.7 * r * Math.sin(t);
  }
  return c;
}

/** Even-odd scan with a bounding-box check, as a JS CPU backend would run it. */
function scan(xs, ys, ox, oy, coords) {
  const nv = coords.length / 2;
  let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity];
  for (let j = 0; j < nv; j++) {
    x0 = Math.min(x0, coords[2 * j]);
    x1 = Math.max(x1, coords[2 * j]);
    y0 = Math.min(y0, coords[2 * j + 1]);
    y1 = Math.max(y1, coords[2 * j + 1]);
  }
  const out = new Uint32Array(2 * Math.ceil(xs.length / 64));
  for (let i = 0; i < xs.length; i++) {
    const px = xs[i] + ox;
    const py = ys[i] + oy;
    if (px < x0 || px > x1 || py < y0 || py > y1) continue;
    let inside = false;
    for (let j = 0, k = nv - 1; j < nv; k = j++) {
      const xj = coords[2 * j], yj = coords[2 * j + 1], xk = coords[2 * k], yk = coords[2 * k + 1];
      if (yj > py !== yk > py && px < ((xk - xj) * (py - yj)) / (yk - yj) + xj) inside = !inside;
    }
    if (inside) out[i >> 5] |= 1 << (i & 31);
  }
  return out;
}

const popcount = (m) => m.reduce((a, w) => {
  let v = w - ((w >>> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return a + ((((v + (v >>> 4)) & 0xf0f0f0f) * 0x1010101) >>> 24);
}, 0);

function median(reps, fn) {
  const t = [];
  for (let r = 0; r < reps; r++) {
    const t0 = performance.now();
    fn();
    t.push(performance.now() - t0);
  }
  return t.sort((a, b) => a - b)[reps >> 1];
}

console.log('| points | build ms | lasso | verts | selected | WASM index ms | JS scan ms |');
console.log('|---|---|---|---|---|---|---|');
for (const n of sizes) {
  const { x, y } = data(n);
  const pts = upload(x, y);
  const build = median(3, () => pts.buildIndex());
  const xs = pts.x().slice();
  const ys = pts.y().slice();
  for (const [target, nv] of [[0.01, 50], [0.1, 120], [0.3, 200]]) {
    let lo = 0;
    let hi = 30;
    for (let it = 0; it < 30; it++) {
      const mid = (lo + hi) / 2;
      if (popcount(pts.selectPolygon(lasso(nv, mid))) < target * n) lo = mid;
      else hi = mid;
    }
    const poly = lasso(nv, hi);
    const selected = popcount(pts.selectPolygon(poly));
    const t = median(9, () => pts.selectPolygon(poly));
    const js = median(3, () => scan(xs, ys, pts.originX, pts.originY, poly));
    console.log(`| ${n.toExponential(0)} | ${build.toFixed(1)} | ${target * 100}% | ${nv} | ${selected} | ${t.toFixed(2)} | ${js.toFixed(1)} |`);
  }
  const knn = median(101, () => pts.nearest(0.3, -0.2, 10));
  console.log(`kNN k=10 at ${n.toExponential(0)}: ${(knn * 1e3).toFixed(0)} us`);
  pts.free();
}
