// Shading and spreading, WASM vs datashader.js's CPU functions, in Node:
// `node tests/node/bench_shade.mjs`. Aggregates are synthetic; median of several runs.
import { ds, dsjs } from './load.mjs';

if (!dsjs) throw new Error('datashader.js not found');
// datashader.js returns ImageData, which Node does not have.
globalThis.ImageData ??= class {
  constructor(data, width, height) {
    Object.assign(this, { data, width, height });
  }
};

const REPS = 7;
const NCAT = 5;
const SIZES = [
  [1000, 1000],
  [3000, 2000],
];

function median(f) {
  f();
  const t = [];
  for (let r = 0; r < REPS; r++) {
    const t0 = performance.now();
    f();
    t.push(performance.now() - t0);
  }
  return t.sort((a, b) => a - b)[REPS >> 1];
}

function aggregates(w, h) {
  let s = 12345;
  const rnd = () => (s = (s * 1103515245 + 12345) >>> 0) / 2 ** 32;
  const counts = new Uint32Array(w * h);
  const mean = new Float32Array(w * h).fill(NaN);
  const cat = new Uint32Array(w * h * NCAT);
  const sparse = new Uint32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const d = 40 * Math.exp(-(((x - w / 2) / (w / 5)) ** 2 + ((y - h / 2) / (h / 6)) ** 2));
      const c = Math.floor(d * 2 * rnd());
      counts[i] = c;
      if (c) mean[i] = 3 + rnd();
      for (let k = 0; k < NCAT; k++) cat[i * NCAT + k] = Math.floor((d / NCAT) * 2 * rnd());
      if (rnd() < 0.003) sparse[i] = 1 + c;
    }
  }
  return { counts, mean, cat, sparse };
}

const stops = dsjs.CMAPS.viridis;
const cmap = new Uint8Array(stops.flat());
const colors = new Uint8Array(dsjs.resolveColorKey(null, NCAT).flat());
console.log(`${'size'.padStart(10)} ${'operation'.padEnd(28)} ${'js cpu'.padStart(9)} ${'wasm'.padStart(9)}`);
for (const [w, h] of SIZES) {
  const { counts, mean, cat, sparse } = aggregates(w, h);
  const img = ds.shade(counts, w, h, cmap);
  const sparseImg = ds.shade(sparse, w, h, cmap);
  const rows = [
    ['shade count eq_hist', () => dsjs.shade({ data: counts, width: w, height: h }, { cmap: 'viridis' }), () => ds.shade(counts, w, h, cmap)],
    ['shade count log', () => dsjs.shade({ data: counts, width: w, height: h }, { cmap: 'viridis', how: 'log' }), () => ds.shade(counts, w, h, cmap, 'log')],
    ['shade mean f32 eq_hist', () => dsjs.shade({ data: mean, width: w, height: h }, { cmap: 'viridis' }), () => ds.shade(mean, w, h, cmap)],
    [`shade count_cat (${NCAT})`, () => dsjs.shade({ data: cat, width: w, height: h, ncat: NCAT }), () => ds.shadeCategorical(cat, w, h, NCAT, colors)],
    ['spread image px=2', () => dsjs.spreadImage(img, w, h, { px: 2 }), () => ds.spreadImage(img, w, h, 2)],
    ['spread count px=2', () => dsjs.spreadAggregate(counts, w, h, { px: 2 }), () => ds.spreadAggregate(counts, w, h, 2)],
    ['dynspread sparse image', () => dsjs.dynspreadImage(sparseImg, w, h), () => ds.dynspreadImage(sparseImg, w, h)],
  ];
  for (const [name, js, wasm] of rows) {
    const a = median(js);
    const b = median(wasm);
    console.log(`${`${w}x${h}`.padStart(10)} ${name.padEnd(28)} ${a.toFixed(1).padStart(9)} ${b.toFixed(1).padStart(9)}`);
  }
}
