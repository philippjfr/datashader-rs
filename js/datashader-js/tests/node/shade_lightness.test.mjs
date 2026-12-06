// The CPU predominance and entropy shading converts each distinct (total, hue) to sRGB once and
// normalises the totals by level; both must give exactly the image of the plain per-pixel
// computation below.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as ds from '../../src/datashader.js';
import { entropyAt } from '../../src/oklab.js';

globalThis.ImageData ??= class {
  constructor(data, width, height) {
    Object.assign(this, { data, width, height });
  }
};

const KEY = [
  [230, 25, 75],
  [60, 180, 75],
  [0, 130, 200],
  [245, 130, 48],
  [145, 30, 180],
];
const RAMP = [
  [0, 0, 255],
  [200, 200, 0],
  [255, 0, 0],
];
const LIGHTNESS = [0.3, 0.85];

function aggregate(ncat, scale, seed = 7) {
  const width = 64;
  const height = 48;
  const rnd = () => (seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296;
  const data = new Uint32Array(width * height * ncat);
  for (let i = 0; i < width * height; i++) {
    if (rnd() < 0.3) continue;
    const dom = Math.floor(rnd() * ncat);
    for (let k = 0; k < ncat; k++) data[i * ncat + k] = Math.floor(rnd() * (k === dom ? scale : scale / 4));
  }
  return { width, height, ncat, data, xRange: [0, 1], yRange: [0, 1] };
}

function rampAt(stops, e) {
  const pos = Math.min(Math.max(e, 0), 1) * (stops.length - 1);
  const k = Math.min(Math.floor(pos), stops.length - 2);
  const w = pos - k;
  return [0, 1, 2].map((ch) => Math.floor(stops[k][ch] + (stops[k + 1][ch] - stops[k][ch]) * w + 0.5));
}

function reference({ width, height, ncat, data }, { shading, how, span, alpha }) {
  const n = width * height;
  const totals = new Uint32Array(n);
  for (let i = 0; i < n; i++) for (let k = 0; k < ncat; k++) totals[i] += data[i * ncat + k];
  const { values, lo, hi } = ds.normalize({ data: totals }, how, span);
  const hues = KEY.slice(0, ncat).map(ds.hueChroma);
  const img = new Uint8ClampedArray(n * 4);
  for (let row = 0; row < height; row++) {
    for (let col = 0; col < width; col++) {
      const i = row * width + col;
      const total = totals[i];
      if (total === 0) continue;
      let cos;
      let sin;
      let c;
      if (shading === 'predominance') {
        let best = 0;
        let k = 0;
        for (let j = 0; j < ncat; j++) if (data[i * ncat + j] > best) [best, k] = [data[i * ncat + j], j];
        const floorP = 1 / ncat;
        const s = ncat < 2 ? 1 : Math.min(Math.max((best / total - floorP) / (1 - floorP), 0), 1);
        [cos, sin, c] = hues[k];
        c *= s;
      } else {
        [cos, sin, c] = ds.hueChroma(rampAt(RAMP, entropyAt(data, i, ncat, total)));
      }
      const t = hi > lo ? Math.min(Math.max((values[i] - lo) / (hi - lo), 0), 1) : 1;
      const o = ((height - 1 - row) * width + col) * 4;
      ds.oklchToRgb(LIGHTNESS[0] + (LIGHTNESS[1] - LIGHTNESS[0]) * t, cos, sin, c, img, o);
      img[o + 3] = alpha;
    }
  }
  return img;
}

const cases = [];
for (const shading of ['predominance', 'entropy']) {
  for (const how of ['linear', 'log', 'cbrt', 'eq_hist']) {
    // Totals up to ~40 (few levels) and up to ~2e5 (wider than eq_hist's exact range).
    for (const scale of [16, 80000]) cases.push({ shading, how, scale, span: null });
  }
  cases.push({ shading, how: 'linear', scale: 16, span: [3, 20] });
  cases.push({ shading, how: 'log', scale: 80000, span: [10, 50000] });
}

for (const { shading, how, scale, span } of cases) {
  for (const ncat of [1, 2, 5]) {
    test(`${shading} ${how} totals x${scale} span ${span} ncat ${ncat} matches the per-pixel computation`, () => {
      const agg = aggregate(ncat, scale);
      const opts = { shading, how, span, alpha: 230 };
      const img = ds.shade(agg, { ...opts, colorKey: KEY.slice(0, ncat), cmap: RAMP, lightness: LIGHTNESS });
      assert.deepEqual(img.data, reference(agg, opts));
    });
  }
}
