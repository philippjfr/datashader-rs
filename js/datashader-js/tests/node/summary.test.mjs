// The summaries of a count_cat aggregate ('predominance': totals, totals minus the largest
// counts and dominant categories; 'entropy_count': totals and 12-bit entropies) shade like the
// counts they summarise. Node has no ImageData, so a minimal one stands in.
import assert from 'node:assert/strict';
import { test } from 'node:test';

globalThis.ImageData ??= class {
  constructor(data, width, height) {
    Object.assign(this, { data, width, height });
  }
};

const ds = await import('../../src/datashader.js');
const { ENTROPY_SCALE } = await import('../../src/oklab.js');
const { ENTROPY_SCALE: WGSL_ENTROPY_SCALE } = await import('../../src/wgsl.js');

const q = (v) => Math.floor(Math.min(Math.max(v, 0), 1) * 4095 + 0.5);

// datashader_core::mixing::summary, as the reference the GPU and Rust paths are tested against.
function summarize(counts, n, ncat, kind) {
  const planes = kind === 'predominance' ? 3 : 2;
  const out = new Uint32Array(planes * n);
  for (let i = 0; i < n; i++) {
    let top = 0;
    let k = 0;
    let total = 0;
    for (let j = 0; j < ncat; j++) {
      const c = counts[i * ncat + j];
      if (c > top) {
        top = c;
        k = j;
      }
      total += c;
    }
    if (total === 0) continue;
    out[i] = total;
    if (kind === 'predominance') {
      out[n + i] = total - top;
      out[2 * n + i] = k;
    } else {
      let h = 0;
      for (let j = 0; j < ncat; j++) {
        const c = counts[i * ncat + j];
        if (c > 0) h -= (c / total) * Math.log(c / total);
      }
      out[n + i] = q(ncat < 2 ? 0 : Math.min(Math.max(h / Math.log(ncat), 0), 1));
    }
  }
  return out;
}

function counts(n, ncat, seed) {
  let s = seed;
  const next = () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return s >>> 0;
  };
  return Uint32Array.from({ length: n * ncat }, (_, i) => {
    switch (next() % 7) {
      case 0:
      case 1:
        return 0;
      case 2:
        return next() % 3;
      case 3:
        return next() % 400;
      case 4:
        return i % ncat === Math.min(2, ncat - 1) ? next() % 90000 : 0;
      default:
        return next() % 40;
    }
  });
}

const maxDiff = (a, b) => a.data.reduce((m, v, i) => Math.max(m, Math.abs(v - b.data[i])), 0);
const colorKey = ['#00c8ff', '#4cff4c', '#ff3c3c', '#ff4cff', '#ffe44c'];

for (const ncat of [1, 2, 5]) {
  test(`summary shades like its counts, ncat ${ncat}`, () => {
    const [width, height] = [53, 37];
    const n = width * height;
    const data = counts(n, ncat, 0x2545f491 + ncat);
    const base = { width, height, xRange: [0, 1], yRange: [0, 1], backend: 'server', ncat };
    const full = new ds.Aggregate({ ...base, data, agg: 'count_cat' });
    for (const how of ['linear', 'log', 'cbrt', 'eq_hist']) {
      for (const shading of ['predominance', 'entropy']) {
        const kind = shading === 'predominance' ? 'predominance' : 'entropy_count';
        const compact = new ds.Aggregate({ ...base, data: summarize(data, n, ncat, kind), agg: kind });
        const opts = { how, shading, colorKey: colorKey.slice(0, ncat), cmap: 'bmy' };
        // Predominance is exact. Entropy picks a colour on a 256-stop ramp at an entropy
        // rounded to 12 bits; a pixel near a stop boundary can land on the neighbouring stop.
        const d = maxDiff(ds.shade(full, opts), ds.shade(compact, opts));
        assert.ok(d <= (shading === 'predominance' ? 0 : 6), `${shading} ${how}: ${d}`);
      }
    }
    const compact = new ds.Aggregate({ ...base, data: summarize(data, n, ncat, 'predominance'), agg: 'predominance' });
    assert.throws(() => ds.shade(compact, { shading: 'mix' }), /predominance/);
    assert.throws(() => ds.shade(compact, { shading: 'entropy' }), /predominance/);
  });
}

test('a summary reads its totals as cell values', async () => {
  const data = Uint32Array.from([3, 0, 5, 7, 1, 0, 2, 0, 1, 0, 2, 1]);
  const agg = new ds.Aggregate({ width: 2, height: 2, xRange: [0, 1], yRange: [0, 1], agg: 'predominance', ncat: 3, data, backend: 'server' });
  assert.equal(await agg.readCell(0, 1), 5);
  const rect = await agg.readRect(0, 0, 2, 2);
  assert.deepEqual(Array.from(rect.data), [3, 0, 5, 7]);
});

test('oklab ENTROPY_SCALE matches the generated WGSL constant', () => {
  assert.equal(ENTROPY_SCALE, WGSL_ENTROPY_SCALE);
});
