// The WASM backend (datashader-js/wasm and the dist/datashader-wasm bundles) in Node, against
// the JS CPU backend. Node has no WebGPU, so 'auto' resolves to wasm when it is registered.
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { test } from 'node:test';

const AGGS = ['count', 'sum', 'mean', 'min', 'max', 'count_cat'];

function data(n, seed = 1) {
  let s = seed;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const x = Float64Array.from({ length: n }, () => 1e6 + rnd() * 1.4 - 0.2);
  const y = Float64Array.from({ length: n }, () => rnd() * 1.4 - 0.2);
  const v = Float64Array.from({ length: n }, () => rnd() * 10 - 5);
  const c = Int32Array.from({ length: n }, () => Math.floor(rnd() * 5) - 1);
  x.set([1e6, 1e6 + 1, 1e6, 1e6 + 1, NaN], 0);
  y.set([0, 1, 1, 0, 0.5], 0);
  v[7] = NaN;
  return { x, y, v, c };
}

const same = (a, b) => assert.deepEqual(Array.from(a).map(String), Array.from(b).map(String));

// WASM float32 points use Canvas::browser, the same float32 binning rule as JS CPU.
// Occupancy, counts and min/max must agree on every cell; sum/mean may differ only by
// float64 summation rounding across accumulation order.
function nearlySame(a, b, agg) {
  const tol = agg === 'sum' || agg === 'mean' ? 1e-6 : 0;
  let bad = 0;
  for (let i = 0; i < a.length; i++) {
    const ok = Object.is(a[i], b[i]) || Math.abs(a[i] - b[i]) <= tol * Math.abs(b[i]);
    if (!ok) bad++;
  }
  assert.equal(bad, 0, `${agg}: ${bad} cells differ`);
}

async function compareWithCpu(ds) {
  const { x, y, v, c } = data(20_000);
  const opts = { categories: c, ncat: 4 };
  const w = await ds.upload(x, y, v, { backend: 'wasm', ...opts });
  const j = await ds.upload(x, y, v, { backend: 'cpu', ...opts });
  assert.ok(w instanceof ds.Points && w.backend === 'wasm');
  for (const [width, height] of [[37, 23], [1, 1], [300, 200]]) {
    const cv = new ds.Canvas({ width, height, xRange: [1e6, 1e6 + 1], yRange: [0, 1] });
    for (const agg of AGGS) {
      const a = await cv.points(w, null, { agg });
      const b = await cv.points(j, null, { agg });
      assert.equal(a.backend, 'wasm');
      assert.equal(a.data.constructor, b.data.constructor, agg);
      assert.equal(a.ncat, b.ncat);
      assert.equal(a.dropped, 0);
      assert.ok(a.timings.aggregate_ms >= 0);
      nearlySame(a.data, b.data, agg);
      const k = Math.max(a.ncat, 1);
      const r = await a.readRect(width - 3, -2, 5, 6);
      assert.deepEqual([r.col, r.row, r.width, r.height], [Math.max(width - 3, 0), 0, Math.min(3, width), Math.min(4, height)]);
      const expected = [];
      for (let i = 0; i < r.height; i++) {
        const o = ((r.row + i) * width + r.col) * k;
        expected.push(...a.data.subarray(o, o + r.width * k));
      }
      assert.equal(r.data.constructor, a.data.constructor);
      same(r.data, expected);
    }
  }
  // Default ranges come from the data, as on the CPU backend.
  const cv = new ds.Canvas({ width: 20, height: 10 });
  const a = await cv.points(w, null);
  const b = await cv.points(j, null);
  assert.deepEqual(a.xRange, b.xRange);
  nearlySame(a.data, b.data, 'count');
  w.destroy();
  w.destroy();
  await assert.rejects(cv.points(w, null), /destroyed/);
}

test('src: wasm entry registers a lazy backend between webgpu and cpu', async () => {
  const ds = await import('../../src/datashader.js');
  assert.deepEqual(ds.backends(), ['webgpu', 'cpu']);
  assert.equal(await ds.fallbackBackend(), 'cpu');
  const wasm = await import('../../src/wasm.js');
  assert.deepEqual(ds.backends(), ['webgpu', 'cpu', 'wasm']);
  let loads = 0;
  wasm.registerWasmBackend({
    module: () => {
      loads++;
      return import('@holoviz/datashader-wasm/inline');
    },
  });
  assert.equal(loads, 0, 'nothing is loaded at registration');
  const pts = await ds.upload([0, 1], [0, 1]);
  assert.equal(pts.backend, 'wasm');
  assert.ok(pts instanceof wasm.WasmPoints);
  await ds.upload([0, 1], [0, 1]);
  assert.equal(loads, 1, 'loaded once');
  assert.equal(await ds.fallbackBackend(), 'wasm');
  await compareWithCpu(ds);
});

test('src: concurrent uploads share a failed instantiation and retry together', async () => {
  const ds = await import('../../src/datashader.js');
  const { registerWasmBackend } = await import('../../src/wasm.js');
  const mod = await import('@holoviz/datashader-wasm/inline');
  let attempts = 0;
  registerWasmBackend({ module: async () => ({
    ...mod,
    async default() {
      if (++attempts === 1) throw new Error('transient failure');
      await mod.default();
    },
  }) });
  const upload = () => ds.upload([0], [0], null, { backend: 'wasm' });
  await Promise.all([assert.rejects(upload(), /transient failure/), assert.rejects(upload(), /transient failure/)]);
  assert.equal(attempts, 1);
  const [points, wasm] = await Promise.all([upload(), ds.wasmModule()]);
  assert.equal(points.backend, 'wasm');
  assert.equal(wasm.Points, mod.Points);
  assert.equal(attempts, 2);
  points.destroy();
});

test('src: errors match the cpu backend', async () => {
  const ds = await import('../../src/datashader.js');
  const { registerWasmBackend } = await import('../../src/wasm.js');
  registerWasmBackend({ module: () => import('@holoviz/datashader-wasm/inline') });
  const x = new Float64Array([0, 1]);
  for (const [opts, pattern] of [
    [{ xRange: [1, 1], yRange: [0, 1] }, /invalid x range \(1, 1\)/],
    [{ xRange: [0, 1], yRange: [0, NaN] }, /invalid y range/],
  ]) {
    for (const backend of ['cpu', 'wasm']) {
      await assert.rejects(new ds.Canvas({ width: 5, height: 5, backend, ...opts }).points(x, x), pattern);
    }
  }
  const cv = new ds.Canvas({ width: 5, height: 5, xRange: [0, 1], yRange: [0, 1], backend: 'wasm' });
  await assert.rejects(cv.points(x, x, { agg: 'sum' }), /needs values/);
  // The memory limit also covers the float64 grid of float reductions on WASM.
  const big = new ds.Canvas({ width: 4000, height: 4000, xRange: [0, 1], yRange: [0, 1], backend: 'wasm', memoryLimit: 2 ** 20 });
  await assert.rejects(big.points(x, x, { agg: 'max', values: x }), /over the memory limit/);
  await assert.rejects(big.points(x, x, { agg: 'count_cat', categories: [0, 1], ncat: 2 }), /over the memory limit/);
  await assert.rejects(big.points(x, x, { agg: 'entropy', categories: [0, 1], ncat: 2 }), /^Error: entropy of a count_cat aggregate .* over the memory limit/);
});

test('src: a wasm module that fails to load is skipped by auto and reported when explicit', async () => {
  const ds = await import('../../src/datashader.js');
  const { registerWasmBackend } = await import('../../src/wasm.js');
  // The default loader fetches the .wasm next to the module, which Node's fetch cannot do.
  registerWasmBackend();
  const warn = console.warn;
  console.warn = () => {};
  try {
    assert.equal((await ds.upload([0], [0])).backend, 'cpu');
    assert.equal(await ds.fallbackBackend(), 'cpu');
    await assert.rejects(ds.upload([0], [0], null, { backend: 'wasm' }), /backend 'wasm' failed to load/);
  } finally {
    console.warn = warn;
  }
  registerWasmBackend({ auto: false, module: () => import('@holoviz/datashader-wasm/inline') });
  assert.equal((await ds.upload([0], [0])).backend, 'cpu');
  assert.equal((await ds.upload([0], [0], null, { backend: 'wasm' })).backend, 'wasm');
});

for (const entry of ['../../dist/datashader-wasm.mjs', '../../dist/datashader-wasm.min.mjs']) {
  const url = new URL(entry, import.meta.url);
  test(`${entry}: wasm with no extra file`, { skip: !existsSync(url) && 'not built' }, async () => {
    const ds = await import(url);
    assert.deepEqual(ds.backends(), ['webgpu', 'cpu', 'wasm']);
    assert.equal((await ds.upload([0, 1], [0, 1])).backend, 'wasm');
    await compareWithCpu(ds);
  });
}

for (const backend of ['cpu', 'wasm']) {
  test(`src: ${backend} write appends and overwrites rows in reserved capacity`, async () => {
    const ds = await import('../../src/datashader.js');
    if (backend === 'wasm') {
      const { registerWasmBackend } = await import('../../src/wasm.js');
      registerWasmBackend({ module: () => import('@holoviz/datashader-wasm/inline') });
    }
    const pts = await ds.upload(new Float64Array([0.1, 0.9]), new Float64Array([0.1, 0.1]), new Float64Array([1, 2]), {
      backend,
      categories: Uint8Array.from([0, 1]),
      ncat: 2,
      capacity: 4,
    });
    assert.equal(pts.writable, true);
    assert.equal(pts.capacity, 4);
    assert.equal(pts.n, 2);
    const cv = new ds.Canvas({ width: 2, height: 2, xRange: [0, 1], yRange: [0, 1], backend });
    // The reserved rows are not aggregated before they are written.
    assert.deepEqual(Array.from((await cv.points(pts, null)).data), [1, 1, 0, 0]);
    assert.deepEqual(Array.from((await cv.points(pts, null, { agg: 'count_cat' })).data), [1, 0, 0, 1, 0, 0, 0, 0]);
    pts.write(2, [0.1, 0.9], [0.9, 0.9], [3, 4], [1, 1]);
    assert.equal(pts.n, 4);
    assert.deepEqual(Array.from((await cv.points(pts, null)).data), [1, 1, 1, 1]);
    // Overwriting a row moves its point; n stays at the rows written so far.
    pts.write(0, [0.9], [0.9], [5], [0]);
    assert.equal(pts.n, 4);
    assert.deepEqual(Array.from((await cv.points(pts, null)).data), [0, 1, 1, 2]);
    const sum = (await cv.points(pts, null, { agg: 'sum' })).data;
    assert.deepEqual(Array.from(sum).map((t) => (Number.isNaN(t) ? null : t)), [null, 2, 3, 9]);
    assert.deepEqual(Array.from((await cv.points(pts, null, { agg: 'count_cat' })).data), [0, 0, 0, 1, 0, 1, 1, 1]);
    assert.throws(() => pts.write(3, [0, 0], [0, 0], [0, 0], [0, 0]), /capacity/);
    const plain = await ds.upload(new Float64Array([0]), new Float64Array([0]), null, { backend });
    assert.equal(plain.capacity, 1);
    assert.equal(plain.writable, true);
    pts.destroy();
    plain.destroy();
  });
}

test('src: wasm streamed appends and ring-buffer rollover match the cpu backend', async () => {
  const ds = await import('../../src/datashader.js');
  const { registerWasmBackend } = await import('../../src/wasm.js');
  registerWasmBackend({ module: () => import('@holoviz/datashader-wasm/inline') });
  const { x, y, v, c } = data(12_000, 7);
  const rollover = 8_000;
  const first = 2_000;
  const head = (a) => a.subarray(0, first);
  const streamed = {};
  for (const backend of ['wasm', 'cpu']) {
    const pts = await ds.upload(head(x), head(y), head(v), { backend, categories: head(c), ncat: 4, capacity: rollover });
    // Append up to the rollover, then overwrite the oldest rows of a ring whose oldest row is at `start`.
    let rows = first;
    let start = 0;
    for (const k of [1_500, 3_000, 1_500, 2_500, 1_500]) {
      const cols = [x, y, v, c].map((a) => a.subarray(rows, rows + k));
      const append = Math.min(k, rollover - pts.n);
      if (append > 0) pts.write(pts.n, ...cols.map((a) => a.subarray(0, append)));
      for (let done = append; done < k; ) {
        const m = Math.min(k - done, rollover - start);
        pts.write(start, ...cols.map((a) => a.subarray(done, done + m)));
        start = (start + m) % rollover;
        done += m;
      }
      rows += k;
    }
    assert.equal(pts.n, rollover);
    assert.equal(rows, x.length);
    streamed[backend] = pts;
  }
  const tail = (a) => a.subarray(x.length - rollover);
  const full = await ds.upload(tail(x), tail(y), tail(v), { backend: 'wasm', categories: tail(c), ncat: 4 });
  const cv = new ds.Canvas({ width: 61, height: 43, xRange: [1e6, 1e6 + 1], yRange: [0, 1] });
  for (const agg of AGGS) {
    const a = (await cv.points(streamed.wasm, null, { agg })).data;
    nearlySame(a, (await cv.points(streamed.cpu, null, { agg })).data, agg);
    nearlySame(a, (await cv.points(full, null, { agg })).data, agg);
  }
  for (const pts of Object.values(streamed)) pts.destroy();
  full.destroy();
});

test('src: wasm aggregates a selection like the gathered rows', async () => {
  const ds = await import('../../src/datashader.js');
  const { registerWasmBackend } = await import('../../src/wasm.js');
  registerWasmBackend({ module: () => import('@holoviz/datashader-wasm/inline') });
  const { x, y, v, c } = data(5_001, 7);
  const n = x.length;
  const flags = Array.from({ length: n }, (_, i) => (i * 2654435761) % 7 < 3);
  const sel = ds.Selection.fromBools(flags);
  const gather = (a, keep) => a.filter((_, i) => flags[i] === keep);
  const opts = { categories: c, ncat: 4 };
  // Spare capacity: rows past n must never count, even for the unselected rows.
  const w = await ds.upload(x, y, v, { backend: 'wasm', capacity: n + 100, ...opts });
  const cv = new ds.Canvas({ width: 31, height: 17, xRange: [1e6, 1e6 + 1], yRange: [0, 1] });
  for (const [mode, keep] of [['selected', true], ['unselected', false]]) {
    const g = await ds.upload(gather(x, keep), gather(y, keep), gather(v, keep), {
      backend: 'wasm',
      categories: gather(c, keep),
      ncat: 4,
    });
    for (const agg of AGGS) {
      const a = await cv.points(w, null, { agg, selection: sel, selectionMode: mode });
      const b = await cv.points(g, null, { agg });
      same(a.data, b.data);
    }
    g.destroy();
  }
  const split = await cv.points(w, null, { selection: sel, selectionMode: 'split' });
  assert.equal(split.agg, 'count_cat');
  assert.equal(split.ncat, 2);
  // The split counts rows, so compare with points that have no values (count would skip NaN).
  const wc = await ds.upload(x, y, null, { backend: 'wasm' });
  const on = await cv.points(wc, null, { selection: sel });
  const off = await cv.points(wc, null, { selection: sel, selectionMode: 'unselected' });
  wc.destroy();
  for (let i = 0; i < on.data.length; i++) {
    assert.equal(split.data[2 * i], off.data[i]);
    assert.equal(split.data[2 * i + 1], on.data[i]);
  }
  await assert.rejects(cv.points(w, null, { selection: new ds.Selection(n + 1) }), /rows/);
  await assert.rejects(cv.points(w, null, { agg: 'sum', selection: sel, selectionMode: 'split' }), /split/);
  await assert.rejects(cv.points(w, null, { selection: sel, selectionMode: 'both' }), /selectionMode/);
  const j = await ds.upload(x, y, v, { backend: 'cpu' });
  await assert.rejects(cv.points(j, null, { selection: sel }), ds.NotSupportedError);
  w.destroy();
});

test('src: wasm maps wide out-of-range category codes to -1 on upload and write', async () => {
  const ds = await import('../../src/datashader.js');
  const { registerWasmBackend } = await import('../../src/wasm.js');
  registerWasmBackend({ module: () => import('@holoviz/datashader-wasm/inline') });
  const cv = new ds.Canvas({ width: 1, height: 1, xRange: [0, 1], yRange: [0, 1], backend: 'wasm' });
  const w = await ds.upload([0.5, 0.5], [0.5, 0.5], null, {
    backend: 'wasm',
    categories: Float64Array.of(4294967296, 1),
    ncat: 2,
  });
  try {
    assert.deepEqual(Array.from((await cv.points(w, null, { agg: 'count_cat' })).data), [0, 1]);
    w.write(0, [0.5], [0.5], null, [-4294967295]);
    assert.deepEqual(Array.from((await cv.points(w, null, { agg: 'count_cat' })).data), [0, 1]);
    assert.deepEqual(Array.from(await w.readCategories()), [-1, 1]);
  } finally {
    w.destroy();
  }
});

test('src: wasm projects map coordinates in chunks across upload and write', async () => {
  const ds = await import('../../src/datashader.js');
  const { registerWasmBackend } = await import('../../src/wasm.js');
  registerWasmBackend({ module: () => import('@holoviz/datashader-wasm/inline') });
  // More rows than one chunk of setX/setY, so the chunk boundaries are crossed.
  const n = (1 << 20) + 12_345;
  let s = 3;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const lng = Float64Array.from({ length: n }, () => 13.3 + rnd() * 0.2);
  const lat = Float64Array.from({ length: n }, () => 52.45 + rnd() * 0.1);
  const half = n >> 1;
  const cv = new ds.Canvas({ width: 64, height: 48, xRange: [13.3, 13.5], yRange: [52.45, 52.55], rangeCoordinates: 'lnglat' });
  const want = (await cv.points(await ds.upload(lng, lat, null, { backend: 'cpu', coordinates: 'lnglat' }), null)).data;
  const w = await ds.upload(lng, lat, null, { backend: 'wasm', coordinates: 'lnglat' });
  same((await cv.points(w, null)).data, want);
  const streamed = await ds.upload(lng.subarray(0, half), lat.subarray(0, half), null, { backend: 'wasm', coordinates: 'lnglat', capacity: n });
  streamed.write(half, lng.subarray(half), lat.subarray(half));
  same((await cv.points(streamed, null)).data, want);
  // Plain arrays take the same path.
  const small = await ds.upload(Array.from(lng.subarray(0, 100)), Array.from(lat.subarray(0, 100)), null, { backend: 'wasm', coordinates: 'lnglat' });
  assert.equal((await cv.points(small, null)).data.reduce((a, b) => a + b, 0), 100);
  for (const p of [w, streamed, small]) p.destroy();
});
