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

// WASM bins in float64 and the JS backends in float32, so a point within float32 rounding of
// an interior pixel edge can land one pixel apart (range inclusion is identical). Each such
// point changes two cells; totals are unchanged.
function nearlySame(a, b, agg, maxMoved = 5) {
  const tol = agg === 'sum' || agg === 'mean' ? 1e-5 : 0;
  let bad = 0;
  for (let i = 0; i < a.length; i++) {
    const ok = Object.is(a[i], b[i]) || Math.abs(a[i] - b[i]) <= tol * Math.abs(b[i]);
    if (!ok) bad++;
  }
  assert.ok(bad <= 2 * maxMoved, `${agg}: ${bad} cells differ`);
  if (agg === 'count' || agg === 'count_cat') {
    assert.equal(a.reduce((s, t) => s + t, 0), b.reduce((s, t) => s + t, 0), `${agg} total`);
  }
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
      return import('datashader-wasm/inline');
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

test('src: errors match the cpu backend', async () => {
  const ds = await import('../../src/datashader.js');
  const { registerWasmBackend } = await import('../../src/wasm.js');
  registerWasmBackend({ module: () => import('datashader-wasm/inline') });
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
  registerWasmBackend({ auto: false, module: () => import('datashader-wasm/inline') });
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
