// API tests for the built package: `node --test tests/node/` after `pixi run build-wasm`.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { ds, upload } from './load.mjs';

const pts2x2 = () => {
  const p = new ds.Points(5, 'float64', true, 2);
  p.setX([0.1, 0.2, 0.9, NaN, 1.0]);
  p.setY([0.1, 0.15, 0.9, 0.5, 1.0]);
  p.setValues([1, 2, 5, 7, NaN]);
  p.setCategories([0, 1, 1, 0, -1]);
  return p;
};

test('reductions and layout', () => {
  const p = pts2x2();
  // With values, count skips the NaN value at (1, 1), like ds.count('v').
  assert.deepEqual(p.aggregate('count', 0, 1, 0, 1, 2, 2), new Uint32Array([2, 0, 0, 1]));
  const mean = p.aggregate('mean', 0, 1, 0, 1, 2, 2);
  assert.ok(mean instanceof Float32Array);
  assert.equal(mean[0], 1.5);
  assert.ok(Number.isNaN(mean[1]) && Number.isNaN(mean[2]));
  assert.deepEqual([...p.aggregate('sum', 0, 1, 0, 1, 2, 2)], [3, NaN, NaN, 5]);
  assert.deepEqual([...p.aggregate('min', 0, 1, 0, 1, 2, 2)], [1, NaN, NaN, 5]);
  assert.deepEqual([...p.aggregate('max', 0, 1, 0, 1, 2, 2)], [2, NaN, NaN, 5]);
  assert.ok(p.aggregateF64('mean', 0, 1, 0, 1, 2, 2) instanceof Float64Array);
  assert.ok(p.aggregateF64('count', 0, 1, 0, 1, 2, 2) instanceof Uint32Array);
  // (height, width, ncat), categories of a pixel contiguous; code -1 is skipped.
  assert.deepEqual(p.aggregate('count_cat', 0, 1, 0, 1, 2, 2), new Uint32Array([1, 1, 0, 0, 0, 0, 0, 1]));
  // Row 0 is y_min: one row of 3 over y in [0, 0.5) would hold the first two points.
  assert.deepEqual(p.aggregate('count', 0, 1, 0, 1, 1, 3), new Uint32Array([2, 0, 1]));
  p.free();
});

test('summaryOfCells scales overflowing totals after combining repeated cells', () => {
  const max = 0xffffffff;
  const packed = new Uint32Array([0, 2, 3, 0, 0, 0, max, max, max]);
  const scaled = new Uint32Array([0, 1, 2, 0, 0, Math.floor(2 * max / 4), max >>> 2]);
  for (const agg of ['predominance', 'entropy_count']) {
    assert.deepEqual(ds.summaryOfCells(packed, 2, 1, agg), ds.summaryOfCells(scaled, 2, 1, agg));
  }
});

test('shadeColorSum matches shadeCategorical for fractional negative baselines', () => {
  const counts = new Uint32Array([1, 0, 0, 7, 14, 6]);
  const colors = new Uint8Array([3, 2, 1, 255, 255, 255]);
  const sums = new Uint32Array([
    1, 7, 20,
    3, 7 * 255, 14 * 3 + 6 * 255,
    2, 7 * 255, 14 * 2 + 6 * 255,
    1, 7 * 255, 14 * 1 + 6 * 255,
  ]);
  for (const b of [-0.1, -1 / 3, -2.7]) {
    const got = ds.shadeColorSum(sums, 3, 1, 2, colors, 'eq_hist', 255, 40, b);
    const want = ds.shadeCategorical(counts, 3, 1, 2, colors, 'eq_hist', 255, 40, b);
    assert.deepEqual(got, want, `baseline ${b}`);
  }
});

test('one upload, many canvases', () => {
  const n = 10_000;
  const x = Float64Array.from({ length: n }, (_, i) => 1e9 + (i % 100) / 100);
  const y = Float64Array.from({ length: n }, (_, i) => Math.floor(i / 100) / 100);
  const p = upload(x, y);
  assert.equal(p.dtype, 'float32');
  assert.equal(p.originX, 1e9);
  // Bounds come from the stored float32 offsets.
  assert.deepEqual([...p.bounds()], [1e9, 1e9 + Math.fround(0.99), 0, Math.fround(0.99)]);
  for (const [w, h] of [[1, 1], [10, 10], [100, 100], [7, 300]]) {
    const c = p.aggregate('count', 1e9, 1e9 + 1, 0, 1, w, h);
    assert.equal(c.length, w * h);
    assert.equal(c.reduce((a, b) => a + b, 0), n);
  }
  // Zoomed to the first column of points only.
  const zoom = p.aggregate('count', 1e9, 1e9 + 0.005, 0, 1, 1, 1);
  assert.equal(zoom[0], 100);
  p.free();
});

test('views write straight into WASM memory', () => {
  const p = new ds.Points(3, 'float32', true, 3);
  p.x().set([0, 0.5, 1]);
  p.y().set([0, 0.5, 1]);
  p.values().set([1, 2, 3]);
  p.categories().set([2, 2, 0]);
  assert.deepEqual([...p.aggregate('sum', 0, 1, 0, 1, 1, 1)], [6]);
  assert.deepEqual([...p.aggregate('count_cat', 0, 1, 0, 1, 1, 1)], [1, 0, 2]);
  assert.equal(p.byteLength, 3 * (3 * 4 + 4));
  const noValues = new ds.Points(1);
  assert.equal(noValues.dtype, 'float32');
  assert.ok(noValues.x() instanceof Float32Array);
  assert.equal(noValues.values(), undefined);
  assert.equal(noValues.categories(), undefined);
  noValues.free();
  p.free();
});

test('chunked writes and unwritten points', () => {
  const p = new ds.Points(4, 'float64');
  p.setX([0.25, 0.75]);
  p.setY([0.25, 0.75]);
  p.setX([0.5], 2);
  p.setY([0.5], 2);
  // The fourth point is never written, so it stays NaN and is dropped.
  assert.deepEqual(p.aggregate('count', 0, 1, 0, 1, 1, 1), new Uint32Array([3]));
  p.free();
});

test('results are copies that survive memory growth and free', () => {
  const p = pts2x2();
  const c = p.aggregate('count', 0, 1, 0, 1, 2, 2);
  const big = new ds.Points(2_000_000, 'float64', true);
  big.free();
  p.free();
  assert.deepEqual(c, new Uint32Array([2, 0, 0, 1]));
});

test('errors are thrown as Error', () => {
  const p = new ds.Points(2);
  const agg = (...a) => () => p.aggregate(...a);
  assert.throws(agg('median', 0, 1, 0, 1, 1, 1), /unknown agg "median"/);
  assert.throws(agg('sum', 0, 1, 0, 1, 1, 1), /needs points created with values/);
  assert.throws(agg('count_cat', 0, 1, 0, 1, 1, 1), /ncat > 0/);
  assert.throws(agg('count', 1, 1, 0, 1, 1, 1), /invalid ranges/);
  assert.throws(agg('count', 0, NaN, 0, 1, 1, 1), /invalid ranges/);
  assert.throws(agg('count', 0, 1, 0, 1, 0, 1), /width and height must be positive/);
  assert.throws(agg('count', 0, 1, 0, 1, 1.5, 1), /width must be a non-negative integer/);
  assert.throws(agg('count', 0, 1, 0, 1, 1000, 1000, 1000), /over the memory limit/);
  assert.throws(() => p.setX([1, 2, 3]), /overruns the 2 points/);
  assert.throws(() => p.setValues([1]), /without values/);
  assert.throws(() => p.setCategories([1]), /without categories/);
  assert.throws(() => new ds.Points(1, 'int8'), /unknown dtype/);
  assert.throws(() => new ds.Points(-1), /length must be/);
  p.free();
  assert.throws(() => p.aggregate('count', 0, 1, 0, 1, 1, 1), /null pointer|freed|moved/i);
  assert.throws(() => new ds.Points(2 ** 32 - 1, 'float64', true), /could not allocate/);
});

test('memory limit', () => {
  assert.equal(ds.defaultMemoryLimit(), 512 * 2 ** 20);
  const p = new ds.Points(1, 'float32', false, 256);
  // 4096 x 4096 x 256 categories x 4 bytes = 16 GiB.
  assert.throws(() => p.aggregate('count_cat', 0, 1, 0, 1, 4096, 4096), /16384 MB, over the memory limit of 512 MB/);
  assert.equal(p.aggregate('count_cat', 0, 1, 0, 1, 64, 64, 64 * 64 * 256 * 4).length, 64 * 64 * 256);
  p.free();
});

test('empty input', () => {
  const p = new ds.Points(0, 'float32', true, 2);
  assert.deepEqual(p.aggregate('count', 0, 1, 0, 1, 2, 1), new Uint32Array(2));
  assert.ok(p.aggregate('max', 0, 1, 0, 1, 2, 1).every(Number.isNaN));
  assert.deepEqual([...p.bounds()], [Infinity, -Infinity, Infinity, -Infinity]);
  p.free();
});

test('inline entry point needs no wasm file', async () => {
  const inline = await import('../../pkg/datashader_wasm_inline.js');
  await inline.default();
  const p = new inline.Points(1);
  p.setX([0.5]);
  p.setY([0.5]);
  assert.deepEqual(p.aggregate('count', 0, 1, 0, 1, 1, 1), new Uint32Array([1]));
  p.free();
  assert.equal(inline.version(), JSON.parse(readFileSync(new URL('../../package.json', import.meta.url))).version);
});

test('allocation failure reports unoverflowed megabytes', () => {
  assert.throws(() => new ds.Points(1e9, 'float64'), /could not allocate 7629 MB/);
  assert.throws(() => new ds.Points(2e9, 'float32'), /could not allocate 7629 MB/);
});
