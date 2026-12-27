// Browser-free checks of the CPU path in Node, for src/ and the bundles. ImageData does not
// exist in Node, so shading is covered by the Playwright suite instead.
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { test } from 'node:test';

const entries = ['../../src/datashader.js', '../../dist/datashader.mjs', '../../dist/datashader.min.mjs'];

for (const entry of entries) {
  const url = new URL(entry, import.meta.url);
  test(`${entry}: CPU count, mean and count_cat`, { skip: !existsSync(url) && 'not built' }, async () => {
    const ds = await import(url);
    const x = new Float64Array([0, 0.25, 0.5, 0.75, 1, NaN, 2]);
    const y = new Float64Array([0, 0.25, 0.5, 0.75, 1, 0.5, 0.5]);
    const v = new Float64Array([1, 2, 3, 4, 5, 6, 7]);
    const cv = new ds.Canvas({ width: 2, height: 2, xRange: [0, 1], yRange: [0, 1], backend: 'cpu' });

    const count = await cv.points(x, y);
    assert.equal(count.backend, 'cpu');
    // Row 0 is y_min; the upper bound folds into the last pixel; NaN and out-of-range drop.
    assert.deepEqual(Array.from(count.data), [2, 0, 0, 3]);

    const mean = await cv.points(x, y, { agg: 'mean', values: v });
    assert.deepEqual(Array.from(mean.data).map((t) => (Number.isNaN(t) ? null : t)), [1.5, null, null, 4]);

    const cat = await cv.points(x, y, { agg: 'count_cat', categories: Uint8Array.from([0, 1, 1, 0, 1, 0, 0]), ncat: 2 });
    assert.equal(cat.ncat, 2);
    assert.deepEqual(Array.from(cat.data), [1, 1, 0, 0, 0, 0, 1, 2]);
  });

  test(`${entry}: CPU min and max rank -0 below 0 in either order`, { skip: !existsSync(url) && 'not built' }, async () => {
    const ds = await import(url);
    const x = new Float64Array([0.25, 0.25, 0.75, 0.75]);
    const y = new Float64Array([0.5, 0.5, 0.5, 0.5]);
    const v = new Float64Array([0, -0, -0, 0]);
    const cv = new ds.Canvas({ width: 2, height: 1, xRange: [0, 1], yRange: [0, 1], backend: 'cpu' });
    const min = await cv.points(x, y, { agg: 'min', values: v });
    const max = await cv.points(x, y, { agg: 'max', values: v });
    assert.ok(Array.from(min.data).every((t) => Object.is(t, -0)), String(Array.from(min.data)));
    assert.ok(Array.from(max.data).every((t) => Object.is(t, 0)), String(Array.from(max.data)));
  });

  test(`${entry}: upload with an explicit origin`, { skip: !existsSync(url) && 'not built' }, async () => {
    const ds = await import(url);
    const x = new Float64Array([1e6 + 0.1, 1e6 + 0.6, NaN]);
    const y = new Float64Array([2, 3, 4]);
    const auto = await ds.upload(x, y, null, { backend: 'cpu' });
    assert.deepEqual([auto.ox, auto.oy], [1e6 + 0.1, 2]);
    const pts = await ds.upload(x, y, null, { backend: 'cpu', origin: [1e6 - 4, -3] });
    assert.deepEqual([pts.ox, pts.oy], [1e6 - 4, -3]);
    const cv = new ds.Canvas({ width: 2, height: 2, xRange: [1e6, 1e6 + 1], yRange: [2, 4], backend: 'cpu' });
    assert.deepEqual(Array.from((await cv.points(pts)).data), [1, 0, 0, 1]);
    for (const origin of [[0], [0, NaN], [Infinity, 0]]) {
      await assert.rejects(ds.upload(x, y, null, { backend: 'cpu', origin }), /origin must be two finite numbers/);
    }
  });

  test(`${entry}: the default origin skips infinite coordinates`, { skip: !existsSync(url) && 'not built' }, async () => {
    const ds = await import(url);
    const x = new Float64Array([1e7 + 0.3, 1e7 + 0.7, -Infinity, Infinity]);
    const y = new Float64Array([-Infinity, 2, 3, Infinity]);
    const pts = await ds.upload(x, y, null, { backend: 'cpu' });
    assert.deepEqual([pts.ox, pts.oy], [1e7 + 0.3, 2]);
    const none = await ds.upload(new Float64Array([-Infinity, NaN]), new Float64Array([Infinity, NaN]), null, { backend: 'cpu' });
    assert.deepEqual([none.ox, none.oy], [0, 0]);
    // test_server.py's test_default_origin_skips_infinite_coordinates expects the same bins.
    const n = 2000;
    const xs = new Float64Array(n + 1).map((_, i) => (i < n ? 1e7 + i / n : -Infinity));
    const ys = new Float64Array(n + 1).fill(0.5);
    const cv = new ds.Canvas({ width: 7, height: 1, xRange: [1e7, 1e7 + 1], yRange: [0, 1], backend: 'cpu' });
    const agg = await cv.points(await ds.upload(xs, ys, null, { backend: 'cpu' }));
    assert.deepEqual(Array.from(await agg.read()), [286, 286, 286, 285, 286, 286, 285]);
  });

  test(`${entry}: cellAt and readCell`, { skip: !existsSync(url) && 'not built' }, async () => {
    const ds = await import(url);
    const x = new Float64Array([0, 0.25, 0.75, 1]);
    const y = new Float64Array([0, 0.25, 0.75, 1]);
    const v = new Float64Array([1, 2, 3, 5]);
    const cv = new ds.Canvas({ width: 2, height: 2, xRange: [0, 1], yRange: [0, 1], backend: 'cpu' });
    const count = await cv.points(x, y);
    assert.deepEqual(count.cellAt(0.9, 0.1), { col: 1, row: 0 });
    assert.deepEqual(count.cellAt(1, 1), { col: 1, row: 1 });
    assert.equal(count.cellAt(1.1, 0.5), null);
    assert.equal(await count.readCell(0, 0), 2);
    assert.equal(await count.readCell(1, 0), 0);
    const mean = await cv.points(x, y, { agg: 'mean', values: v });
    assert.equal(await mean.readCell(1, 1), 4);
    assert.ok(Number.isNaN(await mean.readCell(0, 1)));
    const cat = await cv.points(x, y, { agg: 'count_cat', categories: Uint8Array.from([0, 1, 1, 1]), ncat: 2 });
    assert.deepEqual(Array.from(await cat.readCell(0, 0)), [1, 1]);
    assert.deepEqual(Array.from(await cat.readCell(1, 1)), [0, 2]);
    await assert.rejects(cat.readCell(2, 0), RangeError);
  });

  test(`${entry}: readRect`, { skip: !existsSync(url) && 'not built' }, async () => {
    const ds = await import(url);
    const x = new Float64Array([0.1, 0.5, 0.5, 0.9, 0.9]);
    const y = new Float64Array([0.1, 0.1, 0.5, 0.5, 0.9]);
    const v = new Float64Array([1, 2, 3, 4, 5]);
    const cv = new ds.Canvas({ width: 3, height: 3, xRange: [0, 1], yRange: [0, 1], backend: 'cpu' });
    const count = await cv.points(x, y);
    // [[1, 1, 0], [0, 1, 1], [0, 0, 1]], row 0 first.
    const all = await count.readRect(0, 0, 3, 3);
    assert.deepEqual({ ...all, data: Array.from(all.data) }, { col: 0, row: 0, width: 3, height: 3, data: [1, 1, 0, 0, 1, 1, 0, 0, 1] });
    const inner = await count.readRect(1, 1, 2, 1);
    assert.deepEqual({ ...inner, data: Array.from(inner.data) }, { col: 1, row: 1, width: 2, height: 1, data: [1, 1] });
    const clamped = await count.readRect(-1, 1, 3, 5);
    assert.deepEqual({ ...clamped, data: Array.from(clamped.data) }, { col: 0, row: 1, width: 2, height: 2, data: [0, 1, 0, 0] });
    assert.ok(clamped.data instanceof Uint32Array);
    const outside = await count.readRect(5, 0, 2, 2);
    assert.deepEqual([outside.width, outside.height, outside.data.length], [0, 0, 0]);
    const mean = await cv.points(x, y, { agg: 'mean', values: v });
    const m = await mean.readRect(1, 0, 2, 2);
    assert.ok(m.data instanceof Float32Array);
    assert.deepEqual(Array.from(m.data).map((t) => (Number.isNaN(t) ? null : t)), [2, null, 3, 4]);
    const cat = await cv.points(x, y, { agg: 'count_cat', categories: Uint8Array.from([0, 1, 1, 0, 1]), ncat: 2 });
    const c = await cat.readRect(1, 1, 5, 5);
    assert.deepEqual([c.width, c.height], [2, 2]);
    assert.deepEqual(Array.from(c.data), [0, 1, 1, 0, 0, 0, 0, 1]);
    await assert.rejects(count.readRect(0, 0, 1.5, 1), RangeError);
    await assert.rejects(count.readRect(0, 0, -1, 1), RangeError);
  });

  test(`${entry}: normalize and spread`, { skip: !existsSync(url) && 'not built' }, async () => {
    const ds = await import(url);
    const { values, lo, hi } = ds.normalize({ data: new Uint32Array([0, 1, 3, 0]) }, 'linear');
    assert.deepEqual([lo, hi], [0, 2]);
    assert.deepEqual(Array.from(values).map((t) => (Number.isNaN(t) ? null : t)), [null, 0, 2, null]);
    const spread = ds.spreadAggregate(new Uint32Array([0, 0, 0, 0, 1, 0, 0, 0, 0]), 3, 3, { px: 1, shape: 'square' });
    assert.deepEqual(Array.from(spread), [1, 1, 1, 1, 1, 1, 1, 1, 1]);
    assert.equal(await ds.gpuInfo(), null);
    assert.deepEqual(ds.backends(), ['webgpu', 'cpu']);
  });
}

test('CPU points: write appends and overwrites rows in reserved capacity', async () => {
  const ds = await import('../../src/datashader.js');
  const pts = await ds.upload(new Float64Array([0.1, 0.9]), new Float64Array([0.1, 0.1]), new Float64Array([1, 2]), {
    backend: 'cpu',
    categories: Uint8Array.from([0, 1]),
    ncat: 2,
    capacity: 4,
  });
  assert.equal(pts.writable, true);
  assert.equal(pts.capacity, 4);
  assert.equal(pts.n, 2);
  const cv = new ds.Canvas({ width: 2, height: 2, xRange: [0, 1], yRange: [0, 1], backend: 'cpu' });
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
  const plain = await ds.upload(new Float64Array([0]), new Float64Array([0]), null, { backend: 'cpu' });
  assert.equal(plain.capacity, 1);
  assert.equal(plain.writable, true);
});

test('CPU backend is frozen: reductions added later throw NotSupportedError', async () => {
  const ds = await import('../../src/datashader.js');
  assert.ok(Object.isFrozen(ds.CPU_REDUCTIONS));
  // entropy and purity came after the freeze; Canvas.points derives them from count_cat.
  assert.deepEqual([...ds.CPU_REDUCTIONS, ...ds.MIXING_REDUCTIONS], ds.REDUCTIONS);
  const pts = await ds.upload(new Float64Array([0.1, 0.9]), new Float64Array([0.1, 0.9]), new Float64Array([1, 2]), {
    backend: 'cpu',
  });
  assert.equal(pts.reductions, ds.CPU_REDUCTIONS);
  const cv = new ds.Canvas({ width: 2, height: 2, xRange: [0, 1], yRange: [0, 1], backend: 'cpu' });
  // Stands in for a reduction that lands in core and WebGPU after the freeze.
  ds.REDUCTIONS.push('first');
  try {
    for (const x of [pts, new Float64Array([0.1, 0.9])]) {
      await assert.rejects(cv.points(x, new Float64Array([0.1, 0.9]), { agg: 'first', values: [1, 2] }), (e) => {
        assert.ok(e instanceof ds.NotSupportedError);
        assert.equal(e.feature, "agg 'first'");
        assert.equal(e.backend, 'cpu');
        assert.match(e.message, /^agg 'first' is not supported on the cpu backend; .*datashader-js\/wasm/);
        return true;
      });
    }
    // Backends that do not override `reductions` accept every registered reduction.
    const other = new ds.Points({ backend: 'other', n: 0, ox: 0, oy: 0, hasValues: false, hasCats: false, ncat: 0 });
    assert.ok(other.reductions.includes('first'));
  } finally {
    ds.REDUCTIONS.pop();
  }
  assert.deepEqual(Array.from((await cv.points(pts, null)).data), [1, 0, 0, 1]);
});

test('Points without write support throw NotSupportedError', async () => {
  const ds = await import('../../src/datashader.js');
  const pts = new ds.Points({ backend: 'other', n: 0, ox: 0, oy: 0, hasValues: false, hasCats: false, ncat: 0 });
  assert.throws(() => pts.write(0, [0], [0]), { name: 'NotSupportedError', message: 'write is not supported on the other backend' });
});

test('CPU points copy values and categories on upload and handle negative codes', async () => {
  const ds = await import('../../src/datashader.js');
  const v = new Float32Array([1, 2]);
  const c = new Int32Array([0, 1]);
  const pts = await ds.upload([0, 1], [0, 1], v, { backend: 'cpu', categories: c, ncat: 2 });
  pts.write(0, [0], [0], [9], [1]);
  assert.deepEqual(Array.from(v), [1, 2]);
  assert.deepEqual(Array.from(c), [0, 1]);

  // Uint8Array categories must widen to Int32Array so writing -1 does not wrap to 255.
  const u8 = new Uint8Array([0, 1]);
  const pts2 = await ds.upload([0.5, 0.5], [0.5, 0.5], null, { backend: 'cpu', categories: u8, ncat: 256 });
  pts2.write(0, [0.5], [0.5], null, [-1]);
  assert.deepEqual(Array.from(u8), [0, 1]);
  const cv = new ds.Canvas({ width: 1, height: 1, xRange: [0, 1], yRange: [0, 1], backend: 'cpu' });
  const agg = await cv.points(pts2, null, { agg: 'count_cat' });
  assert.equal(agg.data[255], 0);
  assert.equal(agg.data.reduce((a, b) => a + b, 0), 1);

  // Codes outside int32 (or non-integer/NaN) must map to -1 rather than wrapping modulo 2^32.
  const wide = await ds.upload([0.5, 0.5], [0.5, 0.5], null, {
    backend: 'cpu',
    categories: Float64Array.of(4294967296, 1),
    ncat: 2,
  });
  assert.deepEqual(Array.from((await cv.points(wide, null, { agg: 'count_cat' })).data), [0, 1]);
  wide.write(0, [0.5], [0.5], null, [-4294967295]);
  assert.deepEqual(Array.from((await cv.points(wide, null, { agg: 'count_cat' })).data), [0, 1]);

  const nonInt = await ds.upload([0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5], null, {
    backend: 'cpu',
    categories: Float64Array.of(NaN, Infinity, 0.5, 1),
    ncat: 2,
  });
  assert.deepEqual(Array.from((await cv.points(nonInt, null, { agg: 'count_cat' })).data), [0, 1]);
});

test('CPU shade handles a one-stop cmap and rejects an empty cmap', async () => {
  const ds = await import('../../src/datashader.js');
  const prev = globalThis.ImageData;
  globalThis.ImageData ??= class {
    constructor(data, width, height) {
      Object.assign(this, { data, width, height });
    }
  };
  try {
    const agg = new ds.Aggregate({ width: 2, height: 1, data: new Uint32Array([1, 3]), agg: 'count' });
    const img = ds.shade(agg, { cmap: [[255, 10, 20]], how: 'linear' });
    assert.deepEqual(Array.from(img.data), [255, 10, 20, 255, 255, 10, 20, 255]);
    assert.throws(() => ds.shade(agg, { cmap: [], how: 'linear' }), /cmap/);
  } finally {
    if (prev === undefined) delete globalThis.ImageData;
    else globalThis.ImageData = prev;
  }
});
