// Selection statistics for the built package: `node --test tests/node/`.
import assert from 'node:assert/strict';
import test from 'node:test';
import { ds, upload } from './load.mjs';

test('resident histogram re-bins absolute values, with counts before sums', () => {
  const x = Float64Array.of(0, .5, 1, NaN, 2);
  const hist = new ds.Histogram(x, Int32Array.of(0, 1, 0, 1, 0), 2, Float64Array.of(1, 2, 3, 4, NaN));
  assert.deepEqual([...hist.rebin(2, 0, 1)], [1, 0, 1, 1, 1, 0, 3, 2]);
  assert.deepEqual([...hist.rebin(1, 1, 2)], [1, 0, 3, 0]);
  assert.throws(() => hist.rebin(0, 0, 1), /must be positive/);
  hist.free();
  const counts = new ds.Histogram(x, null, 1);
  assert.deepEqual([...counts.rebin(2, 0, 1)], [1, 2]);
  counts.free();
});

function data(n) {
  let s = 12345;
  const rand = () => {
    s = (s * 1103515245 + 12345) % 2147483648;
    return s / 2147483648;
  };
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  const v = new Float64Array(n);
  const c = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = 1e5 + rand();
    y[i] = rand();
    v[i] = i % 11 === 0 ? NaN : rand() * 4 - 2;
    c[i] = Math.floor(rand() * 5) - 1;
  }
  return { x, y, v, c };
}

const N = 5000;
const rows = Array.from({ length: N }, (_, i) => i).filter((i) => i % 7 === 0 || (i > 1000 && i < 1700));

for (const dtype of ['float32', 'float64']) {
  test(`stats and selected aggregates match the selected rows (${dtype})`, () => {
    const { x, y, v, c } = data(N);
    const pts = upload(x, y, { values: v, categories: c, ncat: 4, dtype });
    const sel = ds.Selection.fromIndices(N, rows);
    const pick = (a) => Float64Array.from(rows, (i) => a[i]);

    const s = pts.columnStats('values', sel);
    const vals = rows.map((i) => (dtype === 'float32' ? Math.fround(v[i]) : v[i])).filter((t) => !Number.isNaN(t));
    assert.equal(s.count, vals.length);
    assert.equal(s.nanCount, rows.length - vals.length);
    assert.equal(s.min, Math.min(...vals));
    assert.equal(s.max, Math.max(...vals));
    const valSum = vals.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(s.sum - valSum) < 1e-9);
    assert.ok(Math.abs(s.mean - valSum / vals.length) < 1e-12);

    // x is stored as offsets from the origin and reported in absolute coordinates.
    const sx = pts.columnStats('x', sel);
    const xs = rows.map((i) => x[i]);
    const xTol = dtype === 'float32' ? 1e-6 : 0;
    assert.ok(Math.abs(sx.min - Math.min(...xs)) <= xTol);
    assert.ok(Math.abs(sx.mean - xs.reduce((a, b) => a + b, 0) / xs.length) <= (dtype === 'float32' ? 1e-6 : 1e-9));

    const want = [0, 0, 0, 0];
    for (const i of rows) if (c[i] >= 0) want[c[i]] += 1;
    assert.deepEqual(Array.from(pts.categoryCounts(sel)), want);

    const h = pts.histogram('values', sel, 8, -2, 2);
    assert.ok(h instanceof Float64Array);
    assert.equal(h.length, 8);
    assert.equal(h.reduce((a, b) => a + b), vals.filter((t) => t >= -2 && t <= 2).length);
    assert.throws(() => pts.histogram('values', sel, 0, -2, 2), /must be positive/);

    // Same origin as `pts`, so both store the same float32 offsets.
    const sub = new ds.Points(rows.length, dtype, true, 4);
    sub.originX = pts.originX;
    sub.originY = pts.originY;
    sub.setX(pick(x));
    sub.setY(pick(y));
    sub.setValues(pick(v));
    sub.setCategories(Int32Array.from(rows, (i) => c[i]));
    const view = [1e5, 1e5 + 1, 0, 1, 16, 12];
    for (const agg of ['count', 'sum', 'mean', 'min', 'max', 'count_cat']) {
      assert.deepEqual(pts.aggregateSelected(sel, agg, ...view), sub.aggregate(agg, ...view), agg);
      assert.deepEqual(pts.aggregateSelectedF64(sel, agg, ...view), sub.aggregateF64(agg, ...view), agg);
    }
    assert.throws(() => pts.aggregateSelected(ds.Selection.full(N + 1), 'count', ...view), /length/);
    for (const o of [pts, sub, sel]) o.free();
  });
}

test('stats on an empty selection', () => {
  const { x, y, v } = data(100);
  const pts = upload(x, y, { values: v });
  const s = pts.columnStats('values', new ds.Selection(100));
  assert.equal(s.count, 0);
  assert.equal(s.sum, 0);
  assert.ok(Number.isNaN(s.mean) && Number.isNaN(s.min) && Number.isNaN(s.max));
  assert.throws(() => pts.categoryCounts(new ds.Selection(100)), /categories/);
  assert.throws(() => pts.columnStats('z', new ds.Selection(100)), /unknown column/);
  assert.throws(() => pts.histogram('values', new ds.Selection(100), 2 ** 29, 0, 1), /memory limit/);
  pts.free();
});

test('aggregateInto and aggregateSelectedInto fill a given array', () => {
  const n = 2000;
  const { x, y, v, c } = data(n);
  const pts = upload(x, y, { values: v, categories: c, ncat: 4 });
  const sel = pts.select('values', 'gt', [0]);
  const view = [1e5, 1e5 + 1, 0, 1, 16, 12];
  const like = (a, Ctor) => new Ctor(a.length).fill(7);
  for (const agg of ['count', 'sum', 'mean', 'min', 'max', 'count_cat']) {
    const f32 = pts.aggregate(agg, ...view);
    const out = like(f32, f32.constructor);
    pts.aggregateInto(out, agg, ...view);
    assert.deepEqual(out, f32, agg);
    const f64 = pts.aggregateF64(agg, ...view);
    const out64 = like(f64, f64.constructor);
    pts.aggregateInto(out64, agg, ...view);
    assert.deepEqual(out64, f64, agg);
    const s = pts.aggregateSelected(sel, agg, ...view);
    const outS = like(s, s.constructor);
    pts.aggregateSelectedInto(outS, sel, agg, ...view);
    assert.deepEqual(outS, s, agg);
  }
  const split = pts.countSplit(sel, ...view);
  const outSplit = new Uint32Array(split.length);
  pts.aggregateSelectedInto(outSplit, sel, 'count_split', ...view);
  assert.deepEqual(outSplit, split);
  // The selection is borrowed, not consumed.
  assert.ok(sel.count() > 0);
  assert.throws(() => pts.aggregateInto(new Uint32Array(5), 'count', ...view), /length 192/);
  assert.throws(() => pts.aggregateInto(new Float32Array(192), 'count', ...view), /Uint32Array/);
  assert.throws(() => pts.aggregateInto(new Uint32Array(192), 'mean', ...view), /Float32Array or Float64Array/);
  assert.throws(() => pts.aggregateInto(new Uint32Array(192), 'count_split', ...view), /unknown agg/);
  for (const o of [pts, sel]) o.free();
});

// numpy.nanquantile (method='linear') by sorting, for reference.
function nanquantile(values, q) {
  const v = Float64Array.from(values.filter((t) => !Number.isNaN(t))).sort();
  if (v.length === 0) return NaN;
  const last = v.length - 1;
  const virt = last * q;
  if (virt >= last) return v[last];
  const p = Math.floor(virt);
  const t = virt - p;
  const d = v[p + 1] - v[p];
  return t >= 0.5 ? v[p + 1] - d * (1 - t) : v[p] + d * t;
}

for (const dtype of ['float32', 'float64']) {
  test(`quantiles and percentileSpan match numpy over a selection (${dtype})`, () => {
    const { x, y, v, c } = data(N);
    v[17] = 1e6; // an outlier the 99th percentile ignores
    const pts = upload(x, y, { values: v, categories: c, ncat: 4, dtype });
    const sel = ds.Selection.fromIndices(N, rows);
    const vals = rows.map((i) => (dtype === 'float32' ? Math.fround(v[i]) : v[i]));
    const qs = [0, 0.01, 0.5, 0.99, 1];
    assert.deepEqual(Array.from(pts.quantiles('values', qs, sel)), qs.map((q) => nanquantile(vals, q)));
    assert.deepEqual(pts.percentileSpan('values', 1, 99, sel), [nanquantile(vals, 0.01), nanquantile(vals, 0.99)]);
    assert.ok(pts.percentileSpan('values', 1, 99, ds.Selection.full(N))[1] < 2);
    assert.deepEqual(Array.from(pts.quantiles('categories', [0.5], ds.Selection.full(N))), [nanquantile(Array.from(c), 0.5)]);
    // x is reported in absolute coordinates.
    const [x0, x1] = pts.percentileSpan('x', 0, 100, sel);
    const xs = rows.map((i) => x[i]);
    const xTol = dtype === 'float32' ? 1e-6 : 0;
    assert.ok(Math.abs(x0 - Math.min(...xs)) <= xTol && Math.abs(x1 - Math.max(...xs)) <= xTol);
    assert.equal(pts.percentileSpan('values', 1, 99, new ds.Selection(N)), undefined);
    assert.throws(() => pts.percentileSpan('values', 99, 1, sel), /percentiles/);
    assert.throws(() => pts.quantiles('values', [2], sel), /quantiles/);
    pts.free();
  });
}

test('percentileSpan of aggregate cells skips empty cells', () => {
  const counts = new Uint32Array(200);
  for (let k = 0; k < 100; k++) counts[2 * k] = k + 1;
  assert.deepEqual(ds.percentileSpan(counts, 0, 100), [1, 100]);
  assert.deepEqual(ds.percentileSpan(counts, 1, 99), [nanquantile(Array.from({ length: 100 }, (_, k) => k + 1), 0.01), nanquantile(Array.from({ length: 100 }, (_, k) => k + 1), 0.99)]);
  assert.deepEqual(ds.percentileSpan(new Float32Array([NaN, 2, NaN, 4]), 50, 50), [3, 3]);
  assert.equal(ds.percentileSpan(new Float64Array([NaN, NaN]), 1, 99), undefined);
  assert.throws(() => ds.percentileSpan(counts, -1, 50), /percentiles/);
});
