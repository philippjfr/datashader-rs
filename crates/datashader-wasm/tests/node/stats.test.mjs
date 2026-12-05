// Selection statistics for the built package: `node --test tests/node/`.
import assert from 'node:assert/strict';
import test from 'node:test';
import { ds, upload } from './load.mjs';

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
    assert.ok(Math.abs(s.sum - vals.reduce((a, b) => a + b, 0)) < 1e-9);
    assert.ok(Math.abs(s.mean - s.sum / s.count) < 1e-12);

    // x is stored as offsets from the origin and reported in absolute coordinates.
    const sx = pts.columnStats('x', sel);
    const xs = rows.map((i) => x[i]);
    assert.ok(Math.abs(sx.min - Math.min(...xs)) < 1e-2);
    assert.ok(Math.abs(sx.mean - xs.reduce((a, b) => a + b, 0) / xs.length) < 1e-2);

    const want = [0, 0, 0, 0];
    for (const i of rows) if (c[i] >= 0) want[c[i]] += 1;
    assert.deepEqual(Array.from(pts.categoryCounts(sel)), want);

    const h = pts.histogram('values', sel, 8, -2, 2);
    assert.ok(h instanceof Float64Array);
    assert.equal(h.length, 8);
    assert.equal(h.reduce((a, b) => a + b), vals.filter((t) => t >= -2 && t <= 2).length);
    assert.throws(() => pts.histogram('values', sel, 0, -2, 2));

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
