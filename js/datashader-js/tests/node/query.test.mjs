// Predicate and query selection without a GPU: the key ranges where.wgsl tests against the
// float64 comparisons of select(), and Points.query on the WASM backend against a row-by-row
// evaluation. test_gpu_select.py runs the same queries on WebGPU.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { keyF32, keyI32, whereTest } from '../../src/gpu_select.js';
import { Selection, evaluateQuery, select } from '../../src/selection.js';

const SPECIAL = [NaN, -0, 0, Infinity, -Infinity, 1e-45, -1e-45, 3.4028234663852886e38, 0.1, 3, -3, 16777216, 2.5];

function columns(n, seed = 7) {
  let s = seed;
  const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  const x = Float64Array.from({ length: n }, () => 1e6 + rnd());
  const y = Float64Array.from({ length: n }, () => rnd());
  const v = Float32Array.from({ length: n }, (_, i) => (i % 7 === 0 ? SPECIAL[i % SPECIAL.length] : rnd() * 20 - 10));
  const c = Int32Array.from({ length: n }, () => Math.floor(rnd() * 6) - 1);
  x[3] = NaN;
  return { x, y, v, c };
}

// where.wgsl's test, replayed on the CPU.
function kernel(t, values, int) {
  const s = new Selection(values.length);
  if (!t) return s;
  for (let i = 0; i < values.length; i++) {
    const w = values[i];
    let ok;
    if (t.mode === 2) ok = !int && Number.isNaN(w);
    else if (t.mode === 3) ok = int || !Number.isNaN(w);
    else {
      const k = int ? keyI32(w) : keyF32(w);
      ok = t.mode === 0 ? t.lo <= k && k <= t.hi : t.members.includes(k);
    }
    if (ok) s.set(i);
  }
  return s;
}

const PREDICATES = [
  ['isnan', []],
  ['notnan', []],
  ['in', [0, 3, -1, 16777216, 16777217]],
  ['in', []],
  ['between', [NaN, 1]],
];
for (const t of [0, -0, 0.1, -2.5, 1e-50, -1e-50, 3, 1e300, Infinity, -Infinity]) {
  PREDICATES.push(['gt', [t]], ['ge', [t]], ['lt', [t]], ['le', [t]], ['between', [-Math.abs(t), Math.abs(t)]]);
}

test('whereTest key ranges select exactly what select() does', () => {
  const { v, c } = columns(4001);
  for (const [op, args] of PREDICATES) {
    assert.ok(kernel(whereTest(op, args, false), v, false).equals(select(v, op, args)), `values ${op} ${args}`);
    assert.ok(kernel(whereTest(op, args, true), c, true).equals(select(c, op, args)), `codes ${op} ${args}`);
  }
  assert.throws(() => whereTest('eq', [1], false), /unknown predicate/);
  assert.throws(() => whereTest('gt', [], false), /takes 1/);
  assert.throws(() => whereTest('in', [1.5], true), /integers/);
});

// Points with every leaf computed in plain JS on float64 coordinates.
function fakePoints({ x, y, v, c }) {
  const n = x.length;
  const by = (f) => {
    const s = new Selection(n);
    for (let i = 0; i < n; i++) if (Number.isFinite(x[i]) && Number.isFinite(y[i]) && f(x[i], y[i])) s.set(i);
    return s;
  };
  return {
    n,
    selectBox: async (x0, x1, y0, y1) => by((px, py) => x0 <= px && px <= x1 && y0 <= py && py <= y1),
    selectRadius: async (cx, cy, r) => by((px, py) => (px - cx) ** 2 + (py - cy) ** 2 <= r * r),
    selectPolygon: async () => {
      throw new Error('unused');
    },
    selectWhere: async (col, op, args) => select(col === 'values' ? v : c, op, args),
  };
}

const QUERIES = [
  { and: [{ where: 'values', op: 'gt', args: [2] }, { radius: [1e6 + 0.5, 0.5, 0.3] }] },
  {
    and: [
      { box: [1e6 + 0.1, 1e6 + 0.6, 0, 1] },
      { or: [{ where: 'categories', op: 'in', args: [0, 2] }, { not: { where: 'values', op: 'le', args: [0] } }] },
    ],
  },
  { or: [{ where: 'x', op: 'gt', args: [1e6 + 0.5] }, { where: 'y', op: 'lt', args: [0.2] }] },
  { where: 'y', op: 'between', args: [0.25, 0.5] },
  { where: 'x', op: 'notnan' },
  { where: 'x', op: 'gt', args: [Infinity] },
  { and: [] },
  { or: [] },
  { not: { and: [{ rows: null }, { where: 'categories', op: 'in', args: [-1] }] } },
];

// Row-by-row reference of a query.
function naive(q, d, i, rows) {
  const finite = Number.isFinite(d.x[i]) && Number.isFinite(d.y[i]);
  if ('and' in q) return q.and.every((p) => naive(p, d, i, rows));
  if ('or' in q) return q.or.some((p) => naive(p, d, i, rows));
  if ('not' in q) return !naive(q.not, d, i, rows);
  if ('rows' in q) return rows.get(i);
  if ('box' in q) {
    const [x0, x1, y0, y1] = q.box;
    return finite && x0 <= d.x[i] && d.x[i] <= x1 && y0 <= d.y[i] && d.y[i] <= y1;
  }
  if ('radius' in q) {
    const [cx, cy, r] = q.radius;
    return finite && (d.x[i] - cx) ** 2 + (d.y[i] - cy) ** 2 <= r * r;
  }
  const col = { values: d.v, categories: d.c, x: d.x, y: d.y }[q.where];
  if ((q.where === 'x' || q.where === 'y') && !finite) return false;
  return select(col.subarray(i, i + 1), q.op, q.args ?? []).get(0);
}

function withRows(q, rows) {
  if (Array.isArray(q)) return q.map((p) => withRows(p, rows));
  if (q && typeof q === 'object' && !(q instanceof Selection)) {
    return Object.fromEntries(Object.entries(q).map(([k, v]) => [k, k === 'rows' ? rows : withRows(v, rows)]));
  }
  return q;
}

test('evaluateQuery composes leaves like the row-by-row rule', async () => {
  const d = columns(3001);
  const rows = Selection.fromIndices(d.x.length, Array.from({ length: 1000 }, (_, i) => 3 * i));
  const pts = fakePoints(d);
  for (const q0 of QUERIES) {
    const q = withRows(q0, rows);
    const got = await evaluateQuery(pts, q);
    const want = Selection.fromBools(Array.from({ length: d.x.length }, (_, i) => naive(q, d, i, rows)));
    assert.ok(got.equals(want), JSON.stringify(q0));
  }
  // A rows leaf is copied, so the caller's selection is untouched.
  const before = rows.count();
  await evaluateQuery(pts, { not: { rows } });
  assert.equal(rows.count(), before);
  await assert.rejects(evaluateQuery(pts, { where: 'x', op: 'in', args: [1] }), /not supported on x/);
  await assert.rejects(evaluateQuery(pts, { rows: new Selection(3) }), /Selection of 3001 rows/);
  await assert.rejects(evaluateQuery(pts, { lasso: [] }), /unknown query part/);
});

test('geometries and spherical radii compose with other query leaves', async () => {
  const ds = await import('../../src/datashader.js');
  const { registerWasmBackend } = await import('../../src/wasm.js');
  registerWasmBackend({ module: () => import('@holoviz/datashader-wasm/inline') });
  const pts = await ds.upload([179.9, -179.9, 179, 0], [60, 60, 60, 60], null, { backend: 'wasm' });
  try {
    const geo = { type: 'Polygon', coordinates: [
      [[178, 59], [180, 59], [180, 61], [178, 61], [178, 59]],
      [[178.5, 59.5], [179.5, 59.5], [179.5, 60.5], [178.5, 60.5], [178.5, 59.5]],
    ] };
    const cap = { radiusMeters: [180, 60, 10000] };
    assert.equal((await pts.selectGeometry(geo)).words[0], 1);
    assert.equal((await pts.query(cap)).words[0], 3);
    assert.equal((await pts.query({ and: [cap, { not: { geometry: geo } }] })).words[0], 2);
    assert.equal((await pts.query({ ...cap, coordinates: null })).words[0], 3);
    await assert.rejects(pts.query({ radiusMeters: [180, 60, 10000, 'mercator'] }), /radiusMeters takes/);
  } finally {
    pts.destroy();
  }
});

test('radiusMeters keeps float32 poles on the wasm backend', async () => {
  const ds = await import('../../src/datashader.js');
  const { registerWasmBackend } = await import('../../src/wasm.js');
  registerWasmBackend({ module: () => import('@holoviz/datashader-wasm/inline') });
  for (const [pole, oy] of [[90, -85.3], [90, -45.1], [-90, 45.1]]) {
    const pts = await ds.upload([0, 0], [oy, pole], null, { backend: 'wasm' });
    try {
      assert.equal((await pts.selectRadiusMeters(0, pole, 1_000_000, 'lonlat')).words[0], 0b10, `${pole} from ${oy}`);
      assert.equal((await pts.query({ radiusMeters: [0, pole, 1_000_000] })).words[0], 0b10);
    } finally {
      pts.destroy();
    }
  }
});

test('wasm backend: query matches the JS evaluation of the same leaves', async () => {
  const ds = await import('../../src/datashader.js');
  const { registerWasmBackend } = await import('../../src/wasm.js');
  registerWasmBackend({ module: () => import('@holoviz/datashader-wasm/inline') });
  const d = columns(5003);
  const pts = await ds.upload(d.x, d.y, d.v, { backend: 'wasm', categories: d.c, ncat: 5, capacity: 6000 });
  try {
    assert.equal(pts.backend, 'wasm');
    const rows = Selection.fromIndices(d.x.length, [0, 1, 2, 3, 10, 4000]);
    // The WASM points hold x and y as float32 offsets from the origin, so the reference uses
    // the same rounded coordinates.
    const r = { ...d, x: d.x.map((v) => pts.ox + Math.fround(v - pts.ox)), y: d.y.map((v) => pts.oy + Math.fround(v - pts.oy)) };
    for (const q0 of QUERIES) {
      const q = withRows(q0, rows);
      const got = await pts.query(q);
      assert.equal(got.length, d.x.length);
      const want = Selection.fromBools(Array.from({ length: d.x.length }, (_, i) => naive(q, r, i, rows)));
      assert.ok(got.equals(want), `${JSON.stringify(q0)}: ${got.clone().xor(want).count()} rows differ`);
    }
    // Spare rows past n are never selected, even by tests the -1 codes there pass.
    const all = await pts.selectWhere('categories', 'notnan');
    assert.equal(all.count(), d.x.length);
    // Written rows are picked up by the next spatial query.
    pts.write(5003, [1e6 + 0.5], [0.5], [7], [2]);
    const near = await pts.selectRadius(1e6 + 0.5, 0.5, 1e-6);
    assert.ok(near.get(5003));
    await assert.rejects(
      pts.query({ and: [{ radius: [1e6 + 0.5, 0.5, 1e-6] }, { where: 'values', op: 'eq_never', args: [] }] }),
      /unknown predicate/,
    );
    await assert.rejects(pts.selectWhere('x', 'gt', [0]), /expected values or categories/);
  } finally {
    pts.destroy();
  }
});
