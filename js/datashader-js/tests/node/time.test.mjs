// Time windows in datashader.js: the window rule of time.js, Arrow timestamp columns, and
// Canvas.points({timeWindow}) on the 'wasm' and 'worker' backends against the time cases of the
// shared parity suite (tests/fixtures/parity/time). The browser suite runs them on WebGPU.
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { after, before, test } from 'node:test';

import { compare, loadSuite, windowOf } from '../../../../tests/fixtures/parity/parity.mjs';
import {
  NAT,
  Canvas,
  NotSupportedError,
  Selection,
  columnWindow,
  normalizeWindow,
  readArrow,
  toInstant,
  toTimes,
  upload,
  uploadArrow,
  windowBounds,
} from '../../src/datashader.js';
import { splitTimes, timeKey } from '../../src/time.js';

const WASM_BUILT = existsSync(new URL('../../../../crates/datashader-wasm/pkg/datashader_wasm_bg.wasm', import.meta.url));
const skipWasm = WASM_BUILT ? false : 'datashader-wasm is not built (pixi run build-wasm)';

const NS = { s: 1_000_000_000n, ms: 1_000_000n, us: 1_000n, ns: 1n };
const UNITS = ['s', 'ms', 'us', 'ns'];
const I64_MAX = 2n ** 63n - 1n;

/** @type {any} */
let w;

before(async () => {
  if (skipWasm) return;
  await import('../../src/wasm_inline.js');
  w = await import('../../src/worker.js');
  w.registerWorkerBackend({ workers: 3, minShardRows: 640 });
});

after(async () => {
  await w?.terminateWorkers();
});

const root = new URL('../../../../tests/fixtures/parity/', import.meta.url);
const suite = await loadSuite((f) => {
  const b = readFileSync(new URL(f, root));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}, 'time/manifest.json');

// The rule, written out on instants in nanoseconds: v (in `unit`) is inside [start, end) when
// start <= v < end, comparing instants exactly.
function inside(v, unit, start, end, wunit) {
  if (v === NAT) return false;
  const t = v * NS[unit];
  return (start === null || t >= start * NS[wunit]) && (end === null || t < end * NS[wunit]);
}

test('windowBounds keeps exactly the values inside the window, for every pair of units', () => {
  const values = [NAT, NAT + 1n, -1001n, -1000n, -999n, -1n, 0n, 1n, 999n, 1000n, 1001n, 1_000_000n, I64_MAX];
  const bounds = [null, -1001n, -1000n, -999n, -1n, 0n, 1n, 999n, 1000n, 1001n];
  for (const unit of UNITS) {
    for (const wunit of UNITS) {
      for (const a of bounds) {
        for (const b of bounds) {
          const lohi = windowBounds({ start: a, end: b, unit: wunit }, unit);
          for (const v of values) {
            const got = lohi !== null && v >= lohi[0] && v <= lohi[1];
            assert.equal(got, inside(v, unit, a, b, wunit), `${v}${unit} in [${a}, ${b}) ${wunit}`);
          }
          const cw = columnWindow({ start: a, end: b, unit: wunit }, unit);
          assert.equal(cw === null, lohi === null);
          if (cw) {
            assert.equal(cw.start, lohi[0]);
            assert.equal(cw.end, lohi[1] === I64_MAX ? undefined : lohi[1] + 1n);
          }
        }
      }
    }
  }
});

test('window bounds: Dates, strings, fractions and mixed units', () => {
  const d = new Date('2024-03-01T12:00:00Z');
  assert.deepEqual(normalizeWindow([d, null]), { start: BigInt(d.getTime()), end: null, unit: 'ms' });
  assert.deepEqual(normalizeWindow(['2024-03-01T12:00:00Z', d]).start, BigInt(d.getTime()));
  // A bigint in ns next to a Date in ms: both become ns.
  assert.deepEqual(normalizeWindow({ start: d, end: 5n, unit: 'ns' }), { start: BigInt(d.getTime()) * 1_000_000n, end: 5n, unit: 'ns' });
  assert.deepEqual(toInstant(1.5, 's'), { value: 1_500_000_000n, unit: 'ns' });
  assert.deepEqual(toInstant(1709294400000.25, 'ms'), { value: 1709294400000250000n, unit: 'ns' });
  assert.equal(toInstant(null), null);
  assert.throws(() => toInstant(NaN), /finite time/);
  assert.throws(() => toInstant('not a date'), /invalid time/);
  assert.throws(() => normalizeWindow([1]), /\[start, end\]/);
  assert.throws(() => normalizeWindow(5), /\[start, end\]/);
  assert.throws(() => windowBounds([0, 1], 'days'), /unknown time unit/);
  // [1.5 s, 2 s) in a column of seconds is [2, 2): empty.
  assert.equal(windowBounds({ start: 1.5, end: 2, unit: 's' }, 's'), null);
  assert.deepEqual(windowBounds({ start: 1.5, end: 3, unit: 's' }, 's'), [2n, 2n]);
  // after + before = between
  assert.deepEqual(windowBounds([null, 10], 'ms'), [NAT + 1n, 9n]);
  assert.deepEqual(windowBounds([10, null], 'ms'), [10n, I64_MAX]);
});

test('toTimes floors numbers, converts Dates and maps missing values to NaT', () => {
  const t = toTimes([0, 1.9, -1.1, NaN, null, Infinity, 2 ** 53 + 2, -(2 ** 70), 2 ** 70, new Date(1500), new Date(NaN)], 'ms');
  assert.deepEqual(Array.from(t), [0n, 1n, -2n, NAT, NAT, NAT, 2n ** 53n + 2n, NAT + 1n, I64_MAX, 1500n, NAT]);
  assert.deepEqual(Array.from(toTimes([new Date(1500)], 's')), [1n]);
  assert.deepEqual(Array.from(toTimes([new Date(1500)], 'us')), [1_500_000n]);
  const big = BigInt64Array.of(1n, 2n);
  assert.equal(toTimes(big), big);
  // Words of large negative values, built without BigInt per row.
  const v = [-(2 ** 40) - 3, 2 ** 52 + 1, -1];
  assert.deepEqual(Array.from(toTimes(v, 'ns')), v.map((x) => BigInt(x)));
});

test('timeKey orders like int64 and splitTimes gives the two planes', () => {
  const vals = [NAT, NAT + 1n, -(2n ** 32n) - 1n, -(2n ** 32n), -1n, 0n, 1n, 2n ** 32n - 1n, 2n ** 32n, I64_MAX];
  const key = (v) => {
    const [lo, hi] = timeKey(v);
    return (BigInt(hi) << 32n) | BigInt(lo);
  };
  for (let i = 1; i < vals.length; i++) assert.ok(key(vals[i - 1]) < key(vals[i]), `${vals[i - 1]} < ${vals[i]}`);
  const { lo, hi } = splitTimes(BigInt64Array.from(vals), 1, 4);
  assert.deepEqual(Array.from(lo), vals.slice(1, 4).map((v) => Number(BigInt.asUintN(32, v))));
  assert.deepEqual(Array.from(hi), vals.slice(1, 4).map((v) => Number(BigInt.asUintN(32, v >> 32n))));
});

test('ArrowTable.times reads timestamp and date columns as pyarrow does', async () => {
  const dir = new URL('../../../../tests/fixtures/arrow/', import.meta.url);
  const expected = JSON.parse(readFileSync(new URL('expected.json', dir), 'utf8')).times['times.arrows'];
  const table = readArrow(readFileSync(new URL('times.arrows', dir)));
  assert.equal(table.numRows, expected.num_rows);
  for (const [name, exp] of Object.entries(expected.columns)) {
    const { times, unit } = table.times(name);
    assert.equal(unit, exp.unit, name);
    assert.deepEqual(Array.from(times), exp.values.map((v) => (v === null ? NAT : BigInt(v))), name);
    assert.throws(() => table.column(name), /unsupported type/);
  }
  assert.equal(table.dtype('ts_us'), 'timestamp[us]');
  assert.throws(() => readArrow(readFileSync(new URL('single.arrows', dir))).times('x'), /not a timestamp/);
});

for (const backend of ['wasm', 'worker']) {
  test(`time parity suite on the ${backend} backend`, { skip: skipWasm }, async () => {
    const resident = {};
    const failures = [];
    for (const c of suite.cases) {
      const d = suite.datasets[c.dataset];
      resident[c.dataset] ??= await upload(d.x, d.y, d.values, {
        backend,
        categories: d.categories,
        ncat: d.ncat,
        origin: d.origin,
        times: d.times,
        timeUnit: d.timeUnit,
      });
      const pts = resident[c.dataset];
      const window = windowOf(c);
      const rows = await pts.selectTime(window);
      if (rows.count() !== c.rows) failures.push(`${c.id}: ${rows.count()} rows, want ${c.rows}`);
      const canvas = new Canvas({ width: c.width, height: c.height, xRange: c.x_range, yRange: c.y_range, backend });
      const agg = await canvas.points(pts, null, { agg: c.agg, timeWindow: window });
      const err = compare(c, 'float64', agg.data, await suite.expected(c, 'float64'));
      if (err) failures.push(err);
    }
    for (const p of Object.values(resident)) p.destroy();
    assert.ok(suite.cases.length > 100);
    assert.deepEqual(failures, []);
  });

  test(`time windows within a selection on the ${backend} backend`, { skip: skipWasm }, async () => {
    const d = suite.datasets.days_ms;
    const pts = await upload(d.x, d.y, d.values, { backend, categories: d.categories, ncat: d.ncat, times: d.times, timeUnit: d.timeUnit });
    const sel = Selection.fromBools(Array.from({ length: pts.n }, (_, i) => i % 3 !== 0));
    const canvas = new Canvas({ width: 24, height: 18, xRange: [-0.1, 1.1], yRange: [-0.1, 1.1], backend });
    const window = windowOf(suite.cases.find((c) => c.dataset === 'days_ms' && c.rows > 100));
    const rows = await pts.selectTime(window);
    for (const agg of ['count', 'sum', 'count_cat']) {
      for (const mode of ['selected', 'unselected']) {
        const within = mode === 'selected' ? rows.clone().and(sel) : rows.clone().and(sel.clone().invert());
        const want = await canvas.points(pts, null, { agg, selection: within });
        const got = await canvas.points(pts, null, { agg, selection: sel, selectionMode: mode, timeWindow: window });
        assert.deepEqual(got.data, want.data, `${agg} ${mode}`);
      }
    }
    // The same window as Dates, strings or [start, end] numbers in ms.
    const ms = [Number(window.start), Number(window.end)];
    for (const form of [ms, ms.map((v) => new Date(v)), ms.map((v) => new Date(v).toISOString())]) {
      assert.deepEqual((await pts.selectTime(form)).words, rows.words);
    }
    await assert.rejects(canvas.points(pts, null, { selection: sel, selectionMode: 'split', timeWindow: window }), /split/);
    assert.equal((await pts.selectTime([5, 5])).count(), 0);
    assert.equal((await pts.query({ and: [{ rows: sel }, { time: window }] })).count(), rows.clone().and(sel).count());
    pts.destroy();
  });

  test(`write and setTimes on the ${backend} backend`, { skip: skipWasm }, async () => {
    const n = 3000;
    const x = Float64Array.from({ length: n }, (_, i) => (i % 50) / 50);
    const y = Float64Array.from({ length: n }, (_, i) => Math.floor(i / 50) / 60);
    const pts = await upload(x.subarray(0, 1000), y.subarray(0, 1000), null, { backend, capacity: n });
    const canvas = new Canvas({ width: 10, height: 10, xRange: [0, 1], yRange: [0, 1], backend });
    await assert.rejects(canvas.points(pts, null, { timeWindow: [0, 1] }), /no times/);
    pts.setTimes(Array.from({ length: 1000 }, (_, i) => i * 1000), 's');
    assert.equal(pts.timeUnit, 's');
    assert.throws(() => pts.setTimes([1], 'ms'), /in s, not ms/);
    // Rows written without times have none; with times they join the windows.
    pts.write(1000, x.subarray(1000, 2000), y.subarray(1000, 2000));
    pts.write(2000, x.subarray(2000), y.subarray(2000), null, null, Array.from({ length: 1000 }, (_, i) => (2000 + i) * 1000));
    const all = await canvas.points(pts, null, {});
    const some = await canvas.points(pts, null, { timeWindow: { start: 0n, end: 10n ** 7n, unit: 's' } });
    const total = (a) => a.data.reduce((s, v) => s + v, 0);
    assert.equal(total(all), n);
    assert.equal(total(some), 2000);
    assert.equal((await pts.selectTime({ start: 500_000n, end: 2_500_000n, unit: 's' })).count(), 1000);
    assert.throws(() => pts.setTimes(new BigInt64Array(n + 1), 's'), /capacity/);
    pts.destroy();
  });
}

test('uploadArrow takes a timestamp column', { skip: skipWasm }, async () => {
  const dir = new URL('../../../../tests/fixtures/arrow/', import.meta.url);
  const bytes = readFileSync(new URL('times.arrows', dir));
  const { times } = readArrow(bytes).times('ts_ns');
  const pts = await uploadArrow(bytes, { x: 'x', y: 'y', times: 'ts_ns', backend: 'wasm' });
  assert.equal(pts.timeUnit, 'ns');
  const negative = times.filter((v) => v !== NAT && v < 0n).length;
  assert.equal((await pts.selectTime([null, 0])).count(), negative);
  const canvas = new Canvas({ width: 8, height: 8, xRange: [0, 1], yRange: [0, 1], backend: 'wasm' });
  const agg = await canvas.points(pts, null, { timeWindow: [null, 0] });
  assert.equal(agg.data.reduce((s, v) => s + v, 0), negative);
  pts.destroy();
});

test('the JS CPU backend does not hold times', async () => {
  const pts = await upload([0, 1], [0, 1], null, { backend: 'cpu' });
  assert.throws(() => pts.setTimes([0, 1]), NotSupportedError);
  await assert.rejects(upload([0, 1], [0, 1], null, { backend: 'cpu', times: [0, 1] }), NotSupportedError);
  const canvas = new Canvas({ width: 4, height: 4, xRange: [0, 1], yRange: [0, 1], backend: 'cpu' });
  await assert.rejects(canvas.points(pts, null, { timeWindow: [0, 1] }), NotSupportedError);
  await assert.rejects(canvas.points(pts, null, { timeWindow: [0] }), /\[start, end\]/);
});
