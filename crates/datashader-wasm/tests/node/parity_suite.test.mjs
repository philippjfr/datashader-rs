// The shared parity suite (tests/fixtures/parity) on datashader-wasm: float32 points against
// the float32-offset expectations, float64 points (both output widths) against the float64 ones.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { ds, upload } from './load.mjs';
import { compare, loadSuite, windowOf } from '../../../../tests/fixtures/parity/parity.mjs';

const root = new URL('../../../../tests/fixtures/parity/', import.meta.url);
const suite = await loadSuite((f) => {
  const b = readFileSync(new URL(f, root));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
});

const RUNS = [
  { dtype: 'float32', fn: 'aggregate', view: 'float32' },
  { dtype: 'float64', fn: 'aggregate', view: 'float64' },
  { dtype: 'float64', fn: 'aggregateF64', view: 'float64' },
];

for (const run of RUNS) {
  test(`parity suite: ${run.dtype} points, ${run.fn}`, async () => {
    const resident = {};
    const failures = [];
    for (const c of suite.cases) {
      const d = suite.datasets[c.dataset];
      resident[c.dataset] ??= upload(d.x, d.y, {
        values: d.values,
        categories: d.categories,
        ncat: d.ncat,
        dtype: run.dtype,
      });
      const pts = resident[c.dataset];
      if (run.dtype === 'float32') {
        assert.deepEqual([pts.originX, pts.originY], d.origin, c.dataset);
      }
      const got = pts[run.fn](c.agg, ...c.x_range, ...c.y_range, c.width, c.height);
      const err = compare(c, run.view, got, await suite.expected(c, run.view));
      if (err) failures.push(err);
    }
    for (const pts of Object.values(resident)) pts.free();
    assert.deepEqual(failures, []);
  });
}

// Longitude and latitude projected to float64 metres by setX and setY, over ranges in metres
// or projected with projectRanges, against datashader on lnglat_to_meters.
const geo = await loadSuite((f) => {
  const b = readFileSync(new URL(f, root));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}, 'geo/manifest.json');

for (const fn of ['aggregate', 'aggregateF64']) {
  test(`geo parity suite: lnglat points, ${fn}`, async () => {
    const resident = {};
    const failures = [];
    for (const c of geo.cases) {
      const d = geo.datasets[c.dataset];
      if (!resident[c.dataset]) {
        const pts = new ds.Points(d.x.length, undefined, true, 0, 'lnglat');
        pts.setX(d.x);
        pts.setY(d.y);
        pts.setValues(d.values);
        resident[c.dataset] = pts;
      }
      const r = ds.projectRanges(c.range_coordinates, ...c.x_range, ...c.y_range);
      const got = resident[c.dataset][fn](c.agg, ...r, c.width, c.height);
      const err = compare(c, 'float64', got, await geo.expected(c, 'float64'));
      if (err) failures.push(err);
    }
    for (const pts of Object.values(resident)) pts.free();
    assert.equal(geo.cases.length, 27);
    assert.deepEqual(failures, []);
  });
}

test('lnglat points need float64 storage', () => {
  assert.throws(() => new ds.Points(1, 'float32', false, 0, 'lnglat'), /float64/);
  assert.throws(() => new ds.Points(1, undefined, false, 0, 'wgs84'), /coordinates/);
  const [x] = ds.lngLatToMeters(new Float64Array([180]), false);
  assert.equal(x, Math.PI * 6378137);
});

// Time windows: int64 times stored with setTimes, the window selected by selectTime and the
// selected rows aggregated, against datashader on the rows inside the window.
const time = await loadSuite((f) => {
  const b = readFileSync(new URL(f, root));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}, 'time/manifest.json');

for (const dtype of ['float32', 'float64']) {
  test(`time parity suite: ${dtype} points`, async () => {
    const resident = {};
    const failures = [];
    for (const c of time.cases) {
      const d = time.datasets[c.dataset];
      if (!resident[c.dataset]) {
        const pts = upload(d.x, d.y, { values: d.values, categories: d.categories, ncat: d.ncat, dtype });
        pts.setTimes(d.times, d.timeUnit);
        assert.equal(pts.timeUnit, d.timeUnit);
        resident[c.dataset] = pts;
      }
      const pts = resident[c.dataset];
      const w = windowOf(c);
      const sel = pts.selectTime(w.start ?? undefined, w.end ?? undefined, w.unit);
      if (sel.count() !== c.rows) failures.push(`${c.id}: ${sel.count()} rows, want ${c.rows}`);
      const got = pts.aggregateSelected(sel, c.agg, ...c.x_range, ...c.y_range, c.width, c.height);
      sel.free();
      const err = compare(c, 'float64', got, await time.expected(c, 'float64'));
      if (err) failures.push(err);
    }
    for (const pts of Object.values(resident)) pts.free();
    assert.ok(time.cases.length > 100);
    assert.deepEqual(failures, []);
  });
}

test('time windows: units, missing times and errors', () => {
  const pts = new ds.Points(5, 'float32', false, 0);
  assert.equal(pts.timeUnit, undefined);
  assert.throws(() => pts.selectTime(0n, 1n, 'ms'), /no times/);
  // Rows 3 and 4 are never written, so they stay missing.
  pts.setTimes(new BigInt64Array([1000n, 1999n, 2000n]), 's');
  assert.throws(() => pts.setTimes(new BigInt64Array([1n]), 'ms'), /in s, not ms/);
  assert.throws(() => pts.setTimes(new BigInt64Array(3), 's', 3), /overruns/);
  assert.throws(() => pts.selectTime(0n, 1n, 'days'), /unknown time unit/);
  const rows = (...a) => Array.from(pts.selectTime(...a).toIndices());
  assert.deepEqual(rows(1000n, 2000n, 's'), [0, 1]);
  assert.deepEqual(rows(1_000_001n, 2_000_000n, 'ms'), [1]);
  assert.deepEqual(rows(undefined, undefined, 'ns'), [0, 1, 2]);
  assert.deepEqual(rows(1999n, undefined, 's'), [1, 2]);
  assert.deepEqual(rows(5n, 5n, 's'), []);
  assert.deepEqual(pts.timeRange(), [1000n, 2000n]);
  pts.free();
});
