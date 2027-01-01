// The shared parity suite (tests/fixtures/parity) on datashader-wasm: float32 points against
// the float32-offset expectations, float64 points (both output widths) against the float64 ones.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { ds, upload } from './load.mjs';
import { compare, loadSuite } from '../../../../tests/fixtures/parity/parity.mjs';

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
