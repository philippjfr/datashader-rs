// Zones against tests/fixtures/zonal/zonal.json (a shapely oracle with the edge rule).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { ds } from './load.mjs';

const cases = JSON.parse(
  readFileSync(new URL('../../../../tests/fixtures/zonal/zonal.json', import.meta.url), 'utf8'),
);
const num = (a) => Float64Array.from(a, (v) => (v === null ? NaN : v));

function zonesOf(c, maxCells) {
  const z = c.zones;
  return new ds.Zones(z.coords, z.rings, z.polygons, z.multipolygons, c.zone_coordinates, maxCells);
}

const coordinatesOf = (c) => (c.point_coordinates === 'cartesian' ? 'cartesian' : 'mercator');

function pointsOf(c, dtype) {
  const p = new ds.Points(c.x.length, dtype, true, c.ncat, coordinatesOf(c));
  p.setX(num(c.x));
  p.setY(num(c.y));
  p.setValues(num(c.values));
  p.setCategories(Int32Array.from(c.codes));
  return p;
}

function same(got, want, what) {
  assert.equal(got.length, want.length, what);
  for (let i = 0; i < want.length; i++) {
    const w = want[i] === null ? NaN : want[i];
    assert.ok(Object.is(got[i], w) || got[i] === w, `${what}[${i}]: ${got[i]} != ${w}`);
  }
}

for (const [name, c] of Object.entries(cases)) {
  const dtypes = c.point_coordinates === 'cartesian' ? ['float32', 'float64'] : ['float64'];
  for (const dtype of dtypes) {
    for (const maxCells of [1, 50, undefined]) {
      test(`zonal ${name} ${dtype} maxCells=${maxCells}`, () => {
        const zones = zonesOf(c, maxCells);
        const p = pointsOf(c, dtype);
        const e = c.expected;
        // Points with values count the non-NaN values.
        same(p.zonal(zones, 'count'), e.count_values, 'count');
        for (const agg of ['sum', 'min', 'max', 'mean']) same(p.zonal(zones, agg), e[agg], agg);
        same(p.zonal(zones, 'count_cat'), e.count_cat, 'count_cat');
        same(p.locateZones(zones), e.locate, 'locate');
        const bare = new ds.Points(c.x.length, dtype, false, 0, coordinatesOf(c));
        bare.setX(num(c.x));
        bare.setY(num(c.y));
        same(bare.zonal(zones, 'count'), e.count, 'count without values');
        bare.free();
        p.free();
        zones.free();
      });
    }
  }
}

test('zonal with a time window and a selection', () => {
  const c = cases.planar;
  const zones = zonesOf(c);
  const n = c.x.length;
  const p = pointsOf(c, 'float64');
  p.setTimes(BigInt64Array.from({ length: n }, (_, i) => BigInt(i) * 1000n), 'ms');
  const window = p.selectTime(1_000_000n, 3_000_000n, 'ms');
  const located = p.locateZones(zones);
  const want = new Float64Array(zones.length);
  for (let i = 1000; i < 3000; i++) if (located[i] >= 0) for (const z of zones.zonesAt(num(c.x)[i], num(c.y)[i])) want[z]++;
  const bare = new ds.Points(n, 'float64', false, 0);
  bare.setX(num(c.x));
  bare.setY(num(c.y));
  same(bare.zonalSelected(window, zones, 'count'), Array.from(want), 'windowed count');
  same(bare.zonalSelected(window, zones, 'count'), Array.from(want), 'reused window');
  window.free();
  const few = ds.Selection.fromIndices(n, Uint32Array.from([0, 1, 2]));
  assert.equal(bare.zonalSelected(few, zones, 'count').reduce((a, b) => a + b, 0), 0);
  few.free();
  assert.equal(zones.length, 17);
  assert.deepEqual(Array.from(zones.extent), [0, 0, 16, 15]);
  assert.ok(zones.mixedCells > 0);
  assert.throws(() => p.zonal(zones, 'median'), /median/);
  assert.throws(() => new ds.Zones([0, 0, 1, 0, 1, 1], [0, 3], [0, 1], undefined, 'wgs84'), /coordinates/);
});

test('zonalSelected borrows the selection, so it can be reused and freed', () => {
  const zones = new ds.Zones([0, 0, 1, 0, 1, 1, 0, 1], [0, 4], [0, 1]);
  const p = new ds.Points(2, 'float64', true, 0);
  p.setX(Float64Array.of(0.5, 0.5));
  p.setY(Float64Array.of(0.5, 0.5));
  p.setValues(Float64Array.of(10, 20));
  const sel = ds.Selection.fromIndices(2, Uint32Array.from([0]));
  assert.deepEqual(Array.from(p.zonalSelected(sel, zones, 'count')), [1]);
  assert.deepEqual(Array.from(p.zonalSelected(sel, zones, 'mean')), [10]);
  assert.deepEqual(Array.from(p.zonal(zones, 'mean')), [15]);
  sel.free();
  p.free();
  zones.free();
});
