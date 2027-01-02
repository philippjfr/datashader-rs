// Zonal aggregation through datashader-js against tests/fixtures/zonal/zonal.json (a shapely
// oracle with the edge rule), from GeoArrow buffers and from GeoJSON, plus zonal frame decoding.
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { test } from 'node:test';

import './helpers.mjs';

const WASM_BUILT = existsSync(new URL('../../../../crates/datashader-wasm/pkg/datashader_wasm_bg.wasm', import.meta.url));
const skip = !WASM_BUILT && 'datashader-wasm is not built';

const cases = JSON.parse(readFileSync(new URL('../../../../tests/fixtures/zonal/zonal.json', import.meta.url), 'utf8'));
const num = (a) => Float64Array.from(a, (v) => (v === null ? NaN : v));

async function load() {
  return { ...(await import('../../src/datashader.js')), ...(await import('../../src/wasm_inline.js')) };
}

function same(got, want, what) {
  assert.equal(got.length, want.length, what);
  for (let i = 0; i < want.length; i++) {
    const w = want[i] === null ? NaN : want[i];
    assert.ok(Object.is(got[i], w) || got[i] === w, `${what}[${i}]: ${got[i]} != ${w}`);
  }
}

const buffers = (c) => ({
  coords: c.zones.coords,
  ringOffsets: c.zones.rings,
  polygonOffsets: c.zones.polygons,
  multipolygonOffsets: c.zones.multipolygons,
});

// The fixture's buffers as GeoJSON features: Polygons, MultiPolygons and a null geometry for a
// zone without polygons.
function features(c) {
  const { coords, rings, polygons, multipolygons } = c.zones;
  const ring = (r) => Array.from({ length: rings[r + 1] - rings[r] }, (_, i) => [coords[2 * (rings[r] + i)], coords[2 * (rings[r] + i) + 1]]);
  const poly = (p) => Array.from({ length: polygons[p + 1] - polygons[p] }, (_, i) => ring(polygons[p] + i));
  const out = [];
  for (let z = 0; z + 1 < multipolygons.length; z++) {
    const parts = Array.from({ length: multipolygons[z + 1] - multipolygons[z] }, (_, i) => poly(multipolygons[z] + i));
    const geometry = parts.length === 0 ? null : parts.length === 1 ? { type: 'Polygon', coordinates: parts[0] } : { type: 'MultiPolygon', coordinates: parts };
    out.push({ type: 'Feature', properties: { zone: z }, geometry });
  }
  return { type: 'FeatureCollection', features: out };
}

// Cartesian points keep float32 offsets from their origin; the origin (0, 0) keeps the
// fixture's quarter-grid points exact. 'mercator' keeps float64 columns, with no projection
// between 'cartesian' zones and the points.
const uploads = (c) => (c.point_coordinates === 'cartesian'
  ? [{ coordinates: 'cartesian', origin: [0, 0] }, { coordinates: 'mercator' }]
  : [{ coordinates: 'mercator' }]);

for (const [name, c] of Object.entries(cases)) {
  for (const input of ['buffers', 'geojson']) {
    for (const opts of uploads(c)) {
      test(`zonal ${name} from ${input} over ${opts.coordinates} points`, { skip }, async () => {
        const ds = await load();
        const src = input === 'buffers' ? buffers(c) : features(c);
        const zones = await ds.uploadZones(src, { coordinates: c.zone_coordinates });
        assert.equal(zones.length, c.expected.count.length);
        assert.equal(zones.coordinates, c.zone_coordinates);
        assert.equal(zones.features?.length ?? null, input === 'geojson' ? zones.length : null);
        const x = num(c.x), y = num(c.y);
        const pts = await ds.upload(x, y, num(c.values), { backend: 'wasm', categories: Int32Array.from(c.codes), ncat: c.ncat, ...opts });
        const bare = await ds.upload(x, y, null, { backend: 'wasm', ...opts });
        try {
          const e = c.expected;
          same(await zones.aggregate(pts), e.count_values, 'count of values');
          same(await zones.aggregate(bare), e.count, 'count');
          for (const agg of ['sum', 'min', 'max', 'mean']) same(await zones.aggregate(pts, { agg }), e[agg], agg);
          same(await zones.aggregate(pts, { agg: 'count_cat' }), e.count_cat, 'count_cat');
          same(await zones.locate(pts), e.locate, 'locate');
        } finally {
          pts.destroy();
          bare.destroy();
          zones.destroy();
        }
      });
    }
  }
}

test('zonal with a time window, a selection and both', { skip }, async () => {
  const ds = await load();
  const c = cases.planar;
  const zones = await ds.uploadZones(buffers(c));
  const x = num(c.x), y = num(c.y);
  const n = x.length;
  const times = Float64Array.from({ length: n }, (_, i) => 1.7e12 + i * 1000);
  const pts = await ds.upload(x, y, null, { backend: 'wasm', coordinates: 'mercator', times });
  const located = await zones.locate(pts);
  // Brute force from zonesAt, which every zone containing a point reports.
  const expect = (keep) => {
    const want = new Float64Array(zones.length);
    for (let i = 0; i < n; i++) if (keep(i) && located[i] >= 0) for (const z of zones.zonesAt(x[i], y[i])) want[z]++;
    return Array.from(want);
  };
  const window = [new Date(1.7e12 + 1000 * 1000), new Date(1.7e12 + 3000 * 1000)];
  const inWindow = (i) => i >= 1000 && i < 3000;
  same(await zones.aggregate(pts, { timeWindow: window }), expect(inWindow), 'windowed count');
  same(await zones.aggregate(pts, { timeWindow: { start: 1.7e12 + 1e6, end: 1.7e12 + 3e6, unit: 'ms' } }), expect(inWindow), 'object window');
  const rows = Uint32Array.from({ length: n / 2 }, (_, i) => 2 * i);
  const sel = ds.Selection.fromIndices(n, rows);
  same(await zones.aggregate(pts, { selection: sel }), expect((i) => i % 2 === 0), 'selected count');
  same(await zones.aggregate(pts, { selection: sel, timeWindow: window }), expect((i) => i % 2 === 0 && inWindow(i)), 'selected and windowed');
  // The selection stays usable: the points get a copy of it.
  assert.equal(sel.count(), rows.length);
  same(await zones.aggregate(pts, { selection: sel }), expect((i) => i % 2 === 0), 'selection reused');
  // The same through query, as a page combining a lasso with a window would.
  const q = await pts.query({ and: [{ rows: sel }, { time: window }] });
  same(await zones.aggregate(pts, { selection: q }), expect((i) => i % 2 === 0 && inWindow(i)), 'query selection');
  await assert.rejects(zones.aggregate(pts, { selection: new ds.Selection(3) }), /3 rows/);
  await assert.rejects(zones.aggregate(pts, { agg: 'median' }), /median/);
  await assert.rejects(zones.aggregate(pts, { agg: 'sum' }), /needs values/);
  await assert.rejects(zones.aggregate(pts, { agg: 'count_cat' }), /categories/);
  const untimed = await ds.upload(x, y, null, { backend: 'wasm' });
  await assert.rejects(zones.aggregate(untimed, { timeWindow: window }), /no times/);
  untimed.destroy();
  pts.destroy();
  zones.destroy();
  assert.throws(() => zones.length, /destroyed/);
});

test('zones from GeoJSON: empty zones, extent, coordinates and errors', { skip }, async () => {
  const ds = await load();
  const square = (x0, y0) => ({ type: 'Polygon', coordinates: [[[x0, y0], [x0 + 1, y0], [x0 + 1, y0 + 1], [x0, y0 + 1], [x0, y0]]] });
  const fc = [{ type: 'Feature', geometry: null }, square(0, 0), { type: 'Feature', geometry: { type: 'MultiPolygon', coordinates: [] } }, { type: 'Feature', geometry: square(1, 0) }];
  const zones = await ds.uploadZones(fc);
  assert.equal(zones.length, 4);
  assert.equal(zones.coordinates, 'lnglat');
  assert.deepEqual(zones.extent, [0, 0, 2, 1]);
  assert.deepEqual(zones.zonesAt(1, 0.5), [3]);
  assert.ok(zones.gridShape[0] > 0 && zones.mixedCells > 0);
  assert.equal(zones.features, fc);
  // Degrees against points held as Web Mercator metres: each lands as its lon/lat would.
  const pts = await ds.upload([0.5, 1.5, 1.5, 3], [0.5, 0.5, 0.25, 0.5], null, { backend: 'wasm', coordinates: 'lnglat' });
  same(await zones.aggregate(pts), [0, 1, 0, 2], 'count');
  same(await zones.locate(pts), [1, 3, 3, -1], 'locate');
  pts.destroy();
  zones.destroy();
  const none = await ds.uploadZones({ type: 'FeatureCollection', features: [] });
  assert.equal(none.length, 0);
  assert.equal(none.extent, null);
  none.destroy();
  await assert.rejects(ds.uploadZones([{ type: 'Point', coordinates: [0, 0] }]), /zone 0 is a Point/);
  await assert.rejects(ds.uploadZones('nope'), /GeoJSON/);
  await assert.rejects(ds.uploadZones([square(0, 0)], { coordinates: 'wgs84' }), /coordinates/);
});

test('zonal needs points on the wasm backend', { skip }, async () => {
  const ds = await load();
  const zones = await ds.uploadZones([{ type: 'Polygon', coordinates: [[[0, 0], [1, 0], [1, 1], [0, 0]]] }]);
  const cpu = await ds.upload([0.5], [0.25], null, { backend: 'cpu' });
  await assert.rejects(zones.aggregate(cpu), (e) => e instanceof ds.NotSupportedError && /backend: 'wasm'/.test(e.message));
  await assert.rejects(zones.aggregate(/** @type {any} */ ({ x: [0] })), /resident Points/);
  const tracks = await ds.uploadTracks([0, 1], [0, 1], [1, 1]);
  await assert.rejects(zones.aggregate(tracks), (e) => e instanceof ds.NotSupportedError && e.backend === 'tracks');
  tracks.destroy();
  zones.destroy();
});

// An uncompressed v1 aggregate frame of height 1, as AggregationService.handle_zonal writes it.
function zonalFrame(reduction, data, { ncat = 0, id = 7n } = {}) {
  const code = { count: 0, sum: 1, min: 2, max: 3, mean: 4, count_cat: 5 }[reduction];
  const dtype = data instanceof Uint32Array ? 0 : data instanceof Float32Array ? 1 : 2;
  const raw = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const width = data.length / Math.max(ncat, 1);
  const buf = new ArrayBuffer(96 + raw.length);
  const dv = new DataView(buf);
  [0x44, 0x53, 0x41, 0x47].forEach((b, i) => dv.setUint8(i, b));
  dv.setUint16(4, 1, true);
  dv.setUint16(6, 96, true);
  dv.setUint8(8, code);
  dv.setUint8(9, dtype);
  dv.setUint32(12, width, true);
  dv.setUint32(16, 1, true);
  dv.setUint32(20, ncat, true);
  dv.setBigUint64(24, id, true);
  dv.setFloat64(40, Math.max(width, 1), true);
  dv.setFloat64(56, 1, true);
  dv.setFloat64(64, NaN, true);
  dv.setFloat64(72, NaN, true);
  dv.setBigUint64(80, BigInt(raw.length), true);
  dv.setBigUint64(88, BigInt(raw.length), true);
  new Uint8Array(buf, 96).set(raw);
  return new Uint8Array(buf);
}

test('decodeZonal reads zonal frames into the layout of Zones.aggregate', async () => {
  const ds = await import('../../src/datashader.js');
  const counts = await ds.decodeZonal(zonalFrame('count', Uint32Array.from([3, 0, 5]), { id: 42n }));
  assert.equal(counts.agg, 'count');
  assert.equal(counts.id, 42n);
  assert.equal(counts.length, 3);
  assert.ok(counts.values instanceof Float64Array);
  same(counts.values, [3, 0, 5], 'count');
  const mean = await ds.decodeZonal(zonalFrame('mean', Float64Array.from([0.125, NaN])));
  same(mean.values, [0.125, null], 'mean');
  const cats = await ds.decodeZonal(zonalFrame('count_cat', Uint32Array.from([1, 2, 0, 0, 4, 5]), { ncat: 3 }));
  assert.equal(cats.ncat, 3);
  assert.equal(cats.length, 2);
  same(cats.values, [1, 2, 0, 0, 4, 5], 'count_cat');
  const grid = zonalFrame('count', Uint32Array.from([1, 2]));
  new DataView(grid.buffer).setUint32(12, 1, true);
  new DataView(grid.buffer).setUint32(16, 2, true);
  await assert.rejects(ds.decodeZonal(grid), /not a zonal frame/);
});

test('zonalColors shades one colour per zone as shade does', async () => {
  const ds = await import('../../src/datashader.js');
  const c = ds.zonalColors([0, 1, 3], { how: 'linear', cmap: [[0, 0, 0], [255, 255, 255]] });
  assert.deepEqual(Array.from(c), [0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255]);
  const f = ds.zonalColors([NaN, -1, 1], { agg: 'mean', how: 'linear', cmap: [[0, 0, 0], [255, 255, 255]] });
  assert.deepEqual(Array.from(f), [0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255]);
  const k = ds.zonalColors([2, 0, 0, 0, 0, 0], { agg: 'count_cat', ncat: 2, colorKey: ['#ff0000', '#0000ff'] });
  assert.deepEqual(Array.from(k.subarray(0, 3)), [255, 0, 0]);
  assert.ok(k[3] > 0 && k[7] === 0 && k[11] === 0);
  assert.throws(() => ds.zonalColors([1, 2, 3], { agg: 'count_cat', ncat: 2 }), RangeError);
});
