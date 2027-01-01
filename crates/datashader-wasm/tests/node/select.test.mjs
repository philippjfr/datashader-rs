// Selection API tests for the built package: `node --test tests/node/`.
import assert from 'node:assert/strict';
import test from 'node:test';
import { ds, upload } from './load.mjs';

const bits = (mask, n) => Array.from({ length: n }, (_, i) => (mask[i >> 5] >>> (i & 31)) & 1);

function grid(dtype) {
  // 20 x 20 lattice far from the origin, plus one NaN point.
  const n = 401;
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  for (let i = 0; i < 400; i++) {
    x[i] = 5e5 + (i % 20);
    y[i] = Math.floor(i / 20);
  }
  x[400] = NaN;
  return { x, y, pts: upload(x, y, { dtype }) };
}

for (const dtype of ['float32', 'float64']) {
  test(`box, radius and polygon selections (${dtype})`, () => {
    const { x, y, pts } = grid(dtype);
    const n = x.length;
    const box = pts.selectBox(5e5 + 2, 5e5 + 5, 1, 3);
    assert.ok(box instanceof Uint32Array);
    assert.equal(box.length, 2 * Math.ceil(n / 64));
    const inBox = (i) => x[i] >= 5e5 + 2 && x[i] <= 5e5 + 5 && y[i] >= 1 && y[i] <= 3;
    assert.deepEqual(bits(box, n), Array.from({ length: n }, (_, i) => (inBox(i) ? 1 : 0)));

    const circle = pts.selectRadius(5e5 + 10, 10, 3);
    const inCircle = (i) => (x[i] - 5e5 - 10) ** 2 + (y[i] - 10) ** 2 <= 9;
    assert.deepEqual(bits(circle, n), Array.from({ length: n }, (_, i) => (inCircle(i) ? 1 : 0)));

    // Square with a square hole (two rings): 10 x 10 points minus 4 x 4.
    const o = 5e5;
    const coords = [o, 0, o + 10, 0, o + 10, 10, o, 10, o + 3, 3, o + 7, 3, o + 7, 7, o + 3, 7];
    const ring = pts.selectPolygon(coords, new Uint32Array([0, 4, 8]));
    assert.equal(bits(ring, n).reduce((a, b) => a + b), 100 - 16);
    const interior = pts.selectPolygon(coords, [0, 4, 8], undefined, true);
    assert.equal(bits(interior, n).reduce((a, b) => a + b), 9 * 9 - 5 * 5);
    const solid = pts.selectPolygon(coords.slice(0, 8));
    assert.equal(bits(solid, n).reduce((a, b) => a + b), 100);

    // `out` accumulates in place.
    const out = pts.selectBox(o, o + 9, 0, 19);
    const same = pts.selectBox(o + 10, o + 19, 0, 19, out);
    assert.equal(same, out);
    assert.equal(bits(out, n).reduce((a, b) => a + b), 400);

    // Rows 190 and 230 tie at the same distance; the lower row wins.
    assert.deepEqual([...pts.nearest(o + 10.1, 10, 3)], [210, 211, 190]);
    assert.deepEqual([...pts.nearest(o + 10.1, 10, 5, 0.5)], [210]);
    assert.ok(pts.indexByteLength > 0);
    pts.free();
  });
}

test('GeoJSON, WKB and WKT use the same index and origin as a lasso', () => {
  const pts = upload([1, 3, 5, 8.5, 9, 0, 2, 4, 6], [1, 3, 3, 0.5, 1, 1, 3, 3, 1]);
  const shell = [[0, 0], [6, 0], [6, 6], [0, 6], [0, 0]];
  const hole = [[2, 2], [4, 2], [4, 4], [2, 4], [2, 2]];
  const island = [[8, 0], [10, 0], [8, 2], [8, 0]];
  const geometry = { type: 'MultiPolygon', coordinates: [[shell, hole], [island]] };
  const feature = { type: 'Feature', geometry };
  const wkt = 'MULTIPOLYGON (((0 0,6 0,6 6,0 6,0 0),(2 2,4 2,4 4,2 4,2 2)),((8 0,10 0,8 2,8 0)))';
  for (const input of [geometry, JSON.stringify(feature), { type: 'FeatureCollection', features: [feature] }, wkt]) {
    const { coords, ringOffsets } = ds.parsePolygon(input);
    assert.deepEqual([...ringOffsets], [0, 5, 10, 14]);
    assert.deepEqual(pts.selectGeometry(input), pts.selectPolygon(coords, ringOffsets));
    assert.equal(pts.selectGeometry(input)[0], 0b010101101);
    assert.equal(pts.selectGeometry(input, undefined, true)[0], 0b000001101);
  }
  const wkb = Buffer.concat([Buffer.from('01030000000100000004000000', 'hex'), Buffer.from(new Float64Array(island.flat()).buffer)]);
  assert.equal(pts.selectGeometry(wkb)[0], 1 << 3);
  assert.throws(() => pts.selectGeometry(wkb.subarray(0, -1)), /Polygon/);
  pts.free();
});

test('radius in meters crosses the antimeridian in both coordinate systems', () => {
  for (const data of ['lnglat', 'mercator']) {
    const lng = [179.9, -179.9, 179, 0, 1];
    const lat = lng.map(() => 60);
    const x = data === 'lnglat' ? lng : ds.lngLatToMeters(Float64Array.from(lng), false);
    const y = data === 'lnglat' ? lat : ds.lngLatToMeters(Float64Array.from(lat), true);
    const pts = upload(x, y);
    assert.equal(pts.selectRadiusMeters(180, 60, 10000, data)[0], 3);
    assert.equal(pts.selectRadiusMeters(0, 60, 60000, data)[0], 24);
    assert.throws(() => pts.selectRadiusMeters(0, 0, -1, data), /radius/);
    pts.free();
  }
});

test('radius in meters keeps poles stored as float32 offsets from a nonzero origin', () => {
  // 90 - (-85.3) rounds to float32 above 175.3, so the reconstructed latitude overshoots 90.
  for (const [pole, oy] of [[90, -85.3], [90, -45.1], [90, -0.3], [-90, 45.1]]) {
    const pts = upload([0, 0], [oy, pole]);
    assert.equal(pts.selectRadiusMeters(0, pole, 1_000_000)[0], 0b10, `${pole} from ${oy}`);
    pts.free();
  }
});

test('radius in meters matches the spherical law of cosines on random global points', () => {
  let seed = 7;
  const rand = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31);
  const n = 20_000;
  const lon = Float64Array.from({ length: n }, () => rand() * 360 - 180);
  const lat = Float64Array.from({ length: n }, () => rand() * 179.98 - 89.99);
  const rad = Math.PI / 180;
  for (const data of ['lnglat', 'mercator']) {
    const x = data === 'lnglat' ? lon : ds.lngLatToMeters(lon, false);
    const y = data === 'lnglat' ? lat : ds.lngLatToMeters(lat, true);
    const pts = upload(x, y, { dtype: 'float64' });
    for (const [a, b, r] of [[0, 0, 1e6], [179.8, 60, 3e5], [-179.9, -80, 2e6], [10, 89.8, 1e5], [0, -90, 1e6], [5, 40, 1.9e7]]) {
      const expected = Array.from(lon, (v, i) => {
        const dot = Math.sin(b * rad) * Math.sin(lat[i] * rad) + Math.cos(b * rad) * Math.cos(lat[i] * rad) * Math.cos((v - a) * rad);
        return Math.acos(Math.min(1, dot)) * 6371008.8 <= r ? 1 : 0;
      });
      assert.deepEqual(bits(pts.selectRadiusMeters(a, b, r, data), n), expected, `${data} ${a} ${b} ${r}`);
    }
    pts.free();
  }
});

test("points uploaded as 'lnglat' select like unprojected points", () => {
  // Stored as Web Mercator metres; meter circles and GeoJSON in degrees must hit the rows they
  // hit on the same points kept in degrees.
  let seed = 11;
  const rand = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31);
  const n = 20_000;
  const lon = Float64Array.from({ length: n }, () => rand() * 90 - 30);
  const lat = Float64Array.from({ length: n }, () => rand() * 89 - 10);
  const degrees = upload(lon, lat, { dtype: 'float64' });
  const projected = new ds.Points(n, undefined, false, 0, 'lnglat');
  // Stored as offsets from an origin in metres, as datashader-js uploads them.
  projected.originX = -3.3e6;
  projected.originY = -1.1e6;
  projected.setX(lon);
  projected.setY(lat);
  const feature = {
    type: 'Feature',
    geometry: {
      type: 'Polygon',
      coordinates: [[[0, 10], [50, 5], [40, 70], [-10, 60], [0, 10]], [[10, 20], [30, 25], [20, 50], [10, 20]]],
    },
  };
  const expected = degrees.selectGeometry(feature);
  assert.ok(bits(expected, n).reduce((a, b) => a + b) > 1000);
  assert.deepEqual(projected.selectGeometry(feature, undefined, false, 'lnglat'), expected);
  // Without rangeCoordinates the geometry is in the stored metres.
  assert.equal(bits(projected.selectGeometry(feature), n).reduce((a, b) => a + b), 0);
  for (const [a, b, r] of [[20, 40, 1e6], [0, 80, 5e5], [-30, -10, 2e6]]) {
    const circle = degrees.selectRadiusMeters(a, b, r);
    assert.deepEqual(projected.selectRadiusMeters(a, b, r), circle, `${a} ${b} ${r}`);
    // The stored metres are used whatever the caller says the points are.
    assert.deepEqual(projected.selectRadiusMeters(a, b, r, 'lnglat'), circle);
  }
  assert.throws(() => projected.selectGeometry(feature, undefined, false, 'wgs84'), /coordinates/);
  degrees.free();
  projected.free();
});

test('setX drops the index, errors are JS errors', () => {
  const { pts } = grid('float64');
  pts.buildIndex(16);
  pts.setX(new Float64Array(401).fill(1));
  assert.equal(pts.indexByteLength, 0);
  // Row 400 had a NaN x and now has x = 1, y = 0.
  assert.equal(bits(pts.selectBox(0, 2, 0, 0.5), 401).reduce((a, b) => a + b), 21);
  assert.throws(() => pts.selectRadius(0, 0, -1), /radius/);
  assert.throws(() => pts.selectPolygon([0, 0, 1]), /odd length/);
  assert.throws(() => pts.selectBox(0, 1, 0, 1, new Uint32Array(3)), /out has length 3/);
  assert.throws(() => pts.nearest(NaN, 0, 1), /finite/);
  pts.free();
});
