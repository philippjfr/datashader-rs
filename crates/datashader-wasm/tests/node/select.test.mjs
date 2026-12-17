// Selection API tests for the built package: `node --test tests/node/`.
import assert from 'node:assert/strict';
import test from 'node:test';
import { upload } from './load.mjs';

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
