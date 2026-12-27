// RowOrder tests for the built package: `node --test tests/node/`.
import assert from 'node:assert/strict';
import test from 'node:test';
import { ds, lcg, upload } from './load.mjs';

function points(n) {
  const rand = lcg(12345);
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = 1e4 + rand() * 10;
    y[i] = rand() * rand() * 10;
  }
  x[7] = NaN;
  return { x, y };
}

const lasso = [1e4 + 2, 1, 1e4 + 8, 2, 1e4 + 7, 6, 1e4 + 3, 5];

for (const dtype of ['float32', 'float64']) {
  test(`morton row order maps selections both ways (${dtype})`, () => {
    const n = 100_000;
    const { x, y } = points(n);
    const pts = upload(x, y, { dtype });
    const order = pts.rowOrder();
    assert.equal(order.length, n);
    const perm = order.order();
    assert.deepEqual([...perm].sort((a, b) => a - b), Array.from({ length: n }, (_, i) => i));
    assert.equal(perm[n - 1], 7);
    const inv = order.inverse();
    assert.ok(perm.every((j, i) => inv[j] === i));

    const xs = order.apply(x);
    const ys = order.apply(y);
    assert.ok(xs instanceof Float64Array);
    assert.equal(xs.length, n);
    assert.ok(xs.every((v, i) => Object.is(v, x[perm[i]])));
    const f32 = order.apply(new Float32Array(x));
    assert.ok(f32 instanceof Float32Array);
    assert.equal(f32.length, n);
    assert.ok(f32.every((v, i) => Object.is(v, Math.fround(x[perm[i]]))));

    const sorted = upload(xs, ys, { dtype });
    const words = (p) => ds.Selection.fromWords(n, p.selectPolygon(lasso));
    const a = words(pts);
    const b = words(sorted);
    assert.ok(a.count() > 10_000);
    assert.ok(order.toOriginal(b).equals(a));
    assert.ok(order.toSorted(a).equals(b));
    assert.ok(b.encode().length * 5 < a.encode().length);
  });
}

test('fromOrder validates and apply checks types and lengths', () => {
  const order = ds.RowOrder.fromOrder([2, 0, 1]);
  assert.deepEqual([...order.apply(new Int32Array([5, 6, 7]))], [7, 5, 6]);
  assert.deepEqual([...order.apply(new Uint8Array([5, 6, 7]))], [7, 5, 6]);
  assert.throws(() => ds.RowOrder.fromOrder([0, 0]), /not a permutation/);
  assert.throws(() => order.apply([1, 2, 3]), /must be a Float32Array/);
  assert.throws(() => order.apply(new Float64Array(4)), /values/);
  assert.throws(() => order.toOriginal(new ds.Selection(4)), /selection/);
});
