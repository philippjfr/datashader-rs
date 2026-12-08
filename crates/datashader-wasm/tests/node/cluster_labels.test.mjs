// Cluster labels for the built package: `node --test tests/node/`.
import assert from 'node:assert/strict';
import test from 'node:test';
import { ds, upload } from './load.mjs';

// Two blobs of category 0 and one of category 1, aggregated with count_cat.
function blobs() {
  const x = [];
  const y = [];
  const c = [];
  const add = (cx, cy, n, code) => {
    for (let i = 0; i < n; i++) {
      x.push(cx + ((i * 0.618) % 1) * 0.06 - 0.03);
      y.push(cy + ((i * 0.414) % 1) * 0.06 - 0.03);
      c.push(code);
    }
  };
  add(0.2, 0.2, 4000, 0);
  add(0.8, 0.7, 3000, 0);
  add(0.25, 0.8, 2000, 1);
  return upload(Float64Array.from(x), Float64Array.from(y), { categories: Int32Array.from(c), ncat: 2 });
}

test('labelAnchors finds one anchor per island, most rows first', () => {
  const pts = blobs();
  const counts = pts.aggregate('count_cat', 0, 1, 0, 1, 50, 40);
  const a = ds.labelAnchors(counts, 50, 40, 2, undefined, undefined, undefined, 1, 0.15, 0.1, 1, 0.2, 0.2, new Float64Array());
  assert.equal(a.length, 3 * 7);
  const rows = [0, 1, 2].map((i) => Array.from(a.subarray(i * 7, i * 7 + 7)));
  assert.deepEqual(rows.map((r) => [r[0], r[1], r[4]]), [[0, 0, 4000], [0, 0, 3000], [0, 1, 2000]]);
  // Grid coordinates: 50 x 40 cells over the unit square.
  assert.ok(Math.abs(rows[0][2] / 50 - 0.2) < 0.03 && Math.abs(rows[0][3] / 40 - 0.2) < 0.03, `${rows[0]}`);
  assert.ok(rows.every((r) => r[6] === -1));

  // Previous anchors are kept and reported.
  const prev = Float64Array.of(0, 1, rows[2][2] + 0.5, rows[2][3]);
  const b = ds.labelAnchors(counts, 50, 40, 2, undefined, undefined, undefined, 1, 0.15, 0.1, 1, 0.2, 0.2, prev);
  assert.equal(b[2 * 7 + 6], 0);
  assert.equal(b[2 * 7 + 2], rows[2][2] + 0.5);
  pts.free();
});

test('labelAnchors switches a group that fills the grid to its fine categories', () => {
  const pts = blobs();
  // Zoomed into the first blob, which covers about a third of the view.
  const counts = pts.aggregate('count_cat', 0.15, 0.25, 0.15, 0.25, 20, 20);
  // Every coarse-0 row is fine category 2.
  const fine = new Uint32Array(20 * 20 * 3);
  for (let cell = 0; cell < 400; cell++) fine[cell * 3 + 2] = counts[cell * 2];
  const parents = Int32Array.of(1, 1, 0);
  const a = ds.labelAnchors(counts, 20, 20, 2, fine, 3, parents, 1, 0.15, 0.1, 1, 0.2, 0.2, new Float64Array());
  assert.deepEqual([a[0], a[1]], [1, 2]);
  assert.throws(() => ds.labelAnchors(counts, 20, 20, 2, fine, 3, undefined, 1, 0.15, 0.1, 1, 0.2, 0.2, new Float64Array()));
  pts.free();
});

test('labelParents and placeLabels', () => {
  assert.deepEqual(ds.labelParents(Int32Array.of(0, 1, 1, 2), Int32Array.of(1, 0, 0, 1), 3, 3), Int32Array.of(1, 0, -1));
  // Three boxes on one anchor: centred, then offsets, never overlapping.
  const boxes = Float64Array.of(100, 100, 60, 14, -1, 100, 100, 60, 14, -1, 300, 50, 40, 14, 3);
  const p = ds.placeLabels(boxes, 400, 200, 3, 10, true);
  assert.equal(p.length % 4, 0);
  assert.deepEqual([p[0], p[1], p[2], p[3]], [0, 0, 100, 100]);
  assert.ok(p.length >= 8);
  // The third keeps its previous offset (right of the anchor).
  const third = p.length / 4 - 1;
  assert.deepEqual([p[third * 4], p[third * 4 + 1]], [2, 3]);
  assert.equal(ds.placeLabels(boxes, 400, 200, 3, 1, true).length, 4);
  assert.throws(() => ds.placeLabels(Float64Array.of(1, 2, 3), 10, 10, 1, 1, true));
});
