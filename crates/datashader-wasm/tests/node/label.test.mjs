// Live labeling for the built package: `node --test tests/node/`.
import assert from 'node:assert/strict';
import test from 'node:test';
import { ds, upload } from './load.mjs';

test('assignLabel writes the selected codes in place and count_cat shows them', () => {
  const n = 1000;
  const x = Float64Array.from({ length: n }, (_, i) => (i % 4) + 0.5);
  const y = new Float64Array(n).fill(0.5);
  const c = Int32Array.from({ length: n }, (_, i) => (i % 3) - 1);
  const pts = upload(x, y, { categories: c, ncat: 4 });
  const rows = Array.from({ length: n }, (_, i) => i).filter((i) => i % 5 === 0 || (i > 300 && i < 420));
  const sel = ds.Selection.fromIndices(n, rows);

  const want = Int32Array.from(c);
  let changed = 0;
  for (const i of rows) {
    changed += want[i] !== 3;
    want[i] = 3;
  }
  assert.equal(pts.assignLabel(sel, 3), changed);
  assert.deepEqual(pts.categories(), want);
  assert.equal(pts.assignLabel(sel, 3), 0);

  const counts = pts.aggregate('count_cat', 0, 4, 0, 1, 4, 1);
  const sum = [0, 0, 0, 0];
  for (let i = 0; i < counts.length; i++) sum[i % 4] += counts[i];
  assert.equal(sum[3], rows.length);

  // -1 unlabels: the rows leave count_cat.
  pts.assignLabel(sel, -1);
  const after = pts.aggregate('count_cat', 0, 4, 0, 1, 4, 1);
  assert.equal(after.filter((_, i) => i % 4 === 3).reduce((a, b) => a + b), 0);

  assert.throws(() => pts.assignLabel(ds.Selection.full(n + 1), 1), /length|rows/);
  const plain = upload(x, y);
  assert.throws(() => plain.assignLabel(sel, 1), /categories/);
  sel.free();
});
