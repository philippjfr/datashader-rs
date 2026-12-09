// Cluster labels through datashader-js with the inline WASM module, on aggregates from the JS
// CPU and WASM backends.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import * as ds from '../../src/datashader.js';
import '../../src/wasm_inline.js';

function islands() {
  const x = [];
  const y = [];
  const c = [];
  const add = (cx, cy, n, code) => {
    for (let i = 0; i < n; i++) {
      x.push(cx + ((i * 0.618) % 1) * 2 - 1);
      y.push(cy + ((i * 0.414) % 1) * 2 - 1);
      c.push(code);
    }
  };
  add(10, 10, 3000, 0);
  add(40, 30, 2000, 0);
  add(15, 35, 2500, 1);
  return { x: Float64Array.from(x), y: Float64Array.from(y), c: Int32Array.from(c) };
}

for (const backend of ['cpu', 'wasm']) {
  test(`labelAnchors on a ${backend} aggregate: data coordinates, islands and previous`, async () => {
    const { x, y, c } = islands();
    const pts = await ds.upload(x, y, null, { backend, categories: c, ncat: 2 });
    const canvas = new ds.Canvas({ width: 50, height: 40, xRange: [0, 50], yRange: [0, 40], backend });
    const agg = await canvas.points(pts, null, { agg: 'count_cat' });
    const a = await ds.labelAnchors(agg);
    assert.deepEqual(a.map((l) => [l.category, l.count]), [[0, 3000], [1, 2500], [0, 2000]]);
    for (const [l, [ex, ey]] of a.map((l, i) => [l, [[10, 10], [15, 35], [40, 30]][i]])) {
      assert.ok(Math.abs(l.x - ex) < 1.5 && Math.abs(l.y - ey) < 1.5, `${JSON.stringify(l)}`);
    }
    // Panned by a cell: the anchors stay at the same data coordinates.
    const panned = new ds.Canvas({ width: 50, height: 40, xRange: [1, 51], yRange: [0, 40], backend });
    const b = await ds.labelAnchors(await panned.points(pts, null, { agg: 'count_cat' }), { previous: a });
    assert.deepEqual(b.map((l) => [l.x, l.y]), a.map((l) => [l.x, l.y]));
    assert.deepEqual(b.map((l) => l.previous), [0, 1, 2]);
    await assert.rejects(ds.labelAnchors(await canvas.points(pts, null, { agg: 'count' })), /count_cat/);
    pts.destroy();
  });
}

test('labelParents and placeLabels', async () => {
  assert.deepEqual(await ds.labelParents([0, 0, 1], new Int16Array([1, 1, 0]), 2, 3), Int32Array.of(1, 0, -1));
  const boxes = [
    { x: 50, y: 50, width: 40, height: 12 },
    { x: 52, y: 50, width: 40, height: 12 },
  ];
  const p = await ds.placeLabels(boxes, { width: 200, height: 100 });
  assert.equal(p.length, 2);
  assert.deepEqual(p[0], { index: 0, offset: 0, x: 50, y: 50 });
  assert.notEqual(p[1].offset, 0);
});
