// Tracks against tests/fixtures/parity/tracks.json (datashader and shapely oracles).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { ds } from './load.mjs';

const cases = JSON.parse(
  readFileSync(new URL('../../../../tests/fixtures/parity/tracks.json', import.meta.url), 'utf8'),
);
const num = (a) => Float64Array.from(a, (v) => (v === null ? NaN : v));

function build(c) {
  let ids;
  let labels = null;
  if (c.id.every((v) => Number.isInteger(v))) {
    ids = BigInt64Array.from(c.id, BigInt);
  } else {
    labels = [];
    ids = Int32Array.from(c.id, (v) => {
      if (v === null) return -1;
      let i = labels.indexOf(v);
      if (i < 0) i = labels.push(v) - 1;
      return i;
    });
  }
  let times;
  if (c.t !== null) times = c.t.every((v) => Number.isInteger(v)) ? BigInt64Array.from(c.t, BigInt) : num(c.t);
  const tr = new ds.Tracks(num(c.x), num(c.y), ids, times, c.max_gap ?? undefined, c.max_jump ?? undefined, c.coordinates);
  tr.setValues(num(c.v));
  tr.setCategories(Int32Array.from(c.c), c.ncat);
  const idOf = (v) => (labels ? labels[Number(v)] : Number(v));
  return { tr, idOf };
}

for (const c of cases) {
  test(`tracks ${c.name}`, () => {
    const { tr, idOf } = build(c);
    assert.deepEqual(Array.from(tr.ids, idOf), c.ids);
    assert.equal(tr.numParts, c.parts.flat().length);
    c.rows.forEach((rows, t) => assert.deepEqual(Array.from(tr.rowsOf(t)), rows));
    const view = [c.x_range[0], c.x_range[1], c.y_range[0], c.y_range[1], c.width, c.height];
    for (const [agg, want] of Object.entries(c.expected)) {
      let got;
      if (agg === 'count_cat') got = tr.countCat(...view);
      else if (agg === 'any') got = Array.from(tr.aggregate('count', ...view), (v) => v > 0);
      else got = tr.aggregateF64(agg, ...view);
      assert.equal(got.length, want.length, agg);
      for (let i = 0; i < want.length; i++) {
        const w = want[i] === null ? NaN : Number(want[i]);
        const g = Number(got[i]);
        assert.ok(Object.is(g, w) || g === w, `${c.name} ${agg} cell ${i}: ${g} != ${w}`);
      }
    }
    for (const r of c.selections) {
      let sel;
      if (r.type === 'box') sel = tr.selectBox(r.x_range[0], r.x_range[1], r.y_range[0], r.y_range[1]);
      else if (r.type === 'polygon') sel = tr.selectPolygon(r.polygon.flat());
      else if (r.type === 'circle') sel = tr.selectRadius(r.x, r.y, r.r);
      else sel = tr.expand(ds.Selection.fromIndices(c.x.length, Uint32Array.from(r.rows)));
      const got = Array.from(tr.selectedIds(sel), idOf).map(String).sort();
      assert.deepEqual(got, r.ids.map(String).sort(), `${c.name} ${r.type}`);
      const rows = tr.rows(sel);
      const want = new Set(Array.from(sel.toIndices()).flatMap((t) => c.rows[t]));
      assert.equal(rows.count(), want.size);
      for (const row of want) assert.ok(rows.get(row));
      // Highlighting the selection draws only its tracks.
      const all = tr.aggregate('count', ...view);
      const only = tr.aggregateSelected(sel, 'count', ...view);
      for (let i = 0; i < all.length; i++) assert.ok(only[i] <= all[i]);
      sel.free();
      rows.free();
    }
    tr.free();
  });
}

test('tracks summary and nearest', () => {
  const tr = new ds.Tracks([0, 3, 3, 10, 10], [0, 0, 4, 0, 5], [1, 1, 1, 2, 2], [0, 1, 2, 0, 1]);
  const s = tr.summary(0);
  assert.equal(s.id, 1n);
  assert.equal(s.points, 3);
  assert.equal(s.length, 7);
  assert.equal(tr.nearest(9, 2, 1.5), 1);
  assert.equal(tr.nearest(20, 20, 1), -1);
  assert.throws(() => new ds.Tracks([0], [0, 1], [1]));
  assert.throws(() => new ds.Tracks([0], [0], [1], undefined, -1));
});

test('tracks take BigInt ids in Arrays', () => {
  const big = 2n ** 60n + 1n;
  const tr = new ds.Tracks([0, 1, 2, 3], [0, 0, 1, 1], [1, 1n, big, big]);
  assert.equal(tr.count, 2);
  const sel = tr.withIds([1n, big]);
  assert.deepEqual(Array.from(tr.selectedIds(sel)), [1n, big]);
  sel.free();
  const one = tr.withIds([1]);
  assert.deepEqual(Array.from(tr.selectedIds(one)), [1n]);
  one.free();
  assert.throws(() => tr.withIds([1.5]), /integers/);
  assert.throws(() => tr.withIds([2n ** 64n]), /64 bits/);
  tr.free();
});
