// The shared parity suite (tests/fixtures/parity) on datashader-wasm: float32 points against
// the float32-offset expectations, float64 points (both output widths) against the float64 ones.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { upload } from './load.mjs';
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
