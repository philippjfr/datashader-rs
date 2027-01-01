// The shared parity suite (tests/fixtures/parity) on the CPU backend in Node, for src/ and the
// bundles. The browser suite (test_parity_suite.py) runs the same cases on WebGPU and WASM.
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { test } from 'node:test';

import { compare, loadSuite } from '../../../../tests/fixtures/parity/parity.mjs';

const root = new URL('../../../../tests/fixtures/parity/', import.meta.url);
const suite = await loadSuite((f) => {
  const b = readFileSync(new URL(f, root));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
});

const entries = ['../../src/datashader.js', '../../dist/datashader.mjs', '../../dist/datashader.min.mjs'];

for (const entry of entries) {
  const url = new URL(entry, import.meta.url);
  test(`${entry}: parity suite on the CPU backend`, { skip: !existsSync(url) && 'not built' }, async () => {
    const ds = await import(url);
    const resident = {};
    const failures = [];
    for (const c of suite.cases) {
      const d = suite.datasets[c.dataset];
      resident[c.dataset] ??= await ds.upload(d.x, d.y, d.values, {
        backend: 'cpu',
        categories: d.categories,
        ncat: d.ncat,
      });
      const canvas = new ds.Canvas({ width: c.width, height: c.height, xRange: c.x_range, yRange: c.y_range, backend: 'cpu' });
      const agg = await canvas.points(resident[c.dataset], null, { agg: c.agg });
      const err = compare(c, 'float32', agg.data, await suite.expected(c, 'float32'));
      if (err) failures.push(err);
    }
    assert.deepEqual(failures, []);
  });
}

const geo = await loadSuite((f) => {
  const b = readFileSync(new URL(f, root));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}, 'geo/manifest.json');

for (const entry of entries) {
  const url = new URL(entry, import.meta.url);
  test(`${entry}: geo parity suite on the CPU backend`, { skip: !existsSync(url) && 'not built' }, async () => {
    const ds = await import(url);
    const resident = {};
    const failures = [];
    for (const c of geo.cases) {
      const d = geo.datasets[c.dataset];
      resident[c.dataset] ??= await ds.upload(d.x, d.y, d.values, { backend: 'cpu', coordinates: 'lnglat' });
      const canvas = new ds.Canvas({
        width: c.width,
        height: c.height,
        xRange: c.x_range,
        yRange: c.y_range,
        rangeCoordinates: c.range_coordinates,
        backend: 'cpu',
      });
      const agg = await canvas.points(resident[c.dataset], null, { agg: c.agg });
      const err = compare(c, 'float64', agg.data, await geo.expected(c, 'float64'));
      if (err) failures.push(err);
    }
    assert.equal(geo.cases.length, 27);
    assert.deepEqual(failures, []);
  });
}
