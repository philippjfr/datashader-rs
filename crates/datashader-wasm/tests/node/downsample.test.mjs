import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ds } from './load.mjs';

function baseSeries() {
  const n = 500;
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  let acc = 0;
  for (let i = 0; i < n; i++) {
    acc += 0.5 + ((i * 7919) % 100) * 0.01;
    x[i] = acc;
    y[i] = Math.sin(i * 0.037) + 0.5 * Math.cos(i * 0.213) + ((i * 37) % 97) * 0.01;
  }
  return { x, y };
}

function skewedSeries() {
  const n = 300;
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = i < 200 ? i * 0.05 : 10.0 + (i - 199) * 1.9;
    y[i] = Math.sin(i * 0.13) + 0.4 * Math.cos(i * 0.47);
  }
  return { x, y };
}

test('downsampleF64 and downsampleF32 match HoloViews and tsdownsample golden outputs', () => {
  const { x, y } = baseSeries();
  const x32 = Float32Array.from(x);
  const y32 = Float32Array.from(y);

  assert.deepEqual(
    Array.from(ds.downsampleF64('lttb', x, y, 20)),
    [0, 26, 42, 60, 105, 115, 139, 178, 194, 233, 252, 278, 312, 351, 385, 396, 416, 459, 485, 499],
  );
  assert.deepEqual(
    Array.from(ds.downsampleF64('lttb', undefined, y, 20)),
    [0, 26, 42, 60, 105, 115, 139, 178, 194, 233, 252, 278, 312, 351, 385, 396, 416, 459, 485, 499],
  );
  assert.deepEqual(
    Array.from(ds.downsampleF64('minmax', x, y, 20)),
    [16, 31, 55, 97, 134, 149, 160, 199, 207, 247, 262, 278, 312, 348, 385, 396, 414, 430, 459, 498],
  );
  assert.deepEqual(
    Array.from(ds.downsampleF64('m4', x, y, 24)),
    [0, 31, 74, 82, 83, 89, 134, 166, 167, 168, 207, 249, 250, 262, 312, 332, 333, 336, 385, 416, 417, 419, 459, 499],
  );
  assert.deepEqual(
    Array.from(ds.downsampleF64('minmax-lttb', x, y, 20, undefined, undefined, true, 4)),
    [0, 16, 31, 55, 105, 115, 139, 178, 207, 223, 262, 278, 325, 336, 359, 411, 430, 459, 469, 499],
  );
  assert.deepEqual(
    Array.from(ds.downsampleF32('minmax-lttb', x32, y32, 20, undefined, undefined, true, 4)),
    [0, 16, 31, 55, 105, 115, 139, 178, 207, 223, 262, 278, 325, 336, 359, 411, 430, 459, 469, 499],
  );

  const sk = skewedSeries();
  assert.deepEqual(
    Array.from(ds.downsampleF64('lttb', sk.x, sk.y, 16)),
    [0, 13, 34, 54, 85, 106, 127, 148, 160, 181, 201, 233, 254, 274, 294, 299],
  );
  assert.deepEqual(
    Array.from(ds.downsampleF64('minmax', sk.x, sk.y, 16)),
    [13, 181, 213, 220, 227, 233, 234, 242, 247, 254, 260, 272, 275, 281, 286, 295],
  );
  assert.deepEqual(
    Array.from(ds.downsampleF64('m4', sk.x, sk.y, 20)),
    [0, 13, 181, 214, 215, 215, 233, 235, 236, 236, 254, 256, 257, 257, 275, 277, 278, 278, 295, 299],
  );
  assert.deepEqual(
    Array.from(ds.downsampleF64('minmax-lttb', sk.x, sk.y, 16, undefined, undefined, true, 4)),
    [0, 181, 201, 214, 220, 227, 233, 240, 252, 255, 262, 275, 281, 288, 294, 299],
  );
});

test('downsampleF64 minmax-lttb matches tsdownsample on offset data', () => {
  // tsdownsample 0.1.5.1 goldens; an expanded triangle area cancels for epoch-scale x.
  const cases = [
    [13, (i) => 1e5 + Math.sin(i), 4, [0, 5, 8, 12]],
    [
      400,
      (i) => 1e5 + Math.sin(0.37 * i) + 0.5 * Math.sin(0.051 * i),
      20,
      [0, 4, 38, 47, 72, 98, 123, 131, 157, 183, 208, 233, 242, 267, 293, 318, 329, 369, 378, 399],
    ],
  ];
  for (const [n, f, nOut, expected] of cases) {
    const x = Float64Array.from({ length: n }, (_, i) => 1.7e12 + i);
    const y = Float64Array.from({ length: n }, (_, i) => f(i));
    for (const parallel of [false, true]) {
      assert.deepEqual(
        Array.from(ds.downsampleF64('minmax-lttb', x, y, nOut, undefined, undefined, parallel, 4)),
        expected,
      );
      assert.deepEqual(
        Array.from(ds.downsampleF64('minmax-lttb', undefined, y, nOut, undefined, undefined, parallel, 4)),
        expected,
      );
    }
  }
});

test('downsample edge cases, gaps, xRange and errors', () => {
  const n = 200;
  const x = Float64Array.from({ length: n }, (_, i) => i * 10);
  const y = Float64Array.from({ length: n }, (_, i) => Math.sin(i * 0.1));

  // Empty, nOut >= n, nOut < 3
  assert.equal(ds.downsampleF64('lttb', new Float64Array(0), new Float64Array(0), 10).length, 0);
  assert.deepEqual(Array.from(ds.downsampleF64('lttb', x.subarray(0, 5), y.subarray(0, 5), 10)), [0, 1, 2, 3, 4]);
  assert.deepEqual(Array.from(ds.downsampleF64('lttb', x, y, 1)), [0]);
  assert.deepEqual(Array.from(ds.downsampleF64('lttb', x, y, 2)), [0, n - 1]);

  // All NaN
  const allNan = new Float64Array(n).fill(NaN);
  assert.equal(ds.downsampleF64('lttb', x, allNan, 20).length, 0);

  // Gaps
  const yg = y.slice();
  yg.fill(NaN, 80, 100);
  for (const alg of ['lttb', 'minmax', 'm4', 'minmax-lttb']) {
    const out = Array.from(ds.downsampleF64(alg, x, yg, 30));
    assert.ok(out.length > 0 && out.length <= 30);
    const nans = out.filter((i) => Number.isNaN(yg[i]));
    assert.deepEqual(nans, [80], `${alg} gap separator`);
  }

  // xRange with and without neighbors
  const withN = Array.from(ds.downsampleF64('lttb', x, y, 15, 205, 595, true));
  assert.equal(withN[0], 20);
  assert.equal(withN[withN.length - 1], 60);
  const withoutN = Array.from(ds.downsampleF64('lttb', x, y, 15, 205, 595, false));
  assert.equal(withoutN[0], 21);
  assert.equal(withoutN[withoutN.length - 1], 59);

  // Unsorted x throws
  assert.throws(() => ds.downsampleF64('lttb', Float64Array.of(0, 2, 1, 3), Float64Array.of(1, 2, 3, 4), 3), /sorted/);
  assert.throws(() => ds.downsampleF64('lttb', x, y, 0), /positive/);
});

test('mixed-precision exports follow each array dtype', () => {
  // MinMax bins in x precision: Python and tsdownsample select [0, 2, 3, 4] here.
  const x = Float32Array.of(1, 1.1, 1.2, 1.3, 1.4);
  const y = Float64Array.of(0, 1, 2, 3, 4);
  assert.deepEqual(Array.from(ds.downsampleX32Y64('minmax', x, y, 4)), [0, 2, 3, 4]);
  assert.deepEqual(Array.from(ds.downsampleF64('minmax', Float64Array.from(x), y, 4)), [0, 1, 2, 4]);
  // LTTB goldens from HoloViews' NumPy `_lttb` with the original dtypes.
  assert.deepEqual(
    Array.from(
      ds.downsampleX32Y64(
        'lttb',
        Float32Array.of(4000001, 4000003, 4000006, 4000009, 4000012, 4000014, 4000017, 4000018, 4000021, 4000023),
        Float64Array.of(0.438, 0.199, -0.675, -1.392, -0.226, -0.875, 1.001, 0.144, 0.782, 0.135),
        5,
      ),
    ),
    [0, 2, 3, 6, 9],
  );
  assert.deepEqual(
    Array.from(
      ds.downsampleX64Y32(
        'lttb',
        Float64Array.of(4000002, 4000003, 4000004, 4000005, 4000006, 4000007),
        Float32Array.of(-1.436, -1.777, -1.621, -0.551, 1.03, 0.174),
        5,
      ),
    ),
    [0, 1, 2, 3, 5],
  );
  const xf = Float32Array.from({ length: 6 }, (_, i) => 1e7 + i);
  const yf = Float32Array.from({ length: 6 }, (_, i) => Math.sin(i));
  assert.deepEqual(Array.from(ds.downsampleF32('lttb', xf, yf, 4)), [0, 2, 3, 5]);
});

test('tight gap budgets keep two points per kept run', () => {
  const n = 1200;
  const x = Float64Array.from({ length: n }, (_, i) => i);
  const y = Float64Array.from({ length: n }, (_, i) => (i % 100 === 99 ? NaN : Math.sin(i)));
  for (const alg of ['lttb', 'minmax', 'm4', 'minmax-lttb']) {
    const idx = Array.from(ds.downsampleF64(alg, x, y, 20));
    assert.equal(idx.length, 20, alg);
    let segs = 0;
    for (let k = 1; k < idx.length; k++) {
      if (!Number.isNaN(y[idx[k - 1]]) && !Number.isNaN(y[idx[k]])) {
        assert.ok(idx[k] - idx[k - 1] < 100 && Math.floor(idx[k - 1] / 100) === Math.floor(idx[k] / 100), alg);
        segs++;
      }
    }
    assert.equal(segs, 7, alg);
  }
});
