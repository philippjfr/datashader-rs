import assert from 'node:assert/strict';
import { after, test } from 'node:test';

import * as ds from '../../src/datashader.js';
import '../../src/wasm_inline.js';
import { registerWorkerBackend, terminateWorkers } from '../../src/worker.js';

registerWorkerBackend({ workers: 2 });
after(() => terminateWorkers());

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

const GOLDEN = [
  ['lttb', 20, [0, 26, 42, 60, 105, 115, 139, 178, 194, 233, 252, 278, 312, 351, 385, 396, 416, 459, 485, 499]],
  ['minmax', 20, [16, 31, 55, 97, 134, 149, 160, 199, 207, 247, 262, 278, 312, 348, 385, 396, 414, 430, 459, 498]],
  ['m4', 24, [0, 31, 74, 82, 83, 89, 134, 166, 167, 168, 207, 249, 250, 262, 312, 332, 333, 336, 385, 416, 417, 419, 459, 499]],
  ['minmax-lttb', 20, [0, 16, 31, 55, 105, 115, 139, 178, 207, 223, 262, 278, 325, 336, 359, 411, 430, 459, 469, 499]],
];

const SKEWED_GOLDEN = [
  ['lttb', 16, [0, 13, 34, 54, 85, 106, 127, 148, 160, 181, 201, 233, 254, 274, 294, 299]],
  ['minmax', 16, [13, 181, 213, 220, 227, 233, 234, 242, 247, 254, 260, 272, 275, 281, 286, 295]],
  ['m4', 20, [0, 13, 181, 214, 215, 215, 233, 235, 236, 236, 254, 256, 257, 257, 275, 277, 278, 278, 295, 299]],
  ['minmax-lttb', 16, [0, 181, 201, 214, 220, 227, 233, 240, 252, 255, 262, 275, 281, 288, 294, 299]],
];

// tsdownsample 0.1.5.1 MinMaxLTTB (minmaxRatio 4) on epoch-scale x and offset y, where an
// expanded triangle area cancels and picks other rows.
const OFFSET_GOLDEN = [
  [13, (i) => 1e5 + Math.sin(i), 4, [0, 5, 8, 12]],
  [
    400,
    (i) => 1e5 + Math.sin(0.37 * i) + 0.5 * Math.sin(0.051 * i),
    20,
    [0, 4, 38, 47, 72, 98, 123, 131, 157, 183, 208, 233, 242, 267, 293, 318, 329, 369, 378, 399],
  ],
];

test('downsample: holes in sparse arrays are NaN gaps on every backend', async () => {
  const y = [0, 1, 2, , 4, 5, 6];
  const yNaN = [0, 1, 2, NaN, 4, 5, 6];
  for (const algorithm of ['lttb', 'minmax', 'm4', 'minmax-lttb']) {
    const want = Array.from(await ds.downsample(null, yNaN, 5, { algorithm, backend: 'wasm' }));
    for (const backend of ['cpu', 'wasm', 'worker', 'auto']) {
      const got = Array.from(await ds.downsample(null, y, 5, { algorithm, backend }));
      assert.deepEqual(got, want, `${backend} ${algorithm}`);
    }
  }
  assert.deepEqual(Array.from(await ds.downsample(null, y, 5, { algorithm: 'minmax', backend: 'cpu' })), [0, 2, 3, 4, 6]);
});

for (const backend of ['cpu', 'wasm', 'worker', 'auto']) {
  test(`downsample (${backend}): minmax-lttb offset-data goldens`, async () => {
    for (const [n, f, nOut, expected] of OFFSET_GOLDEN) {
      const x = Float64Array.from({ length: n }, (_, i) => 1.7e12 + i);
      const y = Float64Array.from({ length: n }, (_, i) => f(i));
      const opts = { algorithm: 'minmax-lttb', minmaxRatio: 4, backend };
      assert.deepEqual(Array.from(await ds.downsample(x, y, nOut, opts)), expected, `${backend} n=${n}`);
      assert.deepEqual(Array.from(await ds.downsample(null, y, nOut, opts)), expected, `${backend} n=${n} implicit`);
    }
  });
}

for (const backend of ['cpu', 'wasm', 'worker', 'auto']) {
  test(`downsample (${backend}): golden parity, f32/f64, implicit x`, async () => {
    const { x, y } = baseSeries();
    const x32 = Float32Array.from(x);
    const y32 = Float32Array.from(y);
    for (const [algorithm, nOut, expected] of GOLDEN) {
      const got = await ds.downsample(x, y, nOut, { algorithm, backend });
      assert.ok(got instanceof Uint32Array);
      assert.deepEqual(Array.from(got), expected, `${backend} ${algorithm} f64`);

      const got32 = await ds.downsample(x32, y32, nOut, { algorithm, backend });
      assert.deepEqual(Array.from(got32), expected, `${backend} ${algorithm} f32`);
    }

    const sk = skewedSeries();
    for (const [algorithm, nOut, expected] of SKEWED_GOLDEN) {
      const got = await ds.downsample(sk.x, sk.y, nOut, { algorithm, backend });
      assert.deepEqual(Array.from(got), expected, `${backend} skewed ${algorithm}`);
    }

    // Implicit x = null agrees across all backends.
    const refImp = await ds.downsample(null, y, 20, { algorithm: 'minmax-lttb', backend: 'cpu' });
    const gotImp = await ds.downsample(null, y, 20, { algorithm: 'minmax-lttb', backend });
    assert.deepEqual(Array.from(gotImp), Array.from(refImp), `${backend} implicit x`);
  });

  test(`downsample (${backend}): edge cases, gaps, xRange and errors`, async () => {
    const n = 200;
    const x = Float64Array.from({ length: n }, (_, i) => i * 10);
    const y = Float64Array.from({ length: n }, (_, i) => Math.sin(i * 0.1));

    // Empty, nOut >= n, nOut < 3
    assert.equal((await ds.downsample(new Float64Array(0), new Float64Array(0), 10, { backend })).length, 0);
    assert.deepEqual(
      Array.from(await ds.downsample(x.subarray(0, 5), y.subarray(0, 5), 10, { backend })),
      [0, 1, 2, 3, 4],
    );
    assert.deepEqual(Array.from(await ds.downsample(x, y, 1, { backend })), [0]);
    assert.deepEqual(Array.from(await ds.downsample(x, y, 2, { backend })), [0, n - 1]);

    // All NaN
    assert.equal((await ds.downsample(x, new Float64Array(n).fill(NaN), 20, { backend })).length, 0);

    // Interior gaps: CPU, WASM and worker agree exactly.
    const yg = y.slice();
    yg.fill(NaN, 0, 5);
    yg.fill(NaN, 70, 90);
    yg.fill(NaN, 195, 200);
    for (const algorithm of ['lttb', 'minmax', 'm4', 'minmax-lttb']) {
      const ref = await ds.downsample(x, yg, 30, { algorithm, backend: 'cpu' });
      const got = await ds.downsample(x, yg, 30, { algorithm, backend });
      assert.deepEqual(Array.from(got), Array.from(ref), `${backend} gaps ${algorithm}`);
      const nans = Array.from(got).filter((i) => Number.isNaN(yg[i]));
      assert.deepEqual(nans, [70], `${backend} gap separator ${algorithm}`);
    }

    // xRange with and without neighbors
    const withN = Array.from(await ds.downsample(x, y, 15, { xRange: [205, 595], neighbors: true, backend }));
    assert.equal(withN[0], 20);
    assert.equal(withN[withN.length - 1], 60);
    const withoutN = Array.from(await ds.downsample(x, y, 15, { xRange: [205, 595], neighbors: false, backend }));
    assert.equal(withoutN[0], 21);
    assert.equal(withoutN[withoutN.length - 1], 59);

    // Unsorted x and invalid options reject, including out-of-window inversions (Finding 7).
    await assert.rejects(
      ds.downsample(Float64Array.of(0, 2, 1, 3), Float64Array.of(1, 2, 3, 4), 3, { backend }),
      /sorted/,
    );
    const badX = Float64Array.from({ length: 20 }, (_, i) => i);
    badX[2] = 15;
    await assert.rejects(
      ds.downsample(badX, badX, 10, { xRange: [14, 16], backend }),
      /sorted/,
    );
    await assert.rejects(ds.downsample(x, y, 0, { backend }), /integer|positive/);
    // Finding 12: consistent option validation across CPU, WASM and worker.
    await assert.rejects(
      ds.downsample(Float64Array.of(0, 1, 2), Float64Array.of(0, 1, 2), 2 ** 32, { backend }),
      /integer/,
    );
    await assert.rejects(
      ds.downsample(Float64Array.of(0, 1, 2, 3), Float64Array.of(0, 1, 2, 3), 3, {
        algorithm: 'lttb',
        minmaxRatio: 1.5,
        backend,
      }),
      /integer/,
    );
    await assert.rejects(
      ds.downsample(Float64Array.of(0, 1, 2, 3), Float64Array.of(0, 1, 2, 3), 3, {
        algorithm: 'lttb',
        minmaxRatio: 0,
        backend,
      }),
      /integer|positive/,
    );

    // Finding 11: collinear LTTB, f32 bin precision, and x=i**4 MinMaxLTTB golden parity.
    const x8 = Float64Array.from({ length: 8 }, (_, i) => i);
    const y8 = Float64Array.from({ length: 8 }, (_, i) => i * 0.1);
    assert.deepEqual(
      Array.from(await ds.downsample(x8, y8, 4, { algorithm: 'lttb', backend })),
      [0, 3, 4, 7],
      `${backend} collinear lttb`,
    );
    const x9f = Float32Array.from({ length: 9 }, (_, i) => i * 0.1);
    const y9f = Float32Array.from({ length: 9 }, (_, i) => Math.sin(i));
    assert.deepEqual(
      Array.from(await ds.downsample(x9f, y9f, 8, { algorithm: 'minmax', backend })),
      [0, 2, 3, 4, 5, 6, 7, 8],
      `${backend} f32 minmax (9, 8)`,
    );
    const x17f = Float32Array.from({ length: 17 }, (_, i) => i * 0.1);
    const y17f = Float32Array.from({ length: 17 }, (_, i) => Math.sin(i));
    assert.deepEqual(
      Array.from(await ds.downsample(x17f, y17f, 16, { algorithm: 'm4', backend })),
      [0, 2, 4, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
      `${backend} f32 m4 (17, 16)`,
    );
    const x41 = Float64Array.from({ length: 41 }, (_, i) => i ** 4);
    const y41 = Float64Array.from({ length: 41 }, (_, i) => Math.sin(i));
    assert.deepEqual(
      Array.from(await ds.downsample(x41, y41, 8, { algorithm: 'minmax-lttb', backend })),
      [0, 20, 23, 27, 30, 33, 36, 40],
      `${backend} minmax-lttb i**4`,
    );

    // Finding 3: rounded-tail interior NaN and inf/-inf without panicking.
    const yTail = Float64Array.from({ length: 17 }, (_, i) => (i === 15 ? NaN : i));
    const tailGot = Array.from(await ds.downsample(null, yTail, 13, { algorithm: 'lttb', backend }));
    const tailRef = Array.from(await ds.downsample(null, yTail, 13, { algorithm: 'lttb', backend: 'cpu' }));
    assert.ok(tailGot.includes(15), `${backend} must keep row 15 NaN break, got ${tailGot}`);
    assert.deepEqual(tailGot, tailRef, `${backend} rounded-tail NaN matches cpu`);

    const yInf = Float64Array.of(0, 1, 2, Infinity, -Infinity, 0);
    assert.deepEqual(
      Array.from(await ds.downsample(null, yInf, 4, { algorithm: 'lttb', backend })),
      [0, 1, 3, 5],
      `${backend} inf/-inf lttb`,
    );

    // Cancellation and ties agree across CPU, WASM and worker (HoloViews' NumPy `_lttb` gives [0, 4, 5, 9]).
    const yCancel = Float64Array.of(0, 0, 0, 0, 0, 1e16, 1, -1e16, 1, 0);
    assert.deepEqual(
      Array.from(await ds.downsample(null, yCancel, 4, { algorithm: 'lttb', backend })),
      [0, 4, 5, 9],
      `${backend} cancellation parity`,
    );
    const yTie = Float64Array.of(0, 1, 1, 1, 1, 1, 0, 1, 1, 0);
    const tieRef = Array.from(await ds.downsample(null, yTie, 5, { algorithm: 'lttb', backend: 'cpu' }));
    assert.deepEqual(
      Array.from(await ds.downsample(null, yTie, 5, { algorithm: 'lttb', backend })),
      tieRef,
      `${backend} tie parity`,
    );

    // Finding 6: boundary golden cases.
    const sinN = (m) => ({
      xs: Float64Array.from({ length: m }, (_, i) => i),
      ys: Float64Array.from({ length: m }, (_, i) => Math.sin(i)),
    });
    const s40 = sinN(40);
    assert.deepEqual(
      Array.from(await ds.downsample(s40.xs, s40.ys, 8, { algorithm: 'minmax-lttb', minmaxRatio: 4, backend })),
      [0, 2, 11, 14, 24, 27, 36, 39],
      `${backend} minmax-lttb equality cutoff`,
    );
    const s10 = sinN(10);
    assert.deepEqual(
      Array.from(await ds.downsample(s10.xs, s10.ys, 8, { algorithm: 'lttb', backend })),
      [0, 1, 2, 3, 5, 6, 7, 9],
      `${backend} lttb (10, 8)`,
    );
    const s31 = sinN(31);
    const mm31 = Array.from(await ds.downsample(null, s31.ys, 22, { algorithm: 'minmax', backend }));
    assert.equal(mm31[mm31.length - 1], 30, `${backend} minmax (31, 22) keeps final sample`);
    const s9 = sinN(9);
    assert.deepEqual(
      Array.from(await ds.downsample(null, s9.ys, 8, { algorithm: 'm4', backend })),
      [0, 2, 4, 4, 5, 6, 7, 8],
      `${backend} m4 (9, 8) keeps unique points in <=4-element bin`,
    );
  });
}

test('downsample: x bins follow tsdownsample edges and ties on every backend', async () => {
  const x16 = Float64Array.from({ length: 16 }, (_, i) => i * 0.1);
  const y16 = Float64Array.from({ length: 16 }, (_, i) => Math.sin(i * 1.7));
  // Ties need float32 x; the search value is rounded to the x dtype whatever the y dtype.
  const xTie = Float32Array.from([0, 1, 1, 2, 2, 3, 3, 4, 4, 5]);
  const yTie = Float32Array.from([3, -1, 2, 0, 5, -2, 1, 4, -3, 0.5]);
  const xM4 = Float32Array.from([0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6]);
  const yM4 = Float32Array.from({ length: 17 }, (_, i) => Math.sin(i * 1.3));
  for (const backend of ['cpu', 'wasm', 'worker', 'auto']) {
    const run = async (x, y, nOut, algorithm) =>
      Array.from(await ds.downsample(x, y, nOut, { algorithm, backend }));
    assert.deepEqual(await run(x16, y16, 10, 'minmax'), [1, 3, 5, 6, 7, 8, 10, 12, 14, 15], backend);
    assert.deepEqual(await run(xTie, yTie, 8, 'minmax'), [0, 1, 3, 4, 5, 6, 7, 8], backend);
    assert.deepEqual(await run(xM4, yM4, 12, 'm4'), [0, 1, 4, 4, 5, 6, 8, 10, 11, 11, 13, 16], backend);
  }
});

test('downsample: 400k alternating value/NaN does not wrap in WASM/worker (Finding 4)', async () => {
  const n = 400_000;
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) y[i] = i % 2 === 0 ? 1.0 : NaN;
  const ref = await ds.downsample(null, y, 50_000, { algorithm: 'lttb', backend: 'cpu' });
  assert.equal(ref[ref.length - 1], 399_998);
  for (let i = 1; i < ref.length; i++) {
    assert.ok(ref[i] > ref[i - 1], `cpu non-monotonic at ${i}: ${ref[i - 1]} -> ${ref[i]}`);
  }
  for (const backend of ['wasm', 'worker']) {
    const got = await ds.downsample(null, y, 50_000, { algorithm: 'lttb', backend });
    assert.equal(got.length, ref.length, `${backend} length`);
    assert.equal(got[got.length - 1], 399_998, `${backend} final index`);
    assert.deepEqual(Array.from(got), Array.from(ref), `${backend} exact parity with cpu`);
  }
});

// Goldens from HoloViews' NumPy `_lttb` (tsdownsample disabled), with the original dtypes. The
// same fixtures are in datashader-core and the datashader-rs Python tests.
const LTTB_PRECISION_CASES = [
  ['collinear f64', Float64Array.from({ length: 10 }, (_, i) => i), Float64Array.from({ length: 10 }, (_, i) => i * 0.1), 4, [0, 4, 6, 9]],
  ['f32', Float32Array.from({ length: 6 }, (_, i) => 1e7 + i), Float32Array.from({ length: 6 }, (_, i) => Math.sin(i)), 4, [0, 2, 3, 5]],
  [
    'f32 duplicates',
    Float32Array.of(22000004, 22000004, 22000004, 22000008, 22000012, 22000012, 22000012, 22000016, 22000018),
    Float32Array.of(-0.537, 0.581, 0.365, 0.294, 0.028, 0.547, -0.736, -0.163, -0.482),
    5,
    [0, 1, 3, 6, 8],
  ],
  [
    'x32 y64',
    Float32Array.of(4000001, 4000003, 4000006, 4000009, 4000012, 4000014, 4000017, 4000018, 4000021, 4000023),
    Float64Array.of(0.438, 0.199, -0.675, -1.392, -0.226, -0.875, 1.001, 0.144, 0.782, 0.135),
    5,
    [0, 2, 3, 6, 9],
  ],
  [
    'x64 y32',
    Float64Array.of(4000002, 4000003, 4000004, 4000005, 4000006, 4000007),
    Float32Array.of(-1.436, -1.777, -1.621, -0.551, 1.03, 0.174),
    5,
    [0, 1, 2, 3, 5],
  ],
];

test('downsample: lttb matches HoloViews NumPy arithmetic per dtype on every backend', async () => {
  for (const backend of ['cpu', 'wasm', 'worker', 'auto']) {
    for (const [name, x, y, nOut, expected] of LTTB_PRECISION_CASES) {
      const got = Array.from(await ds.downsample(x, y, nOut, { algorithm: 'lttb', backend }));
      assert.deepEqual(got, expected, `${backend} ${name}`);
    }
  }
});

test('downsample: float32 x with float64 y bins in x precision on every backend', async () => {
  // Python and tsdownsample select [0, 2, 3, 4]; promoting x to float64 gives [0, 1, 2, 4].
  const x = Float32Array.of(1, 1.1, 1.2, 1.3, 1.4);
  const y = Float64Array.of(0, 1, 2, 3, 4);
  for (const backend of ['cpu', 'wasm', 'worker', 'auto']) {
    const got = Array.from(await ds.downsample(x, y, 4, { algorithm: 'minmax', backend }));
    assert.deepEqual(got, [0, 2, 3, 4], backend);
  }
});

test('downsample: tight gap budgets keep drawable segments without bridging gaps', async () => {
  const n = 1200;
  const x = Float64Array.from({ length: n }, (_, i) => i);
  const y = Float64Array.from({ length: n }, (_, i) => (i % 100 === 99 ? NaN : Math.sin(i)));
  const segments = (idx) => {
    let segs = 0;
    for (let k = 1; k < idx.length; k++) {
      const [a, b] = [idx[k - 1], idx[k]];
      if (Number.isNaN(y[a]) || Number.isNaN(y[b])) continue;
      for (let j = a; j <= b; j++) assert.ok(!Number.isNaN(y[j]), `segment ${a}-${b} bridges a gap`);
      segs++;
    }
    return segs;
  };
  for (const algorithm of ['lttb', 'minmax', 'm4', 'minmax-lttb']) {
    const ref = Array.from(await ds.downsample(x, y, 20, { algorithm, backend: 'cpu' }));
    assert.ok(ref.length <= 20);
    assert.equal(segments(ref), 7, `${algorithm} segments`);
    for (const backend of ['wasm', 'worker']) {
      const got = Array.from(await ds.downsample(x, y, 20, { algorithm, backend }));
      assert.deepEqual(got, ref, `${backend} ${algorithm}`);
    }
  }
});
