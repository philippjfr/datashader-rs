// The 'worker' backend (datashader-js/worker) in Node worker_threads, against the 'wasm'
// backend, which runs the same datashader-wasm on the calling thread.
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { after, before, test } from 'node:test';

const WASM_BUILT = existsSync(new URL('../../../../crates/datashader-wasm/pkg/datashader_wasm_bg.wasm', import.meta.url));
const skip = WASM_BUILT ? false : 'datashader-wasm is not built (pixi run build-wasm)';

// entropy and purity merge per-category counts across shards and take the measure at the end.
const AGGS = ['count', 'sum', 'mean', 'min', 'max', 'count_cat', 'entropy', 'purity'];
// Small shards, so a few thousand rows already spread over every worker.
const MIN_SHARD = 640;

/** @type {any} */
let ds;
/** @type {any} */
let w;

before(async () => {
  if (skip) return;
  ds = await import('../../src/datashader.js');
  await import('../../src/wasm_inline.js');
  w = await import('../../src/worker.js');
  w.registerWorkerBackend({ workers: 4, minShardRows: MIN_SHARD });
});

after(async () => {
  await w?.terminateWorkers();
});

function data(n, seed = 3) {
  let s = seed;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const x = Float64Array.from({ length: n }, () => 1e6 + rnd() * 1.4 - 0.2);
  const y = Float64Array.from({ length: n }, () => rnd() * 1.4 - 0.2);
  const v = Float64Array.from({ length: n }, (_, i) => (i % 17 === 0 ? NaN : rnd() * 10 - 5));
  const c = Int32Array.from({ length: n }, () => Math.floor(rnd() * 5) - 1);
  x[5] = NaN;
  return { x, y, v, c };
}

const same = (a, b, what) => assert.deepEqual(Array.from(a).map(String), Array.from(b).map(String), what);

// sum and mean add float64 partial sums per shard; the float32 results may differ from one
// pass over all rows in the last bit.
function close(a, b, what) {
  assert.equal(a.length, b.length);
  for (let i = 0; i < a.length; i++) {
    if (Object.is(a[i], b[i])) continue;
    assert.ok(Math.abs(a[i] - b[i]) <= 2 ** -22 * Math.abs(b[i]), `${what}: cell ${i} ${a[i]} vs ${b[i]}`);
  }
}

async function both(n, opts = {}) {
  const { x, y, v, c } = data(n);
  const args = { categories: c, ncat: 4, ...opts };
  return {
    worker: await ds.upload(x, y, v, { backend: 'worker', ...args }),
    wasm: await ds.upload(x, y, v, { backend: 'wasm', ...args }),
  };
}

async function compare(pw, pa, cv, opts = {}) {
  for (const agg of AGGS) {
    const a = await cv.points(pw, null, { agg, ...opts });
    const b = await cv.points(pa, null, { agg, ...opts });
    assert.equal(a.backend, 'worker');
    assert.equal(a.data.constructor, b.data.constructor, agg);
    assert.deepEqual([a.xRange, a.yRange, a.ncat], [b.xRange, b.yRange, b.ncat], agg);
    if (agg === 'sum' || agg === 'mean') close(a.data, b.data, agg);
    else same(a.data, b.data, agg);
  }
}

test('one shard below two minimum shards, exact like wasm', { skip }, async () => {
  const { worker, wasm } = await both(1000);
  assert.equal(worker.shards.length, 1);
  assert.equal(worker.info.mode, 'single');
  const cv = new ds.Canvas({ width: 37, height: 23 });
  for (const agg of AGGS) same((await cv.points(worker, null, { agg })).data, (await cv.points(wasm, null, { agg })).data, agg);
  worker.destroy();
  wasm.destroy();
});

test('sharded aggregates match wasm, with and without ranges', { skip }, async () => {
  const { worker, wasm } = await both(10_007);
  assert.equal(worker.shards.length, 4);
  assert.ok(worker.shards.every((s) => s.start % 64 === 0));
  assert.match(worker.info.capability, /^worker: datashader-wasm \S+, 4 workers, sharded$/);
  await compare(worker, wasm, new ds.Canvas({ width: 50, height: 31 }));
  await compare(worker, wasm, new ds.Canvas({ width: 64, height: 40, xRange: [1e6 + 0.1, 1e6 + 1.1], yRange: [0, 1] }));
  // Same-sized aggregates over different views reuse the workers' buffers.
  for (const lo of [0, 0.3, 0.6, 0]) {
    await compare(worker, wasm, new ds.Canvas({ width: 30, height: 20, xRange: [1e6 + lo, 1e6 + lo + 0.4], yRange: [lo, lo + 0.4] }));
  }
  worker.destroy();
  wasm.destroy();
  // Three shards: an uneven merge tree.
  const odd = await both(2_000);
  assert.equal(odd.worker.shards.length, 3);
  await compare(odd.worker, odd.wasm, new ds.Canvas({ width: 21, height: 13 }));
  odd.worker.destroy();
  odd.wasm.destroy();
});

test('infinite sums and signed zeros merge across shards like wasm', { skip }, async () => {
  // Four shards of 640 rows. Cell 0 gets +inf and -inf from different shards, cell 1 both in
  // one shard and a 3 in another, cells 2 and 3 a 0 and a -0 from different shards in both
  // orders. Every other row lies outside the view.
  const n = 4 * MIN_SHARD;
  const x = new Float64Array(n).fill(10);
  const y = new Float64Array(n).fill(0.5);
  const v = new Float64Array(n).fill(1);
  const put = (row, cell, value) => {
    x[row] = cell + 0.5;
    v[row] = value;
  };
  put(1, 0, Infinity);
  put(n - 2, 0, -Infinity);
  put(2, 1, Infinity);
  put(3, 1, -Infinity);
  put(2 * MIN_SHARD + 1, 1, 3);
  put(4, 2, 0);
  put(n - 3, 2, -0);
  put(5, 3, -0);
  put(n - 4, 3, 0);
  const pw = await ds.upload(x, y, v, { backend: 'worker' });
  const pa = await ds.upload(x, y, v, { backend: 'wasm' });
  assert.equal(pw.shards.length, 4);
  const cv = new ds.Canvas({ width: 5, height: 1, xRange: [0, 5], yRange: [0, 1] });
  const show = (a) => Array.from(a, (z) => (Object.is(z, -0) ? '-0' : String(z)));
  for (const agg of ['sum', 'mean', 'min', 'max']) {
    const a = show((await cv.points(pw, null, { agg })).data);
    assert.deepEqual(a, show((await cv.points(pa, null, { agg })).data), agg);
    if (agg === 'sum' || agg === 'mean') assert.deepEqual(a.slice(0, 2), ['NaN', 'NaN'], agg);
    assert.equal(a[4], 'NaN', `${agg}: empty cell`);
  }
  assert.deepEqual(show((await cv.points(pw, null, { agg: 'min' })).data).slice(2, 4), ['-0', '-0']);
  assert.deepEqual(show((await cv.points(pw, null, { agg: 'max' })).data).slice(2, 4), ['0', '0']);
});

test('selections and selected aggregation match wasm across shards', { skip }, async () => {
  const { worker, wasm } = await both(9_001);
  const wkt = 'POLYGON ((1000000 0,1000001 0,1000000.5 1,1000000 0))';
  const radius = { radiusMeters: [8.983157, 0, 0.7], coordinates: 'mercator' };
  const sels = [
    [await worker.selectGeometry(wkt), await wasm.selectGeometry(wkt)],
    [await worker.query(radius), await wasm.query(radius)],
    [await worker.selectBox(1e6 + 0.2, 1e6 + 0.9, 0.1, 0.7), await wasm.selectBox(1e6 + 0.2, 1e6 + 0.9, 0.1, 0.7)],
    [await worker.selectRadius(1e6 + 0.5, 0.5, 0.3), await wasm.selectRadius(1e6 + 0.5, 0.5, 0.3)],
    [
      await worker.selectPolygon([1e6, 0, 1e6 + 1, 0, 1e6 + 0.5, 1], null),
      await wasm.selectPolygon([1e6, 0, 1e6 + 1, 0, 1e6 + 0.5, 1], null),
    ],
    [await worker.selectWhere('values', 'gt', [1]), await wasm.selectWhere('values', 'gt', [1])],
    [await worker.selectWhere('categories', 'in', [0, 2]), await wasm.selectWhere('categories', 'in', [0, 2])],
    [await worker.query({ not: { box: [1e6, 1e6 + 0.5, 0, 0.5] } }), await wasm.query({ not: { box: [1e6, 1e6 + 0.5, 0, 0.5] } })],
  ];
  for (const [a, b] of sels) {
    assert.equal(a.length, 9_001);
    assert.ok(a.count() > 0);
    same(a.words, b.words, 'selection');
  }
  const cv = new ds.Canvas({ width: 40, height: 30 });
  const sel = sels[0][0];
  await compare(worker, wasm, cv, { selection: sel });
  await compare(worker, wasm, cv, { selection: sel, selectionMode: 'unselected' });
  const a = await cv.points(worker, null, { selection: sel, selectionMode: 'split' });
  const b = await cv.points(wasm, null, { selection: sel, selectionMode: 'split' });
  assert.equal(a.ncat, 2);
  same(a.data, b.data, 'split');
  // Points.aggregate takes any reduction with split, which counts rows as on 'wasm'.
  for (const agg of ['sum', 'mean', 'max']) {
    const opts = { selection: sel, selectionMode: 'split' };
    const p = await worker.aggregate(40, 30, a.xRange, a.yRange, agg, opts);
    same(p.data, (await wasm.aggregate(40, 30, a.xRange, a.yRange, agg, opts)).data, `split ${agg}`);
  }
  worker.destroy();
  wasm.destroy();
});

test('writes across shard boundaries, capacity and bounds', { skip }, async () => {
  const n = 5_000;
  const cap = 12_000;
  const { worker, wasm } = await both(n, { capacity: cap });
  assert.equal(worker.capacity, cap);
  assert.equal(worker.shards.reduce((s, sh) => s + sh.capacity, 0), cap);
  const more = data(4_321, 9);
  // Overwrites the tail of the upload and appends across two shard boundaries.
  worker.write(4_000, more.x, more.y, more.v, more.c);
  wasm.write(4_000, more.x, more.y, more.v, more.c);
  assert.equal(worker.n, 8_321);
  await compare(worker, wasm, new ds.Canvas({ width: 33, height: 21 }));
  same(await worker.bounds(), wasm.live().bounds(), 'bounds');
  // The rows past n are not part of a selection, whatever their codes.
  const s = await worker.selectWhere('categories', 'notnan');
  same(s.words, (await wasm.selectWhere('categories', 'notnan')).words, 'notnan');
  assert.throws(() => worker.write(cap - 1, [1, 2], [1, 2], [1, 2], [0, 0]), /exceed the capacity/);
  worker.destroy();
  wasm.destroy();
});

test('errors reach the caller', { skip }, async () => {
  const { worker } = await both(3_000);
  const cv = new ds.Canvas({ width: 10, height: 10, xRange: [0, 0], yRange: [0, 1] });
  await assert.rejects(cv.points(worker), /invalid x range/);
  const big = new ds.Canvas({ width: 4000, height: 4000, xRange: [1e6, 1e6 + 1], yRange: [0, 1], memoryLimit: 2 ** 20 });
  await assert.rejects(big.points(worker, null, { agg: 'mean' }), /memory limit/);
  // A split grid holds two counts per cell: 1.5x the limit here, while one count grid fits.
  const half = new ds.Canvas({ width: 512, height: 384, xRange: [1e6, 1e6 + 1], yRange: [0, 1], memoryLimit: 2 ** 20 });
  const sel = await worker.selectBox(1e6, 1e6 + 0.5, 0, 1);
  await half.points(worker, null, { agg: 'count' });
  await assert.rejects(half.points(worker, null, { selection: sel, selectionMode: 'split' }), /memory limit/);
  // A null limit means the default, as on 'wasm'.
  const nul = await worker.aggregate(40, 30, [1e6, 1e6 + 1], [0, 1], 'count', { memoryLimit: null });
  assert.equal(nul.data.length, 1200);
  await assert.rejects(worker.selectWhere('values', 'nope'), /nope/);
  await assert.rejects(worker.selectWhere('x', 'gt', [0]), RangeError);
  worker.destroy();
  await assert.rejects(worker.bounds(), /destroyed/);
  assert.throws(() => worker.write(0, [1], [2], [3], [0]), /destroyed/);
});

test('the backend is registered and its pool restarts after terminateWorkers', { skip }, async () => {
  assert.ok(ds.backends().includes('worker'));
  const info = await w.workerInfo();
  assert.equal(info.workers, 4);
  assert.equal(info.threads, false);
  await w.terminateWorkers();
  assert.equal(await w.workerInfo(), null);
  const pts = await ds.upload([0, 1, 2], [0, 1, 2], null, { backend: 'worker' });
  const agg = await new ds.Canvas({ width: 3, height: 3 }).points(pts);
  same(agg.data, [1, 0, 0, 0, 1, 0, 0, 0, 1], 'count');
  pts.destroy();
});

test('a crashed worker fails its requests and the next upload starts a new pool', { skip }, async () => {
  const pts = await ds.upload(data(5_000).x, data(5_000).y, null, { backend: 'worker' });
  const pending = new ds.Canvas({ width: 50, height: 50, xRange: [1e6, 1e6 + 1], yRange: [0, 1] }).points(pts);
  await pts.shards[1].ch.worker.terminate();
  // The aggregate in flight and later requests fail instead of hanging.
  await assert.rejects(pending, /worker failed|terminated/);
  await assert.rejects(pts.selectBox(0, 2e6, 0, 1), /worker failed|terminated/);
  const fresh = await ds.upload([0, 1], [0, 1], null, { backend: 'worker' });
  same((await new ds.Canvas({ width: 2, height: 1 }).points(fresh)).data, [1, 1], 'count');
  fresh.destroy();
});

test('concurrent loads after a worker crash share one restarted pool', { skip }, async () => {
  const pts = await ds.upload(data(5_000).x, data(5_000).y, null, { backend: 'worker' });
  const brokenPool = pts.pool;
  await pts.shards[0].ch.worker.terminate();
  // Wait until the pool notices the dead worker.
  await assert.rejects(new ds.Canvas({ width: 10, height: 10 }).points(pts), /worker failed|terminated/);
  assert.equal(brokenPool.broken, true);
  const [a, b] = await Promise.all([
    ds.upload([0, 1], [0, 1], null, { backend: 'worker' }),
    ds.upload([0, 1], [0, 1], null, { backend: 'worker' }),
  ]);
  try {
    assert.notEqual(a.pool, brokenPool);
    assert.equal(a.pool, b.pool, 'concurrent restarts must share one pool');
  } finally {
    a.destroy();
    b.destroy();
  }
});

test('missing .wasm URL reports HTTP status and fetches only once', { skip }, async () => {
  const { createServer } = await import('node:http');
  let hits = 0;
  const server = createServer((req, res) => {
    hits++;
    res.writeHead(404, { 'content-type': 'text/html' });
    res.end('<!doctype html><h1>Not Found</h1>');
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = /** @type {any} */ (server.address());
  const url = `http://127.0.0.1:${port}/missing.wasm`;
  const origCompileStreaming = WebAssembly.compileStreaming;
  try {
    for (const withStreaming of [true, false]) {
      hits = 0;
      WebAssembly.compileStreaming = withStreaming ? origCompileStreaming : undefined;
      w.registerWorkerBackend({ workers: 1, wasm: url });
      await assert.rejects(ds.upload([0], [0], null, { backend: 'worker' }), /404/);
      assert.equal(hits, 1, `expected 1 fetch (compileStreaming=${withStreaming}), got ${hits}`);
    }
  } finally {
    WebAssembly.compileStreaming = origCompileStreaming;
    server.close();
    w.registerWorkerBackend({ workers: 4, minShardRows: MIN_SHARD });
  }
});

test('HTTP .wasm with parameterized or non-wasm Content-Type compiles in a single fetch', { skip }, async () => {
  const { createServer } = await import('node:http');
  const { readFileSync } = await import('node:fs');
  const wasmBytes = readFileSync(new URL('../../../../crates/datashader-wasm/pkg/datashader_wasm_bg.wasm', import.meta.url));
  let hits = 0;
  let contentType = 'application/wasm';
  const server = createServer((req, res) => {
    hits++;
    res.writeHead(200, { 'content-type': contentType });
    res.end(wasmBytes);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = /** @type {any} */ (server.address());
  const url = `http://127.0.0.1:${port}/datashader_wasm_bg.wasm`;
  try {
    for (const ct of ['Application/Wasm', 'application/wasm; charset=utf-8', 'application/wasm', 'application/octet-stream']) {
      hits = 0;
      contentType = ct;
      w.registerWorkerBackend({ workers: 1, wasm: url });
      const pts = await ds.upload([0, 1], [0, 1], null, { backend: 'worker' });
      try {
        same((await new ds.Canvas({ width: 2, height: 1 }).points(pts)).data, [1, 1], ct);
      } finally {
        pts.destroy();
      }
      assert.equal(hits, 1, `expected 1 fetch for Content-Type '${ct}', got ${hits}`);
    }
  } finally {
    await w.terminateWorkers();
    server.close();
    w.registerWorkerBackend({ workers: 4, minShardRows: MIN_SHARD });
  }
});

test('worker backend maps wide out-of-range category codes to -1 on upload and write', { skip }, async () => {
  const cv = new ds.Canvas({ width: 1, height: 1, xRange: [0, 1], yRange: [0, 1], backend: 'worker' });
  const pts = await ds.upload([0.5, 0.5], [0.5, 0.5], null, {
    backend: 'worker',
    categories: Float64Array.of(4294967296, 1),
    ncat: 2,
  });
  try {
    same((await cv.points(pts, null, { agg: 'count_cat' })).data, [0, 1], 'upload');
    pts.write(0, [0.5], [0.5], null, [-4294967295]);
    same((await cv.points(pts, null, { agg: 'count_cat' })).data, [0, 1], 'write');
  } finally {
    pts.destroy();
  }
});

test('radiusMeters keeps poles stored as float32 offsets in every shard', { skip }, async () => {
  for (const [pole, oy] of [[90, -85.3], [-90, 45.1]]) {
    const pts = await ds.upload([0, 0], [oy, pole], null, { backend: 'worker' });
    try {
      assert.equal((await pts.selectRadiusMeters(0, pole, 1_000_000, 'lnglat')).words[0], 0b10, `${pole} from ${oy}`);
    } finally {
      pts.destroy();
    }
  }
});

test("worker points uploaded as 'lnglat' select like unprojected points", { skip }, async () => {
  const { selectRows } = await import('../../src/frame_engine.js');
  let s = 29;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const n = 20_000;
  const lon = Float64Array.from({ length: n }, () => rnd() * 90 - 30);
  const lat = Float64Array.from({ length: n }, () => rnd() * 89 - 10);
  const geometry = {
    type: 'Polygon',
    coordinates: [[[0, 10], [50, 5], [40, 70], [-10, 60], [0, 10]], [[10, 20], [30, 25], [20, 50], [10, 20]]],
  };
  const pts = await ds.upload(lon, lat, null, { backend: 'worker', coordinates: 'lnglat', origin: [-3.3e6, -1.1e6] });
  try {
    const inside = selectRows(lon, lat, geometry);
    assert.ok(inside.count() > 1000);
    assert.deepEqual((await pts.selectGeometry({ type: 'Feature', geometry }, 'lnglat')).words, inside.words);
    assert.deepEqual((await pts.query({ geometry, rangeCoordinates: 'lnglat' })).words, inside.words);
    const rad = Math.PI / 180;
    for (const [a, b, r] of [[20, 40, 1e6], [0, 78, 5e5]]) {
      const expected = new ds.Selection(n);
      for (let i = 0; i < n; i++) {
        const dot = Math.sin(b * rad) * Math.sin(lat[i] * rad) + Math.cos(b * rad) * Math.cos(lat[i] * rad) * Math.cos((lon[i] - a) * rad);
        if (Math.acos(Math.min(1, dot)) * 6371008.8 <= r) expected.words[i >> 5] |= 1 << (i & 31);
      }
      assert.deepEqual((await pts.selectRadiusMeters(a, b, r)).words, expected.words, `${a} ${b} ${r}`);
      assert.deepEqual((await pts.query({ radiusMeters: [a, b, r] })).words, expected.words);
    }
  } finally {
    pts.destroy();
  }
});
