// The aggregate wire format against the shared fixtures in tests/fixtures/aggregate-wire,
// which the Rust and Python tests decode and re-encode too.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { deflateSync } from 'node:zlib';

import { SUMMARY_PLANES, aggregateFromWire, decodeAggregate, readAggregateHeader, shade } from '../../src/datashader.js';

const fixtures = new URL('../../../../tests/fixtures/aggregate-wire/', import.meta.url);
const manifest = JSON.parse(readFileSync(new URL('manifest.json', fixtures), 'utf8'));
const asNumbers = (a) => Array.from(a, (v) => (Number.isNaN(v) ? null : v));

test('codec 2 (zstd) gives a clear error when datashader-wasm is not registered', async () => {
  const bytes = readFileSync(new URL('count_zstd.dsag', fixtures));
  const header = readAggregateHeader(bytes);
  assert.equal(header.codec, 'zstd');
  await assert.rejects(decodeAggregate(bytes), /datashader-wasm/);
  await assert.rejects(aggregateFromWire(bytes), /datashader-wasm/);
  // Register the inline WASM build for the fixture tests that follow.
  await import('../../src/wasm_inline.js');
});

for (const c of manifest) {
  test(`fixture ${c.name}`, async () => {
    const bytes = readFileSync(new URL(c.file, fixtures));
    const d = await decodeAggregate(bytes);
    assert.equal(d.reduction, c.reduction);
    assert.equal(d.dtype, c.dtype);
    assert.equal(d.codec, c.options?.codec ?? 'deflate');
    const planes = d.reduction === 'color_sum' ? 4 : SUMMARY_PLANES[d.reduction];
    const shape = planes ? [planes, d.height, d.width] : d.ncat ? [d.height, d.width, d.ncat] : [d.height, d.width];
    assert.deepEqual(c.shape, shape);
    assert.equal(d.id, BigInt(c.id));
    assert.deepEqual(d.xRange, c.x_range);
    assert.deepEqual(d.yRange, c.y_range);
    assert.deepEqual(asNumbers(d.span), c.span);
    const ctor = { uint32: Uint32Array, float32: Float32Array, float64: Float64Array }[c.dtype];
    assert.ok(d.data instanceof ctor);
    const expected = ctor.from(c.values, (v) => (v === null ? NaN : v));
    assert.deepEqual(asNumbers(d.data), asNumbers(expected));
    if (c.signbit) {
      assert.deepEqual(Array.from(d.data, (v) => v < 0 || Object.is(v, -0)), c.signbit);
    }
  });
}

const zstdFrames = JSON.parse(readFileSync(new URL('zstd-frames.json', fixtures), 'utf8'));
for (const c of zstdFrames) {
  test(`zstd frame ${c.name} is ${c.valid ? 'accepted' : 'rejected'}`, async () => {
    const bytes = Buffer.from(c.frame, 'hex');
    if (c.valid) {
      assert.deepEqual(Array.from((await decodeAggregate(bytes)).data), c.values);
    } else {
      await assert.rejects(decodeAggregate(bytes), /corrupt zstd/);
    }
  });
}

test('aggregateFromWire decodes zstd frames', async () => {
  const c = manifest.find((m) => m.name === 'mean_f64_zstd');
  const agg = await aggregateFromWire(readFileSync(new URL(c.file, fixtures)));
  assert.equal(agg.backend, 'server');
  assert.equal(agg.agg, 'mean');
  assert.equal(agg.wire.codec, 'zstd');
  assert.ok(agg.data instanceof Float32Array);
  assert.deepEqual(asNumbers(agg.data), asNumbers(Float32Array.from(c.values, (v) => (v === null ? NaN : v))));
});

test('aggregateFromWire gives colour sums the colours they were summed with', async () => {
  const c = manifest.find((m) => m.name === 'color_sum');
  const colors = [[228, 26, 28], [55, 126, 184], [77, 175, 74], [1, 2, 3]];
  const agg = await aggregateFromWire(readFileSync(new URL(c.file, fixtures)), { colors });
  assert.equal(agg.agg, 'color_sum');
  assert.equal(agg.ncat, 3);
  assert.deepEqual(agg.colors, colors.slice(0, 3));
  assert.equal(await agg.readCell(0, 0), c.values[0]);

  const noColors = await aggregateFromWire(readFileSync(new URL(c.file, fixtures)));
  const prev = globalThis.ImageData;
  globalThis.ImageData ??= class {
    constructor(data, width, height) {
      Object.assign(this, { data, width, height });
    }
  };
  try {
    for (const opts of [{}, { colorKey: ['red', 'green', 'blue'] }]) {
      assert.throws(
        () => shade(noColors, opts),
        (e) => !(e instanceof TypeError) && /color_sum/.test(e.message) && /colou?rs/i.test(e.message),
      );
    }
  } finally {
    if (prev === undefined) delete globalThis.ImageData;
    else globalThis.ImageData = prev;
  }
});

test('aggregateFromWire gives an Aggregate in float32', async () => {
  const c = manifest.find((m) => m.name === 'mean_f64');
  const agg = await aggregateFromWire(readFileSync(new URL(c.file, fixtures)));
  assert.equal(agg.backend, 'server');
  assert.equal(agg.agg, 'mean');
  assert.ok(agg.data instanceof Float32Array);
  assert.deepEqual(asNumbers(agg.data), asNumbers(Float32Array.from(c.values, (v) => (v === null ? NaN : v))));
  assert.equal(agg.wire.id, BigInt(c.id));
});

test('float32: true narrows float64 frames in the decode and leaves others alone', async () => {
  for (const name of ['mean_f64', 'count']) {
    const c = manifest.find((m) => m.name === name);
    const bytes = readFileSync(new URL(c.file, fixtures));
    const d = await decodeAggregate(bytes, { float32: true });
    assert.equal(d.dtype, c.dtype);
    const ctor = c.dtype === 'float64' ? Float32Array : Uint32Array;
    assert.ok(d.data instanceof ctor);
    assert.deepEqual(asNumbers(d.data), asNumbers(ctor.from(c.values, (v) => (v === null ? NaN : v))));
  }
});

test('rejects malformed buffers', async () => {
  const good = readFileSync(new URL('count.dsag', fixtures));
  assert.throws(() => readAggregateHeader(new Uint8Array(100)), /DSAG/);
  await assert.rejects(decodeAggregate(good.subarray(0, 60)), /truncated/);
  await assert.rejects(decodeAggregate(good.subarray(0, good.length - 1)), /truncated/);
  const version = Uint8Array.from(good);
  version[4] = 2;
  await assert.rejects(decodeAggregate(version), /version/);
  const huge = Uint8Array.from(good);
  new DataView(huge.buffer).setUint32(12, 0xffffffff, true);
  await assert.rejects(decodeAggregate(huge), /raw_bytes/);
  const corrupt = Uint8Array.from(good);
  corrupt[corrupt.length - 3] ^= 0xff;
  await assert.rejects(decodeAggregate(corrupt), /deflate|decodes/);
  // A valid header whose stream inflates past raw_bytes stops at the limit.
  const bomb = Uint8Array.from(good.subarray(0, 96));
  const big = deflateSync(new Uint8Array(1 << 20));
  const withBomb = new Uint8Array(96 + big.length);
  withBomb.set(bomb);
  withBomb.set(big, 96);
  new DataView(withBomb.buffer).setBigUint64(88, BigInt(big.length), true);
  await assert.rejects(decodeAggregate(withBomb), /more than/);
  // Corrupt and oversized zstd streams are rejected too.
  const zgood = readFileSync(new URL('count_zstd.dsag', fixtures));
  const zcorrupt = Uint8Array.from(zgood);
  zcorrupt[zcorrupt.length - 2] ^= 0xff;
  await assert.rejects(decodeAggregate(zcorrupt), /zstd|expected/);
  const zsmall = Uint8Array.from(readFileSync(new URL('mean_f64_zstd.dsag', fixtures)));
  // Claim a 1x1 float64 grid (8 raw bytes) while keeping the larger zstd payload.
  const zview = new DataView(zsmall.buffer);
  zview.setUint32(12, 1, true);
  zview.setUint32(16, 1, true);
  zview.setBigUint64(80, 8n, true);
  await assert.rejects(decodeAggregate(zsmall), /more than/);
});
