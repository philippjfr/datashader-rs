// Tests datashader-wasm's zstd decoder (both decompressZstd and the raw C-ABI used by the
// decode Web Worker) against the shared fixtures in tests/fixtures/aggregate-wire.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { ds, wasm } from './load.mjs';

const fixtures = new URL('../../../../tests/fixtures/aggregate-wire/', import.meta.url);
const manifest = JSON.parse(readFileSync(new URL('manifest.json', fixtures), 'utf8'));
const zstdCases = manifest.filter((c) => c.options?.codec === 'zstd');

const DTYPE_SIZE = { uint32: 4, float32: 4, float64: 8 };
const asNumbers = (a) => Array.from(a, (v) => (Number.isNaN(v) ? null : v));

function unshuffle(src, size) {
  const n = src.length / size;
  const out = new Uint8Array(src.length);
  const words = new Uint32Array(out.buffer);
  const step = size / 4;
  for (let w = 0; w < step; w++) {
    const p0 = src.subarray(4 * w * n, (4 * w + 1) * n);
    const p1 = src.subarray((4 * w + 1) * n, (4 * w + 2) * n);
    const p2 = src.subarray((4 * w + 2) * n, (4 * w + 3) * n);
    const p3 = src.subarray((4 * w + 3) * n, (4 * w + 4) * n);
    for (let i = 0, j = w; i < n; i++, j += step) {
      words[j] = p0[i] | (p1[i] << 8) | (p2[i] << 16) | (p3[i] << 24);
    }
  }
  return out;
}

function decompressRawAbi(payload, expectedBytes) {
  const { memory, ds_zstd_alloc, ds_zstd_free, ds_zstd_decompress } = wasm;
  const errCap = 256;
  const srcPtr = payload.length ? ds_zstd_alloc(payload.length) : 0;
  const dstPtr = expectedBytes ? ds_zstd_alloc(expectedBytes) : 0;
  const errPtr = ds_zstd_alloc(errCap);
  try {
    if (payload.length) new Uint8Array(memory.buffer, srcPtr, payload.length).set(payload);
    const rc = ds_zstd_decompress(srcPtr, payload.length, dstPtr, expectedBytes, errPtr, errCap);
    if (rc !== 0) {
      const msg = rc > 0 ? new TextDecoder().decode(new Uint8Array(memory.buffer, errPtr, rc)) : 'error';
      throw new Error(msg);
    }
    return expectedBytes ? new Uint8Array(memory.buffer, dstPtr, expectedBytes).slice() : new Uint8Array(0);
  } finally {
    if (srcPtr) ds_zstd_free(srcPtr, payload.length);
    if (dstPtr) ds_zstd_free(dstPtr, expectedBytes);
    ds_zstd_free(errPtr, errCap);
  }
}

test('manifest includes zstd fixtures', () => {
  assert.ok(zstdCases.length >= 4);
  assert.ok(ds.compiledModule() instanceof WebAssembly.Module);
});

for (const c of zstdCases) {
  test(`zstd fixture ${c.name}`, () => {
    const buf = readFileSync(new URL(c.file, fixtures));
    const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const headerBytes = dv.getUint16(6, true);
    assert.equal(buf[10], 2); // codec 2 = zstd
    const filters = buf[11];
    const ncat = dv.getUint32(20, true);
    const rawBytes = Number(dv.getBigUint64(80, true));
    const payloadBytes = Number(dv.getBigUint64(88, true));
    const payload = buf.subarray(headerBytes, headerBytes + payloadBytes);

    const raw = ds.decompressZstd(payload, rawBytes);
    const rawAbi = decompressRawAbi(payload, rawBytes);
    assert.deepEqual(rawAbi, raw);

    let decoded = filters & 2 ? unshuffle(raw, DTYPE_SIZE[c.dtype]) : raw;
    if (filters & 1) {
      const u = new Uint32Array(decoded.buffer, decoded.byteOffset, decoded.length / 4);
      const stride = Math.max(ncat, 1);
      for (let i = stride; i < u.length; i++) u[i] = u[i] + u[i - stride];
    }
    const ctor = { uint32: Uint32Array, float32: Float32Array, float64: Float64Array }[c.dtype];
    const got = new ctor(decoded.buffer, decoded.byteOffset, decoded.length / DTYPE_SIZE[c.dtype]);
    const expected = ctor.from(c.values, (v) => (v === null ? NaN : v));
    assert.deepEqual(asNumbers(got), asNumbers(expected));
    if (c.signbit) {
      assert.deepEqual(Array.from(got, (v) => v < 0 || Object.is(v, -0)), c.signbit);
    }
  });
}

test('decompressZstd rejects corrupt, truncated, and wrong-size streams', () => {
  const buf = readFileSync(new URL('count_zstd.dsag', fixtures));
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const rawBytes = Number(dv.getBigUint64(80, true));
  const payload = buf.subarray(96);
  const corrupt = Uint8Array.from(payload);
  corrupt[corrupt.length - 1] ^= 0xff;
  assert.throws(() => ds.decompressZstd(corrupt, rawBytes), /zstd/);
  assert.throws(() => ds.decompressZstd(payload.subarray(0, payload.length - 2), rawBytes), /zstd|expected/);
  assert.throws(() => ds.decompressZstd(payload, rawBytes - 4), /more than/);
  assert.throws(() => ds.decompressZstd(payload, rawBytes + 4), /expected/);
  assert.throws(() => decompressRawAbi(payload, rawBytes - 4), /more than/);
});

// Hand-built frames that libzstd and every other decoder accept or reject alike.
const zstdFrames = JSON.parse(readFileSync(new URL('zstd-frames.json', fixtures), 'utf8'));
for (const c of zstdFrames) {
  test(`zstd frame ${c.name} is ${c.valid ? 'accepted' : 'rejected'}`, () => {
    const buf = Buffer.from(c.frame, 'hex');
    const rawBytes = Number(buf.readBigUInt64LE(80));
    const payload = buf.subarray(96);
    if (c.valid) {
      const expected = new Uint8Array(Uint32Array.from(c.values).buffer);
      assert.deepEqual(ds.decompressZstd(payload, rawBytes), expected);
      assert.deepEqual(decompressRawAbi(payload, rawBytes), expected);
    } else {
      assert.throws(() => ds.decompressZstd(payload, rawBytes), /corrupt zstd/);
      assert.throws(() => decompressRawAbi(payload, rawBytes), /corrupt zstd/);
    }
  });
}

test('the raw ABI decodes into reused memory and reports short output', () => {
  const buf = readFileSync(new URL('count_cat_zstd_frames.dsag', fixtures));
  const rawBytes = Number(buf.readBigUInt64LE(80));
  const payload = buf.subarray(96);
  const first = decompressRawAbi(payload, rawBytes);
  // The freed buffers are handed out again, now holding the previous output.
  for (let i = 0; i < 3; i++) assert.deepEqual(decompressRawAbi(payload, rawBytes), first);
  assert.throws(() => decompressRawAbi(payload, rawBytes - 1), /more than/);
  assert.deepEqual(decompressRawAbi(payload, rawBytes), first);
});
