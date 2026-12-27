// Tests datashader-wasm's zstd decoder (both decompressZstd and the raw C-ABI used by the
// decode Web Worker) against the shared fixtures in tests/fixtures/aggregate-wire.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { ds, wasm } from './load.mjs';

const fixtures = new URL('../../../../tests/fixtures/aggregate-wire/', import.meta.url);
const manifest = JSON.parse(readFileSync(new URL('manifest.json', fixtures), 'utf8'));
const zstdCases = manifest.filter((c) => c.options?.codec === 'zstd');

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
    const rawBytes = Number(dv.getBigUint64(80, true));
    const payloadBytes = Number(dv.getBigUint64(88, true));
    const payload = buf.subarray(headerBytes, headerBytes + payloadBytes);

    const raw = ds.decompressZstd(payload, rawBytes);
    const rawAbi = decompressRawAbi(payload, rawBytes);
    assert.equal(raw.length, rawBytes);
    assert.deepEqual(rawAbi, raw);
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
