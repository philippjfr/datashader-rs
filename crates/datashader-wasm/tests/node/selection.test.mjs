// Selection tests for the built package: `node --test tests/node/` after `pixi run build-wasm`.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { ds, wasm } from './load.mjs';

const fixture = JSON.parse(
  readFileSync(new URL('../../../../tests/fixtures/selections.json', import.meta.url), 'utf8'),
);

const hex = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
const unhex = (s) => Uint8Array.from(s.match(/../g) ?? [], (h) => parseInt(h, 16));

function fromCase(c) {
  const s = ds.Selection.fromIndices(c.len, c.indices);
  for (const [a, b] of c.ranges) s.setRange(a, b);
  return s;
}

test('encoding is byte-identical to datashader-core', () => {
  for (const c of fixture.cases) {
    const s = fromCase(c);
    assert.equal(s.count(), c.count, c.name);
    assert.equal(hex(s.encode()), c.encoded, c.name);
    const d = ds.Selection.decode(unhex(c.encoded), c.len);
    assert.ok(d.equals(s), c.name);
    assert.equal(d.length, c.len);
    s.free();
    d.free();
  }
});

test('set operations and queries', () => {
  const a = ds.Selection.fromIndices(130, [0, 5, 64, 129]);
  const b = ds.Selection.fromIndices(130, [5, 6, 129]);
  const and = a.clone();
  and.and(b);
  assert.deepEqual([...and.toIndices()], [5, 129]);
  const or = a.clone();
  or.or(b);
  assert.deepEqual([...or.toIndices()], [0, 5, 6, 64, 129]);
  const xor = a.clone();
  xor.xor(b);
  assert.deepEqual([...xor.toIndices()], [0, 6, 64]);
  const diff = a.clone();
  diff.andNot(b);
  assert.deepEqual([...diff.toIndices()], [0, 64]);
  const inv = a.clone();
  inv.invert();
  assert.equal(inv.count(), 126);
  assert.ok(a.get(64) && !a.get(63));
  a.set(63);
  a.set(64, false);
  assert.deepEqual([...a.toIndices()], [0, 5, 63, 129]);
  assert.ok(ds.Selection.full(3).any() && new ds.Selection(3).none());
  assert.throws(() => a.and(new ds.Selection(10)), /cannot be combined/);
  assert.throws(() => a.get(130), /out of range/);
  assert.throws(() => ds.Selection.fromIndices(3, [3]), /out of range/);
  assert.throws(() => ds.Selection.decode(new Uint8Array([1, 2, 3]), 10), /not an encoded selection/);
});

test('word views are zero-copy and round trip', () => {
  const s = new ds.Selection(100);
  s.words()[0] = 0b1011;
  s.words()[3] = 1 << 3; // row 64 + 32 + 3
  assert.deepEqual([...s.toIndices()], [0, 1, 3, 99]);
  assert.equal(s.words64()[1], 1n << 35n);
  const copy = ds.Selection.fromWords(100, s.words().slice());
  assert.ok(copy.equals(s));
  assert.throws(() => ds.Selection.fromWords(100, new Uint32Array(4).fill(0xffffffff)), /past the length/);
  assert.throws(() => ds.Selection.fromWords(100, new Uint32Array(2)), /32-bit words/);
});

test('decode rejects lengths past maxLength before allocating', () => {
  const header = (len) => {
    const b = new Uint8Array(16);
    b.set([0x44, 0x53, 0x45, 0x4c, 1]);
    new DataView(b.buffer).setBigUint64(8, BigInt(len), true);
    return b;
  };
  assert.throws(() => ds.Selection.decode(header(2 ** 32), 2 ** 32 - 1), /at most/);
  // 64 KB of 'full' chunks is a valid 2^32 - 1 row selection, 512 MB once decoded.
  const full = new Uint8Array(16 + 65536).fill(1);
  full.set(header(2 ** 32 - 1));
  const before = wasm.memory.buffer.byteLength;
  assert.throws(() => ds.Selection.decode(full, 5_000_000), /more than the 5000000 allowed/);
  assert.ok(wasm.memory.buffer.byteLength - before < 1 << 20, 'decode grew WASM memory');
  assert.throws(() => ds.Selection.decode(full, -1), /maxLength/);
  const ok = ds.Selection.full(70_000);
  const d = ds.Selection.decode(ok.encode(), 70_000);
  assert.ok(d.equals(ok));
  assert.throws(() => ds.Selection.decode(ok.encode(), 69_999), /allowed/);
  ok.free();
  d.free();
});

test('bits past the length written through a view are ignored', () => {
  const s = ds.Selection.fromIndices(70, [1, 69]);
  const clean = s.clone();
  s.words()[3] = 0xffffffff;
  assert.equal(s.count(), 2);
  assert.ok(s.equals(clean) && clean.equals(s));
  assert.deepEqual([...s.toIndices()], [1, 69]);
  const tail = new ds.Selection(70);
  tail.words()[2] |= ~0b111111;
  assert.ok(tail.none() && !tail.any());
  assert.equal(tail.toIndices().length, 0);
  s.free();
  clean.free();
  tail.free();
});

test('predicates over point columns', () => {
  const p = new ds.Points(5, 'float32', true, 3);
  p.originX = 1e9;
  p.setX([1e9, 1e9 + 1, 1e9 + 2, NaN, 1e9 + 4]);
  p.setY([0, 1, 2, 3, 4]);
  p.setValues([0.5, 3, NaN, 7.5, 1]);
  p.setCategories([0, 2, 1, 2, -1]);
  assert.deepEqual([...p.select('values', 'gt', [1]).toIndices()], [1, 3]);
  assert.deepEqual([...p.select('values', 'between', [0.5, 3]).toIndices()], [0, 1, 4]);
  assert.deepEqual([...p.select('values', 'isnan').toIndices()], [2]);
  assert.deepEqual([...p.select('categories', 'in', [2, -1]).toIndices()], [1, 3, 4]);
  // x thresholds are absolute although x is stored relative to originX.
  assert.deepEqual([...p.select('x', 'ge', [1e9 + 2]).toIndices()], [2, 4]);
  assert.deepEqual([...p.select('y', 'lt', [2]).toIndices()], [0, 1]);
  const high = p.select('values', 'notnan');
  high.and(p.select('categories', 'in', [2]));
  assert.deepEqual([...high.toIndices()], [1, 3]);
  assert.throws(() => p.select('values', 'gt'), /argument/);
  assert.throws(() => p.select('z', 'gt', [1]), /unknown column/);
  assert.throws(() => p.select('x', 'in', [1]), /categories/);
  p.free();
});

test("predicate 'in' on x or y is rejected regardless of origin", () => {
  const p = new ds.Points(3, 'float64');
  p.setX([1, 2, 3]);
  p.setY([1, 2, 3]);
  assert.throws(() => p.select('x', 'in', [2]), /categories/);
  assert.throws(() => p.select('y', 'in', [2]), /categories/);
  p.originX = 5;
  p.originY = 5;
  assert.throws(() => p.select('x', 'in', [2]), /categories/);
  assert.throws(() => p.select('y', 'in', [2]), /categories/);
  p.free();
});
