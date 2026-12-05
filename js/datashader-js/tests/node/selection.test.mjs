// Selection checks in Node for src/ and the bundles, against datashader-core's fixture and,
// when datashader-wasm is built, against its Selection.
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { test } from 'node:test';

const fixture = JSON.parse(
  readFileSync(new URL('../../../../crates/datashader-core/tests/fixtures/selections.json', import.meta.url), 'utf8'),
);
const hex = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
const unhex = (s) => Uint8Array.from(s.match(/../g) ?? [], (h) => parseInt(h, 16));

/** xorshift32, so the random cases are the same on every run. */
function rng(seed) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 2 ** 32;
  };
}

function randomBools(r, n) {
  const v = new Array(n).fill(false);
  const density = r();
  let i = 0;
  while (i < n) {
    const end = Math.min(n, i + 1 + Math.floor(r() * (1 + n / 4)));
    const mode = Math.floor(r() * 4);
    for (let j = i; j < end; j++) v[j] = mode === 1 ? true : mode >= 2 ? r() < density : false;
    i = end;
  }
  return v;
}

const where = (v) => v.flatMap((b, i) => (b ? [i] : []));

const entries = ['../../src/datashader.js', '../../dist/datashader.mjs', '../../dist/datashader.min.mjs'];

for (const entry of entries) {
  const url = new URL(entry, import.meta.url);
  const skip = !existsSync(url) && 'not built';

  test(`${entry}: encoding is byte-identical to datashader-core`, { skip }, async () => {
    const { Selection } = await import(url);
    for (const c of fixture.cases) {
      const s = Selection.fromIndices(c.len, c.indices);
      for (const [a, b] of c.ranges) s.setRange(a, b);
      assert.equal(s.count(), c.count, c.name);
      assert.equal(hex(s.encode()), c.encoded, c.name);
      assert.ok(Selection.decode(unhex(c.encoded)).equals(s), c.name);
    }
  });

  test(`${entry}: bits past the length do not reach the encoding`, { skip }, async () => {
    const { Selection } = await import(url);
    for (const n of [70, 65536 + 70]) {
      const s = Selection.fromIndices(n, [n - 1]);
      const clean = s.encode();
      s.words[s.words.length - 1] = 0xffffffff;
      s.words[s.words.length - 2] |= 0x80000000;
      assert.equal(hex(s.encode()), hex(clean));
      assert.equal(Selection.decode(s.encode()).count(), 1);
    }
  });

  test(`${entry}: set operations match a boolean model`, { skip }, async () => {
    const { Selection } = await import(url);
    const r = rng(12345);
    for (const n of [0, 1, 31, 32, 33, 63, 64, 65, 1000, 65536, 140001]) {
      for (let rep = 0; rep < 4; rep++) {
        const a = randomBools(r, n);
        const b = randomBools(r, n);
        const sa = Selection.fromBools(a);
        const sb = Selection.fromBools(b);
        assert.equal(sa.words.length % 2, 0);
        assert.deepEqual([...sa.toIndices()], where(a));
        assert.equal(sa.count(), where(a).length);
        const model = (f) => where(a.map((x, i) => f(x, b[i])));
        assert.deepEqual([...sa.clone().and(sb).toIndices()], model((x, y) => x && y));
        assert.deepEqual([...sa.clone().or(sb).toIndices()], model((x, y) => x || y));
        assert.deepEqual([...sa.clone().xor(sb).toIndices()], model((x, y) => x !== y));
        assert.deepEqual([...sa.clone().andNot(sb).toIndices()], model((x, y) => x && !y));
        assert.deepEqual([...sa.clone().invert().toIndices()], model((x) => !x));
        for (const s of [sa, sa.clone().invert(), sa.clone().xor(sb)]) {
          assert.ok(Selection.decode(s.encode()).equals(s));
          assert.ok(Selection.fromWords(n, s.words).equals(s));
        }
      }
    }
  });

  test(`${entry}: predicates and errors`, { skip }, async () => {
    const { Selection, select } = await import(url);
    const v = new Float32Array([1, 2, NaN, 3, -1]);
    assert.deepEqual([...select(v, 'gt', [1]).toIndices()], [1, 3]);
    assert.deepEqual([...select(v, 'between', [1, 2]).toIndices()], [0, 1]);
    assert.deepEqual([...select(v, 'isnan').toIndices()], [2]);
    assert.deepEqual([...select(v, 'notnan').toIndices()], [0, 1, 3, 4]);
    assert.deepEqual([...select(Int32Array.from([0, 3, -1, 3]), 'in', [3, -1]).toIndices()], [1, 2, 3]);
    assert.throws(() => select(v, 'gt'), /argument/);
    assert.throws(() => select(v, 'eq', [1]), /unknown predicate/);
    const s = new Selection(10);
    assert.throws(() => s.and(new Selection(11)), /cannot be combined/);
    assert.throws(() => s.get(10), /out of range/);
    assert.throws(() => Selection.fromWords(10, [1 << 10, 0]), /past the length/);
    assert.throws(() => Selection.decode(new Uint8Array(3)), /not an encoded selection/);
    const enc = Selection.fromIndices(100, [1, 2]).encode();
    assert.throws(() => Selection.decode(enc.subarray(0, enc.length - 1)), /truncated/);
  });
}

const wasmPkg = new URL('../../../../crates/datashader-wasm/pkg/datashader_wasm.js', import.meta.url);
test('words interoperate with datashader-wasm', { skip: !existsSync(wasmPkg) && 'datashader-wasm not built' }, async () => {
  const { Selection } = await import('../../src/datashader.js');
  const wasm = await import(wasmPkg);
  wasm.initSync({ module: readFileSync(new URL('datashader_wasm_bg.wasm', wasmPkg)) });
  const js = Selection.fromIndices(1000, [0, 31, 32, 63, 64, 999]);
  const w = wasm.Selection.fromWords(js.length, js.words);
  assert.deepEqual([...w.toIndices()], [...js.toIndices()]);
  assert.deepEqual(w.encode(), js.encode());
  assert.ok(Selection.fromWords(1000, w.words().slice()).equals(js));
  w.free();
});
