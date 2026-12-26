// The Arrow IPC reader against the shared fixtures in tests/fixtures/arrow, which the Rust
// core and datashader_rs.read_ipc tests read too, and uploadArrow on the CPU backend.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { ArrowError, ArrowTable, Canvas, readArrow, upload, uploadArrow } from '../../src/datashader.js';

const FIXTURES = new URL('../../../../tests/fixtures/arrow/', import.meta.url);
const EXPECTED = JSON.parse(readFileSync(new URL('expected.json', FIXTURES), 'utf8'));
const TYPES = { float: Float32Array, double: Float64Array, int8: Int8Array, uint16: Uint16Array, int64: Float64Array };

function fixture(name) {
  const b = readFileSync(new URL(name, FIXTURES));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}

const nanToNull = (a) => Array.from(a, (v) => (Number.isNaN(v) ? null : v));

for (const [name, kase] of Object.entries(EXPECTED.cases)) {
  test(`${name} matches pyarrow`, () => {
    const table = readArrow(fixture(name));
    assert.ok(table instanceof ArrowTable);
    assert.equal(table.numRows, kase.num_rows);
    assert.deepEqual(table.names, Object.keys(kase.columns));
    for (const [col, exp] of Object.entries(kase.columns)) {
      if (exp.type === 'dictionary') {
        const codes = table.column(col);
        assert.ok(codes instanceof Int32Array, col);
        assert.deepEqual(Array.from(codes), exp.codes, col);
        assert.deepEqual(Array.from(table.codes(col)), exp.codes, col);
        assert.deepEqual(table.categories(col), exp.categories, col);
      } else if (exp.type === 'unsupported') {
        assert.throws(() => table.column(col), /unsupported type/, col);
      } else {
        const values = table.column(col);
        const hasNull = exp.values.includes(null);
        const want = hasNull && !exp.type.startsWith('float') && exp.type !== 'double' ? Float64Array : TYPES[exp.type];
        assert.ok(values instanceof want, `${col}: ${values.constructor.name}`);
        assert.deepEqual(nanToNull(values), exp.values.map((v) => (v === null ? null : want === Float32Array ? Math.fround(v) : v)), col);
        assert.equal(table.categories(col), null);
      }
    }
  });
}

for (const [name, needle] of Object.entries(EXPECTED.errors)) {
  test(`${name} fails`, () => {
    assert.throws(() => readArrow(fixture(name)), (e) => e instanceof ArrowError && e.message.includes(needle));
  });
}

test('single batch columns view the input', () => {
  const buf = fixture('single.arrows');
  const table = readArrow(buf);
  for (const col of ['x', 'y', 'v', 'cat', 'code8', 'u16']) assert.equal(table.column(col).buffer, buf, col);
  // Widened or converted columns are copies.
  assert.notEqual(table.codes('code8').buffer, buf);
  assert.notEqual(table.column('i64').buffer, buf);
  // An unaligned view of the same bytes is read through copies.
  const shifted = new Uint8Array(buf.byteLength + 1);
  shifted.set(new Uint8Array(buf), 1);
  const x = readArrow(shifted.subarray(1)).column('x');
  assert.notEqual(x.buffer, shifted.buffer);
  assert.deepEqual(Array.from(x), Array.from(table.column('x')));
});

test('truncations and bit flips throw ArrowError or parse, never anything else', () => {
  for (const name of ['single.arrows', 'chunked.arrow', 'int8_index.arrows']) {
    const bytes = new Uint8Array(fixture(name));
    const check = (b) => {
      try {
        const t = readArrow(b);
        for (const n of t.names) {
          for (const read of [() => t.column(n), () => t.codes(n), () => t.categories(n)]) {
            try {
              read();
            } catch (e) {
              if (!(e instanceof ArrowError)) throw e;
            }
          }
        }
      } catch (e) {
        if (!(e instanceof ArrowError)) throw new Error(`${name}: ${e.stack}`);
      }
    };
    for (let cut = 0; cut < bytes.length; cut += 3) check(bytes.subarray(0, cut));
    for (let i = 0; i < bytes.length; i++) {
      for (const bit of [0x01, 0x10, 0x80]) {
        bytes[i] ^= bit;
        check(bytes);
        bytes[i] ^= bit;
      }
    }
  }
});

test('uploadArrow aggregates like upload on the same columns', async () => {
  const buf = fixture('chunked.arrows');
  const table = readArrow(buf);
  const cv = new Canvas({ width: 8, height: 8, xRange: [-3, 10], yRange: [-10, 10], backend: 'cpu' });
  const pts = await uploadArrow(buf, { x: 'x', y: 'y', values: 'v', categories: 'cat', backend: 'cpu' });
  assert.deepEqual(pts.categoryNames, EXPECTED.cases['chunked.arrows'].columns.cat.categories);
  assert.equal(pts.ncat, 5);
  const ref = await upload(Float64Array.from(table.column('x')), Float64Array.from(table.column('y')), Float64Array.from(table.column('v')), {
    backend: 'cpu',
    categories: Int32Array.from(table.codes('cat')),
    ncat: 5,
  });
  for (const agg of ['count', 'sum', 'mean', 'count_cat']) {
    const a = await cv.points(pts, null, { agg });
    const b = await cv.points(ref, null, { agg });
    assert.deepEqual(nanToNull(a.data), nanToNull(b.data), agg);
  }
  const cat = await cv.points(pts, null, { agg: 'count_cat' });
  const codes = table.codes('cat');
  assert.equal(cat.data.reduce((s, v) => s + v, 0), codes.filter((c) => c >= 0).length);
  // An integer column as categories takes ncat from its largest code.
  const ints = await uploadArrow(table, { x: 'x', y: 'y', categories: 'code8', backend: 'cpu' });
  assert.equal(ints.ncat, 3);
  assert.equal(ints.categoryNames, null);
});

test('rawCodes views narrow dictionary indices and falls back to codes', () => {
  const buf = fixture('int8_index.arrows');
  const table = readArrow(buf);
  const raw = table.rawCodes('cat');
  assert.ok(raw instanceof Int8Array);
  assert.equal(raw.buffer, buf);
  assert.deepEqual(Array.from(raw), Array.from(table.codes('cat')));
  const chunked = readArrow(fixture('chunked.arrows'));
  assert.ok(chunked.rawCodes('cat') instanceof Int32Array);
  assert.deepEqual(Array.from(chunked.rawCodes('cat')), Array.from(chunked.codes('cat')));
});

test('metadata-V4 union columns do not misalign later columns', () => {
  // Generated with pyarrow: table({'u': sparse/dense union, 'x': float64([1.5, 2.5])}) in V4 and V5.
  const streams = [
    ['sparse V4', '/////+AAAAAQAAAAAAAKAAwABgAFAAgACgAAAAABAwAEAAAAnP///wQAAAACAAAANAAAAAQAAACY////AAABAxAAAAAYAAAABAAAAAAAAAABAAAAeAAGAAgABgAGAAAAAAACAMT///8AAAEOFAAAACAAAAAEAAAAAQAAADQAAAABAAAAdQAAAAgACAAAAAQACAAAAAQAAAABAAAAAAAAABAAFAAIAAYABwAMAAAAEAAQAAAAAAABAhAAAAAcAAAABAAAAAAAAAABAAAAMAAAAAgADAAIAAcACAAAAAAAAAFAAAAAAAAAAP/////oAAAAFAAAAAAAAAAMABYABgAFAAgADAAMAAAAAAMDABgAAAAoAAAAAAAAAAAACgAYAAwABAAIAAoAAAB8AAAAEAAAAAIAAAAAAAAAAAAAAAYAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAABAAAAAAAAAAGAAAAAAAAAAAAAAAAAAAABgAAAAAAAAAEAAAAAAAAAAAAAAAAwAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAACAAAAAAAAAAAAAAAAAPg/AAAAAAAABED/////AAAAAA=='],
    ['sparse V5', '/////+AAAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAEAAAAnP///wQAAAACAAAANAAAAAQAAACY////AAABAxAAAAAYAAAABAAAAAAAAAABAAAAeAAGAAgABgAGAAAAAAACAMT///8AAAEOFAAAACAAAAAEAAAAAQAAADQAAAABAAAAdQAAAAgACAAAAAQACAAAAAQAAAABAAAAAAAAABAAFAAIAAYABwAMAAAAEAAQAAAAAAABAhAAAAAcAAAABAAAAAAAAAABAAAAMAAAAAgADAAIAAcACAAAAAAAAAFAAAAAAAAAAP/////YAAAAFAAAAAAAAAAMABYABgAFAAgADAAMAAAAAAMEABgAAAAoAAAAAAAAAAAACgAYAAwABAAIAAoAAABsAAAAEAAAAAIAAAAAAAAAAAAAAAUAAAAAAAAAAAAAAAIAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAEAAAAAAAAAAYAAAAAAAAAAAAAAAAAAAAGAAAAAAAAAAQAAAAAAAAAAAAAAADAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAIAAAAAAAAAAAAAAAAA+D8AAAAAAAAEQP////8AAAAA'],
    ['dense V4', '/////+gAAAAQAAAAAAAKAAwABgAFAAgACgAAAAABAwAMAAAACAAIAAAABAAIAAAABAAAAAIAAAA0AAAABAAAAJT///8AAAEDEAAAABgAAAAEAAAAAAAAAAEAAAB4AAYACAAGAAYAAAAAAAIAwP///wAAAQ4UAAAAIAAAAAQAAAABAAAAOAAAAAEAAAB1AAAACAAMAAYACAAIAAAAAAABAAQAAAABAAAAAAAAABAAFAAIAAYABwAMAAAAEAAQAAAAAAABAhAAAAAcAAAABAAAAAAAAAABAAAAMAAAAAgADAAIAAcACAAAAAAAAAFAAAAA//////gAAAAUAAAAAAAAAAwAFgAGAAUACAAMAAwAAAAAAwMAGAAAADAAAAAAAAAAAAAKABgADAAEAAgACgAAAIwAAAAQAAAAAgAAAAAAAAAAAAAABwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAACAAAAAAAAAAIAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAABAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAEAAAAAAAAAAAAAAAAwAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAKAAAAAAAAABQAAAAAAAAAAAAAAAAA+D8AAAAAAAAEQP////8AAAAA'],
    ['dense V5', '/////+gAAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAMAAAACAAIAAAABAAIAAAABAAAAAIAAAA0AAAABAAAAJT///8AAAEDEAAAABgAAAAEAAAAAAAAAAEAAAB4AAYACAAGAAYAAAAAAAIAwP///wAAAQ4UAAAAIAAAAAQAAAABAAAAOAAAAAEAAAB1AAAACAAMAAYACAAIAAAAAAABAAQAAAABAAAAAAAAABAAFAAIAAYABwAMAAAAEAAQAAAAAAABAhAAAAAcAAAABAAAAAAAAAABAAAAMAAAAAgADAAIAAcACAAAAAAAAAFAAAAA/////+gAAAAUAAAAAAAAAAwAFgAGAAUACAAMAAwAAAAAAwQAGAAAADAAAAAAAAAAAAAKABgADAAEAAgACgAAAHwAAAAQAAAAAgAAAAAAAAAAAAAABgAAAAAAAAAAAAAAAgAAAAAAAAAIAAAAAAAAAAgAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAEAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAQAAAAAAAAAAAAAAADAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAoAAAAAAAAAFAAAAAAAAAAAAAAAAAD4PwAAAAAAAARA/////wAAAAA='],
  ];
  for (const [label, b64] of streams) {
    const bytes = new Uint8Array(Buffer.from(b64, 'base64'));
    const table = readArrow(bytes);
    assert.deepEqual(table.names, ['u', 'x'], label);
    assert.deepEqual(Array.from(table.column('x')), [1.5, 2.5], label);
    assert.throws(() => table.column('u'), /unsupported type/, label);
  }
});
