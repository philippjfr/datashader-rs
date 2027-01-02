// GeoArrow and WKB against the shared fixtures in tests/fixtures/geoarrow (which the Rust core
// and datashader_rs read too), uploadArrow of GeoArrow points, apache-arrow tables and
// DatashaderLayer with a GeoArrow table.
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { test } from 'node:test';

import {
  ArrowTable,
  Canvas,
  asArrowTable,
  crsCoordinates,
  decodeWkb,
  readArrow,
  upload,
  uploadArrow,
} from '../../src/datashader.js';
import { createDatashaderLayer } from '../../src/deckgl_layer.js';

const FIXTURES = new URL('../../../../tests/fixtures/geoarrow/', import.meta.url);
const json = (name) => JSON.parse(readFileSync(new URL(name, FIXTURES), 'utf8'));
const WKB = json('wkb.json').cases;
const CRS = json('crs.json').cases;
const EXPECTED = json('expected.json').files;
const WASM_BUILT = existsSync(new URL('../../../../crates/datashader-wasm/pkg/datashader_wasm_bg.wasm', import.meta.url));

function fixture(name) {
  const b = readFileSync(new URL(name, FIXTURES));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}

const hex = (h) => (h == null ? null : Uint8Array.from(h.match(/../g) ?? [], (b) => parseInt(b, 16)));
const nanToNull = (a) => Array.from(a, (v) => (Number.isNaN(v) ? null : v));

function assertGeometry(got, want, label) {
  assert.equal(got.type, want.type, label);
  assert.ok(got.x instanceof Float64Array && got.y instanceof Float64Array, label);
  // Object.is keeps -0.0 apart from 0.
  const same = (a, b) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));
  assert.ok(same(nanToNull(got.x), want.x), `${label} x: ${nanToNull(got.x)}`);
  assert.ok(same(nanToNull(got.y), want.y), `${label} y: ${nanToNull(got.y)}`);
  assert.ok(got.offsets.every((o) => o instanceof Int32Array), label);
  assert.deepEqual(got.offsets.map((o) => Array.from(o)), want.offsets, label);
  assert.deepEqual(got.valid && Array.from(got.valid, Boolean), want.valid, label);
}

for (const c of WKB) {
  test(`decodeWkb: ${c.name}`, () => {
    const blobs = c.wkb.map(hex);
    if (c.expected.error) {
      assert.throws(() => decodeWkb(blobs), (e) => e.message.startsWith(c.expected.error), c.name);
    } else {
      assertGeometry(decodeWkb(blobs), c.expected, c.name);
    }
  });
}

test('decodeWkb rejects corrupt counts without allocating', () => {
  // A linestring claiming 2^32 - 1 vertices.
  assert.throws(() => decodeWkb([hex('0102000000ffffffff')]), /^Error: truncated WKB/);
  assert.throws(() => decodeWkb([new Uint8Array(0)]), /^Error: truncated WKB/);
  assert.throws(() => decodeWkb([hex('01e9030000')]), /^Error: truncated WKB/);
  // ISO dimension 4 is not a WKB code.
  assert.throws(() => decodeWkb([hex('01a10f0000')]), /^Error: unsupported WKB geometry type/);
});

for (const [i, c] of CRS.entries()) {
  const label = `crsCoordinates ${i}: ${c.source} ${'crs' in c ? JSON.stringify(c.crs).slice(0, 60) : '(absent)'}`;
  test(label, () => {
    if (typeof c.expected === 'string') {
      assert.equal(crsCoordinates(c.crs, c.source, c.crs_type), c.expected);
    } else {
      assert.throws(() => crsCoordinates(c.crs, c.source, c.crs_type), (e) => e.message.startsWith(c.expected.error));
    }
  });
}

test('crsCoordinates aliases and strings', () => {
  assert.equal(crsCoordinates('CRS:84'), 'lnglat');
  for (const s of ['EPSG:900913', 'ESRI:102113', 'esri:102100', 'urn:ogc:def:crs:EPSG:9.9:3857']) assert.equal(crsCoordinates(s), 'mercator', s);
  assert.equal(crsCoordinates(JSON.stringify({ id: { authority: 'EPSG', code: 3857 } })), 'mercator');
  assert.equal(crsCoordinates('GEOGCS["WGS 84",AUTHORITY["EPSG","4326"]]'), 'lnglat');
  assert.throws(() => crsCoordinates('4326'), /^Error: unsupported CRS 4326/);
  assert.throws(() => crsCoordinates('my own grid'), /^Error: unsupported CRS my own grid/);
});

for (const [file, want] of Object.entries(EXPECTED)) {
  test(`ArrowTable#geometry: ${file}`, () => {
    const table = readArrow(fixture(file));
    assert.deepEqual(table.geometryColumns(), [want.column]);
    assert.match(table.metadata(want.column)['ARROW:extension:name'], /^geoarrow\./);
    assert.deepEqual(table.metadata('value'), {});
    if (want.error) {
      assert.throws(() => table.geometry(want.column), (e) => e.message.startsWith(want.error));
      // Coordinates given explicitly replace the CRS.
      assert.equal(table.geometry(want.column, { coordinates: 'cartesian' }).coordinates, 'cartesian');
      return;
    }
    const g = table.geometry(want.column);
    assertGeometry(g, want, file);
    assert.equal(g.coordinates, want.coordinates);
    // The other columns read as before.
    assert.equal(table.column('value').length, table.numRows);
  });
}

test('single-batch separated points view the IPC buffer; others are copies', () => {
  const buf = fixture('point_struct.arrows');
  const g = readArrow(buf).geometry('geometry');
  assert.equal(g.x.buffer, buf);
  assert.equal(g.y.buffer, buf);
  for (const [file, col] of [['point_interleaved.arrows', 'geom'], ['point_chunked.arrows', 'geometry']]) {
    const b = fixture(file);
    assert.notEqual(readArrow(b).geometry(col).x.buffer, b, file);
  }
  // Unaligned input is read through copies.
  const bytes = new Uint8Array(buf);
  const shifted = new Uint8Array(bytes.length + 1);
  shifted.set(bytes, 1);
  const s = readArrow(shifted.subarray(1)).geometry('geometry');
  assert.notEqual(s.x.buffer, shifted.buffer);
  assert.deepEqual(nanToNull(s.x), nanToNull(g.x));
});

// ------------------------------------------------------------------------------- apache-arrow tables

// The shape of apache-arrow JS `Data` and `Table`: typed buffers already sliced to the
// chunk, validity bits at `offset + i`, struct children sliced with their parent.
function data(type, length, { offset = 0, nulls = null, values = null, valueOffsets = null, children = [], dictionary = null } = {}) {
  let nullBitmap = new Uint8Array(0);
  let nullCount = 0;
  if (nulls) {
    nullBitmap = new Uint8Array(Math.ceil((offset + length) / 8)).fill(255);
    for (const i of nulls) nullBitmap[(offset + i) >> 3] &= ~(1 << ((offset + i) & 7));
    nullCount = nulls.length;
  }
  return { type, length, offset, nullCount, nullBitmap, values, valueOffsets, children, dictionary };
}

const F64 = { typeId: 3, precision: 2 };
const POINT = { typeId: 13, children: [{ name: 'x', type: F64 }, { name: 'y', type: F64 }] };
const CAT = { typeId: -1, indices: { typeId: 2, bitWidth: 8, isSigned: true }, dictionary: { typeId: 5 } };

function jsTable(columns) {
  return {
    numRows: columns[0].data.reduce((s, d) => s + d.length, 0),
    schema: { fields: columns.map(({ name, type, metadata }) => ({ name, type, metadata: new Map(Object.entries(metadata ?? {})) })) },
    getChild: (name) => {
      const c = columns.find((col) => col.name === name);
      return c ? { data: c.data, length: c.data.reduce((s, d) => s + d.length, 0) } : null;
    },
  };
}

function pointChunk(xs, ys, { nulls = null, offset = 0 } = {}) {
  const n = xs.length;
  return data(POINT, n, {
    offset,
    nulls,
    children: [data(F64, n, { values: Float64Array.from(xs) }), data(F64, n, { values: Float64Array.from(ys) })],
  });
}

const GEO_META = (crs) => ({ 'ARROW:extension:name': 'geoarrow.point', 'ARROW:extension:metadata': JSON.stringify({ crs }) });
const dict = (names) => ({ toArray: () => names });

test('apache-arrow tables read like Arrow IPC', async () => {
  // point_struct.arrows' rows, the null one holding a number under its validity bit.
  const ipc = readArrow(fixture('point_struct.arrows'));
  const want = ipc.geometry('geometry');
  const x = Array.from(want.x, (v) => (Number.isNaN(v) ? 99 : v));
  const y = Array.from(want.y, (v) => (Number.isNaN(v) ? 99 : v));
  const names = ['a', 'b', 'c'];
  const table = jsTable([
    {
      name: 'geometry',
      type: POINT,
      metadata: GEO_META('OGC:CRS84'),
      // The second chunk starts at bit 3 of its bitmap, as a sliced apache-arrow chunk does.
      data: [pointChunk(x.slice(0, 2), y.slice(0, 2)), pointChunk(x.slice(2), y.slice(2), { nulls: [0], offset: 3 })],
    },
    { name: 'value', type: F64, data: [data(F64, 2, { values: Float64Array.of(0, 0.5) }), data(F64, 2, { values: Float64Array.of(1, 1.5), nulls: [0] })] },
    {
      name: 'cat',
      type: CAT,
      data: [data(CAT, 2, { values: Int8Array.of(0, 2), dictionary: dict(names) }), data(CAT, 2, { values: Int8Array.of(1, 1), nulls: [0], dictionary: dict(names) })],
    },
  ]);
  const t = asArrowTable(table);
  assert.equal(asArrowTable(table), t, 'wrapped once per table');
  assert.equal(t.numRows, 4);
  assert.deepEqual(t.names, ['geometry', 'value', 'cat']);
  assert.deepEqual(t.geometryColumns(), ['geometry']);
  assert.equal(t.metadata('geometry')['ARROW:extension:name'], 'geoarrow.point');
  const g = t.geometry('geometry');
  assert.equal(g.coordinates, 'lnglat');
  assert.equal(g.crs, 'OGC:CRS84');
  assertGeometry(g, EXPECTED['point_struct.arrows'], 'apache-arrow points');
  assert.deepEqual(nanToNull(t.column('value')), [0, 0.5, null, 1.5]);
  assert.deepEqual(Array.from(t.codes('cat')), [0, 2, -1, 1]);
  assert.deepEqual(t.categories('cat'), names);

  const cv = new Canvas({ width: 9, height: 7, xRange: [-180, 180], yRange: [-85, 85], rangeCoordinates: 'lnglat', backend: 'cpu' });
  const pts = await uploadArrow(table, { values: 'value', categories: 'cat', backend: 'cpu' });
  assert.deepEqual(pts.categoryNames, names);
  const ref = await upload(want.x, want.y, Float64Array.of(0, 0.5, NaN, 1.5), {
    backend: 'cpu', coordinates: 'lnglat', categories: Int32Array.of(0, 2, -1, 1), ncat: 3,
  });
  for (const agg of ['count', 'sum', 'count_cat']) {
    assert.deepEqual(nanToNull((await cv.points(pts, null, { agg })).data), nanToNull((await cv.points(ref, null, { agg })).data), agg);
  }
  assert.equal((await cv.points(pts, null, { agg: 'count' })).data.reduce((s, v) => s + v, 0), 3);
});

test('an empty chunk without offsets adds no rows', () => {
  const LIST = { typeId: 12, children: [{ name: 'vertices', type: POINT }] };
  const meta = { 'ARROW:extension:name': 'geoarrow.linestring', 'ARROW:extension:metadata': '{}' };
  const empty = data(LIST, 0, { valueOffsets: new Int32Array(0), children: [pointChunk([], [])] });
  const line = data(LIST, 1, { valueOffsets: Int32Array.of(0, 2), children: [pointChunk([0, 1], [0, 1])] });
  for (const chunks of [[empty, line], [empty]]) {
    const g = asArrowTable(jsTable([{ name: 'g', type: LIST, metadata: meta, data: chunks }])).geometry('g');
    const want = chunks.length === 2 ? [[0, 2]] : [[0]];
    assert.deepEqual(g.offsets.map((o) => Array.from(o)), want);
    assert.deepEqual(Array.from(g.x), chunks.length === 2 ? [0, 1] : []);
  }
});

test('apache-arrow single chunks without nulls are views; WKB binary decodes', () => {
  const xs = Float64Array.of(1, 2, 3);
  const vals = Float64Array.of(5, 6, 7);
  const blobs = WKB.find((c) => c.name === 'points little endian').wkb.map(hex);
  const bytes = new Uint8Array(blobs.reduce((s, b) => s + (b?.length ?? 0), 0));
  const offsets = new Int32Array(blobs.length + 1);
  blobs.forEach((b, i) => {
    if (b) bytes.set(b, offsets[i]);
    offsets[i + 1] = offsets[i] + (b?.length ?? 0);
  });
  const BIN = { typeId: 4 };
  const table = jsTable([
    { name: 'pt', type: POINT, metadata: GEO_META(undefined), data: [data(POINT, 3, { children: [data(F64, 3, { values: xs }), data(F64, 3, { values: xs })] })] },
    { name: 'v', type: F64, data: [data(F64, 3, { values: vals })] },
    {
      name: 'wkb',
      type: BIN,
      metadata: { 'ARROW:extension:name': 'geoarrow.wkb', 'ARROW:extension:metadata': '{"crs": "EPSG:3857"}' },
      data: [data(BIN, blobs.length, { values: bytes, valueOffsets: offsets, nulls: [2] })],
    },
  ]);
  const t = asArrowTable(table);
  assert.equal(t.column('v').buffer, vals.buffer);
  const g = t.geometry('pt');
  assert.equal(g.x.buffer, xs.buffer);
  assert.equal(g.coordinates, 'cartesian');
  const w = t.geometry('wkb');
  assert.equal(w.coordinates, 'mercator');
  assertGeometry(w, WKB.find((c) => c.name === 'points little endian').expected, 'apache-arrow wkb');
});

// ------------------------------------------------------------------------------- uploadArrow

const POINT_FILES = ['point_struct.arrows', 'point_interleaved.arrows', 'point_chunked.arrows', 'wkb.arrows'];

async function parity(backend) {
  for (const file of POINT_FILES) {
    const want = EXPECTED[file];
    const buf = fixture(file);
    const table = readArrow(buf);
    const x = Float64Array.from(want.x, (v) => v ?? NaN);
    const y = Float64Array.from(want.y, (v) => v ?? NaN);
    const values = Float64Array.from(table.column('value'));
    const ref = await upload(x, y, values, { backend, coordinates: want.coordinates });
    const cv = want.coordinates === 'lnglat'
      ? new Canvas({ width: 16, height: 12, xRange: [-180, 180], yRange: [-80, 80], rangeCoordinates: 'lnglat', backend })
      : new Canvas({ width: 16, height: 12, xRange: [-1, 5], yRange: [0, 6], backend });
    for (const source of [buf, table]) {
      const pts = await uploadArrow(source, { values: 'value', backend });
      assert.equal(pts.backend, backend);
      for (const agg of ['count', 'sum', 'max']) {
        const a = await cv.points(pts, null, { agg });
        const b = await cv.points(ref, null, { agg });
        assert.deepEqual(nanToNull(a.data), nanToNull(b.data), `${file} ${agg}`);
      }
      const n = (await cv.points(pts, null, { agg: 'count' })).data.reduce((s, v) => s + v, 0);
      assert.equal(n, want.x.filter((v) => v != null).length, file);
      pts.destroy?.();
    }
    ref.destroy?.();
  }
  // geometry names the column; coordinates override the CRS.
  const buf = fixture('point_struct.arrows');
  const lnglat = await uploadArrow(buf, { geometry: 'geometry', backend });
  const cartesian = await uploadArrow(buf, { geometry: 'geometry', coordinates: 'cartesian', backend });
  const cv = new Canvas({ width: 4, height: 4, xRange: [-180, 180], yRange: [-90, 90], backend });
  const sum = async (p) => (await cv.points(p, null, { agg: 'count' })).data.reduce((s, v) => s + v, 0);
  assert.equal(await sum(cartesian), 3);
  // Metres are far outside a range of degrees.
  assert.equal(await sum(lnglat), 0);
  const unsupported = await uploadArrow(fixture('unsupported_crs.arrows'), { coordinates: 'cartesian', backend });
  assert.equal(await sum(unsupported), 3);
}

test('uploadArrow of GeoArrow points matches upload of the same columns (cpu)', () => parity('cpu'));

test('uploadArrow of GeoArrow points matches upload of the same columns (wasm)', { skip: !WASM_BUILT && 'datashader-wasm is not built' }, async () => {
  const { registerWasmBackend } = await import('../../src/wasm.js');
  registerWasmBackend({ module: () => import('@holoviz/datashader-wasm/inline') });
  await parity('wasm');
});

test('uploadArrow refuses other geometry types and unsupported CRSs', async () => {
  for (const file of ['linestring.arrows', 'multipoint.arrows', 'polygon.arrows', 'multilinestring.arrows', 'multipolygon.arrows', 'wkb_large.arrows']) {
    await assert.rejects(
      uploadArrow(fixture(file), { backend: 'cpu' }),
      /holds (multi)?(linestring|point|polygon) geometry, but datashader-js aggregates points; lines, polygons and multipoints aggregate with datashader_rs \(Python\)/,
      file,
    );
  }
  await assert.rejects(uploadArrow(fixture('unsupported_crs.arrows'), { backend: 'cpu' }), /^Error: unsupported CRS EPSG:27700/);
  await assert.rejects(uploadArrow(fixture('point_struct.arrows'), { x: 'value', backend: 'cpu' }), /needs both x and y/);
  const arrowDir = new URL('../../../../tests/fixtures/arrow/single.arrows', import.meta.url);
  await assert.rejects(uploadArrow(readFileSync(arrowDir), { backend: 'cpu' }), /no GeoArrow geometry column/);
});

// ------------------------------------------------------------------------------- DatashaderLayer

function stubLayer(props) {
  class CompositeLayer {
    constructor(p = {}) {
      this.props = p;
      this.state = {};
      this.context = {};
    }
    setState(patch) {
      Object.assign(this.state, patch);
    }
    getCurrentLayer() {
      return this;
    }
  }
  const deck = new Proxy({ CompositeLayer }, { get: (t, k) => (k in t ? t[k] : class {}) });
  const Layer = createDatashaderLayer(deck);
  const layer = Object.create(Layer.prototype);
  const calls = [];
  layer.state = { columns: null, engine: { setData: (d) => calls.push(d) } };
  layer._clearFrame = () => {};
  layer.props = { ...Layer.defaultProps, ...props };
  for (const [k, v] of Object.entries(layer.props)) if (v != null && typeof v === 'object' && 'value' in v && 'type' in v) layer.props[k] = v.value;
  return { layer, calls };
}

test('DatashaderLayer takes points, coordinates and columns from a GeoArrow table', () => {
  const buf = fixture('point_interleaved.arrows');
  const { layer, calls } = stubLayer({ data: buf, values: 'value' });
  layer._loadData();
  assert.equal(calls.length, 1);
  assert.equal(calls[0].coordinates, 'mercator');
  assert.equal(layer._coordinates(), 'mercator');
  assert.deepEqual(Array.from(calls[0].x), [0, 2, 4]);
  assert.deepEqual(Array.from(calls[0].values), [0, 0.5, 1]);
  // The same table again uploads nothing.
  layer._loadData();
  assert.equal(calls.length, 1);
  // An explicit coordinates prop wins over the CRS.
  layer.props = { ...layer.props, coordinates: 'cartesian' };
  layer._loadData();
  assert.equal(calls.length, 2);
  assert.equal(calls[1].coordinates, 'cartesian');
  assert.equal(layer._coordinates(), 'cartesian');
  // An ArrowTable, an apache-arrow table and a typed array over IPC bytes work too.
  for (const data of [readArrow(buf), new Uint8Array(buf)]) {
    layer.props = { ...layer.props, data, coordinates: null };
    layer._loadData();
    assert.equal(calls.at(-1).coordinates, 'mercator');
  }
  assert.ok(readArrow(buf) instanceof ArrowTable);
  // Columns again: the default is longitude and latitude.
  layer.props = { ...layer.props, data: { x: Float64Array.of(1), y: Float64Array.of(2) } };
  layer._loadData();
  assert.equal(calls.at(-1).coordinates, 'lnglat');
  assert.equal(layer._coordinates(), 'lnglat');
});

test('DatashaderLayer reads a dictionary category and refuses non-point geometry', () => {
  const POINT_TABLE = jsTable([
    { name: 'geometry', type: POINT, metadata: GEO_META('EPSG:4326'), data: [pointChunk([1, 2], [3, 4])] },
    { name: 'cat', type: CAT, data: [data(CAT, 2, { values: Int8Array.of(1, 0), dictionary: dict(['p', 'q']) })] },
  ]);
  const { layer, calls } = stubLayer({ data: POINT_TABLE, category: 'cat' });
  layer._loadData();
  assert.equal(calls[0].coordinates, 'lnglat');
  assert.deepEqual(calls[0].names, ['p', 'q']);
  assert.equal(calls[0].ncat, 2);
  assert.deepEqual(Array.from(calls[0].categories), [1, 0]);
  layer.props = { ...layer.props, data: fixture('polygon.arrows'), category: null };
  assert.throws(() => layer._loadData(), /DatashaderLayer: column "geometry" holds polygon geometry, but datashader-js aggregates points/);
});
