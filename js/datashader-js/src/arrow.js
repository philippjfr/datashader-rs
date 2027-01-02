// A minimal Arrow IPC reader: columns as typed arrays that view the input in place.
//
// The same layout rules as datashader-core's `arrow` module (crates/datashader-core/src/
// arrow.rs) and datashader_rs.read_ipc; tests/fixtures/arrow holds all three to pyarrow.

/**
 * @typedef {Float32Array | Float64Array | Int8Array | Int16Array | Int32Array | Uint8Array
 *   | Uint16Array | Uint32Array} ColumnArray
 */

import { NAT } from './time.js';
import { decodeColumn, geoarrowNames } from './geoarrow.js';

/** @typedef {import('./geoarrow.js').Geometry} Geometry */
/** @typedef {import('./geoarrow.js').ArrayChunk} ArrayChunk */
/** @typedef {import('./datashader.js').Coordinates} Coordinates */

const TYPE_NAMES = [
  'none', 'null', 'int', 'float', 'binary', 'utf8', 'bool', 'decimal', 'date', 'time', 'timestamp',
  'interval', 'list', 'struct', 'union', 'fixed_size_binary', 'fixed_size_list', 'map', 'duration',
  'large_binary', 'large_utf8', 'large_list', 'run_end_encoded', 'binary_view', 'utf8_view',
  'list_view', 'large_list_view',
];

const ARRAYS = {
  float32: Float32Array,
  float64: Float64Array,
  int8: Int8Array,
  int16: Int16Array,
  int32: Int32Array,
  uint8: Uint8Array,
  uint16: Uint16Array,
  uint32: Uint32Array,
  int64: BigInt64Array,
  uint64: BigUint64Array,
};

/** Thrown for Arrow data that cannot be parsed or a column that cannot be read. */
export class ArrowError extends Error {
  constructor(message) {
    super(message);
    this.name = 'ArrowError';
  }
}

function fail(msg) {
  throw new ArrowError(msg);
}

// FlatBuffers, read with every offset bounds-checked.
class Table {
  constructor(view, pos) {
    const len = view.byteLength;
    if (pos < 0 || pos + 4 > len) fail('flatbuffer offset out of bounds');
    const vtable = pos - view.getInt32(pos, true);
    if (vtable < 0 || vtable + 4 > len) fail('flatbuffer vtable out of bounds');
    const vtableLen = view.getUint16(vtable, true);
    if (vtableLen < 4 || vtable + vtableLen > len) fail('flatbuffer vtable out of bounds');
    Object.assign(this, { view, pos, vtable, vtableLen });
  }

  static root(view) {
    return new Table(view, deref(view, 0));
  }

  field(i) {
    const slot = 4 + 2 * i;
    if (slot + 2 > this.vtableLen) return null;
    const off = this.view.getUint16(this.vtable + slot, true);
    return off === 0 ? null : this.pos + off;
  }

  scalar(i, size, dflt, read) {
    const p = this.field(i);
    if (p === null) return dflt;
    if (p + size > this.view.byteLength) fail('field out of bounds');
    return read(p);
  }

  u8(i, d = 0) {
    return this.scalar(i, 1, d, (p) => this.view.getUint8(p));
  }

  i16(i, d = 0) {
    return this.scalar(i, 2, d, (p) => this.view.getInt16(p, true));
  }

  i32(i, d = 0) {
    return this.scalar(i, 4, d, (p) => this.view.getInt32(p, true));
  }

  i64(i, d = 0) {
    return this.scalar(i, 8, d, (p) => Number(this.view.getBigInt64(p, true)));
  }

  table(i) {
    const p = this.field(i);
    return p === null ? null : new Table(this.view, deref(this.view, p));
  }

  vector(i, elem) {
    const p = this.field(i);
    if (p === null) return null;
    const start = deref(this.view, p);
    if (start + 4 > this.view.byteLength) fail('flatbuffer vector out of bounds');
    const len = this.view.getUint32(start, true);
    if (start + 4 + len * elem > this.view.byteLength) fail('flatbuffer vector out of bounds');
    return [start + 4, len];
  }

  string(i) {
    const v = this.vector(i, 1);
    if (!v) return null;
    return decoder.decode(new Uint8Array(this.view.buffer, this.view.byteOffset + v[0], v[1]));
  }

  tables(i) {
    const v = this.vector(i, 4);
    if (!v) return [];
    const out = [];
    for (let k = 0; k < v[1]; k++) out.push(new Table(this.view, deref(this.view, v[0] + 4 * k)));
    return out;
  }
}

const decoder = new TextDecoder();

function deref(view, pos) {
  if (pos + 4 > view.byteLength) fail('flatbuffer offset out of bounds');
  const p = pos + view.getUint32(pos, true);
  if (p >= view.byteLength) fail('flatbuffer offset out of bounds');
  return p;
}

function intType(t, dflt = 0) {
  const bits = t.i32(0, dflt);
  if (![8, 16, 32, 64].includes(bits)) fail(`unsupported integer width ${bits}`);
  return `${t.u8(1, 0) ? '' : 'u'}int${bits}`;
}

// The deepest nesting of child fields accepted in a schema.
const MAX_DEPTH = 64;

// A Field's custom_metadata: KeyValue tables of a key and a value string.
function fieldMetadata(field) {
  /** @type {Record<string, string>} */
  const out = {};
  for (const kv of field.tables(6)) {
    const key = kv.string(0);
    if (key != null) out[key] = kv.string(1) ?? '';
  }
  return out;
}

function parseNode(field, depth, budget) {
  if (depth > MAX_DEPTH) fail(`schema nested deeper than ${MAX_DEPTH} levels`);
  if (--budget.left < 0) fail('schema lists more fields than its metadata can hold');
  const typeId = field.u8(2, 0);
  const ty = field.table(3);
  const children = field.tables(5).map((c) => parseNode(c, depth + 1, budget));
  let type;
  let buffers;
  let variadic = false;
  switch (typeId) {
    case 2:
      if (!ty) fail('Int type without parameters');
      type = intType(ty);
      buffers = 2;
      break;
    case 3: {
      const p = ty ? ty.i16(0, 0) : 0;
      if (p > 2 || p < 0) fail(`unknown float precision ${p}`);
      type = `float${[16, 32, 64][p]}`;
      buffers = 2;
      break;
    }
    case 5: case 20: case 4: case 19:
      type = TYPE_NAMES[typeId];
      buffers = 3;
      break;
    case 1: case 22:
      type = TYPE_NAMES[typeId];
      buffers = 0;
      break;
    case 10:
      // TimeUnit: SECOND, MILLISECOND, MICROSECOND, NANOSECOND.
      type = `timestamp[${['s', 'ms', 'us', 'ns'][ty ? ty.i16(0, 0) : 0] ?? fail('unknown timestamp unit')}]`;
      buffers = 2;
      break;
    case 8:
      // DateUnit: DAY (int32), MILLISECOND (int64, the default).
      type = (ty ? ty.i16(0, 1) : 1) === 0 ? 'date32' : 'date64';
      buffers = 2;
      break;
    case 6: case 7: case 9: case 11: case 15: case 18: case 12: case 21: case 17:
      type = TYPE_NAMES[typeId];
      buffers = 2;
      break;
    case 13: case 16:
      type = TYPE_NAMES[typeId];
      buffers = 1;
      break;
    case 14:
      // Sparse unions have only type ids, dense ones also offsets (no validity since v5).
      type = 'union';
      buffers = ty && ty.i16(0, 0) === 1 ? 2 : 1;
      break;
    case 23: case 24:
      type = TYPE_NAMES[typeId];
      buffers = 2;
      variadic = true;
      break;
    case 25: case 26:
      type = TYPE_NAMES[typeId];
      buffers = 3;
      break;
    default:
      fail(`unknown Arrow type id ${typeId}`);
  }
  const d = field.table(4);
  let dictionary = null;
  if (d) {
    const it = d.table(1);
    dictionary = { id: d.i64(0, 0), index: it ? intType(it, 32) : 'int32' };
  }
  // A dictionary-encoded field stores only its indices (validity and data) in a batch; the
  // value type's children live in the dictionary batch.
  return {
    name: field.string(0) ?? '',
    type,
    dictionary,
    buffers: dictionary ? 2 : buffers,
    variadic: dictionary ? false : variadic,
    children: dictionary ? [] : children,
    listSize: typeId === 16 && ty ? ty.i32(0, 0) : 0,
  };
}

// Types kept with their buffers and children for GeoArrow columns.
const NESTED = new Set(['list', 'large_list', 'struct', 'fixed_size_list', 'binary', 'large_binary']);

const WIDTH = { int8: 1, uint8: 1, int16: 2, uint16: 2, int32: 4, uint32: 4, int64: 8, uint64: 8, float32: 4, float64: 8 };

/** Time column types: their unit as epoch counts, storage and the factor to that unit. */
const TIME_TYPES = {
  'timestamp[s]': ['s', BigInt64Array, 1n],
  'timestamp[ms]': ['ms', BigInt64Array, 1n],
  'timestamp[us]': ['us', BigInt64Array, 1n],
  'timestamp[ns]': ['ns', BigInt64Array, 1n],
  date32: ['s', Int32Array, 86400n],
  date64: ['ms', BigInt64Array, 1n],
};
for (const [type, [, Src]] of Object.entries(TIME_TYPES)) WIDTH[type] = Src.BYTES_PER_ELEMENT;

class BatchCursor {
  constructor(rb, body, bodyLen, version = 4) {
    if (rb.table(3)) fail('compressed IPC bodies are not supported; write the data without compression');
    this.view = rb.view;
    this.body = body;
    this.bodyLen = bodyLen;
    this.version = version;
    this.nodes = rb.vector(1, 16) ?? [0, 0];
    this.buffers = rb.vector(2, 16) ?? [0, 0];
    this.variadic = rb.vector(4, 8) ?? [0, 0];
    this.nextNode = 0;
    this.nextBuffer = 0;
    this.nextVariadic = 0;
  }

  i64(p) {
    return Number(this.view.getBigInt64(p, true));
  }

  node() {
    if (this.nextNode >= this.nodes[1]) fail('record batch has fewer field nodes than the schema');
    const p = this.nodes[0] + 16 * this.nextNode++;
    const len = this.i64(p);
    const nulls = this.i64(p + 8);
    if (len < 0 || nulls < 0 || nulls > len) fail('invalid field node');
    return [len, nulls];
  }

  buffer() {
    if (this.nextBuffer >= this.buffers[1]) fail('record batch has fewer buffers than the schema');
    const p = this.buffers[0] + 16 * this.nextBuffer++;
    const offset = this.i64(p);
    const len = this.i64(p + 8);
    if (offset < 0 || len < 0 || offset + len > this.bodyLen) fail('buffer outside the message body');
    return { offset: this.body + offset, len };
  }

  skip(node) {
    this.raw(node);
  }

  // A field's node and buffers, and its children's, as stored.
  raw(node) {
    const [len, nullCount] = this.node();
    let n = node.buffers;
    if (this.version < 4 && node.type === 'union' && !node.dictionary) n += 1;
    if (node.variadic) {
      if (this.nextVariadic >= this.variadic[1]) fail('missing variadic buffer count');
      n += Math.max(0, this.i64(this.variadic[0] + 8 * this.nextVariadic++));
    }
    const buffers = [];
    for (let i = 0; i < n; i++) buffers.push(this.buffer());
    const children = node.children.map((c) => this.raw(c));
    return { raw: true, node, len, nullCount, buffers, children };
  }

  chunk(node) {
    const type = node.dictionary ? node.dictionary.index : node.type;
    const utf8 = type === 'utf8' || type === 'large_utf8';
    const width = utf8 ? 0 : WIDTH[type];
    if (width === undefined) {
      if (!node.dictionary && NESTED.has(node.type)) return this.raw(node);
      this.skip(node);
      return null;
    }
    const [len, nullCount] = this.node();
    const v = this.buffer();
    const validity = nullCount > 0 ? v : null;
    if (validity && validity.len < Math.ceil(len / 8)) fail('validity bitmap shorter than the column');
    let chunk;
    if (utf8) {
      const offsets = this.buffer();
      const data = this.buffer();
      if (len > 0 && offsets.len < (len + 1) * (type === 'large_utf8' ? 8 : 4)) {
        fail('string offsets shorter than the column');
      }
      chunk = { len, nullCount, validity, offsets, data };
    } else {
      const data = this.buffer();
      if (data.len < len * width) fail('data buffer shorter than the column');
      chunk = { len, nullCount, validity, offsets: null, data };
    }
    for (const c of node.children) this.skip(c);
    return chunk;
  }
}

function bytesOf(source) {
  if (source instanceof ArrayBuffer || (typeof SharedArrayBuffer !== 'undefined' && source instanceof SharedArrayBuffer)) {
    return new Uint8Array(source);
  }
  if (ArrayBuffer.isView(source)) return new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
  throw new TypeError('Arrow data must be an ArrayBuffer or a typed array / DataView over one');
}

/**
 * Parses an Arrow IPC stream or file (detected by the `ARROW1` magic).
 *
 * A column is a typed array viewing `source` when it is one record batch without nulls and
 * aligned; otherwise it is assembled into a new array. Float and 8 to 32 bit integer
 * columns keep their type; int64/uint64 columns and integer columns with nulls become
 * Float64Array, nulls NaN. Dictionary-encoded string columns read as Int32Array codes (-1
 * for nulls) with their strings from {@link ArrowTable#categories}. Other column types are
 * listed in `names` but throw when read. Compressed bodies are rejected.
 *
 * @param {ArrayBuffer | ArrayBufferView} source
 * @returns {ArrowTable}
 */
export function readArrow(source) {
  const bytes = bytesOf(source);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = bytes.length >= 6 && String.fromCharCode(...bytes.subarray(0, 6)) === 'ARROW1';
  let pos = 0;
  let end = bytes.length;
  if (magic) {
    const tail = String.fromCharCode(...bytes.subarray(bytes.length - 6)) === 'ARROW1';
    if (bytes.length < 18 || !tail) fail('truncated Arrow IPC file');
    const footer = view.getUint32(bytes.length - 10, true);
    end = bytes.length - 10 - footer;
    if (end < 8) fail('invalid Arrow IPC file footer');
    pos = 8;
  }
  let nodes = null;
  const fields = [];
  const chunks = [];
  const dictionaries = new Map();
  let numRows = 0;
  let batchesSeen = false;
  while (pos + 4 <= end) {
    let len = view.getUint32(pos, true);
    pos += 4;
    if (len === 0xffffffff) {
      if (pos + 4 > end) break;
      len = view.getUint32(pos, true);
      pos += 4;
    }
    if (len === 0) break;
    const metaEnd = pos + len;
    if (metaEnd > end) fail('message metadata past the end of the buffer');
    const meta = new DataView(bytes.buffer, bytes.byteOffset + pos, len);
    const message = Table.root(meta);
    const version = message.i16(0, 0);
    if (version < 3) fail(`Arrow metadata version V${version + 1} is not supported`);
    const headerType = message.u8(1, 0);
    const header = message.table(2);
    const bodyLen = message.i64(3, 0);
    const body = metaEnd;
    if (bodyLen < 0 || body + bodyLen > end) fail('message body past the end of the buffer');
    if (headerType === 1 && header) {
      if (header.i16(0, 0) !== 0) fail('big-endian Arrow data is not supported');
      const fs = header.tables(1);
      // A Field table takes at least 16 bytes, so this never limits a real schema, but a
      // flatbuffer that lists the same child table many times cannot expand exponentially.
      const budget = { left: Math.floor(len / 8) };
      nodes = fs.map((f) => parseNode(f, 0, budget));
      fields.length = 0;
      fs.forEach((f, i) => fields.push({ name: nodes[i].name, type: nodes[i].type, dictionary: nodes[i].dictionary, metadata: fieldMetadata(f) }));
      chunks.length = 0;
      for (let i = 0; i < nodes.length; i++) chunks.push([]);
    } else if (headerType === 2 && header) {
      if (!nodes) fail('dictionary before the schema');
      const id = header.i64(0, 0);
      const delta = header.u8(2, 0) !== 0;
      const rb = header.table(1);
      if (!rb) fail('dictionary batch without data');
      const cursor = new BatchCursor(rb, body - pos, bodyLen, version);
      const owner = nodes.find((n) => n.dictionary && n.dictionary.id === id);
      let chunk = null;
      if (owner && (owner.type === 'utf8' || owner.type === 'large_utf8')) {
        chunk = cursor.chunk({ ...owner, dictionary: null, buffers: 3 });
      }
      const entry = dictionaries.get(id) ?? [];
      if (!delta && entry.length) {
        if (batchesSeen) {
          fail('dictionary replacement between batches is not supported; write one dictionary per column or use deltas');
        }
        entry.length = 0;
      }
      if (chunk) entry.push(shift(chunk, pos));
      dictionaries.set(id, entry);
    } else if (headerType === 3 && header) {
      if (!nodes) fail('record batch before the schema');
      const rows = header.i64(0, 0);
      if (rows < 0) fail('negative batch length');
      const cursor = new BatchCursor(header, body - pos, bodyLen, version);
      nodes.forEach((node, c) => {
        const chunk = cursor.chunk(node);
        if (chunk && chunk.len !== rows) fail('column length differs from the batch length');
        if (chunk) chunks[c].push(shift(chunk, pos));
      });
      numRows += rows;
      batchesSeen = true;
    } else {
      fail(`unexpected IPC message type ${headerType}`);
    }
    pos = body + bodyLen;
  }
  if (!nodes) fail('no schema message in the Arrow IPC data');
  return new ArrowTable(bytes, fields, chunks, dictionaries, numRows);
}

// Buffer offsets are read relative to the message metadata; make them relative to `bytes`.
function shift(chunk, by) {
  const s = (b) => b && { offset: b.offset + by, len: b.len };
  if (chunk.raw) return { ...chunk, buffers: chunk.buffers.map(s), children: chunk.children.map((c) => shift(c, by)) };
  return { ...chunk, validity: s(chunk.validity), offsets: s(chunk.offsets), data: s(chunk.data) };
}

// A typed array over a buffer of `bytes`: a view when aligned, else a copy.
function typed(bytes, buf, Type) {
  const n = Math.floor(buf.len / Type.BYTES_PER_ELEMENT);
  const at = bytes.byteOffset + buf.offset;
  if (at % Type.BYTES_PER_ELEMENT === 0) return new Type(bytes.buffer, at, n);
  return new Type(bytes.slice(buf.offset, buf.offset + n * Type.BYTES_PER_ELEMENT).buffer);
}

const FLOATS = { float32: Float32Array, float64: Float64Array };

// A raw IPC chunk in the layout the GeoArrow decoder reads.
/** @returns {ArrayChunk} */
function arrayChunk(bytes, raw) {
  const { node, len, nullCount, buffers } = raw;
  const type = node.type;
  const validity = nullCount > 0 && buffers[0]?.len > 0 ? bytes.subarray(buffers[0].offset, buffers[0].offset + buffers[0].len) : null;
  if (validity && validity.length < Math.ceil(len / 8)) fail('validity bitmap shorter than the column');
  let offsets = null;
  let values = null;
  if (type === 'list' || type === 'large_list' || type === 'binary' || type === 'large_binary') {
    offsets = typed(bytes, buffers[1], type.startsWith('large') ? BigInt64Array : Int32Array);
    if (len > 0 && offsets.length < len + 1) fail('offsets shorter than the column');
    if (type.endsWith('binary')) values = bytes.subarray(buffers[2].offset, buffers[2].offset + buffers[2].len);
  } else if (type in FLOATS && !node.dictionary) {
    values = typed(bytes, buffers[1], FLOATS[type]);
  }
  return {
    type,
    length: len,
    offset: 0,
    nullCount,
    validity,
    offsets,
    values,
    children: raw.children.map((c) => arrayChunk(bytes, c)),
    names: node.children.map((c) => c.name),
    listSize: node.listSize,
  };
}

function isValid(bytes, validity, i) {
  return !validity || (bytes[validity.offset + (i >> 3)] & (1 << (i & 7))) !== 0;
}

/** The columns of an Arrow IPC buffer; see {@link readArrow}. */
export class ArrowTable {
  constructor(bytes, fields, chunks, dictionaries, numRows) {
    /** @type {number} */
    this.numRows = numRows;
    this._bytes = bytes;
    this._fields = fields;
    this._chunks = chunks;
    this._dictionaries = dictionaries;
    this._cache = new Map();
  }

  /** Every column name, readable or not. @type {string[]} */
  get names() {
    return this._fields.map((f) => f.name);
  }

  _index(name) {
    const i = this._fields.findIndex((f) => f.name === name);
    if (i < 0) fail(`no column ${JSON.stringify(name)} in the Arrow data`);
    return i;
  }

  /**
   * The Arrow type of a column, e.g. `float32` or `dictionary<int8, utf8>`.
   * @param {string} name
   */
  dtype(name) {
    const f = this._fields[this._index(name)];
    return f.dictionary ? `dictionary<${f.dictionary.index}, ${f.type}>` : f.type;
  }

  /**
   * A column as a typed array: a view when it is one aligned chunk without nulls.
   * @param {string} name
   * @returns {ColumnArray}
   */
  column(name) {
    if (!this._cache.has(name)) {
      const c = this._index(name);
      const f = this._fields[c];
      if (f.dictionary && f.type !== 'utf8' && f.type !== 'large_utf8') {
        fail(`column ${JSON.stringify(name)} has a dictionary of ${f.type}, not strings`);
      }
      this._cache.set(name, this._read(c, !!f.dictionary));
    }
    return this._cache.get(name);
  }

  /**
   * Category codes as an Int32Array: a dictionary column's codes, or an integer column's
   * values, with -1 for nulls and values that do not fit.
   * @param {string} name
   * @returns {Int32Array}
   */
  codes(name) {
    const c = this._index(name);
    const f = this._fields[c];
    if (f.dictionary) return /** @type {Int32Array} */ (this.column(name));
    if (!(f.type in WIDTH) || f.type.startsWith('float')) {
      fail(`column ${JSON.stringify(name)} has type ${f.type}; categories need integers or a dictionary`);
    }
    return /** @type {Int32Array} */ (this._read(c, true));
  }

  /**
   * The codes of a dictionary column as stored, without widening to int32, when they are
   * one chunk without nulls (upload converts them itself); otherwise {@link ArrowTable#codes}.
   * @param {string} name
   * @returns {ColumnArray}
   */
  rawCodes(name) {
    const c = this._index(name);
    const f = this._fields[c];
    const chunks = this._chunks[c];
    const type = f.dictionary?.index;
    if (type && chunks.length === 1 && chunks[0].nullCount === 0 && !type.endsWith('64') && type !== 'uint32') {
      const Src = ARRAYS[type];
      const at = this._bytes.byteOffset + chunks[0].data.offset;
      if (at % Src.BYTES_PER_ELEMENT === 0) return new Src(this._bytes.buffer, at, chunks[0].len);
    }
    return this.codes(name);
  }

  /**
   * A timestamp or date column as int64 counts of its unit since the Unix epoch, nulls as NaT
   * (-2^63): the form {@link Points#setTimes} takes. Timestamps keep their unit (a timezone
   * only labels them; the values are UTC), date32 days become seconds and date64 stays in
   * milliseconds. A view when the column is one aligned int64 chunk without nulls.
   * @param {string} name
   * @returns {{times: BigInt64Array, unit: 's' | 'ms' | 'us' | 'ns'}}
   */
  times(name) {
    const c = this._index(name);
    const f = this._fields[c];
    const spec = f.dictionary ? null : TIME_TYPES[f.type];
    if (!spec) fail(`column ${JSON.stringify(name)} has type ${this.dtype(name)}, not a timestamp or date`);
    const [unit, Src, scale] = spec;
    const chunks = this._chunks[c];
    const bytes = this._bytes;
    if (Src === BigInt64Array && chunks.length === 1 && chunks[0].nullCount === 0) {
      const at = bytes.byteOffset + chunks[0].data.offset;
      if (at % 8 === 0) return { times: new BigInt64Array(bytes.buffer, at, chunks[0].len), unit };
    }
    const out = new BigInt64Array(this.numRows);
    let k = 0;
    for (const ch of chunks) {
      const raw = new Src(bytes.slice(ch.data.offset, ch.data.offset + ch.len * Src.BYTES_PER_ELEMENT).buffer);
      for (let i = 0; i < ch.len; i++, k++) {
        if (!isValid(bytes, ch.validity, i)) out[k] = NAT;
        else out[k] = Src === Int32Array ? BigInt(raw[i]) * scale : /** @type {bigint} */ (raw[i]);
      }
    }
    return { times: out, unit };
  }

  /**
   * The strings of a dictionary-encoded column, indexed by its codes, or null.
   * @param {string} name
   * @returns {string[] | null}
   */
  categories(name) {
    const f = this._fields[this._index(name)];
    if (!f.dictionary || (f.type !== 'utf8' && f.type !== 'large_utf8')) return null;
    const large = f.type === 'large_utf8';
    const out = [];
    const bytes = this._bytes;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (const ch of this._dictionaries.get(f.dictionary.id) ?? []) {
      const at = (i) => {
        const p = ch.offsets.offset + i * (large ? 8 : 4);
        const v = large ? Number(view.getBigInt64(p, true)) : view.getInt32(p, true);
        if (v < 0) fail('negative string offset');
        return v;
      };
      for (let i = 0; i < ch.len; i++) {
        const a = at(i);
        const b = at(i + 1);
        if (a > b || b > ch.data.len) fail('string offset outside the data buffer');
        out.push(isValid(bytes, ch.validity, i) ? decoder.decode(bytes.subarray(ch.data.offset + a, ch.data.offset + b)) : '');
      }
    }
    return out;
  }

  /**
   * The key/value metadata of a column's field, e.g. `ARROW:extension:name`.
   * @param {string} name
   * @returns {Record<string, string>}
   */
  metadata(name) {
    return { ...this._fields[this._index(name)].metadata };
  }

  /**
   * Names of the GeoArrow geometry columns (an `ARROW:extension:name` of `geoarrow.*`), in
   * schema order.
   * @returns {string[]}
   */
  geometryColumns() {
    return geoarrowNames(this._fields);
  }

  /**
   * The geometry of a GeoArrow column: geoarrow.point, linestring, polygon, multipoint,
   * multilinestring or multipolygon with separated (struct) or interleaved coordinates, or
   * geoarrow.wkb in binary or large_binary. Separated float64 coordinates of one record batch
   * view the IPC buffer; others are copied once. `coordinates` comes from the column's CRS
   * (see {@link crsCoordinates}), which throws for a CRS other than longitude and latitude or
   * Web Mercator unless `options.coordinates` is given.
   * @param {string} name
   * @param {{coordinates?: Coordinates | null}} [options]
   * @returns {Geometry}
   */
  geometry(name, options = {}) {
    const c = this._index(name);
    const f = this._fields[c];
    if (f.dictionary) fail(`column ${JSON.stringify(name)} is dictionary-encoded, not a GeoArrow geometry`);
    const chunks = this._chunks[c].map((ch) => arrayChunk(this._bytes, ch));
    return decodeColumn(name, f.metadata, chunks, options);
  }

  _read(c, codes) {
    const f = this._fields[c];
    const type = f.dictionary ? f.dictionary.index : f.type;
    const Src = ARRAYS[type];
    if (!Src) fail(`column ${JSON.stringify(f.name)} has unsupported type ${this.dtype(f.name)}`);
    const chunks = this._chunks[c];
    const wide = type === 'int64' || type === 'uint64';
    const nulls = chunks.reduce((s, ch) => s + ch.nullCount, 0);
    const isInt = type.includes('int');
    const Out = codes ? Int32Array : wide || (nulls && isInt) ? Float64Array : Src;
    const bytes = this._bytes;
    if (chunks.length === 1 && nulls === 0 && Out === Src) {
      const { len, data } = chunks[0];
      const at = bytes.byteOffset + data.offset;
      if (at % Src.BYTES_PER_ELEMENT === 0) return new Src(bytes.buffer, at, len);
    }
    const out = new Out(this.numRows);
    const fill = codes ? -1 : NaN;
    let k = 0;
    for (const ch of chunks) {
      // Copy the bytes so an unaligned chunk is never viewed as its type.
      const raw = new Src(bytes.slice(ch.data.offset, ch.data.offset + ch.len * Src.BYTES_PER_ELEMENT).buffer);
      // Without nulls or values outside int32, a typed array copy converts natively.
      if (!ch.validity && !wide && !(codes && type === 'uint32')) {
        out.set(raw, k);
        k += ch.len;
        continue;
      }
      for (let i = 0; i < ch.len; i++, k++) {
        if (!isValid(bytes, ch.validity, i)) {
          out[k] = fill;
        } else if (codes) {
          const v = wide ? Number(raw[i]) : raw[i];
          out[k] = v >= -2147483648 && v <= 2147483647 ? v : -1;
        } else {
          out[k] = wide ? Number(raw[i]) : raw[i];
        }
      }
    }
    return out;
  }
}

// ------------------------------------------------------------------------------- apache-arrow tables

/**
 * The parts of an apache-arrow JS `Table` that datashader-js reads: field metadata and each
 * column's `Data` chunks. Duck-typed, so no apache-arrow import is needed.
 * @typedef {{schema: {fields: any[]}, getChild(name: string): any, numRows?: number}} ArrowJSTableLike
 */

const UNITS = ['s', 'ms', 'us', 'ns'];

const validAt = (d, i) => !(d.nullCount > 0 && d.nullBitmap?.length) || (d.nullBitmap[(d.offset + i) >> 3] & (1 << ((d.offset + i) & 7))) !== 0;

function metadataObject(m) {
  if (m == null) return {};
  if (m instanceof Map) return Object.fromEntries(m);
  return { ...m };
}

function typeName(type) {
  switch (type?.typeId) {
    case 2: return `${type.isSigned ? '' : 'u'}int${type.bitWidth}`;
    case 3: return ['float16', 'float32', 'float64'][type.precision] ?? 'float';
    case 4: return 'binary';
    case 5: return 'utf8';
    case 8: return type.unit === 0 ? 'date32' : 'date64';
    case 10: return `timestamp[${UNITS[type.unit] ?? '?'}]`;
    case 12: return 'list';
    case 13: return 'struct';
    case 16: return 'fixed_size_list';
    case 19: return 'large_binary';
    case 20: return 'large_utf8';
    case 21: return 'large_list';
    case -1: return `dictionary<${typeName(type.indices)}, ${typeName(type.dictionary)}>`;
    default: return `type ${type?.typeId}`;
  }
}

/** @returns {ArrayChunk} */
function dataChunk(d) {
  return {
    type: typeName(d.type),
    length: d.length,
    offset: d.offset ?? 0,
    nullCount: d.nullCount ?? 0,
    validity: d.nullCount > 0 && d.nullBitmap?.length ? d.nullBitmap : null,
    offsets: d.valueOffsets ?? null,
    values: d.values ?? null,
    children: (d.children ?? []).map(dataChunk),
    names: (d.type?.children ?? []).map((f) => f.name),
    listSize: d.type?.listSize ?? 0,
  };
}

// int64 stored as pairs of int32 (apache-arrow before 15) viewed as BigInt64Array.
function int64Values(v) {
  return v instanceof Int32Array || v instanceof Uint32Array ? new BigInt64Array(v.buffer, v.byteOffset, v.length >> 1) : v;
}

/**
 * An apache-arrow JS `Table` read through the {@link ArrowTable} methods that
 * {@link uploadArrow} and `DatashaderLayer` use, with the same rules (views of single chunks
 * without nulls, nulls as NaN or -1 codes). Made by {@link asArrowTable}.
 */
export class ArrowJSTable {
  /** @param {ArrowJSTableLike} table */
  constructor(table) {
    this._table = table;
    this._fields = table.schema.fields.map((f) => ({ name: f.name, type: f.type, metadata: metadataObject(f.metadata) }));
    const first = this._fields.length ? this._data(this._fields[0].name) : [];
    /** @type {number} */
    this.numRows = table.numRows ?? first.reduce((s, d) => s + d.length, 0);
  }

  /** @type {string[]} */
  get names() {
    return this._fields.map((f) => f.name);
  }

  _field(name) {
    const f = this._fields.find((g) => g.name === name);
    if (f == null) fail(`no column ${JSON.stringify(name)} in the Arrow table`);
    return f;
  }

  /** @returns {any[]} */
  _data(name) {
    const v = this._table.getChild(name);
    if (v == null) fail(`no column ${JSON.stringify(name)} in the Arrow table`);
    return v.data ?? [];
  }

  /** @param {string} name */
  dtype(name) {
    return typeName(this._field(name).type);
  }

  /**
   * @param {string} name
   * @returns {ColumnArray}
   */
  column(name) {
    const type = this._field(name).type;
    if (type?.typeId === -1) return this.codes(name);
    if (type?.typeId !== 2 && !(type?.typeId === 3 && type.precision > 0)) {
      fail(`column ${JSON.stringify(name)} has unsupported type ${this.dtype(name)}`);
    }
    const datas = this._data(name);
    const wide = type.typeId === 2 && type.bitWidth === 64;
    const nulls = datas.some((d) => d.nullCount > 0);
    if (datas.length === 1 && !nulls && !wide) return datas[0].values.subarray(0, datas[0].length);
    const Src = datas[0]?.values?.constructor ?? Float64Array;
    const Out = wide || (nulls && type.typeId === 2) ? Float64Array : Src;
    const out = new Out(this.numRows);
    let k = 0;
    for (const d of datas) {
      const vals = wide ? int64Values(d.values) : d.values;
      for (let i = 0; i < d.length; i++, k++) out[k] = validAt(d, i) ? Number(vals[i]) : NaN;
    }
    return out;
  }

  /**
   * @param {string} name
   * @returns {Int32Array}
   */
  codes(name) {
    const type = this._field(name).type;
    const int = type?.typeId === -1 ? type.indices : type;
    if (int?.typeId !== 2) fail(`column ${JSON.stringify(name)} has type ${this.dtype(name)}; categories need integers or a dictionary`);
    const out = new Int32Array(this.numRows);
    let k = 0;
    for (const d of this._data(name)) {
      const vals = int.bitWidth === 64 ? int64Values(d.values) : d.values;
      for (let i = 0; i < d.length; i++, k++) {
        const v = Number(vals[i]);
        out[k] = validAt(d, i) && v >= -2147483648 && v <= 2147483647 ? v : -1;
      }
    }
    return out;
  }

  /**
   * @param {string} name
   * @returns {ColumnArray}
   */
  rawCodes(name) {
    const type = this._field(name).type;
    const datas = this._data(name);
    if (type?.typeId === -1 && datas.length === 1 && !(datas[0].nullCount > 0)) {
      const v = datas[0].values;
      if (v instanceof Int8Array || v instanceof Uint8Array || v instanceof Int16Array || v instanceof Uint16Array || v instanceof Int32Array) {
        return v.subarray(0, datas[0].length);
      }
    }
    return this.codes(name);
  }

  /**
   * @param {string} name
   * @returns {string[] | null}
   */
  categories(name) {
    const type = this._field(name).type;
    if (type?.typeId !== -1 || (type.dictionary?.typeId !== 5 && type.dictionary?.typeId !== 20)) return null;
    const dict = this._data(name).at(-1)?.dictionary;
    if (dict == null) return [];
    const values = typeof dict.toArray === 'function' ? dict.toArray() : dict;
    return Array.from(values, (v) => (v == null ? '' : String(v)));
  }

  /**
   * @param {string} name
   * @returns {{times: BigInt64Array, unit: 's' | 'ms' | 'us' | 'ns'}}
   */
  times(name) {
    const type = this._field(name).type;
    let unit;
    let days = false;
    if (type?.typeId === 10) {
      unit = UNITS[type.unit];
    } else if (type?.typeId === 8) {
      days = type.unit === 0;
      unit = days ? 's' : 'ms';
    }
    if (unit == null) fail(`column ${JSON.stringify(name)} has type ${this.dtype(name)}, not a timestamp or date`);
    const datas = this._data(name);
    if (!days && datas.length === 1 && !(datas[0].nullCount > 0)) {
      return { times: int64Values(datas[0].values).subarray(0, datas[0].length), unit };
    }
    const out = new BigInt64Array(this.numRows);
    let k = 0;
    for (const d of datas) {
      const vals = days ? d.values : int64Values(d.values);
      for (let i = 0; i < d.length; i++, k++) {
        if (!validAt(d, i)) out[k] = NAT;
        else out[k] = days ? BigInt(vals[i]) * 86400n : vals[i];
      }
    }
    return { times: out, unit: /** @type {'s' | 'ms' | 'us' | 'ns'} */ (unit) };
  }

  /**
   * @param {string} name
   * @returns {Record<string, string>}
   */
  metadata(name) {
    return { ...this._field(name).metadata };
  }

  /** @returns {string[]} */
  geometryColumns() {
    return geoarrowNames(this._fields);
  }

  /**
   * @param {string} name
   * @param {{coordinates?: Coordinates | null}} [options]
   * @returns {Geometry}
   */
  geometry(name, options = {}) {
    const f = this._field(name);
    return decodeColumn(name, f.metadata, this._data(name).map(dataChunk), options);
  }
}

const wrapped = new WeakMap();

/**
 * An Arrow table for {@link uploadArrow}, `DatashaderLayer` and GeoArrow reads: an
 * {@link ArrowTable} as it is, an apache-arrow JS `Table` wrapped in an {@link ArrowJSTable}
 * (once per table), or Arrow IPC bytes parsed by {@link readArrow}.
 * @param {ArrowTable | ArrowJSTable | ArrowJSTableLike | ArrayBuffer | ArrayBufferView} source
 * @returns {ArrowTable | ArrowJSTable}
 */
export function asArrowTable(source) {
  if (source instanceof ArrowTable || source instanceof ArrowJSTable) return source;
  if (isArrowJSTable(source)) {
    const t = /** @type {ArrowJSTableLike} */ (source);
    let w = wrapped.get(t);
    if (w == null) wrapped.set(t, (w = new ArrowJSTable(t)));
    return w;
  }
  return readArrow(/** @type {ArrayBuffer | ArrayBufferView} */ (source));
}

/**
 * Whether `x` looks like an apache-arrow JS `Table`.
 * @param {any} x
 * @returns {boolean}
 */
export function isArrowJSTable(x) {
  return x != null && typeof x === 'object' && typeof x.getChild === 'function' && Array.isArray(x.schema?.fields);
}
