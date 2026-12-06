// Decoder for the aggregate wire format written by datashader_rs (Rust core `wire` module):
// a 96-byte little-endian header, then a filtered and optionally deflate-compressed
// payload. The layout is documented in docs/aggregate-wire-format.md.

export const AGGREGATE_WIRE_VERSION = 1;
export const AGGREGATE_WIRE_HEADER_BYTES = 96;
/** Decoded payloads above this size are rejected before allocating (matches the encoder). */
export const AGGREGATE_WIRE_MAX_BYTES = 2 ** 31;

const MAGIC = [0x44, 0x53, 0x41, 0x47]; // "DSAG"
const REDUCTIONS = ['count', 'sum', 'min', 'max', 'mean', 'count_cat', 'entropy', 'purity'];
const DTYPES = ['uint32', 'float32', 'float64'];
const DTYPE_SIZE = [4, 4, 8];
const CODECS = ['none', 'deflate'];
const FILTER_DELTA = 1;
const FILTER_SHUFFLE = 2;

/**
 * @typedef {object} AggregateWireHeader
 * @property {number} version
 * @property {number} headerBytes
 * @property {'count' | 'sum' | 'min' | 'max' | 'mean' | 'count_cat' | 'entropy' | 'purity'} reduction
 * @property {'uint32' | 'float32' | 'float64'} dtype
 * @property {'none' | 'deflate'} codec
 * @property {number} filters Bitmask: 1 delta, 2 byte shuffle.
 * @property {number} width
 * @property {number} height
 * @property {number} ncat 0 for a (height, width) grid.
 * @property {bigint} id Request id echoed by the server.
 * @property {[number, number]} xRange
 * @property {[number, number]} yRange
 * @property {[number, number]} span Min and max over non-empty cells (per-pixel totals for count_cat); NaN if all empty.
 * @property {number} rawBytes
 * @property {number} payloadBytes
 */

/**
 * @typedef {AggregateWireHeader & {data: Uint32Array | Float32Array | Float64Array}} DecodedAggregate
 */

/** @param {ArrayBuffer | ArrayBufferView} buf */
function asBytes(buf) {
  if (buf instanceof Uint8Array) return buf;
  if (ArrayBuffer.isView(buf)) return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  return new Uint8Array(buf);
}

/**
 * Reads and validates the header of an encoded aggregate without touching the payload.
 * @param {ArrayBuffer | ArrayBufferView} buf
 * @returns {AggregateWireHeader}
 */
export function readAggregateHeader(buf) {
  const bytes = asBytes(buf);
  if (bytes.length < 8 || MAGIC.some((m, i) => bytes[i] !== m)) {
    throw new Error('not an aggregate: missing DSAG magic');
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = dv.getUint16(4, true);
  if (version !== AGGREGATE_WIRE_VERSION) throw new Error(`unsupported aggregate version ${version}`);
  const headerBytes = dv.getUint16(6, true);
  if (headerBytes < AGGREGATE_WIRE_HEADER_BYTES || bytes.length < headerBytes) {
    throw new Error('truncated aggregate header');
  }
  const reduction = REDUCTIONS[bytes[8]];
  const dtype = DTYPES[bytes[9]];
  const codec = CODECS[bytes[10]];
  const filters = bytes[11];
  if (!reduction) throw new Error(`unknown reduction code ${bytes[8]}`);
  if (!dtype) throw new Error(`unknown dtype code ${bytes[9]}`);
  if (!codec) throw new Error(`unknown codec ${bytes[10]}`);
  const counts = reduction === 'count' || reduction === 'count_cat';
  if (counts !== (dtype === 'uint32')) throw new Error(`${reduction} aggregates cannot be ${dtype}`);
  if (filters & ~(FILTER_DELTA | FILTER_SHUFFLE)) throw new Error(`unknown filter bits ${filters}`);
  if (filters & FILTER_DELTA && dtype !== 'uint32') throw new Error('the delta filter only applies to uint32');
  const width = dv.getUint32(12, true);
  const height = dv.getUint32(16, true);
  const ncat = dv.getUint32(20, true);
  if ((reduction === 'count_cat') !== ncat > 0) {
    throw new Error('ncat must be positive for count_cat and 0 otherwise');
  }
  const rawBytes = Number(dv.getBigUint64(80, true));
  const payloadBytes = Number(dv.getBigUint64(88, true));
  // Exact as a double up to 2^53, far above the size limit checked next.
  const expected = width * height * Math.max(ncat, 1) * DTYPE_SIZE[bytes[9]];
  if (rawBytes !== expected) {
    throw new Error(`raw_bytes is ${rawBytes}, expected ${expected} for the shape and dtype`);
  }
  if (expected > AGGREGATE_WIRE_MAX_BYTES) {
    throw new Error(`aggregate payload of ${expected} bytes exceeds the limit of ${AGGREGATE_WIRE_MAX_BYTES}`);
  }
  if (payloadBytes > bytes.length - headerBytes) throw new Error('truncated aggregate payload');
  const f = (/** @type {number} */ o) => dv.getFloat64(o, true);
  return {
    version,
    headerBytes,
    reduction: /** @type {AggregateWireHeader['reduction']} */ (reduction),
    dtype: /** @type {AggregateWireHeader['dtype']} */ (dtype),
    codec: /** @type {AggregateWireHeader['codec']} */ (codec),
    filters,
    width,
    height,
    ncat,
    id: dv.getBigUint64(24, true),
    xRange: [f(32), f(40)],
    yRange: [f(48), f(56)],
    span: [f(64), f(72)],
    rawBytes,
    payloadBytes,
  };
}

/**
 * zlib inflate through DecompressionStream (browsers, Node >= 18), stopping with an error
 * as soon as the output exceeds `limit` bytes.
 * @param {Uint8Array} payload
 * @param {number} limit
 */
async function inflate(payload, limit) {
  const out = new Uint8Array(limit);
  let n = 0;
  const stream = new Blob([/** @type {Uint8Array<ArrayBuffer>} */ (payload)]).stream().pipeThrough(new DecompressionStream('deflate'));
  const reader = stream.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (n + value.length > limit) throw new Error(`payload decodes to more than ${limit} bytes`);
      out.set(value, n);
      n += value.length;
    }
  } catch (e) {
    reader.cancel().catch(() => {});
    throw e instanceof Error && e.message.startsWith('payload decodes') ? e : new Error(`corrupt deflate payload: ${e}`);
  }
  if (n !== limit) throw new Error(`payload decodes to ${n} bytes, expected ${limit}`);
  return out;
}

/**
 * Reassembles byte planes into 32-bit words, one store per word instead of one per byte.
 * For 8-byte elements the low and high words are rebuilt from planes 0-3 and 4-7.
 * @param {Uint8Array} src
 * @param {number} size
 */
function unshuffle(src, size) {
  const n = src.length / size;
  const out = new Uint8Array(src.length);
  const words = new Uint32Array(out.buffer);
  const step = size / 4;
  for (let w = 0; w < step; w++) {
    const p0 = src.subarray((4 * w) * n, (4 * w + 1) * n);
    const p1 = src.subarray((4 * w + 1) * n, (4 * w + 2) * n);
    const p2 = src.subarray((4 * w + 2) * n, (4 * w + 3) * n);
    const p3 = src.subarray((4 * w + 3) * n, (4 * w + 4) * n);
    for (let i = 0, j = w; i < n; i++, j += step) {
      words[j] = p0[i] | (p1[i] << 8) | (p2[i] << 16) | (p3[i] << 24);
    }
  }
  return out;
}

const littleEndian = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;

/**
 * Decodes an aggregate from the server. `data` is row-major (height, width), or
 * (height, width, ncat) for count_cat, with row 0 at yRange[0]; float aggregates keep NaN
 * for empty cells. The id is a BigInt.
 * @param {ArrayBuffer | ArrayBufferView} buf
 * @returns {Promise<DecodedAggregate>}
 */
export async function decodeAggregate(buf) {
  if (!littleEndian) throw new Error('decodeAggregate needs a little-endian platform');
  const bytes = asBytes(buf);
  const header = readAggregateHeader(bytes);
  const payload = bytes.subarray(header.headerBytes, header.headerBytes + header.payloadBytes);
  let raw;
  if (header.codec === 'deflate') {
    raw = await inflate(payload, header.rawBytes);
  } else {
    if (payload.length !== header.rawBytes) {
      throw new Error(`payload is ${payload.length} bytes, expected ${header.rawBytes}`);
    }
    raw = payload.slice();
  }
  const size = DTYPE_SIZE[DTYPES.indexOf(header.dtype)];
  if (header.filters & FILTER_SHUFFLE) raw = unshuffle(raw, size);
  /** @type {Uint32Array | Float32Array | Float64Array} */
  let data;
  if (header.dtype === 'uint32') {
    const u = new Uint32Array(raw.buffer, raw.byteOffset, raw.length / 4);
    if (header.filters & FILTER_DELTA) {
      const stride = Math.max(header.ncat, 1);
      // Uint32Array stores wrap modulo 2^32, matching the encoder's wrapping subtraction.
      for (let i = stride; i < u.length; i++) u[i] = u[i] + u[i - stride];
    }
    data = u;
  } else if (header.dtype === 'float32') {
    data = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4);
  } else {
    data = new Float64Array(raw.buffer, raw.byteOffset, raw.length / 8);
  }
  return { ...header, data };
}
