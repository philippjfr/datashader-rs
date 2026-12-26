// Decoder for the aggregate wire format written by datashader_rs (Rust core `wire` module):
// a 96-byte little-endian header, then a filtered and optionally deflate- or zstd-compressed
// payload. The layout is documented in docs/aggregate-wire-format.md.

export const AGGREGATE_WIRE_VERSION = 1;
export const AGGREGATE_WIRE_HEADER_BYTES = 96;
/** Decoded payloads above this size are rejected before allocating (matches the encoder). */
export const AGGREGATE_WIRE_MAX_BYTES = 2 ** 31;

const MAGIC = [0x44, 0x53, 0x41, 0x47]; // "DSAG"
const REDUCTIONS = ['count', 'sum', 'min', 'max', 'mean', 'count_cat', 'entropy', 'purity', 'predominance', 'entropy_count', 'color_sum'];
/** u32 planes per pixel of the summaries of a count_cat aggregate. */
export const SUMMARY_PLANES = Object.freeze({ predominance: 3, entropy_count: 2 });
/** u32 planes per pixel of every planar aggregate: the summaries and the colour sums. */
export const PLANES = Object.freeze({ ...SUMMARY_PLANES, color_sum: 4 });
const DTYPES = ['uint32', 'float32', 'float64'];
const DTYPE_SIZE = [4, 4, 8];
const CODECS = ['none', 'deflate', 'zstd'];
const FILTER_DELTA = 1;
const FILTER_SHUFFLE = 2;

const NO_WASM_ZSTD = 'zstd-compressed aggregates need the datashader-wasm module: import datashader-js/wasm or datashader-js/wasm-inline';

/** @type {(() => Promise<any>) | null} */
let wasmLoader = null;

/**
 * Registers the lazy loader for datashader-wasm used to decode zstd payloads.
 * Called by datashader.js; not part of the public API.
 * @param {() => Promise<any>} loader
 */
export function setWireWasmLoader(loader) {
  wasmLoader = loader;
}

/**
 * @typedef {object} AggregateWireHeader
 * @property {number} version
 * @property {number} headerBytes
 * @property {'count' | 'sum' | 'min' | 'max' | 'mean' | 'count_cat' | 'entropy' | 'purity' | 'predominance' | 'entropy_count' | 'color_sum'} reduction
 * @property {'uint32' | 'float32' | 'float64'} dtype
 * @property {'none' | 'deflate' | 'zstd'} codec
 * @property {number} filters Bitmask: 1 delta, 2 byte shuffle.
 * @property {number} width
 * @property {number} height
 * @property {number} ncat 0 for a (height, width) grid, the number of categories for count_cat, the summaries and color_sum.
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
export function asBytes(buf) {
  if (buf instanceof Uint8Array) return buf;
  if (ArrayBuffer.isView(buf)) return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  return new Uint8Array(buf);
}

/**
 * Validate a view range `[lo, hi]` over `n` cells and return its pixel scale `n / (hi - lo)`.
 * @param {number} lo
 * @param {number} hi
 * @param {number} n
 * @param {string} name
 */
export function axisScale(lo, hi, n, name) {
  const scale = n / (hi - lo);
  if (!(Number.isFinite(lo) && Number.isFinite(hi) && Number.isFinite(scale) && scale > 0)) {
    throw new Error(`invalid ${name} range (${lo}, ${hi}): must be finite with lo < hi`);
  }
  return scale;
}

/**
 * Synchronous cell read from a CPU-backed Aggregate (planar totals, scalar 2D or copied count_cat slice).
 * @param {{agg: string, width: number, ncat: number, data: Uint32Array | Float32Array}} agg
 * @param {number} col
 * @param {number} row
 * @returns {number | Uint32Array}
 */
export function readCpuCell(agg, col, row) {
  const i = row * agg.width + col;
  // Colour sums and summaries hold their totals first.
  if (agg.agg in PLANES || agg.ncat === 0) return agg.data[i];
  const k = agg.ncat;
  return Uint32Array.from(agg.data.subarray(i * k, i * k + k));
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
  const planes = PLANES[/** @type {keyof typeof PLANES} */ (reduction)] ?? 0;
  const counts = reduction === 'count' || reduction === 'count_cat' || planes > 0;
  if (counts !== (dtype === 'uint32')) throw new Error(`${reduction} aggregates cannot be ${dtype}`);
  if (filters & ~(FILTER_DELTA | FILTER_SHUFFLE)) throw new Error(`unknown filter bits ${filters}`);
  if (filters & FILTER_DELTA && dtype !== 'uint32') throw new Error('the delta filter only applies to uint32');
  const width = dv.getUint32(12, true);
  const height = dv.getUint32(16, true);
  const ncat = dv.getUint32(20, true);
  const categorical = reduction === 'count_cat' || planes > 0;
  if (categorical !== ncat > 0) {
    throw new Error('ncat must be positive for count_cat, the summaries and color_sum and 0 otherwise');
  }
  if (planes > 0 && filters & FILTER_DELTA) throw new Error('a summary or colour sums take no delta filter');
  if (reduction in SUMMARY_PLANES && ncat > 256) throw new Error('a summary has at most 256 categories');
  const rawBytes = Number(dv.getBigUint64(80, true));
  const payloadBytes = Number(dv.getBigUint64(88, true));
  // Exact as a double up to 2^53, far above the size limit checked next.
  const perPixel = planes || Math.max(ncat, 1);
  const expected = width * height * perPixel * DTYPE_SIZE[bytes[9]];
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

// Decompress, unshuffle and undo the delta filter: the payload bytes to the raw little-endian
// elements. Self-contained (helpers come in as arguments), so that its source also runs in the
// decode worker after bundling and minification.
async function decodePayload(payload, plan, inflateFn, zstdFn, unshuffleFn) {
  let raw;
  if (plan.codec === 'deflate') {
    raw = await inflateFn(payload, plan.rawBytes);
  } else if (plan.codec === 'zstd') {
    raw = await zstdFn(payload, plan.rawBytes);
  } else {
    if (payload.length !== plan.rawBytes) {
      throw new Error(`payload is ${payload.length} bytes, expected ${plan.rawBytes}`);
    }
    raw = payload.slice();
  }
  if (plan.shuffle) raw = unshuffleFn(raw, plan.size);
  if (plan.delta) {
    const u = new Uint32Array(raw.buffer, raw.byteOffset, raw.length / 4);
    // Uint32Array stores wrap modulo 2^32, matching the encoder's wrapping subtraction.
    for (let i = plan.stride; i < u.length; i++) u[i] = u[i] + u[i - plan.stride];
  }
  if (plan.narrow) {
    const f = Float32Array.from(new Float64Array(raw.buffer, raw.byteOffset, raw.length / 8));
    raw = new Uint8Array(f.buffer);
  }
  return raw;
}

// Raw WASM zstd decompression inside the Blob URL decode worker, which instantiates the
// compiled WebAssembly.Module directly without wasm-bindgen JS glue. Self-contained so its
// source can be stringified into the worker. If the module can't be instantiated, or an
// instance traps (which may leave its allocator inconsistent), the decoder stays off and its
// errors start with "aggregate decode worker failed", so the job decodes on the main thread.
function makeWorkerZstd() {
  let exports = null;
  let broken = null;
  const fail = (why) => new Error(`aggregate decode worker failed: zstd WASM decoder ${why}`);
  const init = (mod) => {
    if (exports || broken) return;
    try {
      const imports = {};
      for (const { module, name, kind } of WebAssembly.Module.imports(mod)) {
        if (kind === 'function') (imports[module] ??= {})[name] = () => {};
      }
      const ex = new WebAssembly.Instance(mod, imports).exports;
      if (typeof ex.ds_zstd_decompress !== 'function') throw new Error('it has no ds_zstd_decompress export');
      exports = ex;
    } catch (err) {
      broken = `could not be instantiated: ${err instanceof Error ? err.message : err}`;
    }
  };
  const decompress = (payload, limit) => {
    if (!exports) throw fail(broken ?? 'is not initialized');
    try {
      return decompressWith(payload, limit);
    } catch (err) {
      if (!(err instanceof WebAssembly.RuntimeError)) throw err;
      exports = null;
      broken = `trapped: ${err.message}`;
      throw fail(broken);
    }
  };
  const decompressWith = (payload, limit) => {
    const { memory, ds_zstd_alloc, ds_zstd_free, ds_zstd_decompress } = exports;
    const errCap = 256;
    const srcPtr = payload.length ? ds_zstd_alloc(payload.length) : 0;
    const dstPtr = limit ? ds_zstd_alloc(limit) : 0;
    const errPtr = ds_zstd_alloc(errCap);
    if ((payload.length && !srcPtr) || (limit && !dstPtr) || !errPtr) {
      if (srcPtr) ds_zstd_free(srcPtr, payload.length);
      if (dstPtr) ds_zstd_free(dstPtr, limit);
      if (errPtr) ds_zstd_free(errPtr, errCap);
      throw new Error(`could not allocate ${limit} bytes in WASM memory`);
    }
    try {
      if (payload.length) new Uint8Array(memory.buffer, srcPtr, payload.length).set(payload);
      const rc = ds_zstd_decompress(srcPtr, payload.length, dstPtr, limit, errPtr, errCap);
      if (rc !== 0) {
        const msg = rc > 0
          ? new TextDecoder().decode(new Uint8Array(memory.buffer, errPtr, rc))
          : 'corrupt zstd payload';
        throw new Error(msg);
      }
      return limit ? new Uint8Array(memory.buffer, dstPtr, limit).slice() : new Uint8Array(0);
    } finally {
      if (srcPtr) ds_zstd_free(srcPtr, payload.length);
      if (dstPtr) ds_zstd_free(dstPtr, limit);
      ds_zstd_free(errPtr, errCap);
    }
  };
  return { init, decompress };
}

function plan(header, float32) {
  return {
    codec: header.codec,
    rawBytes: header.rawBytes,
    shuffle: (header.filters & FILTER_SHUFFLE) !== 0,
    size: DTYPE_SIZE[DTYPES.indexOf(header.dtype)],
    delta: (header.filters & FILTER_DELTA) !== 0,
    stride: Math.max(header.ncat, 1),
    narrow: float32 && header.dtype === 'float64',
  };
}

function typed(header, raw, narrowed) {
  if (header.dtype === 'uint32') return new Uint32Array(raw.buffer, raw.byteOffset, raw.length / 4);
  if (header.dtype === 'float32' || narrowed) return new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4);
  return new Float64Array(raw.buffer, raw.byteOffset, raw.length / 8);
}

async function loadWasmZstd() {
  const mod = wasmLoader ? await wasmLoader() : null;
  if (!mod || typeof mod.decompressZstd !== 'function') {
    throw new Error(NO_WASM_ZSTD);
  }
  return mod;
}

/**
 * Decodes an aggregate from the server. `data` is row-major (height, width), or
 * (height, width, ncat) for count_cat, with row 0 at yRange[0]; float aggregates keep NaN
 * for empty cells. The summaries are planes of height * width words: predominance the
 * totals, the totals minus the largest counts and the dominant categories, entropy_count the
 * totals and the entropies in 12 bits; color_sum holds the totals and the red, green and blue
 * sums of the category colours. The id is a BigInt.
 *
 * Codec `'zstd'` (codec 2) decodes through the datashader-wasm module (import
 * `@holoviz/datashader-js/wasm` or `@holoviz/datashader-js/wasm-inline`); if WASM is not available it rejects
 * with a clear error.
 *
 * With `worker: true` the payload is decompressed and unfiltered in a shared Web Worker, so
 * the calling thread never blocks on it; the compressed payload is copied there and the
 * decoded buffer transferred back. Without Worker support it decodes here. `float32: true`
 * narrows float64 data to float32 as part of the decode (in the worker with `worker: true`);
 * `dtype` still names the wire's.
 * @param {ArrayBuffer | ArrayBufferView} buf
 * @param {{worker?: boolean, float32?: boolean}} [options]
 * @returns {Promise<DecodedAggregate>}
 */
export async function decodeAggregate(buf, { worker = false, float32 = false } = {}) {
  if (!littleEndian) throw new Error('decodeAggregate needs a little-endian platform');
  const bytes = asBytes(buf);
  const header = readAggregateHeader(bytes);
  const payload = bytes.subarray(header.headerBytes, header.headerBytes + header.payloadBytes);
  const p = plan(header, float32);
  let mod = null;
  /** @type {WebAssembly.Module | null} */
  let compiled = null;
  if (p.codec === 'zstd') {
    mod = await loadWasmZstd();
    const m = typeof mod.compiledModule === 'function' ? mod.compiledModule() : null;
    if (typeof WebAssembly !== 'undefined' && m instanceof WebAssembly.Module) compiled = m;
  }
  const zstdMain = mod ? (/** @type {Uint8Array} */ src, /** @type {number} */ limit) => mod.decompressZstd(src, limit) : null;
  const off = worker && (p.codec !== 'zstd' || compiled) ? decodeWorker() : null;
  const raw = off
    ? await off.decode(payload, p, compiled, zstdMain)
    : await decodePayload(payload, p, inflate, zstdMain, unshuffle);
  return { ...header, data: typed(header, raw, p.narrow) };
}

/** @type {{decode: (payload: Uint8Array, plan: object, wasm: WebAssembly.Module | null, zstdFallback: any) => Promise<Uint8Array>} | null | undefined} */
let sharedWorker;

// The decode worker, started on first use from the source of decodePayload and its helpers;
// null where Workers or Blob URLs are unavailable (Node, restrictive CSPs).
function decodeWorker() {
  if (sharedWorker !== undefined) return sharedWorker;
  sharedWorker = null;
  if (typeof Worker === 'undefined' || typeof Blob === 'undefined' || typeof URL?.createObjectURL !== 'function') {
    return null;
  }
  const src = `const decodePayload = (${decodePayload});
const inflate = (${inflate});
const unshuffle = (${unshuffle});
const zstd = (${makeWorkerZstd})();
self.addEventListener('messageerror', () => self.postMessage({ messageError: true }));
self.onmessage = async (e) => {
  const { id, payload, plan, wasm } = e.data;
  try {
    if (wasm) zstd.init(wasm);
    const raw = await decodePayload(payload, plan, inflate, zstd.decompress, unshuffle);
    const out = raw.byteOffset === 0 && raw.byteLength === raw.buffer.byteLength ? raw : raw.slice();
    self.postMessage({ id, raw: out.buffer }, [out.buffer]);
  } catch (err) {
    self.postMessage({ id, error: err instanceof Error ? err.message : String(err) });
  }
};
`;
  let w;
  try {
    const url = URL.createObjectURL(new Blob([src], { type: 'text/javascript' }));
    w = new Worker(url);
    URL.revokeObjectURL(url);
  } catch {
    return null;
  }
  /** @type {Map<number, {resolve: (v: Uint8Array) => void, reject: (e: Error) => void}>} */
  const pending = new Map();
  let next = 0;
  let wasmSent = false;
  let wasmBroken = false;
  let disabled = false;
  const failAll = (/** @type {string} */ msg) => {
    for (const { reject } of pending.values()) reject(new Error(msg));
    pending.clear();
  };
  // Pending jobs fail with "aggregate decode worker failed" and decode on the calling thread,
  // as do later calls.
  const disable = (/** @type {string} */ why) => {
    disabled = true;
    if (sharedWorker === api) sharedWorker = null;
    failAll(`aggregate decode worker failed: ${why}`);
    w.terminate();
  };
  w.onmessage = (e) => {
    const { id, raw, error, messageError } = e.data;
    // The worker could not deserialize a request, and cannot tell which.
    if (messageError) return disable('it could not read a request');
    const job = pending.get(id);
    if (!job) return;
    pending.delete(id);
    if (error) job.reject(new Error(error));
    else job.resolve(new Uint8Array(raw));
  };
  // A reply that cannot be deserialized here names no job either. (Chromium has no
  // onmessageerror on Worker, so this is a listener.)
  w.addEventListener('messageerror', () => disable('a reply could not be read'));
  w.onerror = (e) => {
    e.preventDefault?.();
    // A worker that cannot start (blocked by a CSP, say).
    disable(e.message ?? String(e));
  };
  const api = {
    decode(payload, p, compiled, zstdFallback) {
      const local = () => decodePayload(payload, p, inflate, zstdFallback, unshuffle);
      // The module could not be sent: zstd decodes here, deflate still in the worker.
      if (disabled || (compiled && wasmBroken)) return local();
      const id = next++;
      // A copy: the caller's buffer (a Bokeh property, say) must stay usable.
      const copy = payload.slice();
      const msg = { id, payload: copy, plan: p };
      const withWasm = Boolean(compiled && !wasmSent);
      if (withWasm) msg.wasm = compiled;
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        try {
          w.postMessage(msg, [copy.buffer]);
        } catch (err) {
          // A DataCloneError, say, for a module this browser won't share with workers.
          pending.delete(id);
          const why = `could not send a job: ${err instanceof Error ? err.message : err}`;
          if (withWasm) wasmBroken = true;
          else disable(why);
          reject(new Error(`aggregate decode worker failed: ${why}`));
          return;
        }
        if (withWasm) wasmSent = true;
      }).catch((err) => {
        // Decode here if the worker went away; a corrupt payload fails here too.
        if (String(err?.message).startsWith('aggregate decode worker failed')) return local();
        throw err;
      });
    },
  };
  sharedWorker = api;
  return sharedWorker;
}
