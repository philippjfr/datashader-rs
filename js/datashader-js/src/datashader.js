// datashader.js: browser-side 2D point aggregation and shading.
//
// Backends: WebGPU compute (global atomics into storage buffers) and a typed-array CPU loop;
// others plug in through registerBackend(). The CPU loop is frozen: it is the fallback for pages
// that cannot load WASM, and features added after 0.1 throw NotSupportedError there.
// Pixel mapping follows datashader's Point._build_extend: scale = n / (hi - lo), floor(),
// inclusive bounds with the upper bound folded into the last pixel, NaN and out-of-range
// points dropped. Row 0 of an Aggregate is y_min, as in datashader.
//
// Precision (see docs/notes/datashader-js.md): coordinates are stored as float32 offsets from
// the float64 data minimum and view bounds are subtracted from that origin in float64, so a
// point can land one pixel away from datashader only when its float64 position is within
// float32 rounding of a pixel edge. WebGPU sum/mean accumulate exactly in 64-bit fixed point
// (see FIXED_BITS); the CPU backend uses float64.

import { CMAP_TABLES } from './cmaps.js';
import { GpuShader } from './gpu_shade.js';
import { GpuSpread, SPREAD_MAX_PX } from './gpu_spread.js';
import { decodeAggregate } from './aggregate_wire.js';

export {
  AGGREGATE_WIRE_HEADER_BYTES,
  AGGREGATE_WIRE_MAX_BYTES,
  AGGREGATE_WIRE_VERSION,
  decodeAggregate,
  readAggregateHeader,
} from './aggregate_wire.js';

export { CAPABILITIES_VERSION, capabilities, measureBandwidth } from './capabilities.js';
/** @typedef {import('./capabilities.js').Capabilities} Capabilities */
/** @typedef {import('./capabilities.js').BandwidthEstimate} BandwidthEstimate */
export { Selection, select } from './selection.js';

// WGSL has no float atomics, so WebGPU sum and mean quantize each value to an i32,
// round(v * 2^k), with k chosen so max|v| * 2^k lies in [2^FIXED_BITS, 2^31), and add it into a
// 64-bit two's complement accumulator made of two u32 atomics. Integer adds commute, so the sum
// is exact for the quantized values, independent of order and never loses an update under
// contention. Each value is off by at most max|v| / 2^31, so a cell of n values is within
// n * max|v| / 2^31 of the exact sum before the final rounding to float32; values much smaller
// than max|v| lose relative precision. Up to 2^32 values per cell cannot overflow. +-inf values
// set per-cell flags instead (+inf, -inf, or NaN when both occur, as numpy's nansum).
const FIXED_BITS = 30;
// Points per submission; keeps each GPU dispatch far below a second.
const CHUNK_POINTS = 1 << 22;
const WORKGROUP = 256;
const MAX_DISPATCH_X = 65535;

/**
 * @typedef {'count' | 'sum' | 'mean' | 'min' | 'max' | 'count_cat'} Reduction
 * @typedef {'auto' | 'webgpu' | 'wasm' | 'cpu' | (string & {})} BackendName
 *   'auto' tries the registered auto backends in order (WebGPU, then 'wasm' when
 *   datashader-js/wasm is imported, then CPU). Other names come
 *   from {@link registerBackend}.
 * @typedef {[number, number]} Range A `[lo, hi]` interval in data coordinates.
 * @typedef {ArrayLike<number>} NumericArray Float64Array, Float32Array or any numeric array.
 * @typedef {ArrayLike<number>} CategoryCodes
 *   Integer category codes per point (Uint8Array, Int32Array, ...). Codes outside
 *   `[0, ncat)` mean "missing" and are skipped.
 * @typedef {'eq_hist' | 'linear' | 'log' | 'cbrt'} How Datashader's `how` transform.
 * @typedef {[number, number, number]} RGB
 * @typedef {string | RGB} Color A '#rrggbb' string or an `[r, g, b]` triple of 0-255 values.
 * @typedef {Color[] | Record<string, Color>} ColorKey
 *   Category colours, as a list indexed by code or an object keyed by category name (ordered
 *   by `categoryNames`) or by index string.
 * @typedef {'circle' | 'square'} SpreadShape
 * @typedef {'over' | 'add' | 'saturate' | 'source'} ImageCompositor
 * @typedef {'add' | 'max' | 'min' | 'source'} ArrayCompositor
 * @typedef {{mode: 'none'}
 *   | {mode: 'spread', px?: number, shape?: SpreadShape, how?: ImageCompositor}
 *   | {mode: 'dynspread', threshold?: number, maxPx?: number, shape?: SpreadShape, how?: ImageCompositor}} SpreadSpec
 *   Image-space spreading applied after shading, as datashader's tf.spread / tf.dynspread.
 *   Defaults: px 1, shape 'circle', how 'over', threshold 0.5, maxPx 3.
 */

/**
 * Options shared by {@link shade}, {@link shadeWithInfo}, {@link shadeToCanvas} and
 * {@link shadeGpuToImageData}.
 *
 * @typedef {object} ShadeOptions
 * @property {string | RGB[]} [cmap='viridis'] Colormap name (a key of {@link CMAPS}) or a list
 *   of `[r, g, b]` stops interpolated linearly. Ignored for categorical aggregates.
 * @property {How} [how='eq_hist'] Normalization before colormapping.
 * @property {Range | null} [span=null] Fixed data span `[lo, hi]`; data is clipped to it. Not
 *   valid with eq_hist.
 * @property {string | null} [background=null] '#rrggbb' composited under the image, or null
 *   for transparent empty cells.
 * @property {SpreadSpec | null} [spread=null] Spread or dynspread after shading.
 * @property {ColorKey | null} [colorKey=null] Category colours (count_cat only); defaults to
 *   {@link SETS1TO3}.
 * @property {string[] | null} [categoryNames=null] Orders an object `colorKey`.
 * @property {number} [alpha=255] Alpha of the densest pixel (count_cat only).
 * @property {number} [minAlpha=40] Alpha of the sparsest non-empty pixel (count_cat only).
 * @property {number | null} [colorBaseline=null] Subtracted from every category count before
 *   mixing colours (count_cat only); defaults to the minimum count, as datashader.
 */

/**
 * Reductions accepted by {@link Canvas#points}.
 * @type {Reduction[]}
 */
export const REDUCTIONS = ['count', 'sum', 'mean', 'min', 'max', 'count_cat'];

/**
 * Reductions of the JS CPU backend. The backend is frozen as the fallback for pages that cannot
 * load WASM (a Content Security Policy without 'wasm-unsafe-eval', for example): reductions
 * added to {@link REDUCTIONS} later throw {@link NotSupportedError} on it.
 * @type {readonly Reduction[]}
 */
export const CPU_REDUCTIONS = Object.freeze(['count', 'sum', 'mean', 'min', 'max', 'count_cat']);

/**
 * Thrown when a backend does not implement a feature, such as a reduction or
 * {@link Points#write}. Catch it to retry on another backend.
 */
export class NotSupportedError extends Error {
  /**
   * @param {string} feature What was asked for, e.g. "agg 'std'".
   * @param {string} backend
   * @param {string} [hint] Appended to the message.
   */
  constructor(feature, backend, hint = '') {
    super(`${feature} is not supported on the ${backend} backend${hint ? `; ${hint}` : ''}`);
    this.name = 'NotSupportedError';
    /** @type {string} */
    this.feature = feature;
    /** @type {string} */
    this.backend = backend;
  }
}

const CPU_FROZEN_HINT = 'the JS CPU backend is frozen as the no-WASM fallback, import datashader-js/wasm or use WebGPU';

/** Default cap in bytes on the (height, width, ncat) aggregate; override with Canvas({memoryLimit}). */
export const DEFAULT_MEMORY_LIMIT = 512 * 2 ** 20;
/** Most categories a count_cat aggregate may have (the shader loops are bounded by it). */
export const MAX_CATEGORIES = 256;

// ---------------------------------------------------------------------------
// WGSL
// ---------------------------------------------------------------------------

const WGSL_COMMON = /* wgsl */ `
struct Params {
  n: u32,       // points in this chunk
  offset: u32,  // first point of the chunk in the full buffers
  width: u32,
  height: u32,
  xlo: f32, xhi: f32, xscale: f32, ncat: u32,
  ylo: f32, yhi: f32, yscale: f32, vscale: f32,  // vscale = 2^k for sum
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read> ys: array<f32>;
@group(0) @binding(3) var<storage, read> vs: array<f32>;
@group(0) @binding(4) var<storage, read_write> out0: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> out1: array<atomic<u32>>;
// Per-point category codes (u32; values outside [0, ncat) are skipped).
@group(0) @binding(6) var<storage, read> cat_codes: array<u32>;

// Order-preserving float -> u32 key: negatives flip all bits, others flip the sign bit,
// so unsigned comparison of keys matches float comparison.
fn f2key(f: f32) -> u32 {
  let b = bitcast<u32>(f);
  return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

const SKIP: u32 = 0xFFFFFFFFu;

// Compilers may assume floats are never NaN and fold v != v (or a NaN-dependent comparison)
// away; NVIDIA's Vulkan driver does. Test the bits instead.
fn is_nan(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}

// Flat cell index of point i of this chunk, or SKIP (out of range, NaN, or out of bounds).
fn cell(i: u32) -> u32 {
  let g = P.offset + i;
  if (i >= P.n || g >= arrayLength(&xs) || g >= arrayLength(&ys)) { return SKIP; }
  let x = xs[g];
  let y = ys[g];
  if (is_nan(x) || is_nan(y)) { return SKIP; }
  if (!(P.xlo <= x && x <= P.xhi && P.ylo <= y && y <= P.yhi)) { return SKIP; }
  let fx = floor((x - P.xlo) * P.xscale);
  let fy = floor((y - P.ylo) * P.yscale);
  // max() sends tiny negatives from rounding to 0; min() folds the upper bound into the last pixel.
  let xi = min(u32(max(fx, 0.0)), P.width - 1u);
  let yi = min(u32(max(fy, 0.0)), P.height - 1u);
  let c = yi * P.width + xi;
  if (c >= arrayLength(&out0)) { return SKIP; }
  return c;
}

fn index(gid: vec3<u32>, nw: vec3<u32>) -> u32 {
  return gid.y * nw.x * ${WORKGROUP}u + gid.x;
}
`;

const ENTRY_HEAD = `
@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = index(gid, nw);
  let c = cell(i);
  if (c == SKIP) { return; }
`;
const VALUE = `
  let g = P.offset + i;
  if (g >= arrayLength(&vs)) { return; }
  let v = vs[g];
  if (is_nan(v)) { return; }
`;

const WGSL_ENTRY = {
  count: `${ENTRY_HEAD}  atomicAdd(&out0[c], 1u);\n}`,
  // Cell-major [cell][cat] so the shade pass reads one pixel's categories contiguously.
  count_cat: `${ENTRY_HEAD}
  let g = P.offset + i;
  if (g >= arrayLength(&cat_codes)) { return; }
  let k = cat_codes[g];
  if (k >= P.ncat) { return; }
  let j = c * P.ncat + k;
  if (j >= arrayLength(&out0)) { return; }
  atomicAdd(&out0[j], 1u);
}`,
  // count of non-NaN values, like ds.count('col').
  count_values: `${ENTRY_HEAD}${VALUE}  atomicAdd(&out0[c], 1u);\n}`,
  min: `${ENTRY_HEAD}${VALUE}  atomicMin(&out0[c], f2key(v));\n}`,
  max: `${ENTRY_HEAD}${VALUE}  atomicMax(&out0[c], f2key(v));\n}`,
  // out0 holds [lo, hi, count] per cell, a 64-bit fixed-point sum (see FIXED_BITS); out1 holds
  // the +-inf flags. The low word is added first and its carry goes into the high word with the
  // sign extension; additions mod 2^64 commute, so the words are exact once all threads finish.
  sum: `${ENTRY_HEAD}${VALUE}
  if (3u * c + 2u >= arrayLength(&out0) || c >= arrayLength(&out1)) { return; }
  atomicAdd(&out0[3u * c + 2u], 1u);
  if ((bitcast<u32>(v) & 0x7fffffffu) == 0x7f800000u) {
    atomicOr(&out1[c], select(1u, 2u, (bitcast<u32>(v) & 0x80000000u) != 0u));
    return;
  }
  let q = i32(round(v * P.vscale));
  let lo = bitcast<u32>(q);
  let old = atomicAdd(&out0[3u * c], lo);
  let carry = select(0u, 1u, old + lo < old);
  let hi = select(0u, 0xFFFFFFFFu, q < 0) + carry;
  if (hi != 0u) {
    atomicAdd(&out0[3u * c + 1u], hi);
  }
}`,
};

// Turns raw accumulators into the final value buffer. P.n = cell count, P.mode: 0 sum, 1 mean,
// 2 min, 3 max. `raw` is out0 and `cnt` is out1: for sum and mean, raw holds [lo, hi, count]
// per cell and cnt the +-inf flags, and P.k is the fixed-point exponent. Empty cells become NaN.
const WGSL_RESOLVE = /* wgsl */ `
struct RP { n: u32, mode: u32, _a: u32, k: i32 };
@group(0) @binding(0) var<uniform> P: RP;
@group(0) @binding(1) var<storage, read_write> raw: array<u32>;
@group(0) @binding(2) var<storage, read_write> cnt: array<u32>;
@group(0) @binding(3) var<storage, read_write> res: array<f32>;

fn key2f(k: u32) -> f32 {
  return bitcast<f32>(select(~k, k ^ 0x80000000u, (k & 0x80000000u) != 0u));
}

// The 64-bit two's complement integer hi * 2^32 + lo as f32. Converting the magnitude avoids
// the cancellation of f32(hi) * 2^32 + f32(lo) for small negative sums (hi = 0xFFFFFFFF).
fn fixed_to_f32(lo: u32, hi: u32) -> f32 {
  let neg = (hi & 0x80000000u) != 0u;
  var ml = lo;
  var mh = hi;
  if (neg) {
    ml = ~lo + 1u;
    mh = ~hi + select(0u, 1u, ml == 0u);
  }
  let m = f32(mh) * 4294967296.0 + f32(ml);
  return select(m, -m, neg);
}

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = gid.y * nw.x * ${WORKGROUP}u + gid.x;
  if (i >= P.n || i >= arrayLength(&res) || i >= arrayLength(&raw)) { return; }
  // WGSL rejects NaN constants; building it from a uniform (P._a = 0x7fc00000) is legal.
  var v = bitcast<f32>(P._a);
  if (P.mode == 2u) {
    if (raw[i] != 0xFFFFFFFFu) { v = key2f(raw[i]); }
  } else if (P.mode == 3u) {
    if (raw[i] != 0u) { v = key2f(raw[i]); }
  } else if (3u * i + 2u < arrayLength(&raw) && i < arrayLength(&cnt) && raw[3u * i + 2u] != 0u) {
    let n = raw[3u * i + 2u];
    let inf = cnt[i];
    if (inf == 3u) {
      // +inf and -inf: v stays NaN.
    } else if (inf != 0u) {
      // Built from the uniform: a constant infinity is a shader creation error.
      v = bitcast<f32>((P._a & 0x7f800000u) | select(0u, 0x80000000u, inf == 2u));
    } else {
      // Divide before scaling so a mean of values near the float32 maximum cannot overflow.
      let s = fixed_to_f32(raw[3u * i], raw[3u * i + 1u]);
      v = ldexp(select(s, s / f32(n), P.mode == 1u), -P.k);
    }
  }
  res[i] = v;
}`;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function axisScale(lo, hi, n, name) {
  const scale = n / (hi - lo);
  if (!(Number.isFinite(lo) && Number.isFinite(hi) && Number.isFinite(scale) && scale > 0)) {
    throw new Error(`invalid ${name} range (${lo}, ${hi}): must be finite with lo < hi`);
  }
  return scale;
}

function finiteMin(a) {
  let lo = Infinity;
  for (let i = 0; i < a.length; i++) if (a[i] < lo) lo = a[i];
  return Number.isFinite(lo) ? lo : 0;
}

// Subtract in float64, then round: keeps resolution for data far from zero.
// Codes may be Uint8Array, Int32Array or similar; negative or out-of-range codes mean
// "missing" and are skipped. They wrap to large u32 values here, which the shader rejects
// through `k >= ncat`.
function toU32Codes(cats) {
  return cats instanceof Uint32Array ? cats : Uint32Array.from(cats);
}

function maxAbsFinite(a) {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const v = Math.abs(a[i]);
    if (v > m && v !== Infinity) m = v;
  }
  return m;
}

/**
 * Exponent k of the fixed-point sum: max * 2^k in [2^FIXED_BITS, 2^31), so round(v * 2^k) is an
 * exact i32 for every |v| <= max. Clamped to the normal float32 exponents.
 * @param {number} max Largest finite |value| (as float32).
 */
function fixedExponent(max) {
  if (!(max > 0)) return 0;
  let k = Math.min(Math.max(FIXED_BITS - Math.floor(Math.log2(max)), -126), 127);
  // log2 can round across an integer; nudge k so the bound holds exactly.
  while (k > -126 && max * 2 ** k >= 2 ** 31) k--;
  while (k < 127 && max * 2 ** (k + 1) < 2 ** 31) k++;
  return k;
}

function offsetF32(src, origin) {
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = src[i] - origin;
  return out;
}

/**
 * Result of Canvas.points. The CPU backend fills `data` (Uint32Array for count, otherwise a
 * Float32Array with NaN where empty, row-major, row 0 = y_min). With `keepOnGpu` the WebGPU
 * backend leaves the result in `gpu.buffer` (u32 for count, f32 otherwise, same layout, and
 * shaped so a trailing category axis can be added later); `await agg.read()` fills `data`.
 * Call `agg.destroy()` when done with a GPU-resident aggregate.
 *
 * Categorical (`count_cat`) aggregates have `ncat > 0` and shape (height, width, ncat): a
 * Uint32Array of length height * width * ncat, cell-major so the categories of one pixel are
 * contiguous (the shade pass reads them together; the scatter writes are contiguous per cell
 * too, which is friendlier to atomics than a category-major layout).
 */
export class Aggregate {
  /** @type {Uint32Array | Float32Array | undefined} Cell values; undefined while GPU-resident. */
  data;
  /** @type {number} */
  width;
  /** @type {number} */
  height;
  /** @type {Reduction} */
  agg;
  /** @type {Range} The x range aggregated (the canvas range or the data extent). */
  xRange;
  /** @type {Range} */
  yRange;
  /** @type {string} Backend that produced the aggregate ('webgpu', 'cpu', ...). */
  backend;
  /** @type {number} Updates a backend dropped; 0 for the built-in backends, kept for compatibility. */
  dropped;
  /** @type {{aggregate_ms?: number}} */
  timings;
  /**
   * @type {{buffer: object, type: 'u32' | 'f32', ncat: number, destroy: () => void} | null}
   * The device buffer of a `keepOnGpu` aggregate.
   */
  gpu;
  /** @type {number} Categories per cell; 0 for a 2D aggregate. */
  ncat;

  /** @param {Partial<Aggregate>} fields */
  constructor(fields) {
    Object.assign(this, { dropped: 0, timings: {}, gpu: null, ncat: 0 }, fields);
  }

  /** True while the aggregate lives in a device buffer. */
  get isGpu() {
    return !!this.gpu;
  }

  /**
   * Read the aggregate back to a typed array (cached in `data`).
   * @returns {Promise<Uint32Array | Float32Array>}
   */
  async read() {
    if (!this.data) this.data = await readGpuAggregate(this);
    return this.data;
  }

  /**
   * The cell holding data point `(x, y)`, binned as the aggregation bins points (the upper
   * range bound folds into the last cell), or null outside the ranges. `col` counts from
   * x_min and `row` from y_min.
   * @param {number} x
   * @param {number} y
   * @returns {{col: number, row: number} | null}
   */
  cellAt(x, y) {
    const [x0, x1] = this.xRange;
    const [y0, y1] = this.yRange;
    if (!(x0 <= x && x <= x1 && y0 <= y && y <= y1)) return null;
    const col = Math.min(Math.floor(((x - x0) * this.width) / (x1 - x0)), this.width - 1);
    const row = Math.min(Math.floor(((y - y0) * this.height) / (y1 - y0)), this.height - 1);
    return { col, row };
  }

  /**
   * Value of one cell: a number for a 2D aggregate (0 for an empty count cell, NaN for an
   * empty sum/mean/min/max cell), or the per-category counts for `count_cat`. A GPU-resident
   * aggregate reads back only that cell (4 bytes, or 4 * ncat), with one small copy and
   * mapAsync; the copy is submitted before this returns, so the aggregate may be destroyed
   * while the read is pending.
   * @param {number} col
   * @param {number} row
   * @returns {Promise<number | Uint32Array>}
   */
  async readCell(col, row) {
    if (!(Number.isInteger(col) && Number.isInteger(row) && col >= 0 && row >= 0 && col < this.width && row < this.height)) {
      throw new RangeError(`cell (${col}, ${row}) is outside the ${this.width}x${this.height} aggregate`);
    }
    const k = Math.max(this.ncat, 1);
    const offset = (row * this.width + col) * k;
    let cell;
    if (this.data) cell = this.data.subarray(offset, offset + k);
    else if (this.gpu) cell = await readGpuCells(this, offset, k);
    else throw new Error('the aggregate has been destroyed');
    return this.ncat > 0 ? Uint32Array.from(cell) : cell[0];
  }

  /** Free the device buffer of a GPU-resident aggregate. */
  destroy() {
    this.gpu?.destroy();
    this.gpu = null;
  }
}

/**
 * Decodes a server-computed aggregate (the aggregate wire format, see `decodeAggregate`)
 * into an `Aggregate` with backend 'server', ready for `shade`. float64 payloads are
 * narrowed to float32, the precision every shading path works in; the decoded header,
 * including the request `id` and the value `span`, is on `agg.wire`.
 * @param {ArrayBuffer | ArrayBufferView} buf
 * @returns {Promise<Aggregate & {wire: import('./aggregate_wire.js').AggregateWireHeader}>}
 */
export async function aggregateFromWire(buf) {
  const { data, ...wire } = await decodeAggregate(buf);
  const agg = new Aggregate({
    data: data instanceof Float64Array ? Float32Array.from(data) : data,
    width: wire.width,
    height: wire.height,
    agg: wire.reduction,
    xRange: wire.xRange,
    yRange: wire.yRange,
    backend: 'server',
    ncat: wire.ncat,
  });
  return Object.assign(agg, { wire });
}

// ---------------------------------------------------------------------------
// Resident points
// ---------------------------------------------------------------------------

/**
 * Points made resident by {@link upload}. Each backend subclasses it; pass an instance as the
 * `x` argument of {@link Canvas#points} to aggregate without uploading again.
 *
 * Coordinates are stored as float32 offsets from the float64 origin `(ox, oy)`.
 */
export class Points {
  /**
   * @param {{backend: string, n: number, ox: number, oy: number, hasValues: boolean,
   *   hasCats: boolean, ncat: number}} fields
   */
  constructor({ backend, n, ox, oy, hasValues, hasCats, ncat }) {
    /** Name of the backend holding the points. */
    this.backend = backend;
    /** Number of points. */
    this.n = n;
    this.ox = ox;
    this.oy = oy;
    this.hasValues = hasValues;
    this.hasCats = hasCats;
    /** Number of categories uploaded with the points, 0 without categories. */
    this.ncat = ncat;
    /** Rows the resident buffers hold; {@link Points#write} can fill up to it. */
    this.capacity = n;
  }

  /** True when the backend implements {@link Points#write}. */
  get writable() {
    return false;
  }

  /**
   * Reductions this backend implements; {@link Canvas#points} throws {@link NotSupportedError}
   * for the others. Defaults to all of {@link REDUCTIONS}.
   * @returns {readonly Reduction[]}
   */
  get reductions() {
    return REDUCTIONS;
  }

  /**
   * Overwrite or append rows in place, starting at row `start`, for streaming without a full
   * upload. Coordinates are offset by the origin fixed at upload. `n` grows to cover the rows
   * written; `start + x.length` must not exceed `capacity`. Columns the points were uploaded
   * without are ignored.
   * @param {number} start
   * @param {NumericArray} x
   * @param {NumericArray} y
   * @param {NumericArray | null} [values]
   * @param {CategoryCodes | null} [categories]
   */
  write(start, x, y, values = null, categories = null) {
    throw new NotSupportedError('write', this.backend);
  }

  /** Validate a write and convert its columns like {@link upload} does. */
  _prepareWrite(start, x, y, values, categories) {
    const k = x.length;
    if (y.length !== k || (this.hasValues && values?.length !== k) || (this.hasCats && categories?.length !== k)) {
      throw new Error('write: columns must have the same length');
    }
    if (!(start >= 0 && start + k <= this.capacity)) {
      throw new Error(`write: rows ${start}..${start + k} exceed the capacity ${this.capacity}`);
    }
    return {
      k,
      xf: offsetF32(x, this.ox),
      yf: offsetF32(y, this.oy),
      vf: this.hasValues ? (values instanceof Float32Array ? values : Float32Array.from(values)) : null,
      cats: this.hasCats ? categories : null,
    };
  }

  /**
   * Aggregate into a `width` x `height` grid over the given view. Implemented by backends;
   * the result fields are merged into the {@link Aggregate} that Canvas.points returns.
   * @param {number} width
   * @param {number} height
   * @param {Range} xRange
   * @param {Range} yRange
   * @param {Reduction} agg
   * @param {{keepOnGpu?: boolean, memoryLimit?: number}} [opts]
   * @returns {Promise<Partial<Aggregate>> | Partial<Aggregate>}
   */
  aggregate(width, height, xRange, yRange, agg, opts) {
    throw new Error(`backend '${this.backend}' does not implement aggregate`);
  }

  /** Free backend resources (device buffers, WASM memory). */
  destroy() {}
}

// Frozen as the no-WASM fallback: new features go into datashader-core (and so the WASM backend)
// and WebGPU, and throw NotSupportedError here instead of growing a third implementation.
class CpuPoints extends Points {
  constructor(x, y, values, ox, oy, cats = null, ncat = 0, capacity = 0) {
    super({ backend: 'cpu', n: x.length, ox, oy, hasValues: values !== null, hasCats: cats !== null, ncat });
    if (capacity > x.length) {
      const grow = (a, Ctor) => {
        if (a === null) return null;
        const out = new Ctor(capacity);
        out.set(a);
        return out;
      };
      x = grow(x, Float32Array);
      y = grow(y, Float32Array);
      values = grow(values, Float32Array);
      cats = cats && grow(Int32Array.from(cats), Int32Array);
      this.capacity = capacity;
    }
    Object.assign(this, { x, y, values, cats });
  }

  get writable() {
    return true;
  }

  get reductions() {
    return CPU_REDUCTIONS;
  }

  write(start, x, y, values = null, categories = null) {
    const { k, xf, yf, vf, cats } = this._prepareWrite(start, x, y, values, categories);
    this.x.set(xf, start);
    this.y.set(yf, start);
    if (vf) this.values.set(vf, start);
    if (cats) for (let i = 0; i < k; i++) this.cats[start + i] = cats[i];
    this.n = Math.max(this.n, start + k);
  }

  aggregate(width, height, xRange, yRange, agg) {
    return aggregateCpu(this, width, height, xRange, yRange, agg);
  }
}

class GpuPoints extends Points {
  constructor(ctx, x, y, values, ox, oy, cats = null, ncat = 0, capacity = 0) {
    super({ backend: 'webgpu', n: x.length, ox, oy, hasValues: values !== null, hasCats: cats !== null, ncat });
    this.ctx = ctx;
    this.capacity = Math.max(this.n, capacity);
    const { device } = ctx;
    const bytes = this.capacity * 4;
    const { maxStorageBufferBindingSize: maxBind, maxBufferSize: maxBuf } = device.limits;
    if (bytes > maxBind || bytes > maxBuf) {
      throw new Error(
        `${this.n} points need ${bytes} bytes per column, over the device limit ` +
          `(maxStorageBufferBindingSize=${maxBind}, maxBufferSize=${maxBuf}); ` +
          'use fewer points or the cpu backend',
      );
    }
    // COPY_DST lets write() stream rows in with queue.writeBuffer.
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const make = (arr, size = Math.max(16, bytes)) => {
      const buf = ctx.buffer({
        size,
        usage,
        mappedAtCreation: true,
      });
      new Float32Array(buf.getMappedRange()).set(arr);
      buf.unmap();
      return buf;
    };
    this.xBuf = make(x);
    this.yBuf = make(y);
    this.vBuf = values ? make(values) : make(new Float32Array(1), 16);
    // Upper bound on the finite |value|s ever written, which sets the fixed-point scale of sum
    // and mean. It only grows, so the scale stays valid when write() overwrites rows.
    this.maxAbs = values ? maxAbsFinite(values) : 0;
    // Category codes widen to u32 on upload: one 4-byte word per point keeps the shader
    // indexing trivial and costs 80 MB at 2e7 points.
    this.cBuf = ctx.buffer({
      size: Math.max(16, bytes),
      usage,
      mappedAtCreation: true,
    });
    if (cats) new Uint32Array(this.cBuf.getMappedRange()).set(toU32Codes(cats));
    this.cBuf.unmap();
  }

  get writable() {
    return true;
  }

  write(start, x, y, values = null, categories = null) {
    const { k, xf, yf, vf, cats } = this._prepareWrite(start, x, y, values, categories);
    this.ctx.assertAlive();
    const { queue } = this.ctx.device;
    const at = start * 4;
    if (k > 0) {
      queue.writeBuffer(this.xBuf, at, xf);
      queue.writeBuffer(this.yBuf, at, yf);
      if (vf) {
        queue.writeBuffer(this.vBuf, at, vf);
        this.maxAbs = Math.max(this.maxAbs, maxAbsFinite(vf));
      }
      if (cats) queue.writeBuffer(this.cBuf, at, toU32Codes(cats));
    }
    this.n = Math.max(this.n, start + k);
  }

  aggregate(width, height, xRange, yRange, agg, opts) {
    return aggregateGpu(this, width, height, xRange, yRange, agg, opts);
  }

  destroy() {
    this.xBuf.destroy();
    this.yBuf.destroy();
    this.vBuf.destroy();
    this.cBuf.destroy();
  }
}

/**
 * Thrown by any GPU operation that fails because the device was lost (destroyed, GPU reset,
 * driver crash). `reason` is the GPUDeviceLostInfo reason ('destroyed' or 'unknown').
 * Callers treat it as recoverable: the next GPU operation builds a new device, but points
 * uploaded to the lost device must be uploaded again.
 */
export class DeviceLostError extends Error {
  /**
   * @param {string} reason
   * @param {string} message
   * @param {number | null} [generation] Generation of the lost context (increments per device).
   */
  constructor(reason, message, generation = null) {
    super(`WebGPU device lost (${reason}): ${message}`);
    this.name = 'DeviceLostError';
    this.reason = reason;
    this.generation = generation;
  }
}

// Listeners told about every loss, e.g. the Panel component, which re-uploads and redraws.
const lossListeners = new Set();

/**
 * Call `fn` whenever the shared WebGPU device is lost. The next GPU operation creates a new
 * device; resident points and GPU aggregates from the old one are dead and must be recreated.
 * @param {(info: {reason: string, message: string}, context: object) => void} fn
 * @returns {() => boolean} Unsubscribe.
 */
export function onDeviceLost(fn) {
  lossListeners.add(fn);
  return () => lossListeners.delete(fn);
}

class GpuContext {
  constructor(adapter, device) {
    this.adapter = adapter;
    this.device = device;
    // Swapchain format that the shade pass can write as a storage texture.
    this.canvasFormat = device.features.has('bgra8unorm-storage')
      ? navigator.gpu.getPreferredCanvasFormat()
      : 'rgba8unorm';
    this.pipelines = new Map();
    // Explicit layout: auto layouts drop bindings a shader does not use, but every kernel
    // is dispatched with the same bind group.
    const storage = (type) => ({ visibility: GPUShaderStage.COMPUTE, buffer: { type } });
    this.bindLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, ...storage('read-only-storage') },
        { binding: 2, ...storage('read-only-storage') },
        { binding: 3, ...storage('read-only-storage') },
        { binding: 4, ...storage('storage') },
        { binding: 5, ...storage('storage') },
        { binding: 6, ...storage('read-only-storage') },
      ],
    });
    this.pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.bindLayout] });
    const resolveLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, ...storage('storage') },
        { binding: 2, ...storage('storage') },
        { binding: 3, ...storage('storage') },
      ],
    });
    this.resolveLayout = resolveLayout;
    this.resolvePipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [resolveLayout] }),
      compute: { module: device.createShaderModule({ code: WGSL_RESOLVE }), entryPoint: 'main' },
    });
    // Debug counters: live buffers (leak checks) and mapAsync calls (readback checks).
    this.stats = { liveBuffers: 0, mapCalls: 0, buffersCreated: 0 };
    this.uncaptured = [];
    this.lost = null; // {reason, message} once the device is gone
    this.generation = ++contextGeneration;
    device.lost.then((info) => {
      this.lost = { reason: info.reason, message: info.message };
      console.warn(`WebGPU device lost (reason: ${info.reason}): ${info.message}`);
      // Drop the shared context so the next use creates a fresh device. Clearing the promise
      // as well matters: it still resolves to this dead context otherwise.
      if (gpuContext === this) gpuContext = null;
      gpuContextPromise = null;
      for (const fn of [...lossListeners]) {
        try {
          fn(this.lost, this);
        } catch (e) {
          console.error(e);
        }
      }
    });
    // Validation and out-of-memory errors that nothing awaits would otherwise only reach the
    // console as uncaptured errors; surface them with context.
    device.addEventListener('uncapturederror', (ev) => {
      this.uncaptured.push(ev.error.message);
      if (this.uncaptured.length > 20) this.uncaptured.shift();
      console.warn('WebGPU uncaptured error:', ev.error.message);
    });
  }

  /** Reject with DeviceLostError when the device is gone, for guards before GPU work. */
  assertAlive() {
    if (this.lost) throw new DeviceLostError(this.lost.reason, this.lost.message, this.generation);
  }

  /**
   * Run an async GPU step. Any failure after the device was lost (mapAsync rejecting,
   * onSubmittedWorkDone, validation errors on a dead device) becomes a DeviceLostError instead
   * of leaking a raw browser exception.
   */
  async guard(fn) {
    this.assertAlive();
    try {
      return await fn();
    } catch (e) {
      if (e instanceof DeviceLostError) throw e;
      // device.lost resolves asynchronously; give it a tick so errors caused by the loss are
      // classified correctly.
      await Promise.race([this.device.lost, new Promise((r) => setTimeout(r, 50))]);
      if (this.lost) throw new DeviceLostError(this.lost.reason, this.lost.message, this.generation);
      throw e;
    }
  }

  /** queue.onSubmittedWorkDone() that reports a lost device as DeviceLostError. */
  workDone() {
    return this.guard(() => this.device.queue.onSubmittedWorkDone());
  }

  get shader() {
    this._shader ??= new GpuShader(this);
    return this._shader;
  }

  get spread() {
    this._spread ??= new GpuSpread(this);
    return this._spread;
  }

  /** createBuffer with a live-buffer counter; destroy() decrements it. */
  buffer(desc) {
    this.assertAlive();
    const buf = this.device.createBuffer(desc);
    this.stats.liveBuffers++;
    this.stats.buffersCreated++;
    const destroy = buf.destroy.bind(buf);
    let done = false;
    buf.destroy = () => {
      if (!done) {
        done = true;
        this.stats.liveBuffers--;
        if (!this.lost) destroy();
      }
    };
    return buf;
  }

  /** mapAsync(READ) with a call counter. */
  map(buf) {
    this.stats.mapCalls++;
    return this.guard(() => buf.mapAsync(GPUMapMode.READ));
  }

  pipeline(kind) {
    let p = this.pipelines.get(kind);
    if (!p) {
      const module = this.device.createShaderModule({ code: WGSL_COMMON + WGSL_ENTRY[kind] });
      p = this.device.createComputePipeline({
        layout: this.pipelineLayout,
        compute: { module, entryPoint: 'main' },
      });
      this.pipelines.set(kind, p);
    }
    return p;
  }
}

let gpuContext = null;
let gpuContextPromise = null;
let contextGeneration = 0;

async function getGpuContext() {
  if (gpuContext && !gpuContext.lost) return gpuContext;
  if (gpuContext?.lost) {
    gpuContext = null;
    gpuContextPromise = null;
  }
  if (!gpuContextPromise) {
    gpuContextPromise = (async () => {
      if (typeof navigator === 'undefined' || !navigator.gpu) return null;
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) return null;
      const features = ['bgra8unorm-storage', 'timestamp-query'].filter((f) => adapter.features.has(f));
      const device = await adapter.requestDevice({
        requiredFeatures: features,
        requiredLimits: {
          maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
          maxBufferSize: adapter.limits.maxBufferSize,
        },
      });
      gpuContext = new GpuContext(adapter, device);
      return gpuContext;
    })().catch((e) => {
      console.warn('WebGPU init failed:', e);
      return null;
    });
  }
  const ctx = await gpuContextPromise;
  if (!ctx || ctx.lost) gpuContextPromise = null;
  return ctx && !ctx.lost ? ctx : null;
}

/**
 * @typedef {object} GpuInfo
 * @property {string} [vendor]
 * @property {string} [architecture]
 * @property {string} [device]
 * @property {string} [description]
 * @property {number} maxStorageBufferBindingSize Bytes; caps points per column and grid size.
 * @property {number} maxBufferSize Bytes.
 */

/**
 * Adapter details and limits, or null when WebGPU is unavailable.
 * @returns {Promise<GpuInfo | null>}
 */
export async function gpuInfo() {
  const ctx = await getGpuContext();
  if (!ctx) return null;
  const { vendor, architecture, device, description } = ctx.adapter.info || {};
  const { maxStorageBufferBindingSize, maxBufferSize } = ctx.device.limits;
  return { vendor, architecture, device, description, maxStorageBufferBindingSize, maxBufferSize };
}

// ---------------------------------------------------------------------------
// Backend registry
// ---------------------------------------------------------------------------

/**
 * A backend turns preprocessed point columns into resident {@link Points}.
 *
 * `x` and `y` are float32 offsets from the float64 origin `(ox, oy)` (the data minimum), so
 * every backend sees the same coordinates and agrees with the others cell for cell.
 *
 * @typedef {object} Backend
 * @property {(x: Float32Array, y: Float32Array, values: Float32Array | null, ox: number,
 *   oy: number, categories: CategoryCodes | null, ncat: number, capacity: number) => Points} upload
 *   `capacity` is the number of rows to reserve for {@link Points#write}; backends without
 *   write support ignore it.
 */

/**
 * Returns the backend, or null when it cannot run here (no adapter, failed to load). Called
 * on every upload, so loaders cache whatever is expensive to create. `explicit` is false when
 * the loader is tried as part of 'auto'.
 * @typedef {(request: {explicit: boolean}) => Backend | null | Promise<Backend | null>} BackendLoader
 */

/** @type {Map<string, BackendLoader>} */
const backendLoaders = new Map();
/** Backends tried by 'auto', in order; 'cpu' stays last as the fallback that always works. */
const autoOrder = [];
/** Backends that run on the GPU, skipped by {@link fallbackBackend}. */
const gpuBackends = new Set();

/**
 * Register a backend under `name`, selectable with `backend: name` in {@link upload} and
 * {@link Canvas}. The loader runs lazily on first use, so a backend can `import()` its code
 * (for example a WASM module) only when it is selected. With `auto: true` the backend is
 * also tried by 'auto', ahead of the CPU fallback. `gpu: true` marks a backend that runs on
 * the GPU, which {@link fallbackBackend} skips.
 * @param {string} name
 * @param {BackendLoader} loader
 * @param {{auto?: boolean, gpu?: boolean}} [options]
 */
export function registerBackend(name, loader, { auto = false, gpu = false } = {}) {
  if (name === 'auto') throw new Error("'auto' is reserved");
  backendLoaders.set(name, loader);
  if (gpu) gpuBackends.add(name);
  else gpuBackends.delete(name);
  const i = autoOrder.indexOf(name);
  if (i >= 0) autoOrder.splice(i, 1);
  if (auto) {
    const cpu = autoOrder.indexOf('cpu');
    autoOrder.splice(cpu >= 0 ? cpu : autoOrder.length, 0, name);
  }
}

/** Names of the registered backends (excluding 'auto'). */
export function backends() {
  return [...backendLoaders.keys()];
}

/**
 * Name of the first 'auto' backend that does not use the GPU and is available here ('wasm'
 * when datashader-js/wasm is imported, else 'cpu'). For staying off an unstable GPU, for
 * example after repeated device losses.
 * @returns {Promise<string>}
 */
export async function fallbackBackend() {
  for (const n of autoOrder) {
    if (gpuBackends.has(n)) continue;
    if (await backendLoaders.get(n)({ explicit: false })) return n;
  }
  return 'cpu';
}

/** @param {BackendName} name */
async function resolveBackend(name) {
  if (name === 'auto') {
    for (const n of autoOrder) {
      const b = await backendLoaders.get(n)({ explicit: false });
      if (b) return b;
    }
    throw new Error('no backend available');
  }
  const loader = backendLoaders.get(name);
  if (!loader) throw new Error(`unknown backend '${name}'`);
  const b = await loader({ explicit: true });
  if (!b) throw new Error(name === 'webgpu' ? 'WebGPU is not available' : `backend '${name}' is not available`);
  return b;
}

registerBackend(
  'webgpu',
  async () => {
    const ctx = await getGpuContext();
    return ctx && { upload: (...args) => new GpuPoints(ctx, ...args) };
  },
  { auto: true, gpu: true },
);

const cpuBackend = { upload: (...args) => new CpuPoints(...args) };
registerBackend('cpu', () => cpuBackend, { auto: true });

/**
 * Upload points once; later {@link Canvas#points} calls on the returned object only
 * re-dispatch. Coordinates are stored as float32 offsets from a float64 origin: `origin` when
 * given, else the data minimum. Which pixel a point lands in near a pixel edge depends on the
 * origin, so a server aggregating the same points (datashader_rs with the same origin) or a
 * later upload of a subset gives identical aggregates only when they share it.
 *
 * @param {NumericArray} x
 * @param {NumericArray} y
 * @param {NumericArray | null} [values] Per-point values for sum, mean, min and max (NaN is
 *   skipped). Converted to float32.
 * @param {object} [options]
 * @param {BackendName} [options.backend='auto']
 * @param {CategoryCodes | null} [options.categories] Category codes for count_cat.
 * @param {number} [options.ncat=0] Number of categories, 1 to {@link MAX_CATEGORIES}.
 * @param {number} [options.capacity=0] Rows to reserve, for backends that support
 *   {@link Points#write} (webgpu, wasm and cpu); others ignore it.
 * @param {[number, number] | null} [options.origin] Float64 `[x, y]` origin of the stored
 *   offsets; defaults to the data minimum.
 * @returns {Promise<Points>}
 */
export async function upload(
  x,
  y,
  values = null,
  { backend = 'auto', categories = null, ncat = 0, capacity = 0, origin = null } = {},
) {
  if (x.length !== y.length) throw new Error('x and y must have the same length');
  if (values && values.length !== x.length) throw new Error('values must match x in length');
  if (origin != null && !(origin.length === 2 && Number.isFinite(origin[0]) && Number.isFinite(origin[1]))) {
    throw new Error(`origin must be two finite numbers, got ${origin}`);
  }
  const impl = await resolveBackend(backend);
  const ox = origin != null ? origin[0] : finiteMin(x);
  const oy = origin != null ? origin[1] : finiteMin(y);
  const xf = offsetF32(x, ox);
  const yf = offsetF32(y, oy);
  // Float32 values are used as is; other types are converted once.
  const vf = values instanceof Float32Array ? values : values ? Float32Array.from(values) : null;
  if (categories) {
    if (categories.length !== x.length) throw new Error('categories must match x in length');
    if (!(ncat >= 1 && ncat <= MAX_CATEGORIES)) {
      throw new Error(`ncat must be between 1 and ${MAX_CATEGORIES}, got ${ncat}`);
    }
  }
  return impl.upload(xf, yf, vf, ox, oy, categories, ncat, capacity);
}

// ---------------------------------------------------------------------------
// Canvas
// ---------------------------------------------------------------------------

/**
 * A fixed-size aggregation grid over a view, like datashader's `ds.Canvas`.
 *
 * @example
 * const cvs = new Canvas({ width: 600, height: 400, xRange: [0, 1], yRange: [0, 1] });
 * const agg = await cvs.points(x, y);              // count
 * const img = shade(agg, { cmap: 'fire', how: 'log' });
 */
export class Canvas {
  /**
   * @param {object} [options]
   * @param {number} [options.width=600] Grid width in pixels.
   * @param {number} [options.height=600] Grid height in pixels.
   * @param {Range} [options.xRange] View x range; defaults to the data extent (CPU points only).
   * @param {Range} [options.yRange] View y range; defaults to the data extent (CPU points only).
   * @param {BackendName} [options.backend='auto'] Backend for arrays passed to points().
   * @param {number} [options.memoryLimit] Cap in bytes on a count_cat aggregate
   *   (default {@link DEFAULT_MEMORY_LIMIT}).
   */
  constructor({ width = 600, height = 600, xRange, yRange, backend = 'auto', memoryLimit = DEFAULT_MEMORY_LIMIT } = {}) {
    if (!(width > 0 && height > 0)) throw new Error('width and height must be positive');
    /** @type {number} */
    this.width = width | 0;
    /** @type {number} */
    this.height = height | 0;
    /** @type {Range | undefined} */
    this.xRange = xRange;
    /** @type {Range | undefined} */
    this.yRange = yRange;
    /** @type {BackendName} */
    this.backend = backend;
    /** @type {number} */
    this.memoryLimit = memoryLimit;
  }

  /**
   * Aggregate points. `x` is a Float32Array/Float64Array (uploaded for this call) or the
   * object returned by upload() (kept resident; `y` and `values` are then ignored).
   * `keepOnGpu` (WebGPU only) leaves the aggregate in a device buffer for shadeToCanvas;
   * the default reads it back so `agg.data` is always populated.
   * `agg: 'count_cat'` counts points per category (`categories`: Uint8Array, Int32Array, ...
   * of codes in [0, ncat); other codes are skipped) into a (height, width, ncat) aggregate.
   * With a resident `x`, the categories uploaded with it are used.
   *
   * @param {NumericArray | Points} x
   * @param {NumericArray | null} [y]
   * @param {object} [options]
   * @param {Reduction} [options.agg='count']
   * @param {NumericArray | null} [options.values] Needed by sum, mean, min and max.
   * @param {boolean} [options.keepOnGpu=false]
   * @param {CategoryCodes | null} [options.categories] Needed by count_cat.
   * @param {number} [options.ncat=0]
   * @returns {Promise<Aggregate>}
   */
  async points(x, y, { agg = 'count', values = null, keepOnGpu = false, categories = null, ncat = 0 } = {}) {
    if (!REDUCTIONS.includes(agg)) throw new Error(`unknown agg '${agg}'`);
    const resident = x instanceof Points;
    const cat = agg === 'count_cat';
    if (!resident && agg !== 'count' && !cat && !values) throw new Error(`agg '${agg}' needs values`);
    if (!resident && cat && !categories) throw new Error("agg 'count_cat' needs categories");
    const pts = resident ? x : await upload(x, y, values, { backend: this.backend, categories, ncat });
    try {
      if (!pts.reductions.includes(agg)) {
        throw new NotSupportedError(`agg '${agg}'`, pts.backend, pts.backend === 'cpu' ? CPU_FROZEN_HINT : '');
      }
      if (agg !== 'count' && !cat && !pts.hasValues) throw new Error(`agg '${agg}' needs values`);
      if (cat) {
        if (!pts.hasCats) throw new Error("agg 'count_cat' needs categories uploaded with the points");
        const bytes = this.width * this.height * pts.ncat * 4;
        if (bytes > this.memoryLimit) {
          throw new Error(
            `count_cat aggregate ${this.height}x${this.width}x${pts.ncat} needs ${(bytes / 2 ** 20).toFixed(0)} MB, ` +
              `over the memory limit of ${(this.memoryLimit / 2 ** 20).toFixed(0)} MB ` +
              '(raise Canvas({memoryLimit}), shrink the canvas or use fewer categories)',
          );
        }
      }
      const xRange = this.xRange ?? dataRange(pts, 'x');
      const yRange = this.yRange ?? dataRange(pts, 'y');
      const t0 = performance.now();
      const res = await pts.aggregate(this.width, this.height, xRange, yRange, agg, { keepOnGpu, memoryLimit: this.memoryLimit });
      const timings = { aggregate_ms: performance.now() - t0 };
      return new Aggregate({ ...res, width: this.width, height: this.height, agg, xRange, yRange, timings, ncat: cat ? pts.ncat : 0 });
    } finally {
      if (!resident) pts.destroy();
    }
  }
}

function dataRange(pts, axis) {
  const arr = axis === 'x' ? pts.x : pts.y;
  if (!arr) throw new Error(`${axis}Range is required for resident ${pts.backend} points`);
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < pts.n; i++) {
    if (arr[i] < lo) lo = arr[i];
    if (arr[i] > hi) hi = arr[i];
  }
  const o = axis === 'x' ? pts.ox : pts.oy;
  return [lo + o, hi + o];
}

// View bounds relative to the resident origin, computed in float64 before any rounding.
function relativeView(pts, xRange, yRange, width, height) {
  return {
    xlo: xRange[0] - pts.ox,
    xhi: xRange[1] - pts.ox,
    ylo: yRange[0] - pts.oy,
    yhi: yRange[1] - pts.oy,
    xscale: axisScale(xRange[0], xRange[1], width, 'x'),
    yscale: axisScale(yRange[0], yRange[1], height, 'y'),
  };
}

// ---------------------------------------------------------------------------
// CPU backend
// ---------------------------------------------------------------------------

function aggregateCpu(pts, width, height, xRange, yRange, agg) {
  if (!CPU_REDUCTIONS.includes(agg)) throw new NotSupportedError(`agg '${agg}'`, 'cpu', CPU_FROZEN_HINT);
  const view = relativeView(pts, xRange, yRange, width, height);
  const { x, y, values, n } = pts;
  const ncell = width * height;
  // Same float32 arithmetic as the shader so both backends agree cell for cell.
  const f = Math.fround;
  const xlo = f(view.xlo);
  const xhi = f(view.xhi);
  const ylo = f(view.ylo);
  const yhi = f(view.yhi);
  const sx = f(view.xscale);
  const sy = f(view.yscale);
  const wm1 = width - 1;
  const hm1 = height - 1;

  if (agg === 'count_cat') {
    const { cats, ncat } = pts;
    const data = new Uint32Array(ncell * ncat);
    for (let i = 0; i < n; i++) {
      const px = x[i];
      const py = y[i];
      if (!(xlo <= px && px <= xhi && ylo <= py && py <= yhi)) continue;
      // Negative or out-of-range codes are skipped (datashader wraps negatives into the
      // last category, which this implementation deliberately does not reproduce).
      const k = cats[i];
      if (!(k >= 0 && k < ncat)) continue;
      const xi = Math.min(Math.max(Math.floor(f(f(px - xlo) * sx)), 0), wm1);
      const yi = Math.min(Math.max(Math.floor(f(f(py - ylo) * sy)), 0), hm1);
      data[(yi * width + xi) * ncat + k]++;
    }
    return { data, backend: 'cpu' };
  }

  if (agg === 'count') {
    const data = new Uint32Array(ncell);
    for (let i = 0; i < n; i++) {
      const px = x[i];
      const py = y[i];
      if (!(xlo <= px && px <= xhi && ylo <= py && py <= yhi)) continue;
      if (values && values[i] !== values[i]) continue;
      const xi = Math.min(Math.max(Math.floor(f(f(px - xlo) * sx)), 0), wm1);
      const yi = Math.min(Math.max(Math.floor(f(f(py - ylo) * sy)), 0), hm1);
      data[yi * width + xi]++;
    }
    return { data, backend: 'cpu' };
  }

  const data = new Float32Array(ncell);
  // Float64 accumulators on the CPU; min/max use data itself with a seen mask.
  const acc = agg === 'sum' || agg === 'mean' ? new Float64Array(ncell) : null;
  const cnt = new Uint32Array(ncell);
  if (agg === 'min') data.fill(Infinity);
  else if (agg === 'max') data.fill(-Infinity);
  for (let i = 0; i < n; i++) {
    const px = x[i];
    const py = y[i];
    if (!(xlo <= px && px <= xhi && ylo <= py && py <= yhi)) continue;
    const v = values[i];
    if (v !== v) continue;
    const xi = Math.min(Math.max(Math.floor(f(f(px - xlo) * sx)), 0), wm1);
    const yi = Math.min(Math.max(Math.floor(f(f(py - ylo) * sy)), 0), hm1);
    const c = yi * width + xi;
    cnt[c]++;
    if (agg === 'min') {
      if (v < data[c]) data[c] = v;
    } else if (agg === 'max') {
      if (v > data[c]) data[c] = v;
    } else acc[c] += v;
  }
  for (let c = 0; c < ncell; c++) {
    if (!cnt[c]) data[c] = NaN;
    else if (agg === 'sum') data[c] = acc[c];
    else if (agg === 'mean') data[c] = acc[c] / cnt[c];
  }
  return { data, backend: 'cpu' };
}

// ---------------------------------------------------------------------------
// WebGPU backend
// ---------------------------------------------------------------------------

const KEY_EMPTY = { min: 0xffffffff, max: 0 };

async function aggregateGpu(pts, width, height, xRange, yRange, agg, { keepOnGpu = false } = {}) {
  const { ctx } = pts;
  const { device } = ctx;
  const view = relativeView(pts, xRange, yRange, width, height);
  const ncell = width * height;
  const ncat = agg === 'count_cat' ? pts.ncat : 0;
  // A categorical aggregate holds ncat counters per cell.
  const cellBytes = ncell * Math.max(ncat, 1) * 4;
  const kind = agg === 'mean' ? 'sum' : agg === 'count' && pts.hasValues ? 'count_values' : agg;
  const isSum = kind === 'sum';
  // sum and mean keep [lo, hi, count] per cell in out0 and the +-inf flags in out1.
  const out0Bytes = isSum ? 3 * cellBytes : cellBytes;
  const out1Bytes = isSum ? cellBytes : 16;
  const { maxStorageBufferBindingSize: maxBind, maxBufferSize: maxBuf } = device.limits;
  if (out0Bytes > maxBind || out0Bytes > maxBuf) {
    throw new Error(
      `canvas ${width}x${height}${ncat ? `x${ncat}` : ''} exceeds the device buffer limits ` +
        `(maxStorageBufferBindingSize=${maxBind}, maxBufferSize=${maxBuf})`,
    );
  }
  const pipeline = ctx.pipeline(kind);
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const out0 = ctx.buffer({ size: out0Bytes, usage });
  const out1 = ctx.buffer({ size: out1Bytes, usage });
  // Buffers start zeroed; only min needs a non-zero identity.
  if (agg === 'min') device.queue.writeBuffer(out0, 0, new Uint32Array(ncell).fill(KEY_EMPTY.min));

  const params = new ArrayBuffer(48);
  const u32 = new Uint32Array(params);
  const f32 = new Float32Array(params);
  f32.set([view.xlo, view.xhi, view.xscale], 4);
  u32[7] = ncat;
  const k = isSum ? fixedExponent(pts.maxAbs) : 0;
  f32.set([view.ylo, view.yhi, view.yscale, 2 ** k], 8);
  u32[2] = width;
  u32[3] = height;
  const paramBuf = ctx.buffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const entries = (bufs) => bufs.map((buffer, binding) => ({ binding, resource: { buffer } }));
  const bind = device.createBindGroup({
    layout: ctx.bindLayout,
    entries: entries([paramBuf, pts.xBuf, pts.yBuf, pts.vBuf, out0, out1, pts.cBuf]),
  });

  // Each chunk gets its own submission and is awaited so queued GPU work stays bounded.
  for (let start = 0; start < pts.n; start += CHUNK_POINTS) {
    u32[0] = Math.min(CHUNK_POINTS, pts.n - start);
    u32[1] = start;
    device.queue.writeBuffer(paramBuf, 0, params);
    const groups = Math.ceil(u32[0] / WORKGROUP);
    // 2D dispatch keeps each dimension under the 65535 limit; the shader rebuilds the index.
    const gx = Math.min(groups, MAX_DISPATCH_X);
    const gy = Math.ceil(groups / gx);
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(gx, gy, 1);
    pass.end();
    device.queue.submit([enc.finish()]);
    await ctx.workDone();
  }
  paramBuf.destroy();

  // Resolve the raw accumulators into one value buffer: u32 for count, f32 (NaN = empty)
  // otherwise. Shading and readback both consume this single buffer.
  let result = out0;
  if (agg !== 'count' && agg !== 'count_cat') {
    result = ctx.buffer({ size: cellBytes, usage });
    const rp = ctx.buffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(rp, 0, new Int32Array([ncell, { sum: 0, mean: 1, min: 2, max: 3 }[agg], 0x7fc00000, k]));
    const rbind = device.createBindGroup({
      layout: ctx.resolveLayout,
      entries: entries([rp, out0, out1, result]),
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(ctx.resolvePipeline);
    pass.setBindGroup(0, rbind);
    dispatch1d(pass, ncell);
    pass.end();
    device.queue.submit([enc.finish()]);
    rp.destroy();
    out0.destroy();
  }
  out1.destroy();

  const isCount = agg === 'count' || agg === 'count_cat';
  const gpu = { buffer: result, ctx, destroy: () => result.destroy(), type: isCount ? 'u32' : 'f32', ncat };
  const out = { backend: 'webgpu', gpu };
  if (!keepOnGpu) {
    const agg0 = new Aggregate({ ...out, width, height, ncat });
    out.data = await agg0.read();
    gpu.destroy();
    out.gpu = null;
  }
  return out;
}

function dispatch1d(pass, n) {
  const groups = Math.ceil(n / WORKGROUP);
  const gx = Math.min(groups, MAX_DISPATCH_X);
  pass.dispatchWorkgroups(gx, Math.ceil(groups / gx), 1);
}

async function readGpuAggregate(agg) {
  const { ctx, buffer, type } = agg.gpu;
  const bytes = agg.width * agg.height * Math.max(agg.ncat, 1) * 4;
  const rb = ctx.buffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = ctx.device.createCommandEncoder();
  enc.copyBufferToBuffer(buffer, 0, rb, 0, bytes);
  ctx.device.queue.submit([enc.finish()]);
  try {
    await ctx.map(rb);
    const raw = rb.getMappedRange().slice(0);
    rb.unmap();
    return type === 'u32' ? new Uint32Array(raw) : new Float32Array(raw);
  } finally {
    rb.destroy();
  }
}

// Not async up to the submit, so the copy is queued before the caller can destroy the buffer.
function readGpuCells(agg, offset, count) {
  const { ctx, buffer, type } = agg.gpu;
  const bytes = count * 4;
  const rb = ctx.buffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = ctx.device.createCommandEncoder();
  enc.copyBufferToBuffer(buffer, offset * 4, rb, 0, bytes);
  ctx.device.queue.submit([enc.finish()]);
  return ctx.map(rb).then(
    () => {
      const raw = rb.getMappedRange().slice(0);
      rb.unmap();
      rb.destroy();
      return type === 'u32' ? new Uint32Array(raw) : new Float32Array(raw);
    },
    (error) => {
      rb.destroy();
      throw error;
    },
  );
}

// ---------------------------------------------------------------------------
// Shading
// ---------------------------------------------------------------------------

const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));

/**
 * Named colormaps as lists of `[r, g, b]` stops, shared by the CPU and GPU paths. The default
 * names are datashader's and colorcet's lists at their own lengths (`viridis`, `inferno`,
 * `Greys9`, `Hot`, `Elevation`; `fire`, `bmy`, `kbc`, `blues`, ... with 256 stops), so they
 * shade like `tf.shade` with the same lists. matplotlib's tables are `mpl_viridis`,
 * `mpl_inferno`, `mpl_magma` and `mpl_blues`, and `magma` is matplotlib's.
 * @type {Record<string, RGB[]>}
 */
export const CMAPS = Object.fromEntries(
  Object.entries(CMAP_TABLES).map(([name, t]) => [
    name,
    Array.from({ length: t.length / 3 }, (_, i) => [t[3 * i], t[3 * i + 1], t[3 * i + 2]]),
  ]),
);
CMAPS.mpl_magma = CMAPS.magma;

/** Datashader's Sets1to3 palette (22 distinct colours), the default category colours. */
export const SETS1TO3 = [
  '#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#ffff33', '#a65628', '#f781bf',
  '#999999', '#66c2a5', '#fc8d62', '#8da0cb', '#a6d854', '#ffd92f', '#e5c494', '#ffffb3',
  '#fb8072', '#fdb462', '#fccde5', '#d9d9d9', '#ccebc5', '#ffed6f',
];

const NBINS = 256 * 256;

/**
 * Resolve a colour key to an array of [r, g, b], one per category. `colorKey` is an array of
 * '#rrggbb' strings (or [r, g, b] triples), or an object mapping category names (or index
 * strings) to colours, in which case `categoryNames` orders it. Defaults to SETS1TO3.
 * @param {ColorKey | null | undefined} colorKey
 * @param {number} ncat
 * @param {string[] | null} [categoryNames]
 * @returns {RGB[]}
 */
export function resolveColorKey(colorKey, ncat, categoryNames = null) {
  // The default palette has 22 colours and repeats beyond that; explicit keys must be long enough.
  let list = colorKey ?? Array.from({ length: ncat }, (_, i) => SETS1TO3[i % SETS1TO3.length]);
  if (!Array.isArray(list)) {
    const names = categoryNames ?? Array.from({ length: ncat }, (_, i) => String(i));
    list = names.map((n) => list[n]);
    if (list.some((c) => c === undefined)) throw new Error('colorKey is missing a colour for some categories');
  }
  if (list.length < ncat) {
    throw new Error(`Insufficient colors provided (${list.length}) for the categorical fields available (${ncat})`);
  }
  return list.slice(0, ncat).map((c) => (typeof c === 'string' ? hex(c) : c));
}

/**
 * Datashader's pre-colormap transform (`_interpolate`). Empty cells (0 for count, NaN for
 * float) are masked. Without `span`, the offset is the minimum of the unmasked cells and the
 * output span is the min and max of the transformed data. With `span = [lo, hi]` the data is
 * clipped to it, the offset is `lo`, and the output span is `how` applied to `[0, hi - lo]`
 * (not valid with eq_hist, as in datashader). Returns {values: Float64Array, lo, hi}.
 * @param {{data: Uint32Array | Float32Array | Float64Array}} agg An {@link Aggregate} read
 *   back to the CPU, or any object with a `data` array.
 * @param {How} [how='eq_hist']
 * @param {Range | null} [span]
 * @returns {{values: Float64Array, lo: number, hi: number}}
 */
export function normalize(agg, how = 'eq_hist', span = null) {
  const src = agg.data;
  const n = src.length;
  const isUint = src instanceof Uint32Array;
  const isEmpty = isUint ? (v) => v === 0 : (v) => v !== v;
  const out = new Float64Array(n);
  const fns = { linear: (d) => d, log: Math.log1p, cbrt: Math.cbrt };
  if (how !== 'eq_hist' && !fns[how]) throw new Error(`unknown how '${how}'`);
  if (span && how === 'eq_hist') throw new Error('span is not (yet) valid to use with eq_hist');

  let vmin = Infinity;
  let vmax = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = src[i];
    if (isEmpty(v)) continue;
    if (v < vmin) vmin = v;
    if (v > vmax) vmax = v;
  }
  if (vmin === Infinity) return { values: out.fill(NaN), lo: NaN, hi: NaN };

  if (how === 'eq_hist') {
    eqHist(src, out, isUint, isEmpty, vmin, vmax);
  } else {
    const offset = span ? span[0] : vmin;
    for (let i = 0; i < n; i++) {
      let v = src[i];
      if (isEmpty(v)) {
        out[i] = NaN;
        continue;
      }
      if (span) v = Math.min(Math.max(v, span[0]), span[1]);
      out[i] = fns[how](v - offset);
    }
  }
  if (span) return { values: out, lo: fns[how](0), hi: fns[how](span[1] - span[0]) };
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = out[i];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return { values: out, lo, hi };
}

// Datashader eq_hist: exact bincount for integers spanning fewer than NBINS values, otherwise a
// NBINS-bin histogram with empty bins dropped, CDF interpolated between bin centers.
function eqHist(src, out, isUint, isEmpty, vmin, vmax) {
  const n = src.length;
  if (isUint && vmax - vmin < NBINS) {
    const cdf = new Float64Array(vmax - vmin + 1);
    let total = 0;
    for (let i = 0; i < n; i++) {
      if (!isEmpty(src[i])) {
        cdf[src[i] - vmin]++;
        total++;
      }
    }
    for (let k = 0, run = 0; k < cdf.length; k++) cdf[k] = (run += cdf[k]) / total;
    for (let i = 0; i < n; i++) out[i] = isEmpty(src[i]) ? NaN : cdf[src[i] - vmin];
    return;
  }
  // numpy.histogram: equal-width bins over [vmin, vmax], last bin closed.
  const width = (vmax - vmin) / NBINS;
  const binOf = (v) => (width === 0 ? 0 : Math.min(Math.floor((v - vmin) / width), NBINS - 1));
  const hist = new Float64Array(NBINS);
  for (let i = 0; i < n; i++) if (!isEmpty(src[i])) hist[binOf(src[i])]++;
  const centers = [];
  const cdf = [];
  let total = 0;
  for (let k = 0; k < NBINS; k++) {
    if (hist[k] > 0) {
      total += hist[k];
      centers.push(vmin + (k + 0.5) * width);
      cdf.push(total);
    }
  }
  for (let k = 0; k < cdf.length; k++) cdf[k] /= total;
  const m = centers.length;
  for (let i = 0; i < n; i++) {
    const v = src[i];
    if (isEmpty(v)) {
      out[i] = NaN;
    } else if (m === 1 || v <= centers[0]) {
      out[i] = cdf[0];
    } else if (v >= centers[m - 1]) {
      out[i] = cdf[m - 1];
    } else {
      let a = 0;
      let b = m - 1;
      while (b - a > 1) {
        const mid = (a + b) >> 1;
        if (centers[mid] <= v) a = mid;
        else b = mid;
      }
      out[i] = cdf[a] + ((cdf[b] - cdf[a]) * (v - centers[a])) / (centers[b] - centers[a]);
    }
  }
}

// Linear interpolation between adjacent LUT entries, t in [0, 1]; same math as the shader.
function colorize(stops, t, out, o) {
  const pos = t * (stops.length - 1);
  const k = Math.min(Math.floor(pos), stops.length - 2);
  const w = pos - k;
  for (let ch = 0; ch < 3; ch++) out[o + ch] = Math.round(stops[k][ch] + (stops[k + 1][ch] - stops[k][ch]) * w);
  out[o + 3] = 255;
}

/**
 * CPU categorical shade, a transcription of datashader's _colorize for count aggregates.
 * Colour: per pixel sum_k (count_k - baseline) * colour_k / sum_k (count_k - baseline),
 * truncated to uint8 (pixels whose weights vanish fall back to the mean of the colours of the
 * present categories). Alpha: how applied to the per-pixel total, normalized, then mapped to
 * [minAlpha, alpha]. Row 0 (y_min) is drawn at the bottom.
 */
function shadeCategorical(agg, { colorKey, categoryNames, how, span, background, alpha, minAlpha, colorBaseline }) {
  const { width, height, ncat, data } = agg;
  const colors = resolveColorKey(colorKey, ncat, categoryNames);
  const ncell = width * height;
  const totals = new Uint32Array(ncell);
  let dmin = Infinity;
  for (let i = 0; i < ncell; i++) {
    let t = 0;
    for (let k = 0; k < ncat; k++) {
      const v = data[i * ncat + k];
      t += v;
      if (v < dmin) dmin = v;
    }
    totals[i] = t;
  }
  // Datashader's baseline is nanmin over every cell and category, zeros included.
  const baseline = colorBaseline ?? (dmin === Infinity ? 0 : dmin);
  // Normalize the totals exactly like a 2D count aggregate.
  const { values, lo, hi } = normalize({ data: totals }, how, span);
  const img = new Uint8ClampedArray(ncell * 4);
  const bg = background ? hex(background) : null;
  const range = hi - lo;
  for (let row = 0; row < height; row++) {
    const dst = (height - 1 - row) * width;
    for (let col = 0; col < width; col++) {
      const i = row * width + col;
      const o = (dst + col) * 4;
      if (totals[i] === 0) {
        if (bg) img.set([bg[0], bg[1], bg[2], 255], o);
        continue;
      }
      let r = 0;
      let g = 0;
      let b = 0;
      let w = 0;
      let pr = 0;
      let pg = 0;
      let pb = 0;
      let present = 0;
      for (let k = 0; k < ncat; k++) {
        const v = data[i * ncat + k];
        const c = Math.max(v - baseline, 0);
        r += c * colors[k][0];
        g += c * colors[k][1];
        b += c * colors[k][2];
        w += c;
        pr += colors[k][0];
        pg += colors[k][1];
        pb += colors[k][2];
        present++;
      }
      if (w > 0) img.set([Math.floor(r / w), Math.floor(g / w), Math.floor(b / w)], o);
      else img.set([Math.floor(pr / present), Math.floor(pg / present), Math.floor(pb / present)], o);
      const t = range > 0 ? (values[i] - lo) / range : 1;
      const a = Math.floor(minAlpha + (alpha - minAlpha) * Math.min(Math.max(t, 0), 1));
      if (bg) {
        // Composite over the opaque background like tf.set_background (round to nearest).
        const f = a / 255;
        for (let ch = 0; ch < 3; ch++) img[o + ch] = img[o + ch] * f + bg[ch] * (1 - f);
        img[o + 3] = 255;
      } else {
        img[o + 3] = a;
      }
    }
  }
  return new ImageData(img, width, height);
}

function resolveStops(cmap) {
  const stops = Array.isArray(cmap) ? cmap : CMAPS[cmap];
  if (!stops) throw new Error(`unknown cmap '${cmap}'`);
  return stops;
}

/**
 * Shade an aggregate to RGBA ImageData on the CPU. Aggregate row 0 (y_min) is drawn at the
 * bottom so y increases upward. Empty cells are transparent unless `background` (a '#rrggbb'
 * string) is set. A GPU-resident aggregate must be read back first (`await agg.read()`).
 * Categorical (count_cat) aggregates mix `colorKey` colours as datashader does.
 * @param {Aggregate} agg
 * @param {ShadeOptions} [opts]
 * @returns {ImageData}
 */
export function shade(agg, opts = {}) {
  const { background = null, spread = null } = opts;
  const { image, px } = shadeNoBackground(agg, opts);
  return finishImage(image, { spread: spreadOptions(spread), background, px });
}

/**
 * Shade with spread and background in datashader's order (shade, spread, set_background).
 * Returns {image: ImageData, px} where px is the spread radius applied (dynspread's choice).
 * @param {Aggregate} agg
 * @param {ShadeOptions} [opts]
 * @returns {{image: ImageData, px: number}}
 */
export function shadeWithInfo(agg, opts = {}) {
  const { background = null, spread = null } = opts;
  const { image } = shadeNoBackground(agg, opts);
  return applySpreadAndBackground(image, { spread: spreadOptions(spread), background });
}

function packedFromImageData(img) {
  // ImageData bytes are r, g, b, a: the same layout as the packed little-endian uint32 form.
  return new Uint32Array(img.data.buffer, img.data.byteOffset, img.width * img.height);
}

// ImageData is drawn top row first, but datashader's images have row 0 = y_min (the bottom).
// The 'over', 'saturate' and 'source' operators depend on the order sources are visited, so
// spread runs in datashader's orientation and the result is flipped back.
function flipRows(packed, width, height) {
  const out = new Uint32Array(packed.length);
  for (let r = 0; r < height; r++) out.set(packed.subarray(r * width, (r + 1) * width), (height - 1 - r) * width);
  return out;
}

function applySpreadAndBackground(image, { spread, background }) {
  const { width, height } = image;
  let packed = packedFromImageData(image);
  let px = 0;
  if (spread?.mode === 'spread' || spread?.mode === 'dynspread') {
    const ds = flipRows(packed, width, height);
    let res;
    if (spread.mode === 'spread') {
      px = spread.px;
      res = spreadImage(ds, width, height, { px, shape: spread.shape, how: spread.how });
    } else {
      // Datashader passes the density radius px * 2 to _rgb_density; chooseDynPx does the same.
      const r = dynspreadImage(ds, width, height, spread);
      res = r.data;
      px = r.px;
    }
    packed = flipRows(res, width, height);
  }
  const out = new Uint8ClampedArray(width * height * 4);
  const bg = background ? hex(background) : null;
  const bytes = new Uint8Array(packed.buffer, packed.byteOffset, width * height * 4);
  if (!bg) {
    out.set(bytes);
  } else {
    // set_background: over an opaque colour, so every pixel ends opaque.
    for (let i = 0; i < width * height; i++) {
      const o = i * 4;
      const f = bytes[o + 3] / 255;
      for (let ch = 0; ch < 3; ch++) out[o + ch] = bytes[o + ch] * f + bg[ch] * (1 - f);
      out[o + 3] = 255;
    }
  }
  return { image: new ImageData(out, width, height), px };
}

function finishImage(image, { spread, background }) {
  return applySpreadAndBackground(image, { spread, background }).image;
}

function shadeNoBackground(agg, opts) {
  const { cmap = 'viridis', how = 'eq_hist', span = null, colorKey = null, categoryNames = null, alpha = 255, minAlpha = 40, colorBaseline = null } = opts;
  if (!agg.data) throw new Error('aggregate is on the GPU; await agg.read() or use shadeToCanvas');
  if (agg.ncat > 0) {
    return { image: shadeCategorical(agg, { colorKey, categoryNames, how, span, background: null, alpha, minAlpha, colorBaseline }) };
  }
  const background = null;
  const stops = resolveStops(cmap);
  const { values, lo, hi } = normalize(agg, how, span);
  const { width, height } = agg;
  const img = new Uint8ClampedArray(width * height * 4);
  const bg = background ? hex(background) : null;
  const range = hi - lo;
  for (let row = 0; row < height; row++) {
    const dst = (height - 1 - row) * width;
    for (let col = 0; col < width; col++) {
      const v = values[row * width + col];
      const o = (dst + col) * 4;
      if (v !== v) continue;
      // Zero span (one level): np.interp on a flat span returns the last colormap entry.
      colorize(stops, range > 0 ? Math.min(Math.max((v - lo) / range, 0), 1) : 1, img, o);
    }
  }
  return { image: new ImageData(img, width, height) };
}

// ---------------------------------------------------------------------------
// GPU shading API
// ---------------------------------------------------------------------------

const presenters = new WeakMap();

// 2D aggregates use the colormap pipeline, categorical ones the colour-mixing pipeline.
/**
 * Normalise the public spread option. `spread` is null, or {mode: 'spread', px, shape, how}
 * or {mode: 'dynspread', threshold, maxPx, shape, how}; how defaults to 'over' for images.
 */
function spreadOptions(spread) {
  if (!spread || spread.mode === 'none') return null;
  if (spread.mode !== 'spread' && spread.mode !== 'dynspread') throw new Error(`unknown spread mode '${spread.mode}'`);
  return { how: 'over', shape: 'circle', threshold: 0.5, maxPx: 3, px: 1, ...spread };
}

async function encodeAny(ctx, agg, tex, opts) {
  if (agg.ncat > 0) {
    const colors = resolveColorKey(opts.colorKey, agg.ncat, opts.categoryNames);
    return await ctx.shader.encodeCategorical(agg, tex, {
      colors,
      how: opts.how,
      span: opts.span,
      background: opts.background,
      alpha: opts.alpha ?? 255,
      minAlpha: opts.minAlpha ?? 40,
      baseline: opts.colorBaseline ?? null,
      timing: opts.timing,
      premultiplied: !!opts.premultiplied,
      spread: spreadOptions(opts.spread),
    });
  }
  return await ctx.shader.encode(agg, tex, { ...opts, tables: CMAPS, spread: spreadOptions(opts.spread) });
}

// A canvas can hold only one context type; a WebGPU canvas never serves 2d putImageData.
// The context is configured for one device; after a device loss the next shade comes from a
// new device and reconfigures it, or its swapchain textures would belong to the lost device.
function presenterFor(ctx, canvas, width, height) {
  let p = presenters.get(canvas);
  if (!p) {
    const context = canvas.getContext('webgpu');
    if (!context) throw new Error('canvas already has a non-webgpu context; use a fresh canvas');
    p = { context, ctx: null };
    presenters.set(canvas, p);
  }
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  if (p.ctx !== ctx) {
    // Writing the swapchain texture as a storage texture means the aggregate never leaves
    // the device and no render pass is needed. bgra8unorm is the platform's preferred
    // format; it is storage-writable with the bgra8unorm-storage feature, and other formats
    // would cost an extra copy.
    p.context.configure({
      device: ctx.device,
      format: ctx.canvasFormat,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
      alphaMode: 'premultiplied',
    });
    p.ctx = ctx;
  }
  return p;
}

/**
 * Shade a GPU-resident aggregate straight onto a canvas with a WebGPU context. Nothing is
 * read back. Resolves after the GPU work completes (so callers can time it) and returns
 * {shade_ms, gpu_ms, dynamic}: gpu_ms is null without timestamp queries, and `dynamic` is true
 * when dynspread chose its px on the device (read it with {@link readSpreadPx}). Options mirror shade(),
 * including spread and the count_cat colour options. The canvas gets a 'webgpu' context; a
 * canvas that already has a 2d context cannot be used.
 * @param {Aggregate} agg An aggregate made with `keepOnGpu: true`.
 * @param {HTMLCanvasElement | OffscreenCanvas} canvas Resized to the aggregate's shape.
 * @param {ShadeOptions} [opts]
 * @returns {Promise<{shade_ms: number, gpu_ms: number | null, dynamic: boolean | undefined}>}
 */
export async function shadeToCanvas(agg, canvas, opts = {}) {
  const { cmap = 'viridis', how = 'eq_hist', span = null, background = null } = opts;
  if (!agg.gpu) throw new Error('shadeToCanvas needs an aggregate made with keepOnGpu: true');
  const { ctx } = agg.gpu;
  const p = presenterFor(ctx, canvas, agg.width, agg.height);
  const t0 = performance.now();
  // The swapchain texture is only valid until the current task yields, and banded spread
  // awaits between submissions, so the texture is acquired lazily for the final present pass.
  // The swapchain is premultiplied; the present pass premultiplies when there is no
  // background (a background makes every pixel opaque).
  const post = await encodeAny(ctx, agg, () => p.context.getCurrentTexture(), {
    ...opts, cmap, how, span, background, timing: true, premultiplied: true,
  });
  await ctx.workDone();
  const wall = performance.now() - t0;
  // The 16-byte timestamp read is timing data, not the aggregate, and is skipped on devices
  // without timestamp-query.
  let gpu_ms = null;
  if (post.ts) {
    await ctx.map(post.ts.read);
    const t = new BigUint64Array(post.ts.read.getMappedRange().slice(0));
    post.ts.read.unmap();
    gpu_ms = Number(t[1] - t[0]) / 1e6;
  }
  // The dynspread choice is chosen on the device; px is reported by readSpreadPx() on demand
  // (a 4-byte mapping), kept out of this path so frames stay free of readback.
  return { shade_ms: wall, gpu_ms, dynamic: post.dynamic };
}

/**
 * Read the px the last dynspread frame chose on the device (4-byte mapping, for status or tests).
 * @param {object} ctx The GPU context, `agg.gpu.ctx` of the shaded aggregate.
 * @returns {Promise<number>}
 */
export async function readSpreadPx(ctx) {
  const rb = ctx.buffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = ctx.device.createCommandEncoder();
  enc.copyBufferToBuffer(ctx.spread.pxBuf, 0, rb, 0, 4);
  ctx.device.queue.submit([enc.finish()]);
  try {
    await ctx.map(rb);
    const px = new Uint32Array(rb.getMappedRange().slice(0))[0];
    rb.unmap();
    return px;
  } finally {
    rb.destroy();
  }
}

/**
 * Shade on the GPU and read the RGBA pixels back (for tests and export).
 * @param {Aggregate} agg An aggregate made with `keepOnGpu: true`.
 * @param {ShadeOptions} [opts]
 * @returns {Promise<ImageData>}
 */
export async function shadeGpuToImageData(agg, opts = {}) {
  const { cmap = 'viridis', how = 'eq_hist', span = null, background = null } = opts;
  if (!agg.gpu) throw new Error('shadeGpuToImageData needs an aggregate made with keepOnGpu: true');
  const { ctx } = agg.gpu;
  const { device } = ctx;
  const { width, height } = agg;
  const tex = ctx.shader.target(width, height);
  await encodeAny(ctx, agg, tex, { ...opts, cmap, how, span, background });
  // Rows must be padded to 256 bytes for texture to buffer copies.
  const bpr = Math.ceil((width * 4) / 256) * 256;
  const rb = ctx.buffer({ size: bpr * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: tex }, { buffer: rb, bytesPerRow: bpr }, [width, height]);
  device.queue.submit([enc.finish()]);
  await ctx.map(rb);
  const raw = new Uint8Array(rb.getMappedRange().slice(0));
  rb.unmap();
  rb.destroy();
  const out = new Uint8ClampedArray(width * height * 4);
  for (let r = 0; r < height; r++) out.set(raw.subarray(r * bpr, r * bpr + width * 4), r * width * 4);
  // Storage textures hold straight alpha; match shade(), which also returns straight alpha.
  return new ImageData(out, width, height);
}

/**
 * Debug counters of the shared GPU context: liveBuffers, buffersCreated, mapCalls.
 * @returns {Promise<{liveBuffers: number, buffersCreated: number, mapCalls: number,
 *   generation: number, uncaptured: number} | null>}
 */
export async function gpuStats() {
  const ctx = await getGpuContext();
  return ctx ? { ...ctx.stats, generation: ctx.generation, uncaptured: ctx.uncaptured.length } : null;
}

/**
 * The shared GPU context, for tests that build aggregates by hand.
 * @returns {Promise<any>}
 */
export async function gpuContextForTests() {
  return getGpuContext();
}

// ---------------------------------------------------------------------------
// Spread and dynspread (CPU)
// ---------------------------------------------------------------------------

/**
 * Datashader's stencils: square is all true; circle is sqrt(dx^2 + dy^2) <= r + 0.5.
 * @param {number} px
 * @param {SpreadShape} [shape='circle']
 * @returns {Uint8Array} `(2 px + 1)^2` entries, row-major.
 */
export function spreadMask(px, shape = 'circle') {
  if (shape !== 'circle' && shape !== 'square') throw new Error(`unknown shape '${shape}'`);
  const w = 2 * px + 1;
  const mask = new Uint8Array(w * w);
  const lim = (px + 0.5) * (px + 0.5);
  for (let i = 0; i < w; i++) {
    for (let j = 0; j < w; j++) {
      const dy = i - px;
      const dx = j - px;
      mask[i * w + j] = shape === 'square' || dx * dx + dy * dy <= lim ? 1 : 0;
    }
  }
  return mask;
}

const f64 = new Float64Array(1);

// Image compositing operators on packed straight-alpha RGBA (r | g << 8 | b << 16 | a << 24 as
// uint32), in float64 and truncating like datashader's combine_scaled.
function compositeImage(how, s, d) {
  if (how === 'source') return (s >>> 24) & 255 ? s : d;
  const sr = (s & 255) / 255;
  const sg = ((s >>> 8) & 255) / 255;
  const sb = ((s >>> 16) & 255) / 255;
  const sa = ((s >>> 24) & 255) / 255;
  const dr = (d & 255) / 255;
  const dg = ((d >>> 8) & 255) / 255;
  const db = ((d >>> 16) & 255) / 255;
  const da = ((d >>> 24) & 255) / 255;
  let a;
  let r;
  let g;
  let b;
  if (how === 'over') {
    const factor = 1 - sa;
    a = sa + da * factor;
    if (a === 0) return 0;
    r = (sr * sa + dr * da * factor) / a;
    g = (sg * sa + dg * da * factor) / a;
    b = (sb * sa + db * da * factor) / a;
  } else if (how === 'add') {
    a = Math.min(1, sa + da);
    if (a === 0) return 0;
    r = (sr * sa + dr * da) / a;
    g = (sg * sa + dg * da) / a;
    b = (sb * sa + db * da) / a;
  } else if (how === 'saturate') {
    a = Math.min(1, sa + da);
    if (a === 0) return 0;
    const factor = Math.min(sa, 1 - da);
    r = (factor * sr + dr * da) / a;
    g = (factor * sg + dg * da) / a;
    b = (factor * sb + db * da) / a;
  } else {
    throw new Error(`unknown spread how '${how}' (over, add, saturate, source)`);
  }
  const q = (v) => Math.min(255, Math.trunc(v * 255));
  return ((q(a) << 24) | (q(b) << 16) | (q(g) << 8) | q(r)) >>> 0;
}

/**
 * Spread a packed RGBA image (Uint32Array, row-major, row 0 = y_min or any orientation; the
 * stencil is symmetric). Same semantics as datashader.tf.spread on an Image: sources are
 * visited in row-major order and composited onto a zero-initialised buffer with `how`
 * ('over' default, 'add', 'saturate', 'source'); transparent sources are skipped.
 * @param {Uint32Array} rgba Packed `r | g << 8 | b << 16 | a << 24`, straight alpha.
 * @param {number} width
 * @param {number} height
 * @param {{px?: number, shape?: SpreadShape, how?: ImageCompositor}} [options]
 * @returns {Uint32Array}
 */
export function spreadImage(rgba, width, height, { px = 1, shape = 'circle', how = 'over' } = {}) {
  if (!Number.isInteger(px) || px < 0) throw new Error('px must be an integer >= 0');
  if (!['over', 'add', 'saturate', 'source'].includes(how)) {
    throw new Error(`unknown spread how '${how}' (over, add, saturate, source)`);
  }
  if (px === 0) return rgba;
  const mask = spreadMask(px, shape);
  const w = 2 * px + 1;
  const out = new Uint32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const el = rgba[y * width + x];
      if (!((el >>> 24) & 255)) continue;
      for (let i = 0; i < w; i++) {
        const yy = y + i - px;
        if (yy < 0 || yy >= height) continue;
        for (let j = 0; j < w; j++) {
          const xx = x + j - px;
          if (xx < 0 || xx >= width || !mask[i * w + j]) continue;
          const o = yy * width + xx;
          out[o] = out[o] === 0 ? el : compositeImage(how, el, out[o]);
        }
      }
    }
  }
  return out;
}

const ARRAY_OPS = {
  add: (s, d) => s + d,
  max: (s, d) => Math.max(s, d),
  min: (s, d) => Math.min(s, d),
  source: (s, d) => (s ? s : d),
};

/**
 * Spread a 2D aggregate (Uint32Array count or Float32Array with NaN = empty), like
 * datashader.tf.spread on a non-Image array: default how 'add'; 'max', 'min', 'source' also
 * exist. Empty cells (0 for integers, NaN for floats) are skipped. For a categorical aggregate
 * pass `ncat` and each category layer is spread separately.
 * @template {Uint32Array | Float32Array | Float64Array} T
 * @param {T} data
 * @param {number} width
 * @param {number} height
 * @param {{px?: number, shape?: SpreadShape, how?: ArrayCompositor, ncat?: number}} [options]
 * @returns {T}
 */
export function spreadAggregate(data, width, height, { px = 1, shape = 'circle', how = 'add', ncat = 0 } = {}) {
  if (!Number.isInteger(px) || px < 0) throw new Error('px must be an integer >= 0');
  const op = ARRAY_OPS[how];
  if (!op) throw new Error(`Operator '${how}' not one of the supported array operators: add, max, min, source`);
  if (px === 0) return data;
  const layers = ncat > 0 ? ncat : 1;
  const stride = ncat > 0 ? ncat : 1;
  const isFloat = data instanceof Float32Array || data instanceof Float64Array;
  const mask = spreadMask(px, shape);
  const w = 2 * px + 1;
  const out = new data.constructor(data.length);
  if (isFloat) out.fill(NaN);
  for (let k = 0; k < layers; k++) {
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const el = data[(y * width + x) * stride + k];
        if (isFloat ? el !== el : el === 0) continue;
        for (let i = 0; i < w; i++) {
          const yy = y + i - px;
          if (yy < 0 || yy >= height) continue;
          for (let j = 0; j < w; j++) {
            const xx = x + j - px;
            if (xx < 0 || xx >= width || !mask[i * w + j]) continue;
            const o = (yy * width + xx) * stride + k;
            const cur = out[o];
            out[o] = (isFloat ? cur !== cur : cur === 0) ? el : op(el, cur);
          }
        }
      }
    }
  }
  return out;
}

// Fraction of non-empty pixels with another non-empty pixel within the square of half-width r
// (datashader's _array_density / _rgb_density). Infinity when nothing is non-empty.
function densityOf(nonEmpty, width, height, r) {
  let cnt = 0;
  let hasNeighbors = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (!nonEmpty(y * width + x)) continue;
      cnt++;
      let neighbors = 0;
      for (let i = Math.max(0, y - r); i < Math.min(y + r + 1, height); i++) {
        for (let j = Math.max(0, x - r); j < Math.min(x + r + 1, width); j++) {
          if (nonEmpty(i * width + j)) {
            neighbors++;
            if (neighbors > 1) break;
          }
        }
        if (neighbors > 1) {
          hasNeighbors++;
          break;
        }
      }
    }
  }
  return cnt ? hasNeighbors / cnt : Infinity;
}

/** The px datashader's dynspread picks: first px in 1..maxPx whose density (radius 2 * px) exceeds threshold, minus one. */
function chooseDynPx(nonEmpty, width, height, threshold, maxPx) {
  if (!(threshold >= 0 && threshold <= 1)) throw new Error('threshold must be in [0, 1]');
  if (!Number.isInteger(maxPx) || maxPx < 0) throw new Error('max_px must be >= 0');
  let chosen = 0;
  for (let px = 1; px <= maxPx; px++) {
    chosen = px;
    if (densityOf(nonEmpty, width, height, 2 * px) > threshold) {
      chosen = px - 1;
      break;
    }
  }
  return chosen;
}

/**
 * dynspread on a packed RGBA image: spreads by the largest px in 0..maxPx that keeps the
 * density at or below `threshold`, as datashader.tf.dynspread.
 * @param {Uint32Array} rgba Packed straight-alpha RGBA, as {@link spreadImage}.
 * @param {number} width
 * @param {number} height
 * @param {{threshold?: number, maxPx?: number, shape?: SpreadShape, how?: ImageCompositor}} [options]
 * @returns {{data: Uint32Array, px: number}}
 */
export function dynspreadImage(rgba, width, height, { threshold = 0.5, maxPx = 3, shape = 'circle', how = 'over' } = {}) {
  const px = chooseDynPx((i) => (rgba[i] >>> 24) & 255, width, height, threshold, maxPx);
  return { data: spreadImage(rgba, width, height, { px, shape, how }), px };
}

/**
 * dynspread on an aggregate (2D, or categorical with ncat: density over cells with any non-empty layer).
 * @template {Uint32Array | Float32Array | Float64Array} T
 * @param {T} data
 * @param {number} width
 * @param {number} height
 * @param {{threshold?: number, maxPx?: number, shape?: SpreadShape, how?: ArrayCompositor, ncat?: number}} [options]
 * @returns {{data: T, px: number}}
 */
export function dynspreadAggregate(data, width, height, { threshold = 0.5, maxPx = 3, shape = 'circle', how = 'add', ncat = 0 } = {}) {
  const isFloat = data instanceof Float32Array || data instanceof Float64Array;
  const stride = ncat > 0 ? ncat : 1;
  const nonEmpty = (i) => {
    for (let k = 0; k < stride; k++) {
      const v = data[i * stride + k];
      if (isFloat ? v === v : v !== 0) return true;
    }
    return false;
  };
  const px = chooseDynPx(nonEmpty, width, height, threshold, maxPx);
  return { data: spreadAggregate(data, width, height, { px, shape, how, ncat }), px };
}

/**
 * Test hook: destroy the shared device to simulate a loss (reason 'destroyed'). Real losses
 * (GPU reset, watchdog, driver crash) report 'unknown'; recovery treats both the same way.
 * Resolves once `device.lost` has fired and listeners ran.
 * @returns {Promise<boolean>} false when there is no WebGPU device.
 */
export async function forceDeviceLoss() {
  const ctx = await getGpuContext();
  if (!ctx) return false;
  ctx.device.destroy();
  await ctx.device.lost;
  return true;
}
