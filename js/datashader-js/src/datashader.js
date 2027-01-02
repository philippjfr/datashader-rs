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
// float32 rounding of a pixel edge. WebGPU also keeps the float32 residual of each offset and
// reads it for views narrower than the float32 spacing (deep zooms far from the minimum).
// WebGPU sum/mean accumulate exactly in 96-bit fixed point; the CPU backend uses float64.
// The WGSL lives in crates/datashader-wgsl and is imported through the generated wgsl.js.

import { projectLngLat, projectRanges } from './projection.js';
import { applyEq } from './tiles.js';
export { MAX_LATITUDE, lngLatToMeters, metersToLngLat, projectLngLat, projectRanges } from './projection.js';
/**
 * Units of point coordinates: 'cartesian' (data units, float32 offsets), 'mercator' (Web
 * Mercator metres, kept float64) or 'lnglat' (degrees, projected to float64 metres on upload).
 * @typedef {'lnglat' | 'mercator' | 'cartesian'} Coordinates
 */
import { CMAP_TABLES } from './cmaps.js';
import { downsampleBackend } from './downsample.js';
import { histogramBackend } from './histogram.js';
import { GpuShader } from './gpu_shade.js';
import { DEFAULT_LIGHTNESS, ENTROPY_SCALE, SHADINGS, entropyAt, shadeLightness, shadeSummaryLightness } from './oklab.js';
import { GpuSpread, grid1d, parseHexRgb, readGpuBuffer } from './gpu_spread.js';
export { GpuValidationError } from './gpu_spread.js';
import { assignLabelGpu, readCategoriesGpu } from './gpu_label.js';
import { selectGpu, selectWhereGpu } from './gpu_select.js';
import { Selection, evaluateQuery } from './selection.js';
import { encodeWindowGpu, selectTimeGpu, windowCombine, writeTimesGpu } from './gpu_window.js';
import { checkTimeUnit, normalizeWindow, toTimes } from './time.js';
/** @typedef {import('./time.js').TimeUnit} TimeUnit */
/** @typedef {import('./time.js').TimeWindow} TimeWindow */
import { asArrowTable } from './arrow.js';
import { pointGeometry } from './geoarrow.js';
/** @typedef {import('./selection.js').Query} Query */
/** @typedef {import('./selection.js').PredicateOp} PredicateOp */
import { PLANES, SUMMARY_PLANES, axisScale, decodeAggregate, readCpuCell, setWireWasmLoader } from './aggregate_wire.js';
import {
  AGGREGATE_WGSL,
  FIXED_BITS,
  FLAG_HAS_VALUES,
  FLAG_MASK,
  FLAG_MASK_CATEGORY,
  FLAG_MASK_INVERT,
  FLAG_PRECISE,
  FLAG_QUANT,
  FLAG_ORDER,
  FLAG_ROWS,
  MIX_ENTROPY,
  MIX_PURITY,
  MIXING_WGSL,
  RESOLVE_WGSL,
  SUM_STRIDE,
  WORKGROUP,
} from './wgsl.js';

export {
  AGGREGATE_WIRE_HEADER_BYTES,
  AGGREGATE_WIRE_MAX_BYTES,
  AGGREGATE_WIRE_VERSION,
  SUMMARY_PLANES,
  decodeAggregate,
  readAggregateHeader,
} from './aggregate_wire.js';

export { DEFAULT_LIGHTNESS, SHADINGS, hueChroma, oklchToRgb, rgbToOklab } from './oklab.js';
export { CAPABILITIES_VERSION, capabilities, measureBandwidth } from './capabilities.js';
/** @typedef {import('./capabilities.js').Capabilities} Capabilities */
/** @typedef {import('./tiles.js').MapGrid} MapGrid */
/** @typedef {import('./tiles.js').Normalization} Normalization */
/** @typedef {import('./tiles.js').Tile} Tile */
/** @typedef {import('./capabilities.js').BandwidthEstimate} BandwidthEstimate */
export { Selection, evaluateQuery, select } from './selection.js';
export { LABEL_DEFAULTS, labelAnchors, labelParents, placeLabels } from './labels.js';
export { ZONAL_REDUCTIONS, Zones, decodeZonal, uploadZones, zonalColors } from './zonal.js';
/** @typedef {import('./zonal.js').ZonalReduction} ZonalReduction */
/** @typedef {import('./zonal.js').ZoneBuffers} ZoneBuffers */
/** @typedef {import('./zonal.js').ZoneOptions} ZoneOptions */
/** @typedef {import('./zonal.js').ZonalOptions} ZonalOptions */
/** @typedef {import('./labels.js').LabelAnchor} LabelAnchor */
/** @typedef {import('./labels.js').LabelBox} LabelBox */
/** @typedef {import('./labels.js').PlacedLabel} PlacedLabel */
export { ArrowError, ArrowJSTable, ArrowTable, asArrowTable, isArrowJSTable, readArrow } from './arrow.js';
/** @typedef {import('./arrow.js').ArrowJSTableLike} ArrowJSTableLike */
export { crsCoordinates, decodeWkb } from './geoarrow.js';
/** @typedef {import('./geoarrow.js').Geometry} Geometry */
/** @typedef {import('./geoarrow.js').DecodedGeometry} DecodedGeometry */
/** @typedef {import('./geoarrow.js').GeometryType} GeometryType */
export {
  HALF_WORLD, WORLD, TileCache, TileEngine, applyEq, cellSize, edge, gridLevel, mapGrid, normalization as tileNormalization,
  normalizationOf, snapToLevel, tileBounds, tileGrid, tileId, tileLevel, tileOfId, tileZoom, tilesCovering, visibleTiles,
} from './tiles.js';
export { NAT, TIME_UNITS, columnWindow, normalizeWindow, timeRange, toInstant, toTimes, windowBounds } from './time.js';

// WGSL has no float atomics, so WebGPU sum and mean quantize each value to an i64,
// round(v * 2^k), with k chosen so max|v| * 2^k < 2^FIXED_BITS (2^62), and add it into a 96-bit
// accumulator of three u32 atomics (aggregate.wgsl in datashader-wgsl). Integer adds commute, so
// the sum is exact for the quantized values, independent of order and never loses an update
// under contention. Values down to max|v| * 2^-38 keep full float32 precision, so one outlier
// does not coarsen the other cells. +-inf values set per-cell flags instead (+inf, -inf, or NaN
// when both occur, as numpy's nansum).
// Points per submission; keeps each GPU dispatch far below a second.
const CHUNK_POINTS = 1 << 22;
// Rows converted per queue.writeBuffer when points are uploaded or written to the GPU.
const UPLOAD_CHUNK = 1 << 22;

/**
 * @typedef {'count' | 'sum' | 'mean' | 'min' | 'max' | 'count_cat' | 'color_sum' | 'entropy' | 'purity' | 'predominance' | 'entropy_count'} Reduction
 *   'predominance' and 'entropy_count' are the summaries of count_cat that its 'predominance'
 *   and 'entropy' shadings need (see {@link SUMMARY_PLANES}); a server sends them
 *   ({@link aggregateFromWire}) and Canvas#points builds them without the count_cat aggregate.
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
 * @property {import('./tiles.js').Normalization | null} [normalization=null] A shared
 *   normalization (see tiles.js `normalization`): `linear`, `log` and `cbrt` use its span and
 *   `eq_hist` maps values through its table, with the colormap over the table's range, so that
 *   images of different parts of a dataset (map tiles) colour each value alike. CPU `shade`
 *   only; not with `span` or `percentiles`.
 * @property {Range | null} [percentiles=null] Robust span: `[lo, hi]` percentiles (0 to 100)
 *   of the non-empty cells, computed where the aggregate lives (on the GPU for GPU shading),
 *   so a few extreme cells don't wash out the rest. 2D aggregates only, not with `span` or
 *   eq_hist. For a span over the points, optionally only the selected ones, pass
 *   `points.percentileSpan(...)` of the WASM backend as `span`.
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
 * @property {'mix' | 'predominance' | 'entropy'} [shading='mix'] How a count_cat aggregate is
 *   coloured: 'mix' mixes the `colorKey` colours as datashader, with alpha from the total.
 *   'predominance' and 'entropy' work in OKLab: the total, normalised with `how`, sets the
 *   lightness (see `lightness`) and every non-empty pixel has alpha `alpha`. 'predominance'
 *   takes the hue of the dominant category's colour and scales its chroma by the purity,
 *   rescaled from 1/ncat (grey) to 1; 'entropy' takes hue and chroma from `cmap` at the
 *   pixel's normalised entropy.
 * @property {[number, number]} [lightness=[0.35, 0.9]] OKLab lightness of the sparsest and
 *   densest non-empty pixels, for the 'predominance' and 'entropy' shadings.
 */

/**
 * Reductions accepted by {@link Canvas#points}.
 * @type {Reduction[]}
 */
export const REDUCTIONS = ['count', 'sum', 'mean', 'min', 'max', 'count_cat', 'color_sum', 'predominance', 'entropy_count', 'entropy', 'purity'];

/**
 * Words per pixel that building a 'predominance' or 'entropy_count' summary holds at most on
 * any backend: the summary planes, a scratch plane, the list of touched pixels and, for
 * entropy, a float64 entropy sum. The summary is built one category at a time from the rows
 * grouped by category (datashader-core's category_passes), so this does not grow with ncat;
 * the grouping costs one u32 per row, built on first use and kept with the points.
 */
export const SUMMARY_WORKING_WORDS = Object.freeze({ predominance: 5, entropy_count: 6 });

/**
 * Planes of a 'color_sum' aggregate: per pixel the point count, then the sums of the red,
 * green and blue (0 to 255) of the colours of its points' categories. That is everything
 * count_cat's default colour mixing needs, in 4 words per pixel instead of ncat
 * (datashader-core's color_sum module).
 */
export const COLOR_SUM_PLANES = 4;

// Words per cell of an aggregate's data (all planes of a planar aggregate).
function cellWords(agg) {
  return PLANES[agg.agg] ?? Math.max(agg.ncat, 1);
}

// Aggregates whose data is planes of one word per cell, the totals first.
const planar = (agg) => agg.agg in PLANES;

/**
 * Reductions of the per-category counts that measure how mixed the categories of each pixel
 * are, as float aggregates in [0, 1] with NaN for empty pixels: 'entropy' is the Shannon
 * entropy of the category shares divided by ln(ncat) (0 for a pure pixel, 1 when all ncat
 * categories are equally represented), 'purity' the share of the most frequent category.
 * They need categories like count_cat.
 * @type {readonly Reduction[]}
 */
export const MIXING_REDUCTIONS = Object.freeze(['entropy', 'purity']);

// entropy or purity of each cell of cell-major category counts, NaN for empty cells
// (datashader_core::Mixing).
function mixingOf(counts, ncat, measure) {
  const n = counts.length / ncat;
  // Float32Array like the WebGPU and WASM backends.
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let total = 0;
    let max = 0;
    for (let k = 0; k < ncat; k++) {
      const c = counts[i * ncat + k];
      total += c;
      if (c > max) max = c;
    }
    out[i] = total === 0 ? NaN : measure === 'purity' ? max / total : entropyAt(counts, i, ncat, total);
  }
  return out;
}

/**
 * Reductions of the JS CPU backend. The backend is frozen as the fallback for pages that cannot
 * load WASM (a Content Security Policy without 'wasm-unsafe-eval', for example): reductions
 * added to {@link REDUCTIONS} later throw {@link NotSupportedError} on it.
 * @type {readonly Reduction[]}
 */
export const CPU_REDUCTIONS = Object.freeze(['count', 'sum', 'mean', 'min', 'max', 'count_cat', 'color_sum', 'predominance', 'entropy_count']);

/**
 * The rows of a category code column grouped by category with a counting sort: the rows of
 * category k are `rows[starts[k]..starts[k + 1]]`, in increasing order; rows with a code
 * outside 0..ncat are left out (datashader-core's CategoryOrder).
 * @param {ArrayLike<number>} cats
 * @param {number} n Rows to take from `cats`.
 * @param {number} ncat
 * @param {Uint32Array | null} [index] Order `index[j]` (rows `j` of a subset of rows,
 *   whose codes are `cats[index[j]]`) instead of the rows `0..n`.
 * @returns {{rows: Uint32Array, starts: Uint32Array}}
 */
export function categoryOrder(cats, n, ncat, index = null) {
  const code = index ? (j) => cats[index[j]] : (j) => cats[j];
  const starts = new Uint32Array(ncat + 1);
  for (let j = 0; j < n; j++) {
    const k = code(j);
    if (k >= 0 && k < ncat) starts[k + 1]++;
  }
  for (let k = 0; k < ncat; k++) starts[k + 1] += starts[k];
  const next = starts.slice(0, ncat);
  const rows = new Uint32Array(starts[ncat]);
  for (let j = 0; j < n; j++) {
    const k = code(j);
    if (k >= 0 && k < ncat) rows[next[k]++] = j;
  }
  return { rows, starts };
}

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

function notSupported(feature, backend) {
  return new NotSupportedError(feature, backend, backend === 'cpu' ? CPU_FROZEN_HINT : '');
}

/** Default cap in bytes on the (height, width, ncat) aggregate; override with Canvas({memoryLimit}). */
export const DEFAULT_MEMORY_LIMIT = 512 * 2 ** 20;
/** Most categories a count_cat aggregate may have (the shader loops are bounded by it). */
export const MAX_CATEGORIES = 256;

/**
 * How {@link Canvas#points} applies a `selection`: aggregate the 'selected' rows, the
 * 'unselected' rows, or 'split' every row into a two-category count `[unselected, selected]`.
 * @typedef {'selected' | 'unselected' | 'split'} SelectionMode
 */
export const SELECTION_MODES = Object.freeze(['selected', 'unselected', 'split']);

/**
 * Options {@link Canvas#points} passes to {@link Points#aggregate}.
 * @typedef {object} AggregateOptions
 * @property {boolean} [keepOnGpu]
 * @property {number} [memoryLimit]
 * @property {Selection | null} [selection] Validated: `n` rows, on a backend that is `selectable`.
 * @property {SelectionMode} [selectionMode]
 * @property {RGB[] | null} [colors] The resolved category colours of color_sum.
 * @property {TimeWindow | null} [timeWindow] Validated: the points hold times, and the
 *   selection mode is not 'split'.
 */

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// The finite minimum of x and of y (0 when there is none), the default origin.
function finiteMins(x, y) {
  let lx = Infinity;
  let ly = Infinity;
  for (let i = 0; i < x.length; i++) {
    const a = x[i];
    const b = y[i];
    if (a < lx && a > -Infinity) lx = a;
    if (b < ly && b > -Infinity) ly = b;
  }
  return [Number.isFinite(lx) ? lx : 0, Number.isFinite(ly) ? ly : 0];
}

// Integer typed arrays whose every element already fits losslessly in int32.
function isNarrowInt(a) {
  return (
    a instanceof Int8Array ||
    a instanceof Uint8Array ||
    a instanceof Uint8ClampedArray ||
    a instanceof Int16Array ||
    a instanceof Uint16Array ||
    a instanceof Int32Array
  );
}

const INT32_MIN_BIG = -0x80000000n;
const INT32_MAX_BIG = 0x7fffffffn;

/**
 * Copy category codes from `src[start..end]` into `dst` starting at `offset`.
 * Narrow integer typed arrays take the fast `TypedArray#set` path; wider inputs map any
 * value that cannot fit losslessly in int32 (NaN, non-integers, < -2^31, >= 2^31, non-numbers)
 * to -1 so narrowing never wraps missing codes into `[0, ncat)`.
 * @param {CategoryCodes} src
 * @param {Int32Array} dst
 * @param {number} [offset=0]
 * @param {number} [start=0]
 * @param {number} [end=src.length]
 */
function writeCategoryCodes(src, dst, offset = 0, start = 0, end = src.length) {
  if (end <= start) return;
  if (isNarrowInt(src)) {
    dst.set(start === 0 && end === src.length ? src : rows(src, start, end - start), offset);
    return;
  }
  for (let i = start, j = offset; i < end; i++, j++) {
    const v = src[i];
    if (typeof v === 'number') {
      const c = v | 0;
      dst[j] = c === v ? c : -1;
    } else if (typeof v === 'bigint') {
      dst[j] = v >= INT32_MIN_BIG && v <= INT32_MAX_BIG ? Number(v) : -1;
    } else {
      dst[j] = -1;
    }
  }
}

/**
 * Copy `src[start..end]` into a fresh transferable typed array: narrow integer typed arrays
 * keep their compact element type, while wider inputs normalize to `Int32Array` with
 * non-int32 codes mapped to -1.
 * @param {CategoryCodes} src
 * @param {number} start
 * @param {number} end
 * @returns {Int8Array | Uint8Array | Uint8ClampedArray | Int16Array | Uint16Array | Int32Array}
 */
function sliceCategoryCodes(src, start, end) {
  const a = Math.max(0, Math.min(start, src.length));
  const b = Math.max(a, Math.min(end, src.length));
  if (isNarrowInt(src)) return /** @type {any} */ (rows(src, a, b - a)).slice();
  const out = new Int32Array(b - a);
  writeCategoryCodes(src, out, 0, a, b);
  return out;
}
const TypedArrayProto = Object.getPrototypeOf(Int8Array.prototype);

// Rows i..i+k of a numeric array, as a view when it is typed. The view is made with the
// built-in typed array class rather than subarray(): subarray() constructs through the
// array's species, and subclasses with another constructor signature (BokehJS's NDArrays
// take (init, shape)) then return a view of the whole buffer.
function rows(a, i, k) {
  if (!ArrayBuffer.isView(a)) return Array.prototype.slice.call(a, i, i + k);
  let proto = Object.getPrototypeOf(a);
  while (Object.getPrototypeOf(proto) !== TypedArrayProto) proto = Object.getPrototypeOf(proto);
  const Typed = proto.constructor;
  return new Typed(a.buffer, a.byteOffset + i * Typed.BYTES_PER_ELEMENT, k);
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
 * Exponent k of the fixed-point sum: max * 2^k in [2^(FIXED_BITS - 1), 2^FIXED_BITS), so
 * round(v * 2^k) is an exact i64 for every |v| <= max. Clamped to |k| <= 126 so the shaders'
 * ldexp stays defined. Same as datashader_wgsl::fixed_exponent.
 * @param {number} max Largest finite |value| (as float32).
 */
function fixedExponent(max) {
  if (!(max > 0 && Number.isFinite(max))) return 0;
  let k = Math.min(Math.max(FIXED_BITS - 1 - Math.floor(Math.log2(max)), -126), 126);
  // log2 can round across an integer; nudge k so the bound holds exactly.
  while (k > -126 && max * 2 ** k >= 2 ** FIXED_BITS) k--;
  while (k < 126 && max * 2 ** (k + 1) < 2 ** FIXED_BITS) k++;
  return k;
}

/**
 * Write the float32 offsets of x and y from the float64 origin (ox, oy) into xf and yf, in one
 * pass. Subtracting in float64 before rounding keeps resolution for data far from zero.
 *
 * The float32 rounding errors of the offsets (residuals) go into the array that `residuals()`
 * returns, interleaved as WGSL vec2<f32>. It is called once, at the first row with a non-zero
 * residual, so exact columns never allocate one; it must return a zero-filled Float32Array of
 * at least 2 * x.length, or null to drop the residuals. Without `residuals` none are computed.
 * @returns {Float32Array | null} The residuals, or null when all are 0 (or dropped).
 */
function writeOffsets(x, y, ox, oy, xf, yf, residuals = null) {
  const n = x.length;
  let i = 0;
  if (residuals) {
    for (; i < n; i++) {
      const dx = x[i] - ox;
      const dy = y[i] - oy;
      const fx = Math.fround(dx);
      const fy = Math.fround(dy);
      xf[i] = fx;
      yf[i] = fy;
      const rx = dx - fx;
      const ry = dy - fy;
      // `r - r === 0` is a finiteness test: NaN and infinite coordinates are dropped by the
      // kernels whatever the residual, so theirs stay 0.
      if ((rx !== 0 && rx - rx === 0) || (ry !== 0 && ry - ry === 0)) break;
    }
  }
  const r = residuals && i < n ? residuals() : null;
  if (r) {
    for (; i < n; i++) {
      const dx = x[i] - ox;
      const dy = y[i] - oy;
      const fx = Math.fround(dx);
      const fy = Math.fround(dy);
      xf[i] = fx;
      yf[i] = fy;
      const rx = dx - fx;
      const ry = dy - fy;
      r[2 * i] = rx - rx === 0 ? rx : 0;
      r[2 * i + 1] = ry - ry === 0 ? ry : 0;
    }
  } else {
    for (; i < n; i++) {
      xf[i] = x[i] - ox;
      yf[i] = y[i] - oy;
    }
  }
  return r;
}

/** {@link writeOffsets} into new arrays. */
function offsetColumns(x, y, ox, oy, withResiduals, coordinates = 'cartesian') {
  if (coordinates !== 'cartesian') {
    const { x: xf, y: yf } = coordinates === 'lnglat' ? projectLngLat(x, y) : { x: Float64Array.from(x), y: Float64Array.from(y) };
    if (ox || oy) {
      for (let i = 0; i < xf.length; i++) {
        xf[i] -= ox;
        yf[i] -= oy;
      }
    }
    return { xf, yf, residuals: null };
  }
  const xf = new Float32Array(x.length);
  const yf = new Float32Array(x.length);
  const alloc = withResiduals ? () => new Float32Array(2 * x.length) : null;
  const residuals = writeOffsets(x, y, ox, oy, xf, yf, alloc);
  return { xf, yf, residuals };
}

// A float64 number as a float32 and the float32 of the remainder.
function splitF32(v) {
  const hi = Math.fround(v);
  return [hi, Math.fround(v - hi)];
}

// Whether the float32 spacing at offset `mag` exceeds 1/4096 of a bin of width `bin`, so a view
// needs the residuals (datashader_wgsl::needs_precise).
function needsPrecise(mag, bin) {
  return mag * 2 ** -24 > bin * 2 ** -12;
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
 *
 * Colour sums (`color_sum`) keep `ncat` but hold {@link COLOR_SUM_PLANES} planes of
 * height * width words (totals, red, green and blue sums of the colours in `colors`), so
 * their size does not grow with the number of categories.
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
  /** @type {RGB[] | undefined} The category colours a `color_sum` aggregate was summed with. */
  colors;
  /**
   * @type {((col: number, row: number) => Promise<Uint32Array>) | null | undefined}
   * For `color_sum` and the summaries made by {@link Canvas#points}: counts the categories
   * of one cell from the points, for readCell.
   */
  cellCounts;
  /** Shades holding the device buffer (see `_retainGpu`). */
  _retained = 0;
  /** @type {{destroy: () => void} | null} The device buffer `destroy` left to the last shade. */
  _orphan = null;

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
    if (!this.data) this.data = await readGpuRows(this, [0], this.width * this.height * cellWords(this));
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
   * empty sum/mean/min/max cell), or the per-category counts for `count_cat`. For
   * `color_sum` and the 'predominance' and 'entropy_count' summaries that
   * {@link Canvas#points} made (a server's read their totals) the per-category counts are
   * counted from the points on demand
   * ({@link Points#cellCounts}), so the points must still be resident. A GPU-resident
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
    if (planar(this) && this.cellCounts) return await this.cellCounts(col, row);
    if (this.data) return readCpuCell(this, col, row);
    if (!this.gpu) throw new Error('the aggregate has been destroyed');
    if (planar(this)) return (await readGpuRows(this, [row * this.width + col], 1))[0];
    const k = Math.max(this.ncat, 1);
    const cell = await readGpuRows(this, [(row * this.width + col) * k], k);
    return this.ncat > 0 ? Uint32Array.from(cell) : cell[0];
  }

  /**
   * Values of the window of `width` x `height` cells starting at cell `(col, row)`, clamped to
   * the aggregate, so the window may start at negative indices or run past the edges. `data`
   * holds the clamped window row-major (row 0 = the lowest row), with `ncat` values per cell for
   * `count_cat`; `col`, `row`, `width` and `height` describe the clamped window, with `width`
   * and `height` 0 when it misses the aggregate. A GPU-resident aggregate reads back only the window, one copy
   * per row into a single buffer and one mapAsync, submitted before this returns like
   * {@link Aggregate#readCell}.
   * @param {number} col
   * @param {number} row
   * @param {number} width
   * @param {number} height
   * @returns {Promise<{col: number, row: number, width: number, height: number, data: Uint32Array | Float32Array}>}
   */
  async readRect(col, row, width, height) {
    if (![col, row, width, height].every(Number.isInteger) || width < 0 || height < 0) {
      throw new RangeError(`window (${col}, ${row}, ${width}, ${height}) needs integer indices and sizes >= 0`);
    }
    const c0 = Math.max(col, 0);
    const r0 = Math.max(row, 0);
    const w = Math.max(Math.min(col + width, this.width) - c0, 0);
    const h = Math.max(Math.min(row + height, this.height) - r0, 0);
    const rect = { col: c0, row: r0, width: w && h ? w : 0, height: w && h ? h : 0 };
    // A summary or colour sums read their totals, which come first.
    const k = planar(this) ? 1 : Math.max(this.ncat, 1);
    const span = rect.width * k;
    const offsets = Array.from({ length: rect.height }, (_, i) => ((r0 + i) * this.width + c0) * k);
    let data;
    if (this.data) {
      data = this.data instanceof Uint32Array ? new Uint32Array(span * rect.height) : new Float32Array(span * rect.height);
      offsets.forEach((o, i) => data.set(this.data.subarray(o, o + span), i * span));
    } else if (this.gpu) {
      if (span * rect.height === 0) data = this.gpu.type === 'u32' ? new Uint32Array(0) : new Float32Array(0);
      else data = await readGpuRows(this, offsets, span);
    } else throw new Error('the aggregate has been destroyed');
    return { ...rect, data };
  }

  /** Free the device buffer of a GPU-resident aggregate. */
  destroy() {
    if (this._retained) this._orphan ??= this.gpu;
    else this.gpu?.destroy();
    this.gpu = null;
  }

  /**
   * Keep the device buffer alive across `destroy()` until `release` is called, for a shade
   * that waits for other frames on the context before it reads the aggregate. Returns a view
   * of the aggregate that keeps `gpu` and the release function.
   * @returns {[Aggregate, () => void]}
   */
  _retainGpu() {
    this._retained++;
    const view = Object.create(this, { gpu: { value: this.gpu } });
    let released = false;
    const release = () => {
      if (released) return;
      released = true;
      if (--this._retained === 0 && this._orphan) {
        this._orphan.destroy();
        this._orphan = null;
      }
    };
    return [view, release];
  }
}

/**
 * Decodes a server-computed aggregate (the aggregate wire format, see `decodeAggregate`)
 * into an `Aggregate` with backend 'server', ready for `shade`. float64 payloads are
 * narrowed to float32, the precision every shading path works in; the decoded header,
 * including the request `id` and the value `span`, is on `agg.wire`. The summaries of a
 * count_cat aggregate, 'predominance' and 'entropy_count', shade with the 'predominance' and
 * 'entropy' shading respectively and read their totals as cell values. Colour sums
 * ('color_sum') shade like the counts they came from with the colours they were summed with,
 * `colors`, one [r, g, b] per category (the server does not send them). `worker: true` decodes
 * in a Web Worker (see `decodeAggregate`).
 * @param {ArrayBuffer | ArrayBufferView} buf
 * @param {{worker?: boolean, colors?: RGB[] | null}} [options]
 * @returns {Promise<Aggregate & {wire: import('./aggregate_wire.js').AggregateWireHeader}>}
 */
export async function aggregateFromWire(buf, { worker = false, colors = null } = {}) {
  const { data, ...wire } = await decodeAggregate(buf, { worker, float32: true });
  const agg = new Aggregate({
    data,
    width: wire.width,
    height: wire.height,
    agg: wire.reduction,
    xRange: wire.xRange,
    yRange: wire.yRange,
    backend: 'server',
    ncat: wire.ncat,
    ...(wire.reduction === 'color_sum' && colors ? { colors: colors.slice(0, wire.ncat) } : {}),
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
    /** @type {Coordinates} Input units for subsequent writes. */
    this.coordinates = 'cartesian';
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
    /**
     * Names of the categories by code, set by {@link uploadArrow} from a dictionary column.
     * @type {string[] | null}
     */
    this.categoryNames = null;
    /**
     * Unit of the time column set by {@link Points#setTimes}, null without one.
     * @type {TimeUnit | null}
     */
    this.timeUnit = null;
  }

  /** True when the backend implements {@link Points#write}. */
  get writable() {
    return false;
  }

  /** True when {@link Canvas#points} accepts a `selection` for these points. */
  get selectable() {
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

  /** True when the backend can hold a time column ({@link Points#setTimes}). */
  get timed() {
    return false;
  }

  /**
   * Stores a time column next to the points, for time windows ({@link Canvas#points}
   * `timeWindow` and {@link Points#selectTime}). `times` are counts of `unit` since the Unix
   * epoch: a BigInt64Array as is, numbers floored to whole units, or `Date`s (see
   * {@link toTimes}). Rows past `times.length` (up to `capacity`) have no time and are in no
   * window. Setting times again must use the same unit.
   * @param {BigInt64Array | ArrayLike<number | Date | null>} times At most `capacity` rows.
   * @param {TimeUnit} [unit='ms']
   * @param {number} [start=0] First row to write.
   */
  setTimes(times, unit = 'ms', start = 0) {
    if (!this.timed) throw new NotSupportedError('times', this.backend);
    checkTimeUnit(unit);
    if (this.timeUnit !== null && unit !== this.timeUnit) {
      throw new Error(`these points hold times in ${this.timeUnit}, not ${unit}`);
    }
    if (!(Number.isInteger(start) && start >= 0 && start + times.length <= this.capacity)) {
      throw new RangeError(`times for rows ${start}..${start + times.length} exceed the capacity ${this.capacity}`);
    }
    this._writeTimes(start, toTimes(times, unit), unit);
    this.timeUnit = unit;
  }

  /** @param {number} start @param {BigInt64Array} times @param {TimeUnit} unit @protected */
  _writeTimes(start, times, unit) {
    throw new NotSupportedError('times', this.backend);
  }

  /**
   * Overwrite or append rows in place, starting at row `start`, for streaming without a full
   * upload. Coordinates are offset by the origin fixed at upload. `n` grows to cover the rows
   * written; `start + x.length` must not exceed `capacity`. Columns the points were uploaded
   * without are ignored. `times` (in {@link Points#timeUnit}) writes the time column of the
   * rows too; without them, the rows keep the times they had (none for new rows).
   * @param {number} start
   * @param {NumericArray} x
   * @param {NumericArray} y
   * @param {NumericArray | null} [values]
   * @param {CategoryCodes | null} [categories]
   * @param {BigInt64Array | ArrayLike<number | Date | null> | null} [times]
   */
  write(start, x, y, values = null, categories = null, times = null) {
    throw new NotSupportedError('write', this.backend);
  }

  /** Writes the `times` of a {@link Points#write}, after its other columns. @protected */
  _writeRowTimes(start, k, times) {
    if (times == null) return;
    if (times.length !== k) throw new Error('write: columns must have the same length');
    this.setTimes(times, this.timeUnit ?? 'ms', start);
  }

  _checkWrite(start, x, y, values, categories) {
    const k = x.length;
    if (y.length !== k || (this.hasValues && values?.length !== k) || (this.hasCats && categories?.length !== k)) {
      throw new Error('write: columns must have the same length');
    }
    if (!(start >= 0 && start + k <= this.capacity)) {
      throw new Error(`write: rows ${start}..${start + k} exceed the capacity ${this.capacity}`);
    }
  }

  /** Validate a write and convert its columns like {@link upload} does. */
  _prepareWrite(start, x, y, values, categories) {
    this._checkWrite(start, x, y, values, categories);
    const k = x.length;
    return {
      k,
      ...offsetColumns(x, y, this.ox, this.oy, false, this.coordinates),
      vf: this.hasValues ? toF32(values) : null,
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
   * @param {AggregateOptions} [opts]
   * @returns {Promise<Partial<Aggregate>> | Partial<Aggregate>}
   */
  aggregate(width, height, xRange, yRange, agg, opts) {
    throw new Error(`backend '${this.backend}' does not implement aggregate`);
  }

  /**
   * The per-category counts of the cell `(col, row)` (row 0 at `yRange[0]`) of a `width` x
   * `height` aggregate over the view, binned exactly as count_cat bins the points: the
   * breakdown that a 'color_sum' aggregate does not keep, for a hover. One pass over the
   * points.
   * @param {number} width
   * @param {number} height
   * @param {Range} xRange
   * @param {Range} yRange
   * @param {number} col
   * @param {number} row
   * @returns {Promise<Uint32Array>}
   */
  async cellCounts(width, height, xRange, yRange, col, row) {
    throw new NotSupportedError('cellCounts', this.backend);
  }

  /** Checks the arguments of {@link Points#cellCounts}. */
  _checkCell(width, height, col, row) {
    if (!this.hasCats) throw new Error('cellCounts needs categories uploaded with the points');
    if (!(Number.isInteger(col) && Number.isInteger(row) && col >= 0 && row >= 0 && col < width && row < height)) {
      throw new RangeError(`cell (${col}, ${row}) is outside the ${width}x${height} canvas`);
    }
  }

  /**
   * The rows inside the box `[xMin, xMax] x [yMin, yMax]` (bounds included), in data
   * coordinates. Same rule as datashader-core's GridIndex.select_box.
   * @param {number} xMin
   * @param {number} xMax
   * @param {number} yMin
   * @param {number} yMax
   * @returns {Promise<Selection>}
   */
  async selectBox(xMin, xMax, yMin, yMax) {
    throw notSupported('selectBox', this.backend);
  }

  /**
   * The rows within distance `r` of `(cx, cy)` in data units, boundary included.
   * @param {number} cx
   * @param {number} cy
   * @param {number} r
   * @returns {Promise<Selection>}
   */
  async selectRadius(cx, cy, r) {
    throw notSupported('selectRadius', this.backend);
  }

  /**
   * Great-circle distance in meters from a center in degrees (WASM and worker). Points
   * uploaded with 'lnglat' or 'mercator' coordinates use their stored Web Mercator metres;
   * for 'cartesian' points, `coordinates` says whether they hold 'lnglat' degrees (the
   * default) or 'mercator' metres.
   * @param {number} lon
   * @param {number} lat
   * @param {number} meters
   * @param {'lnglat' | 'mercator'} [coordinates]
   * @returns {Promise<Selection>}
   */
  async selectRadiusMeters(lon, lat, meters, coordinates = undefined) {
    throw notSupported('selectRadiusMeters', this.backend);
  }

  /**
   * Select by GeoJSON object or string, WKT string or WKB bytes, in the units of the stored
   * points (Web Mercator metres for 'lnglat' and 'mercator' uploads), like aggregate ranges.
   * With `rangeCoordinates` 'lnglat' the geometry is in degrees over points in metres and
   * selects what it would before projection (WASM and worker; WebGPU throws). GPU points use
   * the registered WASM reader, then run the ordinary multi-ring polygon kernel.
   * @param {object | string | Uint8Array} input
   * @param {Coordinates} [rangeCoordinates='cartesian']
   * @returns {Promise<Selection>}
   */
  async selectGeometry(input, rangeCoordinates = 'cartesian') {
    if (rangeCoordinates === 'lnglat') throw notSupported("selectGeometry with rangeCoordinates 'lnglat'", this.backend);
    if (rangeCoordinates !== 'cartesian' && rangeCoordinates !== 'mercator') {
      throw new Error(`rangeCoordinates must be 'cartesian', 'mercator' or 'lnglat', got '${rangeCoordinates}'`);
    }
    const mod = await wasmModule();
    if (!mod) throw notSupported('selectGeometry (requires datashader-wasm)', this.backend);
    const { coords, ringOffsets } = mod.parsePolygon(input);
    return this.selectPolygon(coords, ringOffsets);
  }

  /**
   * The rows inside a polygon of interleaved `[x0, y0, x1, y1, ...]` data coordinates, with
   * optional GeoArrow ring offsets for holes and multipolygons (even-odd rule).
   * @param {ArrayLike<number>} coords
   * @param {ArrayLike<number> | null} [ringOffsets]
   * @returns {Promise<Selection>}
   */
  async selectPolygon(coords, ringOffsets = null) {
    throw notSupported('selectPolygon', this.backend);
  }

  /**
   * The rows whose resident `column` ('values' or 'categories') passes predicate `op` with
   * `args` (see {@link select}), exactly as datashader-core's select on the float32 values
   * and int32 codes the points hold.
   * @param {'values' | 'categories'} column
   * @param {PredicateOp} op
   * @param {ArrayLike<number>} [args]
   * @returns {Promise<Selection>}
   */
  async selectWhere(column, op, args = []) {
    throw notSupported('selectWhere', this.backend);
  }

  /**
   * The rows whose time is inside the half-open `window` `[start, end)` (see {@link TimeWindow}),
   * exactly as datashader-core selects them: each bound is rounded up to the column's unit, and
   * rows without a time are outside every window. Needs {@link Points#setTimes}.
   * @param {TimeWindow} window
   * @returns {Promise<Selection>}
   */
  async selectTime(window) {
    throw notSupported('selectTime', this.backend);
  }

  /** Throws unless the points hold times. @protected */
  _checkTimes() {
    if (this.timeUnit === null) throw new Error('these points have no times (see Points.setTimes)');
  }

  /**
   * Live labeling: sets the category code of every row of `selection` to `label`, in place
   * on the backend holding the points (no upload), as datashader-core's assign_label does.
   * The next count_cat shows the new labels. Labels are int32 codes like the categories; a
   * negative label leaves the rows out of count_cat, so -1 works as "unlabeled". Needs
   * points uploaded with categories.
   * @param {Selection} selection `n` rows
   * @param {number} label
   * @returns {Promise<void>}
   */
  async assignLabel(selection, label) {
    throw notSupported('assignLabel', this.backend);
  }

  /**
   * The current category codes (the label column) of the `n` points, as a copy.
   * @returns {Promise<Int32Array>}
   */
  async readCategories() {
    throw notSupported('readCategories', this.backend);
  }

  /**
   * The rows a selection expression picks: predicates, shapes and given rows combined with
   * and, or and not (see {@link Query}), e.g.
   * `{and: [{polygon: lasso}, {where: 'values', op: 'gt', args: [2]}]}`.
   * @param {Query} query
   * @returns {Promise<Selection>}
   */
  query(query) {
    return evaluateQuery(this, query);
  }

  /**
   * Copy category codes into an Int32Array without wrapping out-of-range values.
   * @param {CategoryCodes} src
   * @param {Int32Array} dst
   * @param {number} [offset=0]
   * @param {number} [start=0]
   * @param {number} [end=src.length]
   */
  static _writeCategoryCodes(src, dst, offset = 0, start = 0, end = src.length) {
    writeCategoryCodes(src, dst, offset, start, end);
  }

  /**
   * Slice category codes into a fresh narrow-int or Int32Array copy for transfer.
   * @param {CategoryCodes} src
   * @param {number} start
   * @param {number} end
   */
  static _sliceCategoryCodes(src, start, end) {
    return sliceCategoryCodes(src, start, end);
  }

  /** Free backend resources (device buffers, WASM memory). */
  destroy() {}
}

// Frozen as the no-WASM fallback: new features go into datashader-core (and so the WASM backend)
// and WebGPU, and throw NotSupportedError here instead of growing a third implementation.
class CpuPoints extends Points {
  constructor(x, y, values, ox, oy, cats = null, ncat = 0, capacity = 0) {
    super({ backend: 'cpu', n: x.length, ox, oy, hasValues: values !== null, hasCats: cats !== null, ncat });
    const cap = Math.max(x.length, capacity);
    const copy = (a, Ctor) => {
      if (a === null) return null;
      const out = new Ctor(cap);
      out.set(a);
      return out;
    };
    if (cap > x.length) {
      x = copy(x, x.constructor);
      y = copy(y, y.constructor);
    }
    values = copy(values, Float32Array);
    if (cats !== null) {
      const out = new Int32Array(cap);
      writeCategoryCodes(cats, out);
      cats = out;
    }
    this.capacity = cap;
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
    this._order = null;
    this.x.set(xf, start);
    this.y.set(yf, start);
    if (vf) this.values.set(vf, start);
    if (cats) writeCategoryCodes(cats, this.cats, start);
    this.n = Math.max(this.n, start + k);
  }

  aggregate(width, height, xRange, yRange, agg, opts) {
    return aggregateCpu(this, width, height, xRange, yRange, agg, opts);
  }

  async cellCounts(width, height, xRange, yRange, col, row) {
    this._checkCell(width, height, col, row);
    return aggregateCpu(this, width, height, xRange, yRange, 'cell_cat', { cell: row * width + col }).data;
  }
}

// Shared dispatch methods for WebGPU-resident points (full and quantized).
class GpuBasePoints extends Points {
  get selectable() {
    return true;
  }

  aggregate(width, height, xRange, yRange, agg, opts) {
    return aggregateGpu(this, width, height, xRange, yRange, agg, opts);
  }

  async cellCounts(width, height, xRange, yRange, col, row) {
    this._checkCell(width, height, col, row);
    return (await aggregateGpu(this, width, height, xRange, yRange, 'cell_cat', { cell: row * width + col })).data;
  }

  selectWhere(column, op, args = []) {
    return selectWhereGpu(this, column, op, args);
  }
}

// Takes the columns as given and converts them chunk by chunk on the way to the GPU (see
// _writeRows), for upload and write alike.
class GpuPoints extends GpuBasePoints {
  constructor(ctx, x, y, values, ox, oy, cats = null, ncat = 0, capacity = 0, coordinates = 'cartesian') {
    super({ backend: 'webgpu', n: x.length, ox, oy, hasValues: values !== null, hasCats: cats !== null, ncat });
    this.ctx = ctx;
    this.capacity = Math.max(this.n, capacity);
    const { device } = ctx;
    this.coordinates = coordinates;
    if (coordinates !== 'cartesian' && !this._residualBytes()) {
      throw new Error('projected coordinates exceed the WebGPU residual buffer limit');
    }
    const bytes = this.capacity * 4;
    if (!ctx.fits(bytes)) {
      const { maxStorageBufferBindingSize: maxBind, maxBufferSize: maxBuf } = device.limits;
      throw new Error(
        `${this.n} points need ${bytes} bytes per column, over the device limit ` +
          `(maxStorageBufferBindingSize=${maxBind}, maxBufferSize=${maxBuf}); ` +
          'use fewer points or the cpu backend',
      );
    }
    // COPY_DST lets _writeRows stream rows in with queue.writeBuffer; COPY_SRC lets the
    // label column be read back after assignLabel.
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const make = (size = Math.max(16, bytes), extra = 0) => ctx.buffer({ size, usage: usage | extra });
    this.xBuf = make();
    this.yBuf = make();
    this.vBuf = make(values ? undefined : 16);
    // Category codes widen to u32 on upload: one 4-byte word per point keeps the shader
    // indexing trivial and costs 80 MB at 2e7 points.
    this.cBuf = make(cats ? undefined : 16, GPUBufferUsage.COPY_SRC);
    // Residuals of the float32 offsets (see writeOffsets), allocated on the first non-zero
    // one; until then the kernels bind ctx.emptyStorage and never read them.
    this.rBuf = null;
    // Upper bound on the finite |value|s ever written, which sets the fixed-point scale of sum
    // and mean. It only grows, so the scale stays valid when write() overwrites rows.
    this.maxAbs = 0;
    this._writeRows(0, x, y, values, cats);
  }

  // Bytes of the residual buffer, or 0 when it would exceed the device limits: fewer than half
  // the points of the coordinate columns fit, so those points keep float32 precision.
  _residualBytes() {
    const size = Math.max(16, this.capacity * 8);
    return this.ctx.fits(size) ? size : 0;
  }

  get writable() {
    return true;
  }

  get timed() {
    return true;
  }

  write(start, x, y, values = null, categories = null, times = null) {
    this._checkWrite(start, x, y, values, categories);
    this.ctx.assertAlive();
    this._dropOrders();
    this._writeRows(start, x, y, this.hasValues ? values : null, this.hasCats ? categories : null);
    this.n = Math.max(this.n, start + x.length);
    this._writeRowTimes(start, x.length, times);
  }

  _writeTimes(start, times) {
    this.ctx.assertAlive();
    writeTimesGpu(this, start, times);
  }

  /**
   * The rows inside a time window, computed on the GPU from the resident time planes; only the
   * bitmask is read back.
   * @returns {Promise<Selection>}
   */
  selectTime(window) {
    this._checkTimes();
    return selectTimeGpu(this, window);
  }

  /**
   * Convert rows into staging chunks and queue.writeBuffer each one, so an upload allocates no
   * column-sized intermediate arrays and the GPU process can copy a chunk while the next is
   * converted (a buffer mapped at creation only starts its copy at unmap). Much smaller chunks
   * are slower: 2^18 rows took 4 s for 1e8 points against 0.75 s for 2^22.
   */
  _writeRows(start, x, y, values, cats) {
    const { queue } = this.ctx.device;
    const n = x.length;
    const chunk = Math.min(n, UPLOAD_CHUNK);
    const xs = new Float32Array(chunk);
    const ys = new Float32Array(chunk);
    let rs = null;
    const residuals = () => {
      if (!this.rBuf) {
        const size = this._residualBytes();
        if (!size) return null;
        this.rBuf = this.ctx.buffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      }
      if (rs) rs.fill(0);
      else rs = new Float32Array(2 * chunk);
      return rs;
    };
    const vs = values && !(values instanceof Float32Array) ? new Float32Array(chunk) : null;
    const cs = cats && !(cats instanceof Int32Array) ? new Int32Array(chunk) : null;
    for (let i = 0; i < n; i += chunk) {
      const k = Math.min(chunk, n - i);
      const at = (start + i) * 4;
      let a = rows(x, i, k), b = rows(y, i, k);
      if (this.coordinates === 'lnglat') ({ x: a, y: b } = projectLngLat(a, b));
      // Map coordinates always keep the residuals, so the view bounds are split too and a
      // street-level view of a dataset spanning the globe bins like float64.
      const r = writeOffsets(a, b, this.ox, this.oy, xs, ys, residuals) ?? (this.coordinates === 'cartesian' ? null : residuals());
      queue.writeBuffer(this.xBuf, at, xs, 0, k);
      queue.writeBuffer(this.yBuf, at, ys, 0, k);
      if (r) queue.writeBuffer(this.rBuf, 2 * at, r, 0, 2 * k);
      else if (this.rBuf) queue.writeBuffer(this.rBuf, 2 * at, residuals(), 0, 2 * k);
      if (values) {
        // set() rounds any numeric array to float32, as Float32Array.from would.
        const v = vs ? (vs.set(rows(values, i, k)), vs.subarray(0, k)) : rows(values, i, k);
        queue.writeBuffer(this.vBuf, at, v);
        this.maxAbs = Math.max(this.maxAbs, maxAbsFinite(v));
      }
      if (cats) {
        // Signed int32 two's complement words: negative codes (including -1 for out-of-range
        // wide inputs) are >= 2^31 as u32 in the shaders, so `k >= ncat` skips them.
        if (cs) {
          writeCategoryCodes(cats, cs, 0, i, i + k);
          queue.writeBuffer(this.cBuf, at, cs, 0, k);
        } else {
          queue.writeBuffer(this.cBuf, at, rows(cats, i, k));
        }
      }
    }
  }

  /**
   * The rows inside the box `[xMin, xMax] x [yMin, yMax]` (bounds included), computed on the
   * GPU without moving the points. Same rule as datashader-core's GridIndex.select_box.
   * @returns {Promise<Selection>}
   */
  selectBox(xMin, xMax, yMin, yMax) {
    return selectGpu(this, { box: [xMin, xMax, yMin, yMax] });
  }

  selectRadius(cx, cy, r) {
    return selectGpu(this, { radius: [cx, cy, r] });
  }

  selectPolygon(coords, ringOffsets = null) {
    return selectGpu(this, { polygon: coords, ringOffsets });
  }

  /**
   * Sets the category code of the selected rows to `label` with one GPU pass over the
   * selection's words; only the bitmask (n / 8 bytes) is uploaded.
   * @returns {Promise<void>}
   */
  assignLabel(selection, label) {
    this._dropOrders();
    return assignLabelGpu(this, selection, label);
  }

  readCategories() {
    return readCategoriesGpu(this);
  }

  /**
   * The rows grouped by category for the summary kernels, one entry per aggregation pass,
   * built from the codes read back on first use and kept until the codes change.
   * @returns {Promise<{buffer: GPUBuffer, starts: Uint32Array}[]>}
   */
  categoryOrders() {
    this._orders ??= readCategoriesGpu(this).then(
      (cats) => [new DeviceOrder(this.ctx, cats, this.n, this.ncat)],
      (e) => {
        this._orders = null;
        throw e;
      },
    );
    return this._orders;
  }

  _dropOrders() {
    const old = this._orders;
    this._orders = null;
    old?.then((o) => o.forEach((x) => x.drop())).catch(() => {});
  }

  destroy() {
    this._dropOrders();
    this.xBuf.destroy();
    this.yBuf.destroy();
    this.vBuf.destroy();
    this.cBuf.destroy();
    this.rBuf?.destroy();
    this.tLo?.destroy();
    this.tHi?.destroy();
  }
}

/** Code of a missing (NaN or infinite) coordinate in {@link Quantized} codes. */
export const QUANT_MISSING = 0xffff;
/** Code-space tiles per axis; tile ids are `ty * QUANT_TILES_PER_AXIS + tx`. */
export const QUANT_TILES_PER_AXIS = 256;
/** Default `minSteps` of {@link quantNeedsRefinement}: refine below 8 steps per pixel. */
export const QUANT_DEFAULT_MIN_STEPS = 8;
const QUANT_MAX_CODE = 0xfffe;
const QUANT_TILE_SHIFT = 8;
const QUANT_TILE_WORDS = (QUANT_TILES_PER_AXIS * QUANT_TILES_PER_AXIS) / 32;

/**
 * @typedef {object} Quantized
 * Coordinates quantized by datashader-core (`datashader_rs.quantize` on a server): one
 * `qx | qy << 16` word per point, dequantized exactly to the float32 offset `q * step` from
 * `origin`.
 * @property {Uint32Array} codes
 * @property {[number, number]} origin Float64 coordinate of code 0 on each axis.
 * @property {[number, number]} step Float32 data units per code on each axis.
 */

function checkQuantized(q) {
  const ok = (a, f) => Array.isArray(a) && a.length === 2 && a.every(f);
  if (!(q?.codes instanceof Uint32Array)) throw new Error('quantized codes must be a Uint32Array');
  if (!ok(q.origin, Number.isFinite)) throw new Error(`quantized origin must be two finite numbers, got ${q.origin}`);
  if (!ok(q.step, (s) => Number.isFinite(s) && s > 0 && Math.fround(s) === s)) {
    throw new Error(`quantized step must be two positive float32 numbers, got ${q.step}`);
  }
}

/**
 * Quantization steps per pixel of a view on each axis, as datashader-core computes them.
 * @param {Quantized} q
 * @param {Range} xRange
 * @param {Range} yRange
 * @param {number} width
 * @param {number} height
 * @returns {[number, number]}
 */
export function quantStepsPerPixel(q, xRange, yRange, width, height) {
  const per = (r, n, s) => 1 / ((n / (r[1] - r[0])) * s);
  return [per(xRange, width, q.step[0]), per(yRange, height, q.step[1])];
}

/**
 * Whether a view has fewer than `minSteps` quantization steps per pixel on either axis, so
 * its visible tiles should be refined.
 */
export function quantNeedsRefinement(q, xRange, yRange, width, height, minSteps = QUANT_DEFAULT_MIN_STEPS) {
  const [sx, sy] = quantStepsPerPixel(q, xRange, yRange, width, height);
  return sx < minSteps || sy < minSteps;
}

function tileSpan(lo, hi, origin, step) {
  // Two codes of slack on each side, as in datashader-core.
  const a = Math.floor((lo - origin) / step) - 2;
  const b = Math.ceil((hi - origin) / step) + 2;
  if (!(b >= 0 && a <= QUANT_MAX_CODE)) return null;
  return [Math.max(a, 0) >> QUANT_TILE_SHIFT, Math.min(b, QUANT_MAX_CODE) >> QUANT_TILE_SHIFT];
}

/**
 * Ids of the tiles that can hold a point binned in the view, in increasing order, as
 * datashader-core's `Quantized::visible_tiles`.
 * @param {Quantized} q
 * @param {Range} xRange
 * @param {Range} yRange
 * @returns {Uint32Array}
 */
export function quantVisibleTiles(q, xRange, yRange) {
  const sx = tileSpan(xRange[0], xRange[1], q.origin[0], q.step[0]);
  const sy = tileSpan(yRange[0], yRange[1], q.origin[1], q.step[1]);
  if (!sx || !sy) return new Uint32Array(0);
  const out = new Uint32Array((sx[1] - sx[0] + 1) * (sy[1] - sy[0] + 1));
  let k = 0;
  for (let ty = sy[0]; ty <= sy[1]; ty++) for (let tx = sx[0]; tx <= sx[1]; tx++) out[k++] = ty * QUANT_TILES_PER_AXIS + tx;
  return out;
}

/** Float32 offsets of quantized codes from their origin, NaN for missing points. */
function dequantize(q) {
  const n = q.codes.length;
  const xf = new Float32Array(n);
  const yf = new Float32Array(n);
  const [sx, sy] = q.step;
  for (let i = 0; i < n; i++) {
    const w = q.codes[i];
    const qx = w & 0xffff;
    const qy = w >>> 16;
    // The products are exact (16 + 8 significant bits), so no fround is needed.
    if (qx === QUANT_MISSING || qy === QUANT_MISSING) xf[i] = yf[i] = NaN;
    else {
      xf[i] = qx * sx;
      yf[i] = qy * sy;
    }
  }
  return { xf, yf };
}

// Quantized points on the GPU: 4 bytes a point plus a 8 KB refined-tile bitmask, and the
// rows of the refined tiles at full precision (offsets and residuals, as GpuPoints stores them).
class QuantGpuPoints extends GpuBasePoints {
  constructor(ctx, q, values, cats, ncat) {
    const n = q.codes.length;
    super({ backend: 'webgpu', n, ox: q.origin[0], oy: q.origin[1], hasValues: values !== null, hasCats: cats !== null, ncat });
    this.ctx = ctx;
    this.quant = { step: [Math.fround(q.step[0]), Math.fround(q.step[1])], origin: [...q.origin] };
    const { device } = ctx;
    const auxBytes = (n + QUANT_TILE_WORDS) * 4;
    if (!ctx.fits(auxBytes)) {
      throw new Error(`${n} quantized points need ${auxBytes} bytes, over the device limit`);
    }
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this.aux = ctx.buffer({ size: auxBytes, usage });
    device.queue.writeBuffer(this.aux, 0, q.codes);
    // Unread placeholders: the coordinates are the codes in aux.
    this.xBuf = ctx.buffer({ size: 16, usage });
    this.yBuf = ctx.buffer({ size: 16, usage });
    this.vBuf = ctx.buffer({ size: values ? Math.max(16, n * 4) : 16, usage });
    // COPY_SRC: the summary kernels read the codes back once to group the rows by category.
    this.cBuf = ctx.buffer({ size: cats ? Math.max(16, n * 4) : 16, usage: usage | GPUBufferUsage.COPY_SRC });
    this.maxAbs = 0;
    if (values) {
      const vf = toF32(values);
      device.queue.writeBuffer(this.vBuf, 0, vf);
      this.maxAbs = maxAbsFinite(vf);
    }
    if (cats) {
      let c;
      if (cats instanceof Int32Array) c = rows(cats, 0, n);
      else {
        c = new Int32Array(n);
        writeCategoryCodes(cats, c);
      }
      device.queue.writeBuffer(this.cBuf, 0, c);
    }
    /** Refined rows: {x, y, r, rows, n} buffers, or null. */
    this.refined = null;
    // The residuals of the refined rows; aggregateGpu reads PRECISE from it.
    this.rBuf = null;
    this.refinedTiles = new Uint32Array(0);
  }

  passes() {
    const empty = this.ctx.emptyStorage;
    const out = [{ x: this.xBuf, y: this.yBuf, r: empty, aux: this.aux, n: this.n, flags: FLAG_QUANT }];
    const f = this.refined;
    if (f) out.push({ x: f.x, y: f.y, r: f.r ?? empty, aux: f.rows, n: f.n, flags: FLAG_ROWS });
    return out;
  }

  /**
   * Bin `tiles` at full precision from now on, replacing any earlier refinement: `rows` must
   * be exactly the rows in those tiles (`Quantized.tile_rows` on the server) and `x`, `y`
   * their original float64 coordinates. Empty arrays drop the refinement.
   * @param {ArrayLike<number>} tiles
   * @param {ArrayLike<number>} rows
   * @param {NumericArray} x
   * @param {NumericArray} y
   */
  refine(tiles, rows, x, y) {
    if (rows.length !== x.length || rows.length !== y.length) throw new Error('refine: rows, x and y must have the same length');
    for (const r of rows) if (!(r >= 0 && r < this.n)) throw new Error(`refine: row ${r} is past the ${this.n} points`);
    const total = QUANT_TILES_PER_AXIS * QUANT_TILES_PER_AXIS;
    const bits = new Uint32Array(QUANT_TILE_WORDS);
    for (const t of tiles) {
      if (!(t >= 0 && t < total)) throw new Error(`refine: tile ${t} does not exist`);
      bits[t >>> 5] |= 1 << (t & 31);
    }
    this.ctx.assertAlive();
    this._dropRefined();
    const k = rows.length;
    if (k) {
      const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
      const xf = new Float32Array(k);
      const yf = new Float32Array(k);
      const r = writeOffsets(x, y, this.ox, this.oy, xf, yf, () => new Float32Array(2 * k));
      const make = (a) => {
        const b = this.ctx.buffer({ size: Math.max(16, a.byteLength), usage });
        this.ctx.device.queue.writeBuffer(b, 0, a);
        return b;
      };
      this.refined = { x: make(xf), y: make(yf), r: r ? make(r) : null, rows: make(Uint32Array.from(rows)), n: k };
      this.rBuf = this.refined.r;
      // refineView adds to these rows rather than fetching the refined tiles again.
      this._refinedRows = { rows, x, y };
    }
    this.ctx.device.queue.writeBuffer(this.aux, this.n * 4, bits);
    this.refinedTiles = Uint32Array.from(tiles);
  }

  /**
   * Refine the view when it needs it: below `minSteps` steps per pixel, fetch the visible
   * tiles that are not refined yet with `fetchTiles(tiles)` (resolving to `{rows, x, y}` for
   * exactly those tiles' rows, e.g. from a server's `Quantized.tile_rows`) and refine them
   * together with the ones already refined. Returns whether anything was fetched.
   * @param {Range} xRange
   * @param {Range} yRange
   * @param {number} width
   * @param {number} height
   * @param {(tiles: Uint32Array) => Promise<{rows: ArrayLike<number>, x: NumericArray, y: NumericArray}>} fetchTiles
   * @param {{minSteps?: number}} [options]
   * @returns {Promise<boolean>}
   */
  refineView(xRange, yRange, width, height, fetchTiles, options = {}) {
    // One at a time: overlapping calls would fetch the same tiles and bin their rows twice.
    const run = () => this._refineView(xRange, yRange, width, height, fetchTiles, options);
    const p = (this._refining ?? Promise.resolve()).then(run, run);
    this._refining = p.catch(() => {});
    return p;
  }

  async _refineView(xRange, yRange, width, height, fetchTiles, { minSteps = QUANT_DEFAULT_MIN_STEPS } = {}) {
    if (!quantNeedsRefinement(this.quant, xRange, yRange, width, height, minSteps)) return false;
    const have = new Set(this.refinedTiles);
    const missing = quantVisibleTiles(this.quant, xRange, yRange).filter((t) => !have.has(t));
    if (!missing.length) return false;
    const got = await fetchTiles(missing);
    const prev = this._refinedRows;
    const rows = prev ? concat(prev.rows, got.rows) : Array.from(got.rows);
    const x = prev ? concat(prev.x, got.x) : Array.from(got.x);
    const y = prev ? concat(prev.y, got.y) : Array.from(got.y);
    this.refine([...this.refinedTiles, ...missing], rows, x, y);
    return true;
  }

  _dropRefined() {
    const f = this.refined;
    if (!f) return;
    for (const b of [f.x, f.y, f.r, f.rows]) b?.destroy();
    this.refined = null;
    this.rBuf = null;
    this._refinedRows = null;
  }

  /** As GpuPoints#categoryOrders, for the quantized pass and the refined rows. */
  async categoryOrders() {
    this._cats ??= readCategoriesGpu(this).catch((e) => {
      this._cats = null;
      throw e;
    });
    const cats = await this._cats;
    this._order ??= new DeviceOrder(this.ctx, cats, this.n, this.ncat);
    const f = this.refined;
    if (!f) return [this._order];
    if (this._refinedOf !== f) {
      this._refinedOrder?.drop();
      this._refinedOrder = new DeviceOrder(this.ctx, cats, f.n, this.ncat, Uint32Array.from(this._refinedRows.rows));
      this._refinedOf = f;
    }
    return [this._order, this._refinedOrder];
  }

  destroy() {
    this._order?.drop();
    this._refinedOrder?.drop();
    this._dropRefined();
    for (const b of [this.aux, this.xBuf, this.yBuf, this.vBuf, this.cBuf]) b.destroy();
  }
}

function concat(a, b) {
  const out = Array.from(a);
  for (const v of b) out.push(v);
  return out;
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
        { binding: 4, ...storage('read-only-storage') },
        { binding: 5, ...storage('storage') },
        { binding: 6, ...storage('read-only-storage') },
        { binding: 7, ...storage('read-only-storage') },
        { binding: 8, ...storage('read-only-storage') },
      ],
    });
    this.pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.bindLayout] });
    this.aggregateModule = device.createShaderModule({ code: AGGREGATE_WGSL });
    const resolveLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, ...storage('read-only-storage') },
        { binding: 2, ...storage('storage') },
      ],
    });
    this.resolveLayout = resolveLayout;
    // mixing.wgsl has the same bindings as resolve.wgsl: uniform, counts in, f32 out.
    this.mixPipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [resolveLayout] }),
      compute: { module: device.createShaderModule({ code: MIXING_WGSL }), entryPoint: 'mix' },
    });
    this.resolvePipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [resolveLayout] }),
      compute: { module: device.createShaderModule({ code: RESOLVE_WGSL }), entryPoint: 'resolve' },
    });
    // Bound in place of the residuals of points that have none (binding 6), of the mask of
    // an aggregation without a selection (binding 7) and of the quantized codes (binding 8).
    this.emptyStorage = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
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

  /**
   * Run `fn` after every earlier call on this context has settled. Shading frames share the
   * shader's and spreader's uniforms and scratch buffers, and spread awaits the GPU between
   * its submissions, so two frames that overlapped would draw each other's pixels.
   */
  exclusive(fn) {
    const run = (this._exclusive ?? Promise.resolve()).then(fn);
    this._exclusive = run.catch(() => {});
    return run;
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

  /** Whether a storage buffer of `bytes` fits within the device limits. */
  fits(bytes) {
    const { maxStorageBufferBindingSize, maxBufferSize } = this.device.limits;
    return bytes <= maxStorageBufferBindingSize && bytes <= maxBufferSize;
  }

  /** mapAsync(READ) with a call counter. */
  map(buf) {
    this.stats.mapCalls++;
    return this.guard(() => buf.mapAsync(GPUMapMode.READ));
  }

  /** @param {'count' | 'count_cat' | 'color_sum' | 'cell_cat' | 'min_key' | 'max_key' | 'sum_fixed' | 'pred_count' | 'ent_count' | 'pred_merge' | 'ent_merge' | 'pred_finish' | 'ent_finish'} entryPoint */
  pipeline(entryPoint) {
    let p = this.pipelines.get(entryPoint);
    if (!p) {
      p = this.device.createComputePipeline({
        layout: this.pipelineLayout,
        compute: { module: this.aggregateModule, entryPoint },
      });
      this.pipelines.set(entryPoint, p);
    }
    return p;
  }
}

let gpuContext = null;
let gpuContextPromise = null;
let contextGeneration = 0;

async function getGpuContext() {
  if (gpuContext) return gpuContext;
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
          maxTextureDimension2D: adapter.limits.maxTextureDimension2D,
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
 *   oy: number, categories: CategoryCodes | null, ncat: number, capacity: number,
 *   residuals: Float32Array | null) => Points} [upload]
 *   `capacity` is the number of rows to reserve for {@link Points#write}; backends without
 *   write support ignore it. `residuals` holds the float32 rounding error of each (x, y)
 *   offset, interleaved, for backends that set `residuals: true`; null when all are 0.
 * @property {boolean} [residuals] Whether upload wants the residuals.
 * @property {(x: NumericArray, y: NumericArray, values: NumericArray | null, ox: number,
 *   oy: number, categories: CategoryCodes | null, ncat: number, capacity: number,
 *   coordinates: Coordinates) => Points} [uploadGeo] Receives raw columns for map uploads.
 * @property {(x: NumericArray, y: NumericArray, values: NumericArray | null, ox: number,
 *   oy: number, categories: CategoryCodes | null, ncat: number, capacity: number) => Points}
 *   [uploadColumns] Used instead of `upload` when present (a backend has one of the two):
 *   takes the validated columns as given, for backends that convert them straight into their
 *   own memory (see writeOffsets).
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

/**
 * The loaded datashader-wasm module of the 'wasm' backend, for the datashader-core algorithms
 * that run on the main thread (see labels.js), or null when datashader-js/wasm (or
 * wasm-inline) is not imported or the module failed to load. A failed load is not cached, so
 * a later call retries.
 * @returns {Promise<any>}
 */
export async function wasmModule() {
  const loader = backendLoaders.get('wasm');
  const b = loader ? await loader({ explicit: false }) : null;
  return b?.module ?? null;
}

setWireWasmLoader(wasmModule);

/** @typedef {import('./downsample.js').DownsampleAlgorithm} DownsampleAlgorithm */
/** @typedef {import('./downsample.js').DownsampleBackend} DownsampleBackend */
/** @typedef {import('./downsample.js').DownsampleOptions} DownsampleOptions */

/**
 * 1D time-series downsampling (`'lttb'`, `'minmax'`, `'m4'`, `'minmax-lttb'`), returning row
 * indices as a `Uint32Array`. Pass `null` for `x` to use implicit `0..y.length`. Uses the
 * `'worker'`, `'wasm'` or `'cpu'` backend (no WebGPU backend).
 * @param {ArrayLike<number> | null | undefined} x
 * @param {ArrayLike<number>} y
 * @param {number} nOut
 * @param {DownsampleOptions} [options]
 * @returns {Promise<Uint32Array>}
 */
export async function downsample(x, y, nOut, options = {}) {
  return downsampleBackend(
    x,
    y,
    nOut,
    options,
    async (name, explicit) => {
      const loader = backendLoaders.get(name);
      if (!loader) {
        if (explicit) throw new Error(`unknown backend '${name}'`);
        return null;
      }
      return loader({ explicit });
    },
    () => autoOrder,
  );
}

/** Upload a column once. rebin returns bin-major counts then, if weighted, sums.
 * @param {ArrayLike<number>} values
 * @param {{backend?: string, categories?: Int32Array | null, ncat?: number, weights?: Float64Array | null}} [options]
 */
export async function uploadHistogram(values, options = {}) {
  return histogramBackend(values, options, getGpuContext, wasmModule, dispatch1d);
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
    return (
      ctx && {
        uploadColumns: (...args) => new GpuPoints(ctx, ...args),
        uploadGeo: (...args) => new GpuPoints(ctx, ...args),
        uploadQuantized: (q, values, cats, ncat) => new QuantGpuPoints(ctx, q, values, cats, ncat),
      }
    );
  },
  { auto: true, gpu: true },
);

const cpuBackend = {
  upload: (...args) => new CpuPoints(...args),
  uploadGeo(x, y, values, ox, oy, cats, ncat, capacity, coordinates) {
    const { xf, yf } = offsetColumns(x, y, ox, oy, false, coordinates);
    const pts = new CpuPoints(xf, yf, toF32(values), ox, oy, cats, ncat, capacity);
    pts.coordinates = coordinates;
    return pts;
  },
};
registerBackend('cpu', () => cpuBackend, { auto: true });

function checkCategories(categories, n, ncat, target) {
  if (!categories) return;
  if (categories.length !== n) throw new Error(`categories must match ${target} in length`);
  if (!(ncat >= 1 && ncat <= MAX_CATEGORIES)) {
    throw new Error(`ncat must be between 1 and ${MAX_CATEGORIES}, got ${ncat}`);
  }
}

function toF32(values) {
  return values instanceof Float32Array ? values : values ? Float32Array.from(values) : null;
}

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
 * @param {Coordinates} [options.coordinates='cartesian'] Project 'lnglat' degrees once, or use 'mercator' metres.
 * @param {[number, number] | null} [options.origin] Float64 `[x, y]` origin of the stored
 *   offsets; defaults to the data minimum.
 * @param {BigInt64Array | ArrayLike<number | Date | null> | null} [options.times] A time
 *   column for time windows (webgpu, wasm and worker), see {@link Points#setTimes}.
 * @param {TimeUnit} [options.timeUnit='ms'] Unit of `times`.
 * @returns {Promise<Points>}
 */
export async function upload(
  x,
  y,
  values = null,
  { backend = 'auto', categories = null, ncat = 0, capacity = 0, origin = null, coordinates = 'cartesian', times = null, timeUnit = 'ms' } = {},
) {
  if (x.length !== y.length) throw new Error('x and y must have the same length');
  if (times != null) {
    if (times.length !== x.length) throw new Error('times must match x in length');
    const pts = await upload(x, y, values, { backend, categories, ncat, capacity, origin, coordinates });
    try {
      pts.setTimes(times, timeUnit);
    } catch (e) {
      pts.destroy();
      throw e;
    }
    return pts;
  }
  if (values && values.length !== x.length) throw new Error('values must match x in length');
  if (origin != null && !(origin.length === 2 && Number.isFinite(origin[0]) && Number.isFinite(origin[1]))) {
    throw new Error(`origin must be two finite numbers, got ${origin}`);
  }
  const impl = await resolveBackend(backend);
  checkCategories(categories, x.length, ncat, 'x');
  if (coordinates !== 'cartesian') {
    if (coordinates !== 'lnglat' && coordinates !== 'mercator') throw new Error(`unknown coordinates '${coordinates}'`);
    if (!impl.uploadGeo) throw new NotSupportedError('map coordinates', backend);
    const [ox, oy] = origin ?? [0, 0];
    return impl.uploadGeo(x, y, values, ox, oy, categories, ncat, capacity, coordinates);
  }
  const [ox, oy] = origin != null ? origin : finiteMins(x, y);
  if (impl.uploadColumns) return impl.uploadColumns(x, y, values, ox, oy, categories, ncat, capacity);
  // Only backends that read them get the float32 residuals of the offsets.
  const { xf, yf, residuals } = offsetColumns(x, y, ox, oy, !!impl.residuals);
  // Float32 values are used as is; other types are converted once.
  const vf = toF32(values);
  return impl.upload(xf, yf, vf, ox, oy, categories, ncat, capacity, residuals);
}

/**
 * Upload columns of Arrow IPC data, see {@link readArrow}, or of an apache-arrow JS `Table`.
 * Columns are passed to {@link upload} as typed arrays viewing the IPC buffer, so float32 and
 * float64 columns are not converted on the way in. `categories` names a dictionary-encoded
 * string column (its strings become `points.categoryNames`) or an integer column; `ncat`
 * defaults to the dictionary's size, or the largest code plus one.
 *
 * Without `x` and `y`, the points come from a GeoArrow point column: `geometry`, or the
 * table's first GeoArrow column (geoarrow.point, or geoarrow.wkb holding points). Its CRS
 * sets `coordinates` (EPSG:4326 and OGC:CRS84 'lnglat', EPSG:3857 'mercator', none
 * 'cartesian'; others throw) unless `coordinates` is given. Null and empty points are NaN and
 * never counted. datashader-js aggregates points only: other geometry types throw.
 *
 * @example
 * const pts = await uploadArrow(await (await fetch('cells.arrows')).arrayBuffer(), {
 *   x: 'umap_x', y: 'umap_y', categories: 'cell_type',
 * });
 * const agg = await cvs.points(pts, null, { agg: 'count_cat' });
 * const img = shade(agg, { categoryNames: pts.categoryNames });
 *
 * @param {import('./arrow.js').ArrowTable | import('./arrow.js').ArrowJSTable | ArrowJSTableLike | ArrayBuffer | ArrayBufferView} source
 * @param {object} columns
 * @param {string | null} [columns.x]
 * @param {string | null} [columns.y]
 * @param {string | null} [columns.geometry] A GeoArrow point column, used without `x` and `y`.
 * @param {string | null} [columns.values]
 * @param {string | null} [columns.categories]
 * @param {number} [columns.ncat]
 * @param {BackendName} [columns.backend='auto']
 * @param {number} [columns.capacity=0]
 * @param {Coordinates | null} [columns.coordinates] Defaults to 'cartesian' for `x` and `y`, and
 *   to what the CRS of a geometry column says.
 * @param {[number, number] | null} [columns.origin]
 * @param {string | null} [columns.times] A timestamp or date column, kept for time windows in
 *   its own unit (see {@link ArrowTable#times}).
 * @returns {Promise<Points>}
 */
export async function uploadArrow(
  source,
  { x = null, y = null, geometry = null, values = null, categories = null, ncat, backend = 'auto', capacity = 0, origin = null, coordinates = null, times = null },
) {
  const table = asArrowTable(source);
  let xs;
  let ys;
  if (x == null && y == null) {
    const g = pointGeometry(table, geometry, coordinates, 'uploadArrow');
    xs = g.x;
    ys = g.y;
    coordinates = g.coordinates;
  } else {
    if (x == null || y == null) throw new Error('uploadArrow needs both x and y, or neither to use a GeoArrow geometry column');
    xs = table.column(x);
    ys = table.column(y);
  }
  const t = times == null ? null : table.times(times);
  const v = values == null ? null : table.column(values);
  let codes = null;
  let names = null;
  if (categories != null) {
    codes = table.rawCodes(categories);
    names = table.categories(categories);
    if (ncat == null) {
      if (names) {
        ncat = names.length;
      } else {
        let max = -1;
        for (let i = 0; i < codes.length; i++) if (codes[i] > max) max = codes[i];
        ncat = max + 1;
      }
    }
  }
  const pts = await upload(xs, ys, v, {
    backend,
    categories: codes,
    ncat: ncat ?? 0,
    coordinates: coordinates ?? 'cartesian',
    capacity,
    origin,
    times: t?.times ?? null,
    timeUnit: t?.unit ?? 'ms',
  });
  pts.categoryNames = names;
  return pts;
}

/**
 * Upload quantized coordinates ({@link Quantized}, e.g. from `datashader_rs.quantize` on a
 * server). WebGPU keeps the codes (4 bytes a point) and bins the dequantized offsets in the
 * kernels; its points have `refine` and `refineView` to bin deep-zoom tiles at full
 * precision. Other backends (cpu, wasm, worker) upload the dequantized float32 offsets and
 * give the same aggregates, without refinement. The origin is the quantization origin.
 *
 * @param {Quantized} q
 * @param {NumericArray | null} [values]
 * @param {object} [options]
 * @param {BackendName} [options.backend='auto']
 * @param {CategoryCodes | null} [options.categories]
 * @param {number} [options.ncat=0]
 * @returns {Promise<Points>}
 */
export async function uploadQuantized(q, values = null, { backend = 'auto', categories = null, ncat = 0 } = {}) {
  checkQuantized(q);
  const n = q.codes.length;
  if (values && values.length !== n) throw new Error('values must match the codes in length');
  checkCategories(categories, n, ncat, 'the codes');
  const impl = await resolveBackend(backend);
  if (impl.uploadQuantized) return impl.uploadQuantized(q, values, categories, ncat);
  const { xf, yf } = dequantize(q);
  const [ox, oy] = q.origin;
  if (impl.uploadColumns) {
    // Backends that take raw columns (the worker pool) get origin + offset in float64, whose
    // float32 offset from the origin is the dequantized offset again.
    const abs = (f, o) => {
      const out = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        out[i] = o + f[i];
        if (Math.fround(out[i] - o) !== f[i] && f[i] === f[i]) {
          throw new NotSupportedError('uploadQuantized', backend, 'the codes do not survive float64 at this origin');
        }
      }
      return out;
    };
    return impl.uploadColumns(abs(xf, ox), abs(yf, oy), values, ox, oy, categories, ncat, 0);
  }
  return impl.upload(xf, yf, toF32(values), ox, oy, categories, ncat, 0, null);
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
   * @param {Coordinates} [options.rangeCoordinates='mercator'] Units of `xRange` and `yRange`:
   *   'lnglat' gives them in degrees, projected to Web Mercator metres (latitudes clamped to
   *   the square).
   * @param {BackendName} [options.backend='auto'] Backend for arrays passed to points().
   * @param {number} [options.memoryLimit] Cap in bytes on a count_cat aggregate
   *   (default {@link DEFAULT_MEMORY_LIMIT}).
   */
  constructor({ width = 600, height = 600, xRange, yRange, backend = 'auto', memoryLimit = DEFAULT_MEMORY_LIMIT, rangeCoordinates = 'mercator' } = {}) {
    if (!['cartesian', 'mercator', 'lnglat'].includes(rangeCoordinates)) {
      throw new Error(`rangeCoordinates must be 'cartesian', 'mercator' or 'lnglat', got '${rangeCoordinates}'`);
    }
    if (rangeCoordinates === 'lnglat' && (!xRange || !yRange)) {
      throw new Error("rangeCoordinates 'lnglat' needs both xRange and yRange");
    }
    if (xRange && yRange) [xRange, yRange] = projectRanges(rangeCoordinates, xRange, yRange);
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
   * With a resident `x`, the categories uploaded with it are used. `agg: 'entropy'` and
   * `'purity'` reduce those per-category counts to one float per pixel (see
   * {@link MIXING_REDUCTIONS}); the JS CPU backend computes them from a count_cat aggregate.
   * `agg: 'color_sum'` sums the colours of the categories instead ({@link COLOR_SUM_PLANES}
   * words per pixel whatever ncat), which shades to the same pixels as count_cat with the
   * default 'mix' shading and a `colorBaseline` of null or at most 0; the colours come from
   * `colorKey` and `categoryNames` as in {@link shade}. Its `readCell` counts the categories
   * of the cell from the points on demand.
   *
   * @param {NumericArray | Points} x
   * @param {NumericArray | null} [y]
   * @param {object} [options]
   * @param {Reduction} [options.agg='count']
   * @param {Coordinates} [options.coordinates='cartesian'] Input units for non-resident columns.
   * @param {NumericArray | null} [options.values] Needed by sum, mean, min and max.
   * @param {boolean} [options.keepOnGpu=false]
   * @param {CategoryCodes | null} [options.categories] Needed by count_cat and color_sum.
   * @param {number} [options.ncat=0]
   * @param {Selection | null} [options.selection] Rows to aggregate, `n` rows long (webgpu
   *   and wasm points). With `selectionMode` 'selected' (the default) only the selected rows
   *   are aggregated, with 'unselected' only the others, and with 'split' (agg 'count')
   *   every row is counted by whether it is selected, a count_cat aggregate with ncat 2 whose
   *   categories are `[unselected, selected]`. On WebGPU the selection is uploaded as a
   *   bitmask (n / 8 bytes) that every kernel reads; the points are not uploaded again.
   * @param {SelectionMode} [options.selectionMode='selected']
   * @param {TimeWindow | null} [options.timeWindow] Only the rows whose time is inside this
   *   half-open window `[start, end)` are aggregated, as {@link Points#selectTime} selects
   *   them, within the `selection` when there is one (not with 'split'). Needs points holding
   *   times (webgpu, wasm and worker). The columns are not copied: on WebGPU the window runs
   *   on the GPU into the row mask the aggregation reads.
   * @param {BigInt64Array | ArrayLike<number | Date | null> | null} [options.times] Time column
   *   of non-resident points, in `timeUnit`.
   * @param {TimeUnit} [options.timeUnit='ms']
   * @param {ColorKey | null} [options.colorKey] Category colours of color_sum.
   * @param {string[] | null} [options.categoryNames] Category names for a colorKey object;
   *   defaults to the names uploaded with the points.
   * @returns {Promise<Aggregate>}
   */
  async points(
    x,
    y,
    {
      agg = 'count',
      coordinates = 'cartesian',
      values = null,
      keepOnGpu = false,
      categories = null,
      ncat = 0,
      selection = null,
      selectionMode = 'selected',
      timeWindow = null,
      times = null,
      timeUnit = 'ms',
      colorKey = null,
      categoryNames = null,
    } = {},
  ) {
    if (!REDUCTIONS.includes(agg)) throw new Error(`unknown agg '${agg}'`);
    if (timeWindow !== null) {
      normalizeWindow(timeWindow);
      if (selection !== null && selectionMode === 'split') {
        throw new Error("selectionMode 'split' cannot be combined with a timeWindow");
      }
    }
    if (selection !== null) {
      if (!(selection instanceof Selection)) throw new TypeError('selection must be a Selection');
      if (!SELECTION_MODES.includes(selectionMode)) {
        throw new Error(`unknown selectionMode '${selectionMode}', expected one of ${SELECTION_MODES.join(', ')}`);
      }
      if (selectionMode === 'split' && agg !== 'count') {
        throw new Error(`selectionMode 'split' counts rows; use agg 'count', not '${agg}'`);
      }
    }
    const split = selection !== null && selectionMode === 'split';
    const resident = x instanceof Points;
    const cat = agg === 'count_cat';
    const colorSum = agg === 'color_sum';
    const summary = agg in SUMMARY_PLANES;
    const byCat = cat || colorSum || summary || MIXING_REDUCTIONS.includes(agg);
    if (!resident && agg !== 'count' && !byCat && !values) throw new Error(`agg '${agg}' needs values`);
    if (!resident && byCat && !categories) throw new Error(`agg '${agg}' needs categories`);
    const pts = resident ? x : await upload(x, y, values, { backend: this.backend, categories, ncat, coordinates, times, timeUnit });
    try {
      // Backends without entropy and purity (the frozen JS CPU loop) reduce a count_cat
      // aggregate here instead.
      const viaCounts = MIXING_REDUCTIONS.includes(agg) && !pts.reductions.includes(agg) && pts.reductions.includes('count_cat');
      if (!pts.reductions.includes(agg) && !viaCounts) {
        throw notSupported(`agg '${agg}'`, pts.backend);
      }
      if (agg !== 'count' && !byCat && !pts.hasValues) throw new Error(`agg '${agg}' needs values`);
      if (timeWindow !== null) {
        if (!pts.timed) throw notSupported('timeWindow', pts.backend);
        pts._checkTimes();
      }
      if (selection !== null) {
        if (!pts.selectable) throw notSupported('selection', pts.backend);
        if (selection.length !== pts.n) {
          throw new RangeError(`the selection has ${selection.length} rows, the points ${pts.n}`);
        }
      }
      if (byCat) {
        if (!pts.hasCats) throw new Error(`agg '${agg}' needs categories uploaded with the points`);
        // entropy and purity also hold their one float per pixel next to the counts.
        const words = colorSum ? COLOR_SUM_PLANES : summary ? SUMMARY_WORKING_WORDS[agg] : pts.ncat + (cat ? 0 : 1);
        const bytes = this.width * this.height * words * 4;
        if (bytes > this.memoryLimit) {
          const what = cat || colorSum || summary ? `${agg} aggregate` : `${agg} of a count_cat aggregate`;
          throw new Error(
            `${what} ${this.height}x${this.width}x${words} needs ${(bytes / 2 ** 20).toFixed(0)} MB, ` +
              `over the memory limit of ${(this.memoryLimit / 2 ** 20).toFixed(0)} MB ` +
              '(raise Canvas({memoryLimit}), shrink the canvas or use fewer categories)',
          );
        }
      }
      // Backends that hold the points elsewhere (the worker pool) report their bounds.
      const bounds = (!this.xRange || !this.yRange) && pts.bounds ? await pts.bounds() : null;
      const xRange = this.xRange ?? (bounds ? [bounds[0], bounds[1]] : dataRange(pts, 'x'));
      const yRange = this.yRange ?? (bounds ? [bounds[2], bounds[3]] : dataRange(pts, 'y'));
      const t0 = performance.now();
      const colors = colorSum ? resolveColorKey(colorKey, pts.ncat, categoryNames ?? pts.categoryNames) : null;
      const opts = { keepOnGpu, memoryLimit: this.memoryLimit, selection, selectionMode, colors, timeWindow };
      let res = await pts.aggregate(this.width, this.height, xRange, yRange, viaCounts ? 'count_cat' : agg, opts);
      if (viaCounts) res = { ...res, data: mixingOf(res.data, pts.ncat, agg) };
      const timings = { aggregate_ms: performance.now() - t0 };
      return new Aggregate({
        ...res,
        width: this.width,
        height: this.height,
        agg: split ? 'count_cat' : agg,
        xRange,
        yRange,
        timings,
        ncat: split ? 2 : cat || colorSum || summary ? pts.ncat : 0,
        ...(colorSum && { colors }),
        ...((colorSum || summary) && {
          // Counted over every row, whatever the selection.
          cellCounts: resident ? (col, row) => pts.cellCounts(this.width, this.height, xRange, yRange, col, row) : null,
        }),
      });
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

/**
 * datashader-core's summary_by_category: the 'predominance' or 'entropy_count' planes of rows
 * grouped by category (`order`, see {@link categoryOrder}), with `cellOf(row)` the cell of a
 * row or -1. One category at a time is counted into a scratch plane and the cells it touched
 * fold into the summary, in category order, so ties and the entropy sum follow the core.
 */
function summaryByCategory({ rows, starts }, ncat, ncell, agg, cellOf) {
  const entropy = agg === 'entropy_count';
  const data = new Uint32Array(SUMMARY_PLANES[agg] * ncell);
  const scratch = new Uint32Array(ncell);
  const touched = new Uint32Array(ncell);
  const h = entropy ? new Float64Array(ncell) : null;
  if (entropy) {
    for (let j = 0; j < rows.length; j++) {
      const c = cellOf(rows[j]);
      if (c >= 0) data[c]++;
    }
  }
  for (let k = 0; k < ncat; k++) {
    let nt = 0;
    for (let j = starts[k]; j < starts[k + 1]; j++) {
      const c = cellOf(rows[j]);
      if (c >= 0 && scratch[c]++ === 0) touched[nt++] = c;
    }
    for (let t = 0; t < nt; t++) {
      const c = touched[t];
      const v = scratch[c];
      scratch[c] = 0;
      if (entropy) {
        const p = v / data[c];
        h[c] -= p * Math.log(p);
      } else {
        data[c] += v;
        if (v > data[ncell + c]) {
          data[ncell + c] = v;
          data[2 * ncell + c] = k;
        }
      }
    }
  }
  const ln = Math.log(ncat);
  for (let c = 0; c < ncell; c++) {
    if (!entropy) data[ncell + c] = data[c] - data[ncell + c];
    else if (data[c] && ncat >= 2) data[ncell + c] = Math.floor(Math.min(Math.max(h[c] / ln, 0), 1) * ENTROPY_SCALE + 0.5);
  }
  return data;
}

function aggregateCpu(pts, width, height, xRange, yRange, agg, opts = {}) {
  if (!CPU_REDUCTIONS.includes(agg) && agg !== 'cell_cat') throw notSupported(`agg '${agg}'`, 'cpu');
  const view = relativeView(pts, xRange, yRange, width, height);
  const { x, y, values, n } = pts;
  const ncell = width * height;
  // Same float32 arithmetic as the shader so both backends agree cell for cell; map
  // coordinates are float64 metres and bin in float64.
  const f = pts.coordinates === 'cartesian' ? Math.fround : (v) => v;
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

  if (agg in SUMMARY_PLANES) {
    const cellOf = (i) => {
      const px = x[i];
      const py = y[i];
      if (!(xlo <= px && px <= xhi && ylo <= py && py <= yhi)) return -1;
      const xi = Math.min(Math.max(Math.floor(f(f(px - xlo) * sx)), 0), wm1);
      const yi = Math.min(Math.max(Math.floor(f(f(py - ylo) * sy)), 0), hm1);
      return yi * width + xi;
    };
    pts._order ??= categoryOrder(pts.cats, n, pts.ncat);
    return { data: summaryByCategory(pts._order, pts.ncat, ncell, agg, cellOf), backend: 'cpu' };
  }

  if (agg === 'color_sum' || agg === 'cell_cat') {
    // color_sum: the planes of COLOR_SUM_PLANES; cell_cat: the categories of cell opts.cell.
    const { cats, ncat } = pts;
    const sums = agg === 'color_sum';
    const data = new Uint32Array(sums ? COLOR_SUM_PLANES * ncell : ncat);
    const { colors = [], cell = -1 } = opts;
    for (let i = 0; i < n; i++) {
      const px = x[i];
      const py = y[i];
      if (!(xlo <= px && px <= xhi && ylo <= py && py <= yhi)) continue;
      const k = cats[i];
      if (!(k >= 0 && k < ncat)) continue;
      const xi = Math.min(Math.max(Math.floor(f(f(px - xlo) * sx)), 0), wm1);
      const yi = Math.min(Math.max(Math.floor(f(f(py - ylo) * sy)), 0), hm1);
      const c = yi * width + xi;
      if (!sums) {
        if (c === cell) data[k]++;
        continue;
      }
      const rgb = colors[k];
      data[c]++;
      data[ncell + c] += rgb[0];
      data[2 * ncell + c] += rgb[1];
      data[3 * ncell + c] += rgb[2];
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
    // -0 ranks below 0, as in the core and the GPU keys, so mixed zeros give one answer.
    if (agg === 'min') {
      if (v < data[c] || (v === 0 && data[c] === 0 && Object.is(v, -0))) data[c] = v;
    } else if (agg === 'max') {
      if (v > data[c] || (v === 0 && data[c] === 0 && Object.is(data[c], -0))) data[c] = v;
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

const ENTRY_POINT = {
  count: 'count',
  count_cat: 'count_cat',
  color_sum: 'color_sum',
  cell_cat: 'cell_cat',
  min: 'min_key',
  max: 'max_key',
  sum: 'sum_fixed',
  mean: 'sum_fixed',
};
const PARAMS_BYTES = 80;

async function aggregateGpu(pts, width, height, xRange, yRange, agg, opts = {}) {
  const { keepOnGpu = false, selection = null, selectionMode = 'selected', timeWindow = null } = opts;
  const { ctx } = pts;
  const { device } = ctx;
  const view = relativeView(pts, xRange, yRange, width, height);
  const ncell = width * height;
  const split = selection !== null && selectionMode === 'split';
  // The split is count_cat with the selected bit as the category.
  if (split) agg = 'count_cat';
  const mixing = MIXING_REDUCTIONS.includes(agg);
  const colorSum = agg === 'color_sum';
  const summary = agg in SUMMARY_PLANES;
  // The categories of the one cell opts.cell, for Points#cellCounts.
  const cellOnly = agg === 'cell_cat';
  const ncat = split ? 2 : agg === 'count_cat' || mixing || colorSum || summary || cellOnly ? pts.ncat : 0;
  // A categorical aggregate holds ncat counters per cell, colour sums four planes and a
  // summary its planes and a scratch plane (aggregate.wgsl, pred_count).
  const words = colorSum ? COLOR_SUM_PLANES : summary ? SUMMARY_PLANES[agg] + 1 : Math.max(ncat, 1);
  const cellBytes = cellOnly ? ncat * 4 : ncell * words * 4;
  const isSum = agg === 'sum' || agg === 'mean';
  // sum and mean keep [w0, w1, w2, count, flags] per cell (aggregate.wgsl, sum_fixed).
  const outBytes = isSum ? SUM_STRIDE * cellBytes : cellBytes;
  if (!ctx.fits(outBytes)) {
    const { maxStorageBufferBindingSize: maxBind, maxBufferSize: maxBuf } = device.limits;
    throw new Error(
      `canvas ${width}x${height}${ncat ? `x${ncat}` : ''} exceeds the device buffer limits ` +
        `(maxStorageBufferBindingSize=${maxBind}, maxBufferSize=${maxBuf})`,
    );
  }
  const pipeline = summary ? null : ctx.pipeline(mixing ? 'count_cat' : ENTRY_POINT[agg]);
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  // Buffers start zeroed, the empty value of every accumulator.
  const out = ctx.buffer({ size: outBytes, usage });

  // Bounds are split into a float32 and the float32 of the remainder; the residuals are read
  // only when the float32 offsets alone would be too coarse for this view's bins.
  const [xlo, xloLo] = splitF32(view.xlo);
  const [xhi, xhiLo] = splitF32(view.xhi);
  const [ylo, yloLo] = splitF32(view.ylo);
  const [yhi, yhiLo] = splitF32(view.yhi);
  const precise =
    pts.rBuf !== null &&
    (needsPrecise(Math.max(Math.abs(view.xlo), Math.abs(view.xhi)), 1 / view.xscale) ||
      needsPrecise(Math.max(Math.abs(view.ylo), Math.abs(view.yhi)), 1 / view.yscale));
  const k = isSum ? fixedExponent(pts.maxAbs) : 0;
  const params = new ArrayBuffer(PARAMS_BYTES);
  const u32 = new Uint32Array(params);
  const f32 = new Float32Array(params);
  u32[2] = width;
  u32[3] = height;
  f32.set([xlo, xhi, view.xscale], 4);
  u32[7] = ncat;
  f32.set([ylo, yhi, view.yscale], 8);
  new Int32Array(params)[11] = cellOnly ? opts.cell : k;
  f32.set([xloLo, xhiLo, yloLo, yhiLo], 12);
  // A time window is written into the mask on the GPU, combined with the selection there, so
  // the mask then holds exactly the rows to aggregate.
  const maskFlags = timeWindow
    ? FLAG_MASK
    : !selection
      ? 0
      : split
        ? FLAG_MASK_CATEGORY
        : FLAG_MASK | (selectionMode === 'unselected' ? FLAG_MASK_INVERT : 0);
  u32[16] = (pts.hasValues ? FLAG_HAS_VALUES : 0) | (precise ? FLAG_PRECISE : 0) | maskFlags;
  // A mask per call (n / 8 bytes): calls on the same points may overlap between the awaits of
  // their chunks, so a shared one could change under a running aggregation.
  let maskBuf = ctx.emptyStorage;
  if (selection || timeWindow) {
    const bytes = Math.max(16, 8 * Math.ceil(pts.n / 64));
    maskBuf = ctx.buffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    if (selection) device.queue.writeBuffer(maskBuf, 0, selection.words);
    if (timeWindow) {
      const enc = device.createCommandEncoder();
      const owned = encodeWindowGpu(pts, enc, timeWindow, maskBuf, windowCombine(selection, selectionMode));
      device.queue.submit([enc.finish()]);
      for (const b of owned) b.destroy();
    }
  }
  const paramBuf = ctx.buffer({ size: PARAMS_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  // color_sum reads the colour key where the values would be (aggregate.wgsl, binding 3).
  let keyBuf = null;
  if (colorSum) {
    const key = Float32Array.from(opts.colors.slice(0, ncat).flat());
    keyBuf = ctx.buffer({ size: Math.max(16, key.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(keyBuf, 0, key);
  }
  const entries = (bufs) => bufs.map((buffer, binding) => ({ binding, resource: { buffer } }));
  // Quantized points run one pass over the codes and one over the refined rows.
  const passes = pts.passes?.() ?? [
    { x: pts.xBuf, y: pts.yBuf, r: pts.rBuf ?? ctx.emptyStorage, aux: ctx.emptyStorage, n: pts.n, flags: 0 },
  ];
  const flags = u32[16];
  if (pts.quant) {
    u32[17] = pts.n;
    f32[18] = pts.quant.step[0];
    f32[19] = pts.quant.step[1];
  }
  if (summary) await summaryGpu(pts, agg, params, passes, out, maskBuf, ncell);
  else for (const p of passes) {
    const bind = device.createBindGroup({
      layout: ctx.bindLayout,
      entries: entries([paramBuf, p.x, p.y, keyBuf ?? pts.vBuf, pts.cBuf, out, p.r, maskBuf, p.aux]),
    });
    u32[16] = flags | p.flags;
    // Each chunk gets its own submission and is awaited so queued GPU work stays bounded.
    for (let start = 0; start < p.n; start += CHUNK_POINTS) {
      u32[0] = Math.min(CHUNK_POINTS, p.n - start);
      u32[1] = start;
      device.queue.writeBuffer(paramBuf, 0, params);
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind);
      dispatch1d(pass, u32[0]);
      pass.end();
      device.queue.submit([enc.finish()]);
      await ctx.workDone();
    }
  }
  paramBuf.destroy();
  keyBuf?.destroy();
  if (selection || timeWindow) maskBuf.destroy();
  if (cellOnly) {
    try {
      return { data: await readGpuRows({ gpu: { ctx, buffer: out, type: 'u32' } }, [0], ncat), backend: 'webgpu' };
    } finally {
      out.destroy();
    }
  }

  // Resolve the raw accumulators into one value buffer: u32 for count, f32 (NaN = empty)
  // otherwise. Shading and readback both consume this single buffer.
  let result = out;
  if (mixing) {
    // Per-category counts to one f32 per cell (mixing.wgsl), on the device.
    result = ctx.buffer({ size: ncell * 4, usage });
    const mp = ctx.buffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(mp, 0, new Uint32Array([ncell, ncat, agg === 'entropy' ? MIX_ENTROPY : MIX_PURITY, 0x7fc00000]));
    const mbind = device.createBindGroup({ layout: ctx.resolveLayout, entries: entries([mp, out, result]) });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(ctx.mixPipeline);
    pass.setBindGroup(0, mbind);
    dispatch1d(pass, ncell);
    pass.end();
    device.queue.submit([enc.finish()]);
    mp.destroy();
    out.destroy();
  } else if (agg !== 'count' && agg !== 'count_cat' && !colorSum && !summary) {
    result = ctx.buffer({ size: cellBytes, usage });
    const rp = ctx.buffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(rp, 0, new Int32Array([ncell, { sum: 0, mean: 1, min: 2, max: 3 }[agg], 0x7fc00000, k]));
    const rbind = device.createBindGroup({
      layout: ctx.resolveLayout,
      entries: entries([rp, out, result]),
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(ctx.resolvePipeline);
    pass.setBindGroup(0, rbind);
    dispatch1d(pass, ncell);
    pass.end();
    device.queue.submit([enc.finish()]);
    rp.destroy();
    out.destroy();
  }

  const isCount = agg === 'count' || agg === 'count_cat' || colorSum || summary;
  const outCat = mixing ? 0 : ncat;
  const gpu = { buffer: result, ctx, destroy: () => result.destroy(), type: isCount ? 'u32' : 'f32', ncat: outCat };
  const res = { backend: 'webgpu', gpu };
  if (!keepOnGpu) {
    const agg0 = new Aggregate({ ...res, width, height, ncat: outCat, agg });
    res.data = await agg0.read();
    gpu.destroy();
    res.gpu = null;
  }
  return res;
}

/**
 * Dispatches the category-ordered passes of a 'predominance' or 'entropy_count' summary into
 * `out` (aggregate.wgsl, pred_count and friends): for entropy first the totals over every
 * ordered row, then for each category its count and merge passes, then the finish pass over
 * the cells. Every dispatch gets its own slot of one uniform buffer, written once, and the
 * dispatches are submitted in batches of about CHUNK_POINTS points so queued work stays bounded.
 */
async function summaryGpu(pts, agg, params, passes, out, maskBuf, ncell) {
  const { ctx } = pts;
  const { device } = ctx;
  const pre = agg === 'predominance' ? 'pred' : 'ent';
  // Points written while the orders were built drop them; take the new ones.
  let orders = await pts.categoryOrders();
  while (orders.some((o) => o.dropped)) orders = await pts.categoryOrders();
  for (const o of orders) o.use();
  const base = new Uint32Array(params);
  const flags = base[16];
  /** @type {{entry: string, pass: number, offset: number, n: number, k: number}[]} */
  const steps = [];
  const rows = (entry, k, lo, hi) => {
    passes.forEach((_, pass) => {
      const { starts } = orders[pass];
      const a = starts[lo];
      const b = starts[hi];
      for (let at = a; at < b; at += CHUNK_POINTS) steps.push({ entry, pass, offset: at, n: Math.min(CHUNK_POINTS, b - at), k });
    });
  };
  if (pre === 'ent') rows('count', 0, 0, pts.ncat);
  for (let k = 0; k < pts.ncat; k++) {
    rows(`${pre}_count`, k, k, k + 1);
    rows(`${pre}_merge`, k, k, k + 1);
  }
  const align = Math.max(PARAMS_BYTES, device.limits.minUniformBufferOffsetAlignment);
  const slots = steps.length + 1;
  const uniforms = new ArrayBuffer(slots * align);
  steps.forEach((s, i) => {
    const u = new Uint32Array(uniforms, i * align, PARAMS_BYTES / 4);
    u.set(base);
    u[0] = s.n;
    u[1] = s.offset;
    u[11] = s.k;
    // Every ordered row counts, whatever its value (count would skip NaN values).
    u[16] = (flags & ~FLAG_HAS_VALUES) | passes[s.pass].flags | FLAG_ORDER;
  });
  new Uint32Array(uniforms, steps.length * align, PARAMS_BYTES / 4).set(base);
  const paramBuf = ctx.buffer({ size: uniforms.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  try {
    device.queue.writeBuffer(paramBuf, 0, uniforms);
    const bind = (slot, p, order) =>
      device.createBindGroup({
        layout: ctx.bindLayout,
        entries: [{ buffer: paramBuf, offset: slot * align, size: PARAMS_BYTES }, p.x, p.y, pts.vBuf, order, out, p.r, maskBuf, p.aux].map(
          (resource, binding) => ({ binding, resource: binding ? { buffer: resource } : resource }),
        ),
      });
    let enc = device.createCommandEncoder();
    let pass = enc.beginComputePass();
    let queued = 0;
    for (let i = 0; i < steps.length; i++) {
      const s = steps[i];
      pass.setPipeline(ctx.pipeline(s.entry));
      pass.setBindGroup(0, bind(i, passes[s.pass], orders[s.pass].buffer));
      dispatch1d(pass, s.n);
      queued += s.n;
      if (queued >= CHUNK_POINTS) {
        pass.end();
        device.queue.submit([enc.finish()]);
        await ctx.workDone();
        enc = device.createCommandEncoder();
        pass = enc.beginComputePass();
        queued = 0;
      }
    }
    pass.setPipeline(ctx.pipeline(`${pre}_finish`));
    pass.setBindGroup(0, bind(steps.length, passes[0], orders[0].buffer));
    dispatch1d(pass, ncell);
    pass.end();
    device.queue.submit([enc.finish()]);
    await ctx.workDone();
  } finally {
    paramBuf.destroy();
    for (const o of orders) o.release();
  }
}

/**
 * The rows of an aggregation pass grouped by category for the summary kernels, on the device:
 * the order of the point rows (or for `rowsOf`, of a pass's refined rows, whose rows are
 * `rowsOf[j]`) and its category starts. Dropped when the codes change, and freed once no
 * aggregation uses it.
 */
class DeviceOrder {
  constructor(ctx, cats, n, ncat, rowsOf = null) {
    const { rows, starts } = categoryOrder(cats, n, ncat, rowsOf);
    this.buffer = ctx.buffer({ size: Math.max(16, rows.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    if (rows.length) ctx.device.queue.writeBuffer(this.buffer, 0, rows);
    this.starts = starts;
    this.users = 0;
    this.dropped = false;
  }

  use() {
    this.users++;
  }

  release() {
    if (--this.users === 0 && this.dropped) this.buffer.destroy();
  }

  drop() {
    this.dropped = true;
    if (this.users === 0) this.buffer.destroy();
  }
}

function dispatch1d(pass, n) {
  const [gx, gy] = grid1d(n, WORKGROUP);
  pass.dispatchWorkgroups(gx, gy, 1);
}

// Rows of `span` values starting at each of `offsets`, packed into one readback. Copies are
// submitted before the first await so the caller can destroy the source buffer right after.
async function readGpuRows(agg, offsets, span) {
  const { ctx, buffer, type } = agg.gpu;
  const bytes = span * 4;
  const rb = ctx.buffer({ size: bytes * offsets.length, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  try {
    const enc = ctx.device.createCommandEncoder();
    offsets.forEach((o, i) => enc.copyBufferToBuffer(buffer, o * 4, rb, i * bytes, bytes));
    ctx.device.queue.submit([enc.finish()]);
    await ctx.map(rb);
    const raw = rb.getMappedRange().slice(0);
    rb.unmap();
    return type === 'u32' ? new Uint32Array(raw) : new Float32Array(raw);
  } finally {
    rb.destroy();
  }
}

// ---------------------------------------------------------------------------
// Shading
// ---------------------------------------------------------------------------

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
  return list.slice(0, ncat).map((c) => (typeof c === 'string' ? parseHexRgb(c) : c));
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
  // A shared normalization's eq_hist table arrives in place of a span (see shadeNoBackground).
  const table = how === 'eq_hist' && span && !Array.isArray(span) ? /** @type {any} */ (span).eq : null;
  if (span && how === 'eq_hist' && table == null) throw new Error('span is not (yet) valid to use with eq_hist');
  if (table != null) {
    for (let i = 0; i < n; i++) out[i] = isEmpty(src[i]) ? NaN : applyEq(table, src[i]);
    return { values: out, lo: table.y[0], hi: table.y[table.y.length - 1] };
  }

  let vmin = Infinity;
  let vmax = -Infinity;
  // Separate loops with the emptiness test inlined: these run over every cell of the canvas.
  if (isUint) {
    for (let i = 0; i < n; i++) {
      const v = src[i];
      if (v === 0) continue;
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    }
  } else {
    for (let i = 0; i < n; i++) {
      const v = src[i];
      if (v !== v) continue;
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    }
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

/**
 * The `[lo, hi]` percentiles (0 to 100) of the non-empty cells of an aggregate read back to
 * the CPU, as a span for {@link shade}: `numpy.nanpercentile` with empty cells (0 counts,
 * NaN) left out, linear interpolation. Returns null when every cell is empty or a
 * percentile is infinite.
 * @param {{data: Uint32Array | Float32Array | Float64Array}} agg
 * @param {Range} [percentiles=[1, 99]]
 * @returns {Range | null}
 */
export function percentileSpan(agg, percentiles = [1, 99]) {
  const [plo, phi] = percentiles;
  if (!(plo >= 0 && phi <= 100 && plo <= phi)) throw new Error('percentiles must be between 0 and 100 with lo <= hi');
  const src = agg.data;
  const isUint = src instanceof Uint32Array;
  let n = 0;
  for (let i = 0; i < src.length; i++) {
    const v = src[i];
    if (isUint ? v !== 0 : v === v) n++;
  }
  if (n === 0) return null;
  const vals = new Float64Array(n);
  for (let i = 0, k = 0; i < src.length; i++) {
    const v = src[i];
    if (isUint ? v !== 0 : v === v) vals[k++] = v;
  }
  vals.sort();
  // numpy's _quantile (method='linear') and _lerp.
  const at = (q) => {
    const last = n - 1;
    const virt = last * q;
    if (virt >= last) return vals[last];
    const prev = Math.floor(virt);
    const t = virt - prev;
    const a = vals[prev];
    const b = vals[prev + 1];
    const d = b - a;
    return t >= 0.5 ? b - d * (1 - t) : a + d * t;
  };
  const span = [at(plo / 100), at(phi / 100)];
  return Number.isFinite(span[0]) && Number.isFinite(span[1]) ? span : null;
}

// Datashader eq_hist: exact bincount for integers spanning fewer than NBINS values, otherwise a
// NBINS-bin histogram with empty bins dropped, CDF interpolated between bin centers.
function eqHist(src, out, isUint, isEmpty, vmin, vmax) {
  const n = src.length;
  if (isUint && vmax - vmin < NBINS) {
    const cdf = new Float64Array(vmax - vmin + 1);
    let total = 0;
    for (let i = 0; i < n; i++) {
      const v = src[i];
      if (v !== 0) {
        cdf[v - vmin]++;
        total++;
      }
    }
    for (let k = 0, run = 0; k < cdf.length; k++) cdf[k] = (run += cdf[k]) / total;
    for (let i = 0; i < n; i++) {
      const v = src[i];
      out[i] = v === 0 ? NaN : cdf[v - vmin];
    }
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
  if (stops.length === 1) {
    for (let ch = 0; ch < 3; ch++) out[o + ch] = Math.round(stops[0][ch]);
    out[o + 3] = 255;
    return;
  }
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
function shadeCategorical(agg, { colorKey, categoryNames, how, span, alpha, minAlpha, colorBaseline }) {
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
  const key = [0, 0, 0];
  for (const c of colors) for (let j = 0; j < 3; j++) key[j] += c[j];
  const range = hi - lo;
  for (let row = 0; row < height; row++) {
    const dst = (height - 1 - row) * width;
    for (let col = 0; col < width; col++) {
      const i = row * width + col;
      if (totals[i] === 0) continue;
      const o = (dst + col) * 4;
      let r = 0;
      let g = 0;
      let b = 0;
      let w = 0;
      for (let k = 0; k < ncat; k++) {
        const v = data[i * ncat + k];
        const c = Math.max(v - baseline, 0);
        r += c * colors[k][0];
        g += c * colors[k][1];
        b += c * colors[k][2];
        w += c;
      }
      if (w > 0) {
        img[o] = Math.floor(r / w);
        img[o + 1] = Math.floor(g / w);
        img[o + 2] = Math.floor(b / w);
      } else {
        img[o] = Math.floor(key[0] / ncat);
        img[o + 1] = Math.floor(key[1] / ncat);
        img[o + 2] = Math.floor(key[2] / ncat);
      }
      const t = range > 0 ? (values[i] - lo) / range : 1;
      img[o + 3] = Math.floor(minAlpha + (alpha - minAlpha) * Math.min(Math.max(t, 0), 1));
    }
  }
  return new ImageData(img, width, height);
}

/**
 * Why a 'color_sum' aggregate cannot be shaded with `colorBaseline` and the per-category
 * counts (count_cat) are needed instead, or null when it can. Colour sums reproduce the 'mix'
 * shading of the counts for any baseline that clips no count: every explicit baseline at or
 * below 0, and datashader's default (the smallest count of any pixel and category) once some
 * pixel holds fewer points than there are categories, which makes it 0. WebGPU shading always
 * takes the default baseline as 0, for colour sums as for counts.
 * @param {Aggregate} agg A color_sum aggregate read back to the CPU.
 * @param {number | null} [colorBaseline]
 * @returns {string | null}
 */
export function colorSumNeedsCounts(agg, colorBaseline = null) {
  if (colorBaseline != null) return colorBaseline > 0 ? 'a positive colorBaseline clips counts' : null;
  const { ncat, data } = agg;
  if (ncat <= 1 || !data) return null;
  const n = agg.width * agg.height;
  for (let i = 0; i < n; i++) if (data[i] < ncat) return null;
  return 'every pixel may hold every category, so the default colorBaseline is unknown';
}

// The colours a color_sum aggregate was summed with, checked against a shade's colorKey.
function colorSumColors(agg, colorKey, categoryNames) {
  if (!agg.colors || agg.colors.length < agg.ncat) {
    throw new Error('color_sum aggregate needs the colors it was summed with; pass colors to aggregateFromWire()');
  }
  if (colorKey == null) return agg.colors;
  const want = resolveColorKey(colorKey, agg.ncat, categoryNames);
  if (want.some((c, k) => c.some((v, j) => v !== agg.colors[k][j]))) {
    throw new Error('colorKey differs from the colours the color_sum aggregate was summed with; aggregate again');
  }
  return want;
}

/**
 * shadeCategorical for colour sums: the same pixels as shading the counts they came from (see
 * {@link colorSumNeedsCounts}). The weighted colour sums are rgb_sum - baseline * key_sum over
 * total - baseline * ncat.
 */
function shadeColorSum(agg, { colorKey, categoryNames, how, span, alpha, minAlpha, colorBaseline }) {
  const why = colorSumNeedsCounts(agg, colorBaseline);
  if (why) throw new Error(`a color_sum aggregate cannot be shaded here: ${why}; aggregate count_cat`);
  const { width, height, ncat, data } = agg;
  const colors = colorSumColors(agg, colorKey, categoryNames);
  const ncell = width * height;
  const totals = data.subarray(0, ncell);
  let baseline = colorBaseline ?? 0;
  if (colorBaseline == null && ncat === 1) {
    baseline = Infinity;
    for (let i = 0; i < ncell; i++) if (totals[i] < baseline) baseline = totals[i];
    if (baseline === Infinity) baseline = 0;
  }
  const key = [0, 0, 0];
  for (const c of colors) for (let j = 0; j < 3; j++) key[j] += c[j];
  const { values, lo, hi } = normalize({ data: totals }, how, span);
  const img = new Uint8ClampedArray(ncell * 4);
  const range = hi - lo;
  for (let row = 0; row < height; row++) {
    const dst = (height - 1 - row) * width;
    for (let col = 0; col < width; col++) {
      const i = row * width + col;
      if (totals[i] === 0) continue;
      const o = (dst + col) * 4;
      const w = totals[i] - baseline * ncat;
      for (let j = 0; j < 3; j++) {
        img[o + j] = w > 0 ? Math.floor((data[(j + 1) * ncell + i] - baseline * key[j]) / w) : Math.floor(key[j] / ncat);
      }
      const t = range > 0 ? (values[i] - lo) / range : 1;
      img[o + 3] = Math.floor(minAlpha + (alpha - minAlpha) * Math.min(Math.max(t, 0), 1));
    }
  }
  return new ImageData(img, width, height);
}

/**
 * normalize() of Uint32 totals as a table indexed by `total - vmin` rather than a value per
 * cell, when the non-empty totals (between vmin and vmax) span fewer than NBINS levels: the
 * same numbers without a Float64Array the size of the canvas. Null when normalize() has to do
 * it (wider range, all empty, or eq_hist with a span).
 */
function normalizeLevels(totals, vmin, vmax, how, span) {
  if (how === 'eq_hist' && span) return null;
  if (vmin === Infinity || vmax - vmin >= NBINS) return null;
  const counts = new Float64Array(vmax - vmin + 1);
  for (let i = 0; i < totals.length; i++) if (totals[i] !== 0) counts[totals[i] - vmin]++;
  const table = new Float64Array(counts.length).fill(NaN);
  if (how === 'eq_hist') {
    // eqHist's exact path: the cumulative share of cells at or below each level.
    let total = 0;
    for (let k = 0; k < counts.length; k++) total += counts[k];
    for (let k = 0, run = 0; k < counts.length; k++) {
      run += counts[k];
      if (counts[k] > 0) table[k] = run / total;
    }
    return { vmin, table, lo: table[0], hi: table[counts.length - 1] };
  }
  // Every other `how` maps each value on its own, so normalising the distinct levels gives the
  // same values and the same lo and hi.
  const levels = [];
  for (let k = 0; k < counts.length; k++) if (counts[k] > 0) levels.push(vmin + k);
  const { values, lo, hi } = normalize({ data: Uint32Array.from(levels) }, how, span);
  levels.forEach((v, j) => (table[v - vmin] = values[j]));
  return { vmin, table, lo, hi };
}

function lightnessArgs(agg, valueAt, lo, hi, { colorKey, categoryNames, cmap, alpha, shading, lightness }) {
  const range = hi - lo;
  const t = (i) => (range > 0 ? Math.min(Math.max((valueAt(i) - lo) / range, 0), 1) : 1);
  const colors = shading === 'predominance' ? resolveColorKey(colorKey, agg.ncat, categoryNames) : null;
  const stops = shading === 'entropy' ? resolveStops(cmap) : null;
  return { t, opts: { shading, colors, stops, lightness, alpha } };
}

// Predominance and entropy shading on the CPU (oklab.js), with the totals normalised as in
// shadeCategorical.
function shadeCategoricalLightness(agg, options) {
  const { width, height, ncat, data } = agg;
  const { how, span } = options;
  const ncell = width * height;
  const totals = new Uint32Array(ncell);
  let vmin = Infinity;
  let vmax = -Infinity;
  for (let i = 0, o = 0; i < ncell; i++) {
    let t = 0;
    for (const end = o + ncat; o < end; o++) t += data[o];
    totals[i] = t;
    if (t !== 0) {
      if (t < vmin) vmin = t;
      if (t > vmax) vmax = t;
    }
  }
  const levels = normalizeLevels(totals, vmin, vmax, how, span);
  let value;
  let lo;
  let hi;
  if (levels) {
    const { vmin, table } = levels;
    ({ lo, hi } = levels);
    value = (i) => table[totals[i] - vmin];
  } else {
    const norm = normalize({ data: totals }, how, span);
    ({ lo, hi } = norm);
    value = (i) => norm.values[i];
  }
  const { t, opts } = lightnessArgs(agg, value, lo, hi, options);
  return new ImageData(shadeLightness(agg, totals, t, opts), width, height);
}

// shadeCategoricalLightness of a summary: the same normalised totals, read from the summary.
function shadeSummary(agg, options) {
  const { width, height, data } = agg;
  const totals = data.subarray(0, width * height);
  const { values, lo, hi } = normalize({ data: totals }, options.how, options.span);
  const { t, opts } = lightnessArgs(agg, (i) => values[i], lo, hi, options);
  return new ImageData(shadeSummaryLightness(agg, t, opts), width, height);
}

function resolveStops(cmap) {
  const stops = Array.isArray(cmap) ? cmap : CMAPS[cmap];
  if (!stops) throw new Error(`unknown cmap '${cmap}'`);
  if (stops.length === 0) throw new Error('cmap must have at least one colour stop');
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
  return shadeWithInfo(agg, opts).image;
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
  return applySpreadAndBackground(shadeNoBackground(agg, opts), { spread: spreadOptions(spread), background });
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
  const bg = background ? parseHexRgb(background) : null;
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

function checkPercentiles(agg, { span = null, how = 'eq_hist', percentiles = null }) {
  if (!percentiles) return;
  if (agg.ncat > 0) throw new Error('percentiles need a 2D aggregate');
  if (span) throw new Error('give span or percentiles, not both');
  if (how === 'eq_hist') throw new Error('percentiles are not valid with eq_hist');
}

function shadeNoBackground(agg, opts) {
  const { cmap = 'viridis', how = 'eq_hist', colorKey = null, categoryNames = null, alpha = 255, minAlpha = 40, colorBaseline = null } = opts;
  if (!agg.data) throw new Error('aggregate is on the GPU; await agg.read() or use shadeToCanvas');
  checkPercentiles(agg, opts);
  let span = opts.percentiles ? percentileSpan(agg, opts.percentiles) : opts.span ?? null;
  const norm = opts.normalization ?? null;
  if (norm != null) {
    if (opts.span || opts.percentiles) throw new Error('give normalization, or span or percentiles, not both');
    if (norm.span == null) return new ImageData(new Uint8ClampedArray(agg.width * agg.height * 4), agg.width, agg.height);
    span = how === 'eq_hist' ? { eq: norm.eq } : norm.span;
  }
  const { shading = 'mix', lightness = DEFAULT_LIGHTNESS } = opts;
  if (!SHADINGS.includes(shading)) throw new Error(`unknown shading '${shading}'`);
  if (agg.agg in SUMMARY_PLANES) {
    const want = agg.agg === 'predominance' ? 'predominance' : 'entropy';
    if (shading !== want) throw new Error(`a ${agg.agg} aggregate shades with '${want}', not '${shading}'`);
    return shadeSummary(agg, { colorKey, categoryNames, cmap, how, span, alpha, shading, lightness });
  }
  if (agg.agg === 'color_sum') {
    if (shading !== 'mix') throw new Error(`a color_sum aggregate shades with 'mix', not '${shading}'`);
    return shadeColorSum(agg, { colorKey, categoryNames, how, span, alpha, minAlpha, colorBaseline });
  }
  if (agg.ncat > 0 && shading !== 'mix') {
    return shadeCategoricalLightness(agg, { colorKey, categoryNames, cmap, how, span, alpha, shading, lightness });
  }
  if (agg.ncat > 0) {
    return shadeCategorical(agg, { colorKey, categoryNames, how, span, alpha, minAlpha, colorBaseline });
  }
  if (shading !== 'mix') throw new Error(`shading '${shading}' needs a count_cat aggregate`);
  const stops = resolveStops(cmap);
  const { values, lo, hi } = normalize(agg, how, span);
  const { width, height } = agg;
  const img = new Uint8ClampedArray(width * height * 4);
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
  return new ImageData(img, width, height);
}

// ---------------------------------------------------------------------------
// GPU shading API
// ---------------------------------------------------------------------------

const presenters = new WeakMap();

/**
 * Normalise the public spread option. `spread` is null, or {mode: 'spread', px, shape, how}
 * or {mode: 'dynspread', threshold, maxPx, shape, how}; how defaults to 'over' for images.
 */
function spreadOptions(spread) {
  if (!spread || spread.mode === 'none') return null;
  if (spread.mode !== 'spread' && spread.mode !== 'dynspread') throw new Error(`unknown spread mode '${spread.mode}'`);
  return { how: 'over', shape: 'circle', threshold: 0.5, maxPx: 3, px: 1, ...spread };
}

function encodeAny(ctx, agg, tex, opts) {
  return ctx.exclusive(() => encodeAnyNow(ctx, agg, tex, opts));
}

// 2D aggregates use the colormap pipeline, categorical ones the colour-mixing pipeline.
async function encodeAnyNow(ctx, agg, tex, opts) {
  checkPercentiles(agg, opts);
  if (agg.ncat > 0) {
    const colors =
      agg.agg === 'color_sum' ? colorSumColors(agg, opts.colorKey, opts.categoryNames) : resolveColorKey(opts.colorKey, agg.ncat, opts.categoryNames);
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
      shading: opts.shading ?? 'mix',
      lightness: opts.lightness ?? DEFAULT_LIGHTNESS,
      cmap: opts.cmap ?? 'viridis',
      tables: CMAPS,
    });
  }
  if ((opts.shading ?? 'mix') !== 'mix') throw new Error(`shading '${opts.shading}' needs a count_cat aggregate`);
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
  if (opts.normalization != null) throw new Error('normalization is for shade on the CPU; read the aggregate back first');
  const { ctx } = agg.gpu;
  const p = presenterFor(ctx, canvas, agg.width, agg.height);
  const t0 = performance.now();
  // The 16-byte timestamp read is timing data, not the aggregate, and is skipped on devices
  // without timestamp-query. Each frame has its own: frames on one context can overlap.
  const tsRead = ctx.device.features.has('timestamp-query')
    ? ctx.buffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    : null;
  // The encode waits for earlier frames on the context, and the caller may destroy the
  // aggregate meanwhile (a newer frame replacing it).
  const [view, release] = agg._retainGpu();
  agg = view;
  try {
    // The swapchain texture is only valid until the current task yields, and banded spread
    // awaits between submissions, so the texture is acquired lazily for the final present pass.
    // The swapchain is premultiplied; the present pass premultiplies when there is no
    // background (a background makes every pixel opaque).
    const post = await encodeAny(ctx, agg, () => p.context.getCurrentTexture(), {
      ...opts, cmap, how, span, background, timing: tsRead, premultiplied: true,
    });
    await ctx.workDone();
    const wall = performance.now() - t0;
    let gpu_ms = null;
    if (post.ts) {
      await ctx.map(tsRead);
      const t = new BigUint64Array(tsRead.getMappedRange().slice(0));
      tsRead.unmap();
      gpu_ms = Number(t[1] - t[0]) / 1e6;
    }
    // The dynspread choice is chosen on the device; px is reported by readSpreadPx() on demand
    // (a 4-byte mapping), kept out of this path so frames stay free of readback.
    return { shade_ms: wall, gpu_ms, dynamic: post.dynamic };
  } finally {
    release();
    tsRead?.destroy();
  }
}

/**
 * Read the px the last dynspread frame chose on the device (4-byte mapping, for status or tests).
 * @param {object} ctx The GPU context, `agg.gpu.ctx` of the shaded aggregate.
 * @returns {Promise<number>}
 */
export async function readSpreadPx(ctx) {
  return new Uint32Array(await readGpuBuffer(ctx, ctx.spread.pxBuf, 0, 4))[0];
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
  // Rows must be padded to 256 bytes for texture to buffer copies.
  const bpr = Math.ceil((width * 4) / 256) * 256;
  // The target texture is shared too: copy it out before the next frame on the context.
  const [view, release] = agg._retainGpu();
  const rb = await ctx
    .exclusive(async () => {
      const tex = ctx.shader.target(width, height);
      await encodeAnyNow(ctx, view, tex, { ...opts, cmap, how, span, background, timing: null });
      const rb = ctx.buffer({ size: bpr * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = device.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: tex }, { buffer: rb, bytesPerRow: bpr }, [width, height]);
      device.queue.submit([enc.finish()]);
      return rb;
    })
    .finally(release);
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
 * A copy of a CPU aggregate (from the server, say) in a device buffer, so that
 * {@link shadeToCanvas} shades it on the GPU; null without WebGPU. uint32 data (count,
 * count_cat, colour sums and the summaries) or float32 with NaN for empty cells (sum, mean,
 * min, max, entropy, purity). Throws a RangeError when the data is larger than a storage
 * buffer binding on this device, or wider or taller than its largest texture. Destroy it when
 * done.
 * @param {Aggregate} agg
 * @returns {Promise<Aggregate | null>}
 */
export async function uploadAggregate(agg) {
  const type = agg.data instanceof Uint32Array ? 'u32' : agg.data instanceof Float32Array && !agg.ncat ? 'f32' : null;
  if (!type) throw new Error('uploadAggregate takes uint32 aggregates or 2D float32 ones');
  const ctx = await getGpuContext();
  if (!ctx) return null;
  const bytes = agg.data.byteLength;
  const { maxTextureDimension2D: maxDim } = ctx.device.limits;
  // shadeToCanvas draws into a texture of the aggregate's size.
  if (agg.width > maxDim || agg.height > maxDim) {
    throw new RangeError(`a ${agg.width}x${agg.height} aggregate is larger than a texture on this device (maxTextureDimension2D=${maxDim})`);
  }
  if (!ctx.fits(bytes)) {
    const { maxStorageBufferBindingSize: maxBind, maxBufferSize: maxBuf } = ctx.device.limits;
    throw new RangeError(
      `a ${agg.width}x${agg.height} ${agg.agg} aggregate needs ${bytes} bytes, over the device limit ` +
        `(maxStorageBufferBindingSize=${maxBind}, maxBufferSize=${maxBuf})`,
    );
  }
  const buffer = ctx.buffer({
    size: Math.max(16, bytes),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  ctx.device.queue.writeBuffer(buffer, 0, agg.data);
  const gpu = { buffer, ctx, destroy: () => buffer.destroy(), type, ncat: agg.ncat };
  const { width, height, xRange, yRange, ncat } = agg;
  return Object.assign(
    new Aggregate({ width, height, xRange, yRange, ncat, agg: agg.agg, colors: agg.colors, backend: 'webgpu', gpu, data: agg.data }),
    { wire: /** @type {any} */ (agg).wire },
  );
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
  } else {
    a = Math.min(1, sa + da);
    if (a === 0) return 0;
    const factor = Math.min(sa, 1 - da);
    r = (factor * sr + dr * da) / a;
    g = (factor * sg + dg * da) / a;
    b = (factor * sb + db * da) / a;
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
  const isFloat = data instanceof Float32Array || data instanceof Float64Array;
  const mask = spreadMask(px, shape);
  const w = 2 * px + 1;
  const out = new data.constructor(data.length);
  if (isFloat) out.fill(NaN);
  for (let k = 0; k < layers; k++) {
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const el = data[(y * width + x) * layers + k];
        if (isFloat ? el !== el : el === 0) continue;
        for (let i = 0; i < w; i++) {
          const yy = y + i - px;
          if (yy < 0 || yy >= height) continue;
          for (let j = 0; j < w; j++) {
            const xx = x + j - px;
            if (xx < 0 || xx >= width || !mask[i * w + j]) continue;
            const o = (yy * width + xx) * layers + k;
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
