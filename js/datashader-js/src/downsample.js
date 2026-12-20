// 1D time-series downsampling (LTTB, MinMax, M4, MinMaxLTTB) across WASM, worker and JS CPU
// backends. No WebGPU backend: an O(n) scan is memory-bandwidth bound and faster on CPU/WASM.

/**
 * @typedef {'lttb' | 'minmax' | 'm4' | 'minmax-lttb'} DownsampleAlgorithm
 */

/**
 * @typedef {'auto' | 'worker' | 'wasm' | 'cpu'} DownsampleBackend
 */

/**
 * @typedef {object} DownsampleOptions
 * @property {DownsampleAlgorithm} [algorithm='lttb']
 * @property {[number, number] | null} [xRange=null] Optional visible `[xMin, xMax]` window
 *   found by binary search on ascending `x` (or implicit `0..n`).
 * @property {boolean} [neighbors=true] Include one sample immediately outside each end of
 *   `xRange` so the rendered line crosses the plot edges.
 * @property {number} [minmaxRatio=4] Candidate multiplier for `'minmax-lttb'`.
 * @property {DownsampleBackend} [backend='auto']
 */

const ALGORITHMS = new Set(['lttb', 'minmax', 'm4', 'minmax-lttb', 'minmax_lttb']);
const BACKENDS = new Set(['auto', 'worker', 'wasm', 'cpu']);
const MAX_U32 = 0xffffffff;

/**
 * Normalize algorithm alias and validate common options consistently across all backends.
 * @param {ArrayLike<number> | null | undefined} x
 * @param {ArrayLike<number>} y
 * @param {number} nOut
 * @param {DownsampleOptions} options
 */
function validateArgs(x, y, nOut, options) {
  const { algorithm = 'lttb', xRange = null, neighbors = true, minmaxRatio = 4, backend = 'auto' } = options;
  if (!ALGORITHMS.has(algorithm)) {
    throw new Error(`unknown downsampling algorithm '${algorithm}', expected lttb, minmax, m4 or minmax-lttb`);
  }
  const alg = algorithm === 'minmax_lttb' ? 'minmax-lttb' : algorithm;
  if (!BACKENDS.has(backend)) {
    throw new Error(`unknown downsample backend '${backend}', expected auto, worker, wasm or cpu`);
  }
  if (!Number.isInteger(nOut) || nOut <= 0 || nOut > MAX_U32) {
    throw new RangeError(`nOut must be an integer between 1 and ${MAX_U32}, got ${nOut}`);
  }
  if (!Number.isInteger(minmaxRatio) || minmaxRatio <= 0 || minmaxRatio > MAX_U32) {
    throw new RangeError(`minmaxRatio must be an integer between 1 and ${MAX_U32}, got ${minmaxRatio}`);
  }
  if (x != null && x.length !== y.length) {
    throw new RangeError(`y has length ${y.length}, expected ${x.length}`);
  }
  /** @type {[number, number] | null} */
  let xr = null;
  if (xRange != null) {
    if (!Array.isArray(xRange) || xRange.length !== 2) {
      throw new RangeError('xRange must be a [lo, hi] pair');
    }
    const [lo, hi] = xRange;
    if (!(Number.isFinite(lo) && Number.isFinite(hi) && lo <= hi)) {
      throw new RangeError(`invalid range (${lo}, ${hi}): must be finite with lo <= hi`);
    }
    xr = [lo, hi];
  }
  return { algorithm: alg, xRange: xr, neighbors: Boolean(neighbors), minmaxRatio, backend };
}

/**
 * Check that `x[start..end)` has no NaNs and is non-decreasing.
 * @param {ArrayLike<number>} x
 * @param {number} start
 * @param {number} end
 */
function checkSorted(x, start, end) {
  if (end <= start) return;
  let prev = x[start];
  if (prev !== prev) throw new Error('x must be sorted in ascending order without NaN');
  for (let i = start + 1; i < end; i++) {
    const v = x[i];
    if (!(prev <= v)) throw new Error('x must be sorted in ascending order without NaN');
    prev = v;
  }
}

/**
 * Binary search on a validated ascending `x`.
 * @param {ArrayLike<number>} x
 * @param {(v: number) => boolean} pred
 */
function partitionPoint(x, pred) {
  let lo = 0;
  let hi = x.length;
  while (lo < hi) {
    const mid = lo + ((hi - lo) >>> 1);
    if (pred(x[mid])) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * Resolve `[start, end)` row range, validating full sortedness of `x`.
 * @param {ArrayLike<number> | null | undefined} x
 * @param {number} len
 * @param {[number, number] | null} xRange
 * @param {boolean} neighbors
 * @returns {[number, number]}
 */
function resolveRange(x, len, xRange, neighbors) {
  if (len === 0) return [0, 0];
  if (x != null) checkSorted(x, 0, len);
  if (xRange == null) return [0, len];
  const [lo, hi] = xRange;
  if (x != null) {
    if (x[len - 1] < lo || x[0] > hi) return [0, 0];
    const left = partitionPoint(x, (v) => v < lo);
    const right = partitionPoint(x, (v) => v <= hi);
    const start = neighbors ? Math.max(0, left - 1) : left;
    const end = neighbors ? Math.min(len, right + 1) : right;
    return [start, end];
  }
  const last = len - 1;
  if (last < lo || 0 > hi) return [0, 0];
  const left = lo <= 0 ? 0 : Math.min(len, Math.ceil(lo));
  const right = hi >= last ? len : Math.min(len, Math.max(0, Math.floor(hi) + 1));
  const start = neighbors ? Math.max(0, left - 1) : left;
  const end = neighbors ? Math.min(len, right + 1) : right;
  return [start, end];
}

/**
 * First min and max indices in `y[s..e)`, or null if any NaN is found.
 * @param {ArrayLike<number>} y
 * @param {number} s
 * @param {number} e
 * @returns {[number, number] | null}
 */
function scanMinMax(y, s, e) {
  const first = y[s];
  if (first !== first) return null;
  let minVal = first;
  let maxVal = first;
  let minIdx = s;
  let maxIdx = s;
  for (let i = s + 1; i < e; i++) {
    const v = y[i];
    if (v !== v) return null;
    if (v < minVal) {
      minVal = v;
      minIdx = i;
    }
    if (v > maxVal) {
      maxVal = v;
      maxIdx = i;
    }
  }
  return [minIdx, maxIdx];
}

/** @param {ArrayLike<number>} y @param {number} s @param {number} e */
function hasAnyNaN(y, s, e) {
  for (let i = s; i < e; i++) {
    if (y[i] !== y[i]) return true;
  }
  return false;
}

/**
 * Equal-index bin splits `[start, end)` relative to `[base, base + len)`.
 * @param {number} base
 * @param {number} len
 * @param {number} nbBins
 * @returns {number[]} Flat pairs `[s0, e0, s1, e1, ...]`.
 */
function indexBins(base, len, nbBins) {
  if (nbBins <= 1) return [base, base + len];
  const step = (len - 1) / nbBins;
  const out = new Array(nbBins * 2);
  let start = 0;
  for (let b = 0; b < nbBins; b++) {
    const end = b + 1 === nbBins ? len : Math.min(len, Math.floor((b + 1) * step) + 1);
    out[2 * b] = base + start;
    out[2 * b + 1] = base + end;
    start = end;
  }
  return out;
}

/**
 * Equal-width x bin splits `[start, end)` relative to `[base, base + len)`, reproducing
 * tsdownsample's sequential binning (see `x_bins` in datashader-core) except that the last
 * bin always runs to the end of the slice.
 * @param {ArrayLike<number> | null | undefined} x
 * @param {number} base
 * @param {number} len
 * @param {number} nbBins
 * @param {boolean} f32X
 * @returns {number[]}
 */
function xBins(x, base, len, nbBins, f32X) {
  if (x == null || nbBins <= 1 || len === 0) return indexBins(base, len, nbBins);
  const x0 = x[base];
  const x1 = x[base + len - 1];
  const span = x1 - x0;
  if (!(span > 0 && Number.isFinite(span))) return indexBins(base, len, nbBins);
  const step = x1 / nbBins - x0 / nbBins;
  const out = new Array(nbBins * 2);
  let start = base;
  const limit = base + len;
  for (let b = 0; b < nbBins; b++) {
    out[2 * b] = start;
    if (b + 1 === nbBins) {
      out[2 * b + 1] = limit;
      break;
    }
    const half = (b + 1) / 2;
    const raw = x0 + step * half + step * half + 1e-12;
    const sv = f32X ? Math.fround(raw) : raw;
    if (start >= limit || x[start] >= sv) {
      out[2 * b + 1] = start;
      continue;
    }
    let lo = start;
    let hi = limit - 1;
    while (lo < hi) {
      const mid = lo + ((hi - lo) >>> 1);
      if (x[mid] < sv) lo = mid + 1;
      else hi = mid;
    }
    const end = x[lo] <= sv ? lo + 1 : lo;
    out[2 * b + 1] = end;
    start = end;
  }
  return out;
}

/** @returns {number[] | null} */
function minmaxNoNaN(x, y, base, len, nOut, f32X) {
  if (len === 0) return [];
  if (nOut >= len) {
    const out = new Array(len);
    for (let i = 0; i < len; i++) out[i] = base + i;
    return out;
  }
  if (nOut === 1) return hasAnyNaN(y, base, base + len) ? null : [base];
  const bins = xBins(x, base, len, Math.floor(nOut / 2), f32X);
  const out = [];
  for (let i = 0; i < bins.length; i += 2) {
    const s = bins[i];
    const e = bins[i + 1];
    const m = e - s;
    if (m === 0) continue;
    if (m <= 2) {
      if (hasAnyNaN(y, s, e)) return null;
      for (let j = s; j < e; j++) out.push(j);
    } else {
      const mm = scanMinMax(y, s, e);
      if (mm === null) return null;
      const [lo, hi] = mm;
      if (lo <= hi) out.push(lo, hi);
      else out.push(hi, lo);
    }
  }
  return out;
}

/** @returns {number[] | null} */
function m4NoNaN(x, y, base, len, nOut, f32X) {
  if (len === 0) return [];
  if (nOut >= len) {
    const out = new Array(len);
    for (let i = 0; i < len; i++) out[i] = base + i;
    return out;
  }
  if (nOut < 4) {
    if (nOut === 1) return hasAnyNaN(y, base, base + len) ? null : [base];
    if (nOut === 2) return hasAnyNaN(y, base, base + len) ? null : [base, base + len - 1];
    return lttbNoNaN(x, y, base, len, 3, false);
  }
  const bins = xBins(x, base, len, Math.floor(nOut / 4), f32X);
  const out = [];
  for (let i = 0; i < bins.length; i += 2) {
    const s = bins[i];
    const e = bins[i + 1];
    const m = e - s;
    if (m === 0) continue;
    if (m <= 4) {
      if (hasAnyNaN(y, s, e)) return null;
      for (let j = s; j < e; j++) out.push(j);
    } else {
      const mm = scanMinMax(y, s, e);
      if (mm === null) return null;
      const [lo, hi] = mm;
      if (lo <= hi) out.push(s, lo, hi, e - 1);
      else out.push(s, hi, lo, e - 1);
    }
  }
  return out;
}

/**
 * 4-lane summation matching `datashader-core`'s `sum_f64` reduction order bit for bit.
 * @param {ArrayLike<number>} arr
 * @param {number} start
 * @param {number} end
 */
function sumF64(arr, start, end) {
  let s0 = 0;
  let s1 = 0;
  let s2 = 0;
  let s3 = 0;
  let i = start;
  const limit = end - 3;
  for (; i < limit; i += 4) {
    s0 += arr[i];
    s1 += arr[i + 1];
    s2 += arr[i + 2];
    s3 += arr[i + 3];
  }
  let tail = 0;
  for (; i < end; i++) tail += arr[i];
  return (s0 + s1) + (s2 + s3) + tail;
}

/** @returns {number[] | null} */
function lttbNoNaN(x, y, base, len, nOut, midAvgX) {
  if (len === 0) return [];
  if (nOut >= len) {
    const out = new Array(len);
    for (let i = 0; i < len; i++) out[i] = base + i;
    return out;
  }
  if (nOut === 1) return hasAnyNaN(y, base, base + len) ? null : [base];
  if (nOut === 2) return hasAnyNaN(y, base, base + len) ? null : [base, base + len - 1];

  const yFirst = y[base];
  const yLast = y[base + len - 1];
  if (yFirst !== yFirst || yLast !== yLast) return null;

  const blockSize = (len - 2) / (nOut - 2);
  const offset = (i) => Math.min(len - 1, Math.floor(1 + i * blockSize));
  const xAt = (i) => (x != null ? x[base + i] : i);

  const out = new Array(nOut);
  out[0] = base;
  let prevX = xAt(0);
  let prevY = yFirst;

  for (let i = 0; i < nOut - 3; i++) {
    const o0 = offset(i);
    const o1 = offset(i + 1);
    const o2 = offset(i + 2);
    const nextLen = o2 - o1;
    const sumY = sumF64(y, base + o1, base + o2);
    if (sumY !== sumY && hasAnyNaN(y, base + o1, base + o2)) return null;
    const avgNextY = sumY / nextLen;

    let avgNextX;
    if (x == null) {
      avgNextX = 0.5 * (o1 + o2 - 1);
    } else if (midAvgX) {
      avgNextX = 0.5 * (x[base + o1] + x[base + o2 - 1]);
    } else {
      avgNextX = sumF64(x, base + o1, base + o2) / nextLen;
    }

    const dy = prevY - avgNextY;
    const dx = avgNextX - prevX;
    const c = prevX * avgNextY - avgNextX * prevY;
    let best = o0;
    let bestArea = -1;
    for (let j = o0; j < o1; j++) {
      const yb = y[base + j];
      if (yb !== yb) return null;
      const xb = xAt(j);
      const area = Math.abs(xb * dy + yb * dx + c);
      if (area > bestArea) {
        bestArea = area;
        best = j;
      }
    }
    prevX = xAt(best);
    prevY = y[base + best];
    out[i + 1] = base + best;
  }

  const o0 = offset(nOut - 3);
  const o1 = offset(nOut - 2);
  let lastX = xAt(len - 1);
  let lastY = yLast;
  if (midAvgX && o1 + 1 < len) {
    const sumY = sumF64(y, base + o1, base + len);
    if (sumY !== sumY && hasAnyNaN(y, base + o1, base + len)) return null;
    lastY = sumY / (len - o1);
    lastX = x == null ? 0.5 * (o1 + len - 1) : 0.5 * (x[base + o1] + x[base + len - 1]);
  } else if (o1 + 1 < len && hasAnyNaN(y, base + o1, base + len - 1)) {
    return null;
  }
  const dy = prevY - lastY;
  const dx = lastX - prevX;
  const c = prevX * lastY - lastX * prevY;
  let best = o0;
  let bestArea = -1;
  for (let j = o0; j < o1; j++) {
    const yb = y[base + j];
    if (yb !== yb) return null;
    const xb = xAt(j);
    const area = Math.abs(xb * dy + yb * dx + c);
    if (area > bestArea) {
      bestArea = area;
      best = j;
    }
  }
  out[nOut - 2] = base + best;
  out[nOut - 1] = base + len - 1;
  return out;
}

/** @returns {number[] | null} */
function minmaxLttbNoNaN(x, y, base, len, nOut, minmaxRatio, f32X) {
  if (len === 0) return [];
  if (nOut >= len) {
    const out = new Array(len);
    for (let i = 0; i < len; i++) out[i] = base + i;
    return out;
  }
  if (nOut < 3 || minmaxRatio <= 1 || len < nOut * (minmaxRatio + 1)) {
    return lttbNoNaN(x, y, base, len, nOut, true);
  }
  if (y[base] !== y[base] || y[base + len - 1] !== y[base + len - 1]) return null;

  const mmOut = (nOut * minmaxRatio) & ~1;
  const inner = minmaxNoNaN(x, y, base + 1, len - 2, mmOut, f32X);
  if (inner === null) return null;

  const m = inner.length + 2;
  const cand = new Uint32Array(m);
  cand[0] = base;
  for (let i = 0; i < inner.length; i++) cand[i + 1] = inner[i];
  cand[m - 1] = base + len - 1;

  const cx = new Float64Array(m);
  const cy = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    const idx = cand[i];
    cx[i] = x != null ? x[idx] : idx - base;
    cy[i] = y[idx];
  }
  const picked = lttbNoNaN(cx, cy, 0, m, nOut, true);
  if (picked === null) return null;
  const out = new Array(picked.length);
  for (let i = 0; i < picked.length; i++) out[i] = cand[picked[i]];
  return out;
}

function runClean(algorithm, x, y, base, len, nOut, minmaxRatio, f32X) {
  let res;
  if (algorithm === 'lttb') res = lttbNoNaN(x, y, base, len, nOut, false);
  else if (algorithm === 'minmax') res = minmaxNoNaN(x, y, base, len, nOut, f32X);
  else if (algorithm === 'm4') res = m4NoNaN(x, y, base, len, nOut, f32X);
  else res = minmaxLttbNoNaN(x, y, base, len, nOut, minmaxRatio, f32X);
  return res;
}

function downsampleWithGaps(algorithm, x, y, base, len, nOut, minmaxRatio, f32X) {
  /** @type {[number, number][]} */
  const runs = [];
  let i = 0;
  while (i < len) {
    while (i < len && y[base + i] !== y[base + i]) i++;
    const start = i;
    while (i < len && y[base + i] === y[base + i]) i++;
    if (start < i) runs.push([start, i]);
  }
  if (runs.length === 0) return [];
  if (runs.length === 1) {
    const [rs, re] = runs[0];
    return runClean(algorithm, x, y, base + rs, re - rs, nOut, minmaxRatio, f32X);
  }
  const k = runs.length;
  const gaps = k - 1;
  if (2 * k - 1 > nOut) {
    const maxRuns = Math.ceil(nOut / 2);
    const out = [];
    let prevIdx = 0;
    const useBig = (maxRuns - 1) * (k - 1) > Number.MAX_SAFE_INTEGER;
    for (let j = 0; j < maxRuns; j++) {
      const idx =
        maxRuns === 1
          ? 0
          : useBig
            ? Number((BigInt(j) * BigInt(k - 1)) / BigInt(maxRuns - 1))
            : Math.floor((j * (k - 1)) / (maxRuns - 1));
      if (j > 0) {
        out.push(base + runs[prevIdx][1]);
      }
      out.push(base + runs[idx][0]);
      prevIdx = idx;
    }
    return out;
  }

  const finiteBudget = nOut - gaps;
  let totalFinite = 0;
  let minTwoSum = 0;
  for (const [rs, re] of runs) {
    const rl = re - rs;
    totalFinite += rl;
    minTwoSum += Math.min(rl, 2);
  }
  if (finiteBudget >= totalFinite) {
    const out = [];
    for (let idx = 0; idx < k; idx++) {
      if (idx > 0) out.push(base + runs[idx - 1][1]);
      for (let j = runs[idx][0]; j < runs[idx][1]; j++) out.push(base + j);
    }
    return out;
  }

  const alloc = new Array(k);
  let used = 0;
  for (let idx = 0; idx < k; idx++) {
    const rl = runs[idx][1] - runs[idx][0];
    alloc[idx] = minTwoSum <= finiteBudget ? Math.min(rl, 2) : 1;
    used += alloc[idx];
  }
  const remBudget = finiteBudget - used;
  const caps = new Array(k);
  let totalCap = 0;
  for (let idx = 0; idx < k; idx++) {
    caps[idx] = runs[idx][1] - runs[idx][0] - alloc[idx];
    totalCap += caps[idx];
  }
  if (remBudget > 0 && totalCap > 0) {
    /** @type {[number, number][]} */
    const fracs = [];
    let added = 0;
    for (let idx = 0; idx < k; idx++) {
      const cap = caps[idx];
      if (cap === 0) continue;
      const exact = (remBudget * cap) / totalCap;
      const whole = Math.min(cap, Math.floor(exact));
      alloc[idx] += whole;
      added += whole;
      if (whole < cap) fracs.push([idx, remBudget * cap - whole * totalCap]);
    }
    let leftover = remBudget - added;
    fracs.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
    for (const [idx] of fracs) {
      if (leftover === 0) break;
      if (alloc[idx] < runs[idx][1] - runs[idx][0]) {
        alloc[idx]++;
        leftover--;
      }
    }
  }

  const out = [];
  for (let idx = 0; idx < k; idx++) {
    if (idx > 0) out.push(base + runs[idx - 1][1]);
    const [rs, re] = runs[idx];
    const part = runClean(algorithm, x, y, base + rs, re - rs, alloc[idx], minmaxRatio, f32X);
    for (let j = 0; j < part.length; j++) out.push(part[j]);
  }
  return out;
}

/**
 * Pure JS CPU implementation of 1D downsampling, matching `datashader-core` index for index.
 * @param {ArrayLike<number> | null | undefined} x
 * @param {ArrayLike<number>} y
 * @param {number} nOut
 * @param {{algorithm: DownsampleAlgorithm, xRange: [number, number] | null, neighbors: boolean, minmaxRatio: number}} opts
 * @returns {Uint32Array}
 */
export function downsampleCpu(x, y, nOut, { algorithm, xRange, neighbors, minmaxRatio }) {
  const [start, end] = resolveRange(x, y.length, xRange, neighbors);
  const len = end - start;
  if (len === 0) return new Uint32Array(0);
  if (nOut >= len) {
    const out = new Uint32Array(len);
    for (let i = 0; i < len; i++) out[i] = start + i;
    return out;
  }
  const f32X = x instanceof Float32Array && y instanceof Float32Array;
  const fast = runClean(algorithm, x, y, start, len, nOut, minmaxRatio, f32X);
  const indices = fast ?? downsampleWithGaps(algorithm, x, y, start, len, nOut, minmaxRatio, f32X);
  return Uint32Array.from(indices);
}

/**
 * Prepare typed arrays for WASM / worker dispatch: keep float32 when both inputs are Float32Array,
 * otherwise convert to Float64Array.
 * @param {ArrayLike<number> | null | undefined} x
 * @param {ArrayLike<number>} y
 */
export function prepareTypedArrays(x, y) {
  const useF32 = y instanceof Float32Array && (x == null || x instanceof Float32Array);
  if (useF32) {
    return {
      f32: true,
      x: x == null ? null : /** @type {Float32Array} */ (x),
      y: /** @type {Float32Array} */ (y),
    };
  }
  return {
    f32: false,
    x: x == null ? null : x instanceof Float64Array ? x : Float64Array.from(x),
    y: y instanceof Float64Array ? y : Float64Array.from(y),
  };
}

/**
 * Dispatch `downsample` to the selected backend (`'auto'`, `'worker'`, `'wasm'`, or `'cpu'`).
 * @param {ArrayLike<number> | null | undefined} x
 * @param {ArrayLike<number>} y
 * @param {number} nOut
 * @param {DownsampleOptions} options
 * @param {(name: string, explicit: boolean) => Promise<any>} getBackend
 * @param {() => string[]} getAutoOrder
 * @returns {Promise<Uint32Array>}
 */
export async function downsampleBackend(x, y, nOut, options, getBackend, getAutoOrder) {
  const opts = validateArgs(x, y, nOut, options);
  const { algorithm, xRange, neighbors, minmaxRatio, backend } = opts;

  const runWasm = (mod) => {
    const { f32, x: xt, y: yt } = prepareTypedArrays(x, y);
    const xMin = xRange ? xRange[0] : undefined;
    const xMax = xRange ? xRange[1] : undefined;
    return f32
      ? mod.downsampleF32(algorithm, xt ?? undefined, yt, nOut, xMin, xMax, neighbors, minmaxRatio)
      : mod.downsampleF64(algorithm, xt ?? undefined, yt, nOut, xMin, xMax, neighbors, minmaxRatio);
  };

  if (backend === 'cpu') {
    return downsampleCpu(x, y, nOut, opts);
  }
  if (backend === 'wasm') {
    const b = await getBackend('wasm', true);
    if (!b?.module?.downsampleF64) throw new Error("backend 'wasm' is not available");
    return runWasm(b.module);
  }
  if (backend === 'worker') {
    const b = await getBackend('worker', true);
    if (!b?.downsample) throw new Error("backend 'worker' is not available");
    return b.downsample(algorithm, x, y, nOut, { xRange, neighbors, minmaxRatio });
  }

  // 'auto': try registered non-GPU backends in autoOrder (worker, wasm), then JS CPU.
  for (const name of getAutoOrder()) {
    if (name === 'worker') {
      const b = await getBackend('worker', false);
      if (b?.downsample) {
        return b.downsample(algorithm, x, y, nOut, { xRange, neighbors, minmaxRatio });
      }
    } else if (name === 'wasm') {
      const b = await getBackend('wasm', false);
      if (b?.module?.downsampleF64) return runWasm(b.module);
    }
  }
  return downsampleCpu(x, y, nOut, opts);
}
