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

/** @param {boolean} toF32 @param {number} v */
const roundIf = (toF32, v) => (toF32 ? Math.fround(v) : v);

/**
 * NumPy's pairwise summation over `arr[start..end)`, accumulating in float32 when `f32`, so
 * bucket means match `ndarray.mean()` (and `datashader-core`'s `pairwise_sum`) bit for bit.
 * @param {ArrayLike<number>} arr
 * @param {number} start
 * @param {number} end
 * @param {boolean} f32
 * @returns {number}
 */
function pairwiseSum(arr, start, end, f32) {
  const n = end - start;
  if (n < 8) {
    let res = -0;
    for (let i = start; i < end; i++) res = roundIf(f32, res + arr[i]);
    return res;
  }
  if (n <= 128) {
    const r = [arr[start], arr[start + 1], arr[start + 2], arr[start + 3], arr[start + 4], arr[start + 5], arr[start + 6], arr[start + 7]];
    const blocks = start + n - (n % 8);
    let i = start + 8;
    for (; i < blocks; i += 8) {
      for (let j = 0; j < 8; j++) r[j] = roundIf(f32, r[j] + arr[i + j]);
    }
    const add = (a, b) => roundIf(f32, a + b);
    let res = add(add(add(r[0], r[1]), add(r[2], r[3])), add(add(r[4], r[5]), add(r[6], r[7])));
    for (; i < end; i++) res = add(res, arr[i]);
    return res;
  }
  let n2 = Math.floor(n / 2);
  n2 -= n2 % 8;
  return roundIf(f32, pairwiseSum(arr, start, start + n2, f32) + pairwiseSum(arr, start + n2, end, f32));
}

/**
 * LTTB reproducing HoloViews' NumPy `_lttb` (see `lttb_numpy` in datashader-core): `np.arange`
 * bucket offsets, pairwise-summed means and float32 intermediates where NumPy computes in
 * float32.
 * @returns {number[] | null}
 */
function lttbNumpy(x, y, base, len, nOut) {
  const x32 = x instanceof Float32Array;
  const y32 = y instanceof Float32Array;
  const p32 = x32 && y32;
  const blockSize = (len - 2) / (nOut - 2);
  const delta = 1 + blockSize - 1;
  const offset = (i) => Math.min(len - 1, Math.floor(1 + i * delta));
  const xAt = (i) => (x != null ? x[base + i] : i);

  const out = new Array(nOut);
  out[0] = base;
  let prevX = xAt(0);
  let prevY = y[base];
  for (let i = 0; i < nOut - 2; i++) {
    const o0 = offset(i);
    const o1 = offset(i + 1);
    let nextX;
    let nextY;
    if (i + 3 < nOut) {
      const o2 = offset(i + 2);
      const sumY = pairwiseSum(y, base + o1, base + o2, y32);
      if (sumY !== sumY && hasAnyNaN(y, base + o1, base + o2)) return null;
      nextY = roundIf(y32, sumY / (o2 - o1));
      nextX = x == null ? 0.5 * (o1 + o2 - 1) : roundIf(x32, pairwiseSum(x, base + o1, base + o2, x32) / (o2 - o1));
    } else {
      if (o1 + 1 < len && hasAnyNaN(y, base + o1, base + len - 1)) return null;
      nextX = xAt(len - 1);
      nextY = y[base + len - 1];
    }
    const dy = roundIf(y32, prevY - nextY);
    const dx = roundIf(x32, nextX - prevX);
    const c = roundIf(p32, roundIf(p32, prevX * nextY) - roundIf(p32, nextX * prevY));
    let best = o0;
    let bestArea = -1;
    for (let j = o0; j < o1; j++) {
      const yb = y[base + j];
      if (yb !== yb) return null;
      const area = Math.abs(roundIf(p32, roundIf(p32, roundIf(p32, xAt(j) * dy) + roundIf(p32, yb * dx)) + c));
      if (area !== area) {
        // NumPy's argmax returns the first NaN (from inf - inf); later NaN y still bails out.
        for (let k = j + 1; k < o1; k++) if (y[base + k] !== y[base + k]) return null;
        best = j;
        break;
      }
      if (area > bestArea) {
        bestArea = area;
        best = j;
      }
    }
    prevX = xAt(best);
    prevY = y[base + best];
    out[i + 1] = base + best;
  }
  out[nOut - 1] = base + len - 1;
  return out;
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
  if (!midAvgX) return lttbNumpy(x, y, base, len, nOut);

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

    const avgNextX = x == null ? 0.5 * (o1 + o2 - 1) : 0.5 * (x[base + o1] + x[base + o2 - 1]);

    // tsdownsample's form, relative to the previous pick: the expanded
    // `x * dy + y * dx + c` cancels badly for epoch-scale x.
    const d1 = prevX - avgNextX;
    const d2 = avgNextY - prevY;
    let best = o0;
    let bestArea = -1;
    for (let j = o0; j < o1; j++) {
      const yb = y[base + j];
      if (yb !== yb) return null;
      const xb = xAt(j);
      const area = Math.abs(d1 * (yb - prevY) - (prevX - xb) * d2);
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
  if (o1 + 1 < len) {
    const sumY = sumF64(y, base + o1, base + len);
    if (sumY !== sumY && hasAnyNaN(y, base + o1, base + len)) return null;
    lastY = sumY / (len - o1);
    lastX = x == null ? 0.5 * (o1 + len - 1) : 0.5 * (x[base + o1] + x[base + len - 1]);
  }
  const d1 = prevX - lastX;
  const d2 = lastY - prevY;
  let best = o0;
  let bestArea = -1;
  for (let j = o0; j < o1; j++) {
    const yb = y[base + j];
    if (yb !== yb) return null;
    const xb = xAt(j);
    const area = Math.abs(d1 * (yb - prevY) - (prevX - xb) * d2);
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
  const kept = selectRuns(runs, nOut);
  if (kept.length === 1) {
    const [rs, re] = kept[0];
    return runClean(algorithm, x, y, base + rs, re - rs, nOut, minmaxRatio, f32X);
  }
  return allocateRuns(algorithm, x, y, base, kept, nOut, minmaxRatio, f32X);
}

/**
 * Port of `select_runs` in datashader-core: keep every run when each can have `min(len, 2)`
 * points plus a NaN break between runs; otherwise drop single-sample runs (a line cannot draw
 * them) and keep evenly spaced multi-sample runs at two points each.
 * @param {[number, number][]} runs
 * @param {number} nOut
 */
function selectRuns(runs, nOut) {
  const k = runs.length;
  let minCost = k - 1;
  for (const [rs, re] of runs) minCost += Math.min(re - rs, 2);
  if (minCost <= nOut) return runs;
  const multi = runs.filter(([rs, re]) => re - rs >= 2);
  if (multi.length === 0) return evenlySpaced(runs, Math.ceil(nOut / 2));
  if (3 * multi.length - 1 <= nOut) return multi;
  return evenlySpaced(multi, Math.max(1, Math.floor((nOut + 1) / 3)));
}

/**
 * @param {[number, number][]} runs
 * @param {number} m
 */
function evenlySpaced(runs, m) {
  const k = runs.length;
  if (m >= k) return runs;
  const useBig = (m - 1) * (k - 1) > Number.MAX_SAFE_INTEGER;
  const out = [];
  for (let j = 0; j < m; j++) {
    const idx =
      m === 1
        ? 0
        : useBig
          ? Number((BigInt(j) * BigInt(k - 1)) / BigInt(m - 1))
          : Math.floor((j * (k - 1)) / (m - 1));
    out.push(runs[idx]);
  }
  return out;
}

/**
 * Largest-remainder budget split across kept runs, with one NaN break between runs.
 * @param {[number, number][]} runs
 */
function allocateRuns(algorithm, x, y, base, runs, nOut, minmaxRatio, f32X) {
  const k = runs.length;
  const finiteBudget = nOut - (k - 1);
  let totalFinite = 0;
  for (const [rs, re] of runs) totalFinite += re - rs;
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
    alloc[idx] = Math.min(runs[idx][1] - runs[idx][0], 2);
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
  const f32X = x instanceof Float32Array;
  const fast = runClean(algorithm, x, y, start, len, nOut, minmaxRatio, f32X);
  const indices = fast ?? downsampleWithGaps(algorithm, x, y, start, len, nOut, minmaxRatio, f32X);
  return Uint32Array.from(indices);
}

/**
 * Prepare typed arrays for WASM / worker dispatch. Each array keeps float32 when it is a
 * Float32Array and is otherwise converted to Float64Array, so bin edges and LTTB arithmetic
 * follow each array's own precision on every backend. With implicit `x`, `xF32` follows `y`.
 * @param {ArrayLike<number> | null | undefined} x
 * @param {ArrayLike<number>} y
 */
export function prepareTypedArrays(x, y) {
  const yF32 = y instanceof Float32Array;
  const xF32 = x == null ? yF32 : x instanceof Float32Array;
  /** @param {ArrayLike<number>} a */
  const typed = (a) => (a instanceof Float32Array || a instanceof Float64Array ? a : Float64Array.from(a));
  return { xF32, yF32, x: x == null ? null : typed(x), y: typed(y) };
}

/**
 * Name of the datashader-wasm export for the given precisions.
 * @param {boolean} xF32
 * @param {boolean} yF32
 */
export function wasmDownsampleName(xF32, yF32) {
  if (xF32 === yF32) return xF32 ? 'downsampleF32' : 'downsampleF64';
  return xF32 ? 'downsampleX32Y64' : 'downsampleX64Y32';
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

  const prepared = prepareTypedArrays(x, y);
  const wasmName = wasmDownsampleName(prepared.xF32, prepared.yF32);
  const runWasm = (mod) => {
    const xMin = xRange ? xRange[0] : undefined;
    const xMax = xRange ? xRange[1] : undefined;
    const { x: xt, y: yt } = prepared;
    return mod[wasmName](algorithm, xt ?? undefined, yt, nOut, xMin, xMax, neighbors, minmaxRatio);
  };

  // The CPU paths take the prepared arrays too, so holes in sparse arrays read as NaN gaps
  // the same way on every backend.
  if (backend === 'cpu') {
    return downsampleCpu(prepared.x, prepared.y, nOut, opts);
  }
  if (backend === 'wasm') {
    const b = await getBackend('wasm', true);
    if (!b?.module?.[wasmName]) throw new Error("backend 'wasm' is not available");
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
      if (b?.module?.[wasmName]) return runWasm(b.module);
    }
  }
  return downsampleCpu(prepared.x, prepared.y, nOut, opts);
}
