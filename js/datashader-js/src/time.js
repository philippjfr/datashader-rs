// Timestamp columns and time windows, the JavaScript side of datashader-core's
// selection::time.
//
// A timestamp column is a BigInt64Array of counts of a unit ('s', 'ms', 'us' or 'ns') since the
// Unix epoch, with -2^63 (NaT) for a missing time. A window is half-open, [start, end), with
// either side open (null). Its bounds become bounds in the column's unit by rounding up, in
// BigInt arithmetic, so every backend selects exactly the rows datashader-core selects.

/** @typedef {'s' | 'ms' | 'us' | 'ns'} TimeUnit */
/**
 * A window bound: a `Date`, an ISO string (read by `Date.parse`, so to the millisecond), a
 * bigint count of the window's unit, or a number of the window's unit (a fractional number is
 * rounded to the nanosecond).
 * @typedef {Date | string | bigint | number | null | undefined} TimeBound
 */
/**
 * `[start, end]` bounds, or `{start, end, unit}` with the unit of numeric bounds
 * (default 'ms', the unit of `Date.getTime()` and of Bokeh's date sliders).
 * @typedef {[TimeBound, TimeBound] | {start?: TimeBound, end?: TimeBound, unit?: TimeUnit}} TimeWindow
 */

export const TIME_UNITS = Object.freeze(['s', 'ms', 'us', 'ns']);
/** The missing time, outside every window. */
export const NAT = -(2n ** 63n);
const I64_MAX = 2n ** 63n - 1n;
const NS = { s: 1_000_000_000n, ms: 1_000_000n, us: 1_000n, ns: 1n };

/** @param {string} unit @returns {TimeUnit} */
export function checkTimeUnit(unit) {
  if (!(unit in NS)) throw new RangeError(`unknown time unit ${JSON.stringify(unit)}, expected one of s, ms, us, ns`);
  return /** @type {TimeUnit} */ (unit);
}

/** ceil(a / b) for b > 0. @param {bigint} a @param {bigint} b */
function ceilDiv(a, b) {
  const q = a / b;
  return a % b !== 0n && a > 0n ? q + 1n : q;
}

/**
 * The instant `t` (a count of `from`) as a count of `to`, rounded up.
 * @param {bigint} t
 * @param {TimeUnit} from
 * @param {TimeUnit} to
 */
export function ceilTo(t, from, to) {
  const f = NS[from];
  const c = NS[to];
  return f >= c ? t * (f / c) : ceilDiv(t, c / f);
}

/**
 * A column as a BigInt64Array of counts of `unit`: a BigInt64Array as is, or numbers (or
 * `Date`s) converted. Numbers are counts of `unit` and are floored to whole units, which keeps
 * every window whose bounds are whole units exact (Bokeh sends datetimes as float
 * milliseconds). NaN, null and non-finite values are missing.
 * @param {BigInt64Array | ArrayLike<number | Date | null>} times
 * @param {TimeUnit} [unit='ms']
 * @returns {BigInt64Array}
 */
export function toTimes(times, unit = 'ms') {
  checkTimeUnit(unit);
  if (times instanceof BigInt64Array) return times;
  const n = times.length;
  const out = new BigInt64Array(n);
  // The two 32-bit words of each value, little-endian: a BigInt per row would cost ~10x.
  const words = new Uint32Array(out.buffer);
  for (let i = 0; i < n; i++) {
    let v = times[i];
    if (v instanceof Date) {
      const ms = v.getTime();
      v = !Number.isFinite(ms) ? NaN : unit === 's' ? ms / 1000 : ms * Number(NS.ms / NS[unit]);
    }
    const f = Math.floor(/** @type {number} */ (v));
    if (v === null || !Number.isFinite(f)) {
      out[i] = NAT;
    } else if (Math.abs(f) <= Number.MAX_SAFE_INTEGER) {
      const hi = Math.floor(f / 4294967296);
      words[2 * i] = f - hi * 4294967296;
      words[2 * i + 1] = hi;
    } else {
      // Past 2^53 a float is already an integer; clamp what int64 cannot hold.
      const b = BigInt(f);
      out[i] = b > I64_MAX ? I64_MAX : b <= NAT ? NAT + 1n : b;
    }
  }
  return out;
}

/**
 * A bound as `{value, unit}`, null for an open side.
 * @param {TimeBound} v
 * @param {TimeUnit} unit Unit of bigint and number bounds.
 * @returns {{value: bigint, unit: TimeUnit} | null}
 */
export function toInstant(v, unit = 'ms') {
  checkTimeUnit(unit);
  if (v === null || v === undefined) return null;
  if (v instanceof Date || typeof v === 'string') {
    const ms = v instanceof Date ? v.getTime() : Date.parse(v);
    if (!Number.isFinite(ms)) throw new RangeError(`invalid time ${JSON.stringify(String(v))}`);
    return { value: BigInt(ms), unit: 'ms' };
  }
  if (typeof v === 'bigint') return { value: v, unit };
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new RangeError(`a window bound must be a finite time, got ${v}`);
  if (Number.isInteger(v)) return { value: BigInt(v), unit };
  // Split so a millisecond count near 2e12 keeps its sub-millisecond part.
  const whole = Math.floor(v);
  return { value: BigInt(whole) * NS[unit] + BigInt(Math.round((v - whole) * Number(NS[unit]))), unit: 'ns' };
}

/**
 * A window as bigint bounds in one unit (the finer of the two bounds'), exactly.
 * @param {TimeWindow} window
 * @returns {{start: bigint | null, end: bigint | null, unit: TimeUnit}}
 */
export function normalizeWindow(window) {
  let start;
  let end;
  let unit = 'ms';
  if (Array.isArray(window)) {
    if (window.length !== 2) throw new RangeError('a time window is [start, end]');
    [start, end] = window;
  } else if (window && typeof window === 'object') {
    ({ start, end } = window);
    unit = window.unit ?? 'ms';
  } else {
    throw new TypeError('a time window is [start, end] or {start, end, unit}');
  }
  const a = toInstant(start, /** @type {TimeUnit} */ (unit));
  const b = toInstant(end, /** @type {TimeUnit} */ (unit));
  const units = [a, b].filter((p) => p !== null).map((p) => p.unit);
  const common = units.length ? units.reduce((u, w) => (NS[w] < NS[u] ? w : u)) : checkTimeUnit(unit);
  const scale = (p) => (p === null ? null : p.value * (NS[p.unit] / NS[common]));
  return { start: scale(a), end: scale(b), unit: common };
}

/**
 * The inclusive bounds `[lo, hi]` of the values of a column in `unit` inside `window`, or
 * null when none can be. NaT and both ends of int64 are outside, as in datashader-core.
 * @param {TimeWindow} window
 * @param {TimeUnit} unit
 * @returns {[bigint, bigint] | null}
 */
export function windowBounds(window, unit) {
  checkTimeUnit(unit);
  const w = normalizeWindow(window);
  let lo = w.start === null ? NAT + 1n : ceilTo(w.start, w.unit, unit);
  let hi = w.end === null ? I64_MAX : ceilTo(w.end, w.unit, unit) - 1n;
  if (lo < NAT + 1n) lo = NAT + 1n;
  if (hi > I64_MAX) hi = I64_MAX;
  return lo <= hi ? [lo, hi] : null;
}

/**
 * The [low word, high word ^ 2^31] key of an int64, as window.wgsl compares them.
 * @param {bigint} v
 * @returns {[number, number]}
 */
export function timeKey(v) {
  const u = BigInt.asUintN(64, v);
  return [Number(u & 0xffffffffn), Number((u >> 32n) ^ 0x80000000n)];
}

/**
 * The low and high u32 words of `times[start..end)`: the two planes window.wgsl reads.
 * @param {BigInt64Array} times
 * @param {number} [start=0]
 * @param {number} [end=times.length]
 */
export function splitTimes(times, start = 0, end = times.length) {
  const words = new Uint32Array(times.buffer, times.byteOffset + start * 8, 2 * (end - start));
  const lo = new Uint32Array(end - start);
  const hi = new Uint32Array(end - start);
  // Little-endian: the low word first.
  for (let i = 0, j = 0; i < lo.length; i++, j += 2) {
    lo[i] = words[j];
    hi[i] = words[j + 1];
  }
  return { lo, hi };
}

/**
 * The first and last time of a column that is not NaT, or null.
 * @param {BigInt64Array} times
 * @returns {[bigint, bigint] | null}
 */
export function timeRange(times) {
  let lo = null;
  let hi = null;
  for (let i = 0; i < times.length; i++) {
    const v = times[i];
    if (v === NAT) continue;
    if (lo === null || v < lo) lo = v;
    if (hi === null || v > hi) hi = v;
  }
  return lo === null ? null : [lo, hi];
}

/**
 * A window as half-open bigint bounds `{start, end}` in a column's `unit` (undefined for an
 * open side), selecting the same rows as `window`, or null when it selects none. For hosts
 * whose window takes bounds in the column's unit, such as datashader-wasm's `selectTime`.
 * @param {TimeWindow} window
 * @param {TimeUnit} unit
 * @returns {{start: bigint, end: bigint | undefined} | null}
 */
export function columnWindow(window, unit) {
  const b = windowBounds(window, unit);
  if (b === null) return null;
  return { start: b[0], end: b[1] === I64_MAX ? undefined : b[1] + 1n };
}
