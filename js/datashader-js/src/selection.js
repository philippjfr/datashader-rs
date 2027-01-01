// Row selections as bitmasks, the JavaScript side of datashader-core's Selection.
//
// The words are a Uint32Array of 32-bit halves, low half first, so bit i is bit (i & 31) of
// words[i >> 5]: the same bytes as datashader-core's little-endian u64 words, a WebGPU
// `array<u32>` storage buffer and datashader-wasm's `Selection.words()`. The array length is
// always even (whole 64-bit words). Bits past `length` should stay zero; `words` is a public,
// writable array, so the methods that read bits clear them first. `encode()` writes
// the format of docs/selection-format.md, byte for byte as datashader-core does.

const MAX_LEN = 0xffffffff;
const CHUNK_BITS = 1 << 16;
const MAGIC = [0x44, 0x53, 0x45, 0x4c]; // "DSEL"
const VERSION = 1;
const HEADER = 16;
const EMPTY = 0;
const FULL = 1;
const ARRAY = 2;
const RUNS = 3;
const BITMAP = 4;

/** @param {number} w */
function popcount(w) {
  w -= (w >>> 1) & 0x55555555;
  w = (w & 0x33333333) + ((w >>> 2) & 0x33333333);
  return (((w + (w >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

/** @param {number} n @param {string} name */
function checkCount(n, name) {
  if (!Number.isInteger(n) || n < 0 || n > MAX_LEN) {
    throw new RangeError(`${name} must be an integer in [0, ${MAX_LEN}], got ${n}`);
  }
}

/** The number of Uint32 halves for `length` rows: whole 64-bit words. @param {number} length */
const halfWords = (length) => 2 * Math.ceil(length / 64);

/** Mask of the valid bits of 32-bit word `k` for `length` rows. @param {number} length @param {number} k */
function validMask(length, k) {
  const bits = length - k * 32;
  if (bits >= 32) return 0xffffffff;
  if (bits <= 0) return 0;
  return ((1 << bits) - 1) >>> 0;
}

/**
 * Clear bits at or past `length` in `words` (e.g. spare capacity rows holding NaN/-1 that some
 * predicates still pass).
 * @param {Uint32Array} words
 * @param {number} length
 */
export function clearTail(words, length) {
  for (let k = Math.floor(length / 32); k < words.length; k++) words[k] &= validMask(length, k);
}

/**
 * A set of rows `0..length` as a bitmask. Binary operations need selections of the same
 * length and modify the receiver in place, returning it.
 */
export class Selection {
  /**
   * No rows selected out of `length`.
   * @param {number} length
   */
  constructor(length) {
    checkCount(length, 'length');
    /** @type {number} */
    this.length = length;
    /** The bitmask as 32-bit halves of 64-bit words, low half first. @type {Uint32Array} */
    this.words = new Uint32Array(halfWords(length));
  }

  /** All `length` rows selected. @param {number} length */
  static full(length) {
    const s = new Selection(length);
    s.words.fill(0xffffffff);
    s.#clearTail();
    return s;
  }

  /**
   * The rows in `indices`, in any order.
   * @param {number} length
   * @param {ArrayLike<number>} indices
   */
  static fromIndices(length, indices) {
    const s = new Selection(length);
    for (let k = 0; k < indices.length; k++) s.set(indices[k]);
    return s;
  }

  /**
   * The rows whose flag is truthy.
   * @param {ArrayLike<unknown>} flags
   */
  static fromBools(flags) {
    const s = new Selection(flags.length);
    const w = s.words;
    for (let i = 0; i < flags.length; i++) if (flags[i]) w[i >>> 5] |= 1 << (i & 31);
    return s;
  }

  /**
   * Copies words laid out as `words` (from datashader-wasm's `Selection.words()`, a GPU
   * readback or another selection). Throws unless there are `2 * ceil(length / 64)` of them
   * with the bits past `length` clear.
   * @param {number} length
   * @param {ArrayLike<number>} words
   */
  static fromWords(length, words) {
    const s = new Selection(length);
    if (words.length !== s.words.length) {
      throw new RangeError(`${length} rows need ${s.words.length} 32-bit words, got ${words.length}`);
    }
    s.words.set(words);
    for (let k = Math.floor(length / 32); k < s.words.length; k++) {
      if (s.words[k] & ~validMask(length, k)) throw new RangeError('bits past the length are set');
    }
    return s;
  }

  #clearTail() {
    clearTail(this.words, this.length);
  }

  /** @param {number} i */
  #row(i) {
    if (!Number.isInteger(i) || i < 0 || i >= this.length) {
      throw new RangeError(`row ${i} is out of range for ${this.length} rows`);
    }
    return i;
  }

  /** @param {Selection} other */
  #same(other) {
    if (other.length !== this.length) {
      throw new RangeError(`selections of ${this.length} and ${other.length} rows cannot be combined`);
    }
    return other.words;
  }

  /** Whether row `i` is selected. @param {number} i */
  get(i) {
    this.#row(i);
    return ((this.words[i >>> 5] >>> (i & 31)) & 1) === 1;
  }

  /**
   * Selects (default) or deselects row `i`.
   * @param {number} i
   * @param {boolean} [selected=true]
   */
  set(i, selected = true) {
    this.#row(i);
    if (selected) this.words[i >>> 5] |= 1 << (i & 31);
    else this.words[i >>> 5] &= ~(1 << (i & 31));
    return this;
  }

  /**
   * Selects (default) or deselects the rows `start <= i < end`.
   * @param {number} start
   * @param {number} end
   * @param {boolean} [selected=true]
   */
  setRange(start, end, selected = true) {
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end > this.length) {
      throw new RangeError(`range ${start}..${end} is out of range for ${this.length} rows`);
    }
    if (start < end) setBits(this.words, start, end, selected);
    return this;
  }

  /** The number of selected rows. */
  count() {
    this.#clearTail();
    const w = this.words;
    let n = 0;
    for (let k = 0; k < w.length; k++) n += popcount(w[k]);
    return n;
  }

  any() {
    this.#clearTail();
    return this.words.some((w) => w !== 0);
  }

  none() {
    return !this.any();
  }

  /** Keeps only the rows also in `other`. @param {Selection} other */
  and(other) {
    const o = this.#same(other);
    const w = this.words;
    for (let k = 0; k < w.length; k++) w[k] &= o[k];
    return this;
  }

  /** Adds the rows of `other`. @param {Selection} other */
  or(other) {
    const o = this.#same(other);
    const w = this.words;
    for (let k = 0; k < w.length; k++) w[k] |= o[k];
    return this;
  }

  /** Toggles the rows of `other`. @param {Selection} other */
  xor(other) {
    const o = this.#same(other);
    const w = this.words;
    for (let k = 0; k < w.length; k++) w[k] ^= o[k];
    return this;
  }

  /** Removes the rows of `other`. @param {Selection} other */
  andNot(other) {
    const o = this.#same(other);
    const w = this.words;
    for (let k = 0; k < w.length; k++) w[k] &= ~o[k];
    return this;
  }

  /** Selects exactly the rows that were not selected. */
  invert() {
    const w = this.words;
    for (let k = 0; k < w.length; k++) w[k] = ~w[k];
    this.#clearTail();
    return this;
  }

  clone() {
    const s = new Selection(this.length);
    s.words.set(this.words);
    return s;
  }

  /** @param {Selection} other */
  equals(other) {
    if (other.length !== this.length) return false;
    this.#clearTail();
    other.#clearTail();
    for (let k = 0; k < this.words.length; k++) if (this.words[k] !== other.words[k]) return false;
    return true;
  }

  /** The selected rows, ascending. */
  toIndices() {
    const out = new Uint32Array(this.count());
    const w = this.words;
    let n = 0;
    for (let k = 0; k < w.length; k++) {
      let v = w[k];
      while (v !== 0) {
        const low = v & -v;
        out[n++] = k * 32 + (31 - Math.clz32(low));
        v = (v ^ low) >>> 0;
      }
    }
    return out;
  }

  /** @returns {Generator<number>} */
  *[Symbol.iterator]() {
    this.#clearTail();
    const w = this.words;
    for (let k = 0; k < w.length; k++) {
      let v = w[k];
      while (v !== 0) {
        const low = v & -v;
        yield k * 32 + (31 - Math.clz32(low));
        v = (v ^ low) >>> 0;
      }
    }
  }

  /** The compressed wire format (docs/selection-format.md). */
  encode() {
    return encode(this);
  }

  /**
   * Reads the bytes of `encode()` from any implementation. Throws, before allocating, if
   * they describe more than `maxLength` rows: pass the row count of the data the selection
   * applies to, since a few bytes can describe billions of rows.
   * @param {Uint8Array} bytes
   * @param {number} maxLength
   */
  static decode(bytes, maxLength) {
    return decode(bytes, maxLength);
  }
}

/**
 * @param {Uint32Array} w
 * @param {number} start
 * @param {number} end exclusive, > start
 * @param {boolean} [selected=true]
 */
function setBits(w, start, end, selected = true) {
  const first = start >>> 5;
  const last = (end - 1) >>> 5;
  const lo = (0xffffffff << (start & 31)) >>> 0;
  const hi = 0xffffffff >>> (31 - ((end - 1) & 31));
  /** @param {number} k @param {number} m */
  const apply = (k, m) => {
    if (selected) w[k] |= m;
    else w[k] &= ~m;
  };
  if (first === last) {
    apply(first, lo & hi);
    return;
  }
  apply(first, lo);
  w.fill(selected ? 0xffffffff : 0, first + 1, last);
  apply(last, hi);
}

/** A growable little-endian byte buffer. */
class Writer {
  constructor() {
    this.buf = new Uint8Array(256);
    this.len = 0;
  }

  /** @param {number} n */
  reserve(n) {
    if (this.len + n <= this.buf.length) return;
    const next = new Uint8Array(Math.max(this.buf.length * 2, this.len + n));
    next.set(this.buf.subarray(0, this.len));
    this.buf = next;
  }

  /** @param {number} v */
  u8(v) {
    this.reserve(1);
    this.buf[this.len++] = v;
  }

  /** @param {number} v */
  u16(v) {
    this.reserve(2);
    this.buf[this.len++] = v & 0xff;
    this.buf[this.len++] = v >>> 8;
  }

  /** @param {number} v */
  u32(v) {
    this.u16(v & 0xffff);
    this.u16(v >>> 16);
  }
}

/**
 * Writes `(start, length - 1)` of each maximal run of set bits in `w[k0..k1]`, skipping
 * through whole words of zeros or ones.
 * @param {Uint32Array} w
 * @param {number} k0
 * @param {number} k1
 * @param {Writer} out
 */
function writeRuns(w, k0, k1, out) {
  let start = -1;
  for (let k = k0; k < k1; k++) {
    const base = (k - k0) * 32;
    let pos = 0;
    while (pos < 32) {
      const rest = w[k] >>> pos;
      if (start < 0) {
        if (rest === 0) break;
        pos += 31 - Math.clz32(rest & -rest);
        start = base + pos;
      } else {
        const inv = ~rest >>> 0;
        const ones = inv === 0 ? 32 : 31 - Math.clz32(inv & -inv);
        // A run reaching bit 31 continues into the next word.
        if (pos + ones >= 32) break;
        pos += ones;
        out.u16(start);
        out.u16(base + pos - start - 1);
        start = -1;
      }
    }
  }
  if (start >= 0) {
    out.u16(start);
    out.u16((k1 - k0) * 32 - start - 1);
  }
}

/** @param {Selection} sel */
function encode(sel) {
  // `words` is a public, writable array; encode as if bits past the length were clear without
  // mutating the caller's mask.
  for (let k = Math.floor(sel.length / 32); k < sel.words.length; k++) {
    if (sel.words[k] & ~validMask(sel.length, k)) {
      const clean = sel.clone();
      clearTail(clean.words, clean.length);
      return encode(clean);
    }
  }
  const out = new Writer();
  for (const b of MAGIC) out.u8(b);
  out.u8(VERSION);
  out.u8(0);
  out.u16(0);
  out.u32(sel.length);
  out.u32(0);
  const w = sel.words;
  const chunks = Math.ceil(sel.length / CHUNK_BITS);
  for (let c = 0; c < chunks; c++) {
    const bits = Math.min(CHUNK_BITS, sel.length - c * CHUNK_BITS);
    const k0 = c * (CHUNK_BITS / 32);
    const k1 = k0 + halfWords(bits);
    let count = 0;
    let runs = 0;
    let carry = 0;
    for (let k = k0; k < k1; k++) {
      const v = w[k];
      count += popcount(v);
      runs += popcount((v & ~((v << 1) | carry)) >>> 0);
      carry = v >>> 31;
    }
    if (count === 0) {
      out.u8(EMPTY);
    } else if (count === bits) {
      out.u8(FULL);
    } else {
      const runsSize = 4 * runs;
      const arraySize = 2 * count;
      const bitmapSize = 4 * (k1 - k0);
      if (runsSize <= arraySize && runsSize <= bitmapSize) {
        out.u8(RUNS);
        out.u16(runs - 1);
        writeRuns(w, k0, k1, out);
      } else if (arraySize <= bitmapSize) {
        out.u8(ARRAY);
        out.u16(count - 1);
        for (let k = k0; k < k1; k++) {
          let v = w[k];
          while (v !== 0) {
            const low = v & -v;
            out.u16((k - k0) * 32 + (31 - Math.clz32(low)));
            v = (v ^ low) >>> 0;
          }
        }
      } else {
        out.u8(BITMAP);
        for (let k = k0; k < k1; k++) out.u32(w[k]);
      }
    }
  }
  return out.buf.slice(0, out.len);
}

/** @param {Uint8Array} bytes @param {number} maxLength */
function decode(bytes, maxLength) {
  checkCount(maxLength, 'maxLength');
  const fail = (/** @type {string} */ msg) => {
    throw new RangeError(msg);
  };
  if (bytes.length < HEADER || MAGIC.some((b, i) => bytes[i] !== b)) fail('not an encoded selection');
  if (bytes[4] !== VERSION) fail(`selection format version ${bytes[4]} is not supported (expected ${VERSION})`);
  if (bytes[5] || bytes[6] || bytes[7]) fail('reserved header bytes are not zero');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (dv.getUint32(12, true) !== 0) fail(`a selection holds at most ${MAX_LEN} rows`);
  const length = dv.getUint32(8, true);
  if (length > maxLength) fail(`the selection has ${length} rows, more than the ${maxLength} allowed`);
  const chunks = Math.ceil(length / CHUNK_BITS);
  // One tag byte per chunk at least; a full chunk is one byte for 65536 rows, which is why
  // maxLength bounds the allocation too.
  if (chunks > bytes.length - HEADER) {
    fail(`truncated selection: ${length} rows need at least ${chunks} chunk bytes, got ${bytes.length - HEADER}`);
  }
  const sel = new Selection(length);
  const w = sel.words;
  let pos = HEADER;
  const take = (/** @type {number} */ n) => {
    if (pos + n > bytes.length) fail('truncated selection');
    const p = pos;
    pos += n;
    return p;
  };
  const u16 = () => dv.getUint16(take(2), true);
  for (let c = 0; c < chunks; c++) {
    const bits = Math.min(CHUNK_BITS, length - c * CHUNK_BITS);
    const k0 = c * (CHUNK_BITS / 32);
    const tag = bytes[take(1)];
    if (tag === EMPTY) continue;
    if (tag === FULL) {
      setBits(w, k0 * 32, k0 * 32 + bits);
    } else if (tag === ARRAY) {
      const n = u16() + 1;
      let prev = -1;
      for (let j = 0; j < n; j++) {
        const b = u16();
        if (b >= bits || b <= prev) fail('array container offsets out of order or range');
        w[k0 + (b >>> 5)] |= 1 << (b & 31);
        prev = b;
      }
    } else if (tag === RUNS) {
      const n = u16() + 1;
      let free = 0;
      for (let j = 0; j < n; j++) {
        const s = u16();
        const e = s + u16() + 1;
        if (s < free || e > bits) fail('run container runs out of order or range');
        setBits(w, k0 * 32 + s, k0 * 32 + e);
        free = e;
      }
    } else if (tag === BITMAP) {
      const n = halfWords(bits);
      for (let k = 0; k < n; k++) w[k0 + k] = dv.getUint32(take(4), true);
      for (let k = Math.floor(bits / 32); k < n; k++) {
        if (w[k0 + k] & ~validMask(bits, k)) fail('bitmap container sets bits past the length');
      }
    } else {
      fail(`unknown container type ${tag}`);
    }
  }
  if (pos !== bytes.length) fail('trailing bytes after the selection');
  return sel;
}

/**
 * @typedef {'gt' | 'ge' | 'lt' | 'le' | 'between' | 'isnan' | 'notnan' | 'in'} PredicateOp
 */

/** @param {string} op @param {ArrayLike<number>} args */
export function checkPredicate(op, args) {
  const arity = { gt: 1, ge: 1, lt: 1, le: 1, between: 2, isnan: 0, notnan: 0 }[op];
  if (op !== 'in' && arity === undefined) {
    throw new RangeError(`unknown predicate ${JSON.stringify(op)}, expected one of gt, ge, lt, le, between, isnan, notnan, in`);
  }
  if (arity !== undefined && args.length !== arity) {
    throw new RangeError(`predicate ${JSON.stringify(op)} takes ${arity} argument(s), got ${args.length}`);
  }
}

/** @param {string} column */
export function checkWhereColumn(column) {
  if (column !== 'values' && column !== 'categories') {
    throw new RangeError(`unknown column ${JSON.stringify(column)}, expected values or categories`);
  }
}

/**
 * The rows where a test on `values` holds, as datashader-core's `select`: `gt`, `ge`, `lt`
 * and `le` take one threshold, `between` an inclusive `[lo, hi]`, `isnan` and `notnan`
 * nothing and `in` the integer members (category codes). NaN fails every test but isnan.
 * @param {ArrayLike<number>} values
 * @param {PredicateOp} op
 * @param {ArrayLike<number>} [args=[]]
 */
export function select(values, op, args = []) {
  checkPredicate(op, args);
  const [a, b] = [args[0], args[1]];
  const s = new Selection(values.length);
  const w = s.words;
  const n = values.length;
  // One loop per operator: a shared loop calling a test closure would go megamorphic and
  // run several times slower.
  switch (op) {
    case 'gt':
      for (let i = 0; i < n; i++) if (values[i] > a) w[i >>> 5] |= 1 << (i & 31);
      break;
    case 'ge':
      for (let i = 0; i < n; i++) if (values[i] >= a) w[i >>> 5] |= 1 << (i & 31);
      break;
    case 'lt':
      for (let i = 0; i < n; i++) if (values[i] < a) w[i >>> 5] |= 1 << (i & 31);
      break;
    case 'le':
      for (let i = 0; i < n; i++) if (values[i] <= a) w[i >>> 5] |= 1 << (i & 31);
      break;
    case 'between':
      for (let i = 0; i < n; i++) {
        const v = values[i];
        if (a <= v && v <= b) w[i >>> 5] |= 1 << (i & 31);
      }
      break;
    case 'isnan':
      for (let i = 0; i < n; i++) if (values[i] !== values[i]) w[i >>> 5] |= 1 << (i & 31);
      break;
    case 'notnan':
      for (let i = 0; i < n; i++) if (values[i] === values[i]) w[i >>> 5] |= 1 << (i & 31);
      break;
    default: {
      for (let k = 0; k < args.length; k++) {
        if (!Number.isSafeInteger(args[k])) throw new RangeError('predicate "in" takes integers');
      }
      // Small non-negative codes go through a lookup table, the rest through a Set.
      let max = -1;
      for (let k = 0; k < args.length; k++) if (args[k] >= 0 && args[k] < 1 << 20) max = Math.max(max, args[k]);
      const table = new Uint8Array(max + 1);
      const others = new Set();
      for (let k = 0; k < args.length; k++) {
        if (args[k] >= 0 && args[k] <= max) table[args[k]] = 1;
        else others.add(args[k]);
      }
      const hasOthers = others.size > 0;
      for (let i = 0; i < n; i++) {
        const v = values[i];
        if (table[v] === 1 || (hasOthers && others.has(v))) w[i >>> 5] |= 1 << (i & 31);
      }
    }
  }
  return s;
}

/**
 * A selection expression over resident points, the same shape as datashader_rs.query in
 * Python:
 * - `{where: column, op, args}`: a predicate (see {@link select}) on `'values'`,
 *   `'categories'`, `'x'` or `'y'`. Coordinate predicates (`gt`, `ge`, `lt`, `le`, `between`,
 *   `notnan`) run as unbounded boxes, so like every spatial part they only select points with
 *   both coordinates finite.
 * - `{box: [xMin, xMax, yMin, yMax]}`, `{radius: [cx, cy, r]}`,
 *   `{polygon: coords, ringOffsets?}`: spatial parts in data coordinates.
 * - `{rows: selection}`: given rows, such as an earlier selection.
 * - `{time: window}`: the rows whose time is inside a half-open window (see
 *   `Points.selectTime`), for points holding times.
 * - `{and: [...]}`, `{or: [...]}`, `{not: expr}`. `{and: []}` is every row and `{or: []}`
 *   none; `not` is the complement within all rows, so it includes NaN values.
 * @typedef {{where: string, op: PredicateOp, args?: ArrayLike<number>}
 *   | {box: number[]} | {radius: number[]}
 *   | {radiusMeters: number[], coordinates?: 'lnglat' | 'mercator'}
 *   | {geometry: object | string | Uint8Array, rangeCoordinates?: 'cartesian' | 'mercator' | 'lnglat'}
 *   | {polygon: ArrayLike<number>, ringOffsets?: ArrayLike<number> | null}
 *   | {rows: Selection} | {time: import('./time.js').TimeWindow}
 *   | {and: Query[]} | {or: Query[]} | {not: Query}} Query
 */

const f64 = new Float64Array(1);
const f64Bits = new BigInt64Array(f64.buffer);

/** The next float64 above `v` (or below, with `dir` -1). */
function nextAfter(v, dir) {
  if (v === 0) return dir * Number.MIN_VALUE;
  f64[0] = v;
  f64Bits[0] += (v > 0) === (dir > 0) ? 1n : -1n;
  return f64[0];
}

/**
 * A coordinate predicate as an unbounded box, or null when it passes nothing.
 * @returns {number[] | null}
 */
function coordinateBox(axis, op, args) {
  const arity = { gt: 1, ge: 1, lt: 1, le: 1, between: 2, notnan: 0 }[op];
  if (arity === undefined) {
    throw new RangeError(`predicate ${JSON.stringify(op)} is not supported on ${axis}, expected one of gt, ge, lt, le, between, notnan`);
  }
  if (args.length !== arity) throw new RangeError(`predicate ${JSON.stringify(op)} takes ${arity} argument(s), got ${args.length}`);
  const [a, b] = [args[0], args[1]];
  if (Number.isNaN(a) || Number.isNaN(b)) return null;
  // Strict bounds move to the next float64, which is exact for float64 coordinates.
  const open = (v, dir) => {
    if (Math.abs(v) !== Infinity) return nextAfter(v, dir);
    return v * dir > 0 ? null : -dir * Number.MAX_VALUE;
  };
  let range;
  if (op === 'gt') range = [open(a, 1), Infinity];
  else if (op === 'ge') range = [a, Infinity];
  else if (op === 'lt') range = [-Infinity, open(a, -1)];
  else if (op === 'le') range = [-Infinity, a];
  else if (op === 'between') range = [a, b];
  else range = [-Infinity, Infinity];
  if (range[0] === null || range[1] === null || !(range[0] <= range[1])) return null;
  const all = [-Infinity, Infinity];
  return axis === 'x' ? [...range, ...all] : [...all, ...range];
}

// Order of the parts of an `and`: given rows, then spatial parts, nested expressions and
// predicates, so that an empty result stops before the column scans.
function cost(q) {
  if ('rows' in q) return 0;
  if ('box' in q || 'radius' in q || 'radiusMeters' in q || 'geometry' in q || 'polygon' in q || 'time' in q) return 1;
  if ('and' in q || 'or' in q || 'not' in q) return 2;
  return 3;
}

/**
 * Evaluate `query` (see {@link Query}) on resident points through their `selectBox`,
 * `selectRadius`, `selectPolygon` and `selectWhere` methods.
 * @param {{n: number, selectBox: Function, selectRadius: Function, selectPolygon: Function,
 *   selectRadiusMeters: Function, selectGeometry: Function, selectWhere: Function,
 *   selectTime?: Function}} points
 * @param {Query} query
 * @returns {Promise<Selection>}
 */
export async function evaluateQuery(points, query) {
  const n = points.n;
  const run = async (/** @type {any} */ q) => {
    if (q === null || typeof q !== 'object') throw new TypeError('a query part must be an object');
    if ('and' in q) {
      const parts = [...q.and].sort((a, b) => cost(a) - cost(b));
      let acc = null;
      for (const p of parts) {
        const s = await run(p);
        acc = acc ? acc.and(s) : s;
        if (acc.none()) break;
      }
      return acc ?? Selection.full(n);
    }
    if ('or' in q) {
      const acc = new Selection(n);
      for (const p of q.or) acc.or(await run(p));
      return acc;
    }
    if ('not' in q) return (await run(q.not)).invert();
    if ('rows' in q) {
      if (!(q.rows instanceof Selection) || q.rows.length !== n) {
        throw new RangeError(`rows must be a Selection of ${n} rows`);
      }
      return q.rows.clone();
    }
    if ('box' in q) return points.selectBox(...q.box);
    if ('radius' in q) return points.selectRadius(...q.radius);
    if ('radiusMeters' in q) {
      const r = q.radiusMeters;
      if (!Array.isArray(r) || r.length !== 3) throw new TypeError('radiusMeters takes [lon, lat, meters]');
      return points.selectRadiusMeters(r[0], r[1], r[2], q.coordinates ?? undefined);
    }
    if ('geometry' in q) return points.selectGeometry(q.geometry, q.rangeCoordinates ?? 'cartesian');
    if ('polygon' in q) return points.selectPolygon(q.polygon, q.ringOffsets ?? null);
    if ('time' in q) {
      if (typeof points.selectTime !== 'function') throw new TypeError('these points have no selectTime');
      return points.selectTime(q.time);
    }
    if ('where' in q) {
      const args = q.args ?? [];
      if (q.where === 'x' || q.where === 'y') {
        const box = coordinateBox(q.where, q.op, args);
        return box ? points.selectBox(...box) : new Selection(n);
      }
      return points.selectWhere(q.where, q.op, args);
    }
    throw new TypeError(`unknown query part with keys ${JSON.stringify(Object.keys(q))}`);
  };
  return run(query);
}
