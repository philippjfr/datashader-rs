// Tracks: the rows of each track id joined into a path in time order, aggregated as lines and
// selected whole, by datashader-core's tracks module through datashader-wasm. Needs the
// 'wasm' backend (import '@holoviz/datashader-js/wasm' or '@holoviz/datashader-js/wasm-inline').

import { axisScale } from './aggregate_wire.js';
import { DEFAULT_MEMORY_LIMIT, NotSupportedError, Points, Selection, wasmModule } from './datashader.js';

/** @typedef {import('./datashader.js').Reduction} Reduction */

const TRACK_REDUCTIONS = Object.freeze(['count', 'sum', 'mean', 'min', 'max', 'count_cat']);

/**
 * The ids of a track column as datashader-wasm takes them: BigInt64Array and Int32Array as
 * they are (Int32Array codes below 0 are missing ids), arrays of numbers as float64 and of
 * numbers and BigInts as int64. Anything else (strings, or numbers mixed with null or
 * undefined) is factorized to codes in order of first appearance, null and undefined being
 * missing ids that belong to no track.
 * @param {ArrayLike<any>} ids
 * @returns {{ids: BigInt64Array | Int32Array | Float64Array, labels: any[] | null}}
 */
function trackIds(ids) {
  if (ids instanceof BigInt64Array || ids instanceof Int32Array) return { ids, labels: null };
  if (ids instanceof BigUint64Array) return { ids: BigInt64Array.from(ids), labels: null };
  if (ArrayBuffer.isView(ids)) return { ids: Float64Array.from(/** @type {ArrayLike<number>} */ (ids)), labels: null };
  let kind = 'number';
  for (let i = 0; i < ids.length; i++) {
    const t = typeof ids[i];
    if (t === 'bigint') kind = 'bigint';
    else if (t !== 'number') {
      kind = 'labels';
      break;
    }
  }
  if (kind === 'bigint') return { ids: BigInt64Array.from(ids, (v) => BigInt(v)), labels: null };
  if (kind === 'number') return { ids: Float64Array.from(ids), labels: null };
  const index = new Map();
  const labels = [];
  const codes = new Int32Array(ids.length);
  for (let i = 0; i < ids.length; i++) {
    const v = ids[i];
    if (v == null) {
      codes[i] = -1;
      continue;
    }
    let c = index.get(v);
    if (c === undefined) {
      c = labels.length;
      index.set(v, c);
      labels.push(v);
    }
    codes[i] = c;
  }
  return { ids: codes, labels };
}

function trackTimes(time) {
  if (time == null) return null;
  if (time instanceof BigInt64Array || time instanceof Float64Array) return time;
  if (time.length > 0 && typeof time[0] === 'bigint') return BigInt64Array.from(time);
  return Float64Array.from(time, (t) => (t == null ? NaN : t instanceof Date ? t.getTime() : Number(t)));
}

/**
 * Tracks resident in WASM memory, usable as the points of {@link Canvas#points}: each track's
 * segments are drawn as lines, so 'count' counts segments per pixel (or tracks per pixel with
 * `density: 'tracks'`), 'sum', 'mean', 'min' and 'max' reduce the value of each segment's first
 * row, and 'count_cat' counts segments per category. A `selection` over rows is widened to
 * whole tracks before aggregating. The select methods return every row of every track with a
 * segment in the region. Call `destroy()` to free the memory.
 */
export class TrackPoints extends Points {
  /**
   * @param {any} mod The loaded datashader-wasm module.
   * @param {any} tracks A datashader-wasm Tracks.
   * @param {{hasValues: boolean, hasCats: boolean, ncat: number, density: 'segments' | 'tracks',
   *   labels: any[] | null, time: ArrayLike<any> | null}} fields
   */
  constructor(mod, tracks, { hasValues, hasCats, ncat, density, labels, time }) {
    super({ backend: 'wasm', n: tracks.length, ox: 0, oy: 0, hasValues, hasCats, ncat });
    /** @type {any} */
    this.mod = mod;
    /** @type {any} */
    this.tracks = tracks;
    this.density = density;
    /** Labels of the track ids when they were not integers, in code order. */
    this.labels = labels;
    /** @type {ArrayLike<any> | null} */
    this.time = time;
  }

  get selectable() {
    return true;
  }

  /** @returns {readonly Reduction[]} */
  get reductions() {
    return TRACK_REDUCTIONS;
  }

  /**
   * Number of tracks.
   * @returns {number}
   */
  get trackCount() {
    return this.live().count;
  }

  /**
   * Number of parts: tracks plus the breaks at gaps and jumps.
   * @returns {number}
   */
  get numParts() {
    return this.live().numParts;
  }

  /**
   * Bytes held in WASM memory by the tracks: the x and y columns (float64), the value and
   * category columns when given, and the track index (order, offsets, ids, bounds).
   * @returns {number}
   */
  get byteLength() {
    return this.live().byteLength;
  }

  /** @private */
  live() {
    if (!this.tracks) throw new Error('tracks were destroyed');
    return this.tracks;
  }

  /**
   * @param {number} width
   * @param {number} height
   * @param {[number, number]} xRange
   * @param {[number, number]} yRange
   * @param {import('./datashader.js').Reduction} agg
   * @param {import('./datashader.js').AggregateOptions} [opts]
   * @returns {any}
   */
  aggregate(width, height, xRange, yRange, agg, opts = {}) {
    const { memoryLimit = DEFAULT_MEMORY_LIMIT, selection = null, selectionMode = 'selected' } = /** @type {any} */ (opts);
    const t = this.live();
    axisScale(xRange[0], xRange[1], width, 'x');
    axisScale(yRange[0], yRange[1], height, 'y');
    const cells = width * height * (agg === 'count_cat' ? this.ncat : 1);
    if (cells * (agg === 'count_cat' ? 4 : 8) > memoryLimit) {
      throw new Error(`a ${agg} aggregate of ${height}x${width} is over the memory limit of ${(memoryLimit / 2 ** 20).toFixed(0)} MB`);
    }
    const name = agg === 'count' && this.density === 'tracks' ? 'count_tracks' : agg;
    const view = [xRange[0], xRange[1], yRange[0], yRange[1], width, height];
    if (selection == null) {
      const data = agg === 'count_cat' ? t.countCat(...view) : t.aggregate(name, ...view);
      return { data, backend: 'wasm' };
    }
    if (selectionMode === 'split') throw new NotSupportedError("selectionMode 'split'", 'tracks');
    const sel = this.trackSelection(selection);
    try {
      if (selectionMode === 'unselected') sel.invert();
      const data = agg === 'count_cat' ? t.countCatSelected(sel, ...view) : t.aggregateSelected(sel, name, ...view);
      return { data, backend: 'wasm' };
    } finally {
      sel.free();
    }
  }

  /** @returns {Promise<Uint32Array>} */
  async cellCounts() {
    throw new NotSupportedError('cellCounts', 'tracks');
  }

  /**
   * The tracks with a row in `rows` (a Selection over rows), as a datashader-wasm Selection
   * over tracks; free it after use.
   * @param {Selection} rows
   * @returns {any}
   */
  trackSelection(rows) {
    if (rows.length !== this.n) throw new RangeError(`the selection has ${rows.length} rows, the tracks ${this.n}`);
    const sel = this.mod.Selection.fromWords(this.n, rows.words);
    try {
      return this.live().expand(sel);
    } finally {
      sel.free();
    }
  }

  /**
   * Every row of the tracks in `tracks` (a datashader-wasm Selection over tracks, freed here).
   * @private
   */
  _rows(tracks) {
    try {
      const rows = this.live().rows(tracks);
      try {
        return Selection.fromWords(this.n, rows.words());
      } finally {
        rows.free();
      }
    } finally {
      tracks.free();
    }
  }

  /**
   * Every row of every track with a segment in the box (bounds included).
   * @returns {Promise<Selection>}
   */
  async selectBox(xMin, xMax, yMin, yMax) {
    return this._rows(this.live().selectBox(xMin, xMax, yMin, yMax));
  }

  /**
   * Every row of every track with a segment within `r` of `(cx, cy)`.
   * @returns {Promise<Selection>}
   */
  async selectRadius(cx, cy, r) {
    return this._rows(this.live().selectRadius(cx, cy, r));
  }

  /**
   * Every row of every track with a segment in the polygon (interleaved x, y vertices; with
   * `ringOffsets`, the vertex index where each ring starts, holes by even-odd).
   * @param {Float64Array | ArrayLike<number>} coords
   * @param {Uint32Array | ArrayLike<number> | null} [ringOffsets]
   * @returns {Promise<Selection>}
   */
  async selectPolygon(coords, ringOffsets = null) {
    const rings = ringOffsets == null ? undefined : Uint32Array.from(ringOffsets);
    return this._rows(this.live().selectPolygon(Float64Array.from(coords), rings));
  }

  /**
   * Every row of the tracks with these ids (labels when the ids were labels).
   * @param {ArrayLike<any>} ids
   * @returns {Selection}
   */
  selectIds(ids) {
    let wanted = Array.from(ids);
    if (this.labels != null) {
      const index = new Map(this.labels.map((l, i) => [l, i]));
      wanted = wanted.map((v) => index.get(v)).filter((v) => v !== undefined);
    }
    const arg = wanted.some((v) => typeof v === 'bigint') ? BigInt64Array.from(wanted, (v) => BigInt(v)) : Float64Array.from(wanted, Number);
    return this._rows(this.live().withIds(arg));
  }

  /**
   * The ids of the tracks with a row in `rows` (labels when the ids were labels).
   * @param {Selection} rows
   * @returns {any[]}
   */
  selectedIds(rows) {
    const sel = this.trackSelection(rows);
    try {
      return this._labels(this.live().selectedIds(sel));
    } finally {
      sel.free();
    }
  }

  /** @private */
  _labels(ids) {
    if (this.labels != null) return Array.from(ids, (c) => this.labels?.[Number(c)]);
    return Array.from(ids, (v) => (Number.isSafeInteger(Number(v)) ? Number(v) : v));
  }

  /**
   * The track nearest to `(x, y)` with a segment within `maxDist`, as {@link TrackPoints#summary}
   * describes it, or null.
   * @param {number} x
   * @param {number} y
   * @param {number} maxDist
   */
  nearest(x, y, maxDist) {
    const t = this.live().nearest(x, y, maxDist);
    return t < 0 ? null : this.summary(t);
  }

  /**
   * `{track, id, points, parts, first, last, length, start, end}` of the track with index
   * `track` (0 to trackCount - 1, in order of first appearance): `id` is its id (or label),
   * `first` and `last` its first and last rows in time order, `start` and `end` the time
   * column at those rows (null without times), and `length` its length along the ground in
   * metres for map coordinates, in data units otherwise.
   * @param {number} track
   */
  summary(track) {
    const s = this.live().summary(track);
    const [id] = this._labels([s.id]);
    const time = this.time;
    return {
      track,
      id,
      points: s.points,
      parts: s.parts,
      first: s.first,
      last: s.last,
      length: s.length,
      start: time == null ? null : time[s.first],
      end: time == null ? null : time[s.last],
    };
  }

  destroy() {
    this.tracks?.free();
    this.tracks = null;
  }
}

/**
 * @typedef {object} TrackOptions
 * @property {ArrayLike<any> | null} [time] Orders each track: epoch numbers, BigInt64Array
 *   (nanoseconds or milliseconds) or Dates. Without it rows keep their order within a track.
 * @property {number | bigint | null} [maxGap] Breaks a track where consecutive rows are more
 *   than this apart in time (in the unit of `time`).
 * @property {number | null} [maxJump] Breaks a track where consecutive rows are more than this
 *   apart in x and y (Web Mercator metres for 'lnglat' and 'mercator').
 * @property {import('./datashader.js').Coordinates} [coordinates='cartesian']
 * @property {import('./datashader.js').NumericArray | null} [values] Values for sum, mean,
 *   min and max (segment i to i + 1 takes the value of row i).
 * @property {ArrayLike<number> | null} [categories] Category codes for count_cat.
 * @property {number} [ncat=0]
 * @property {'segments' | 'tracks'} [density='segments'] What 'count' counts per pixel: the
 *   segments crossing it, or the tracks (each counted once however often it crosses).
 */

/**
 * Builds tracks from points: rows grouped by `ids` (integers, BigInts or labels), ordered by
 * `time` within each track and broken at gaps over `maxGap` or jumps over `maxJump`. Rows
 * already grouped and in time order are not reordered.
 * @example
 * import '@holoviz/datashader-js/wasm';
 * const tracks = await uploadTracks(lon, lat, mmsi, { time, maxGap: 3600e3, coordinates: 'lnglat' });
 * const agg = await cvs.points(tracks, null, { agg: 'count' });
 * const lasso = await tracks.selectPolygon(coords);  // whole tracks
 * @param {ArrayLike<number>} x
 * @param {ArrayLike<number>} y
 * @param {ArrayLike<any>} ids
 * @param {TrackOptions} [options]
 * @returns {Promise<TrackPoints>}
 */
export async function uploadTracks(x, y, ids, { time = null, maxGap = null, maxJump = null, coordinates = 'cartesian', values = null, categories = null, ncat = 0, density = 'segments' } = {}) {
  if (density !== 'segments' && density !== 'tracks') throw new Error(`unknown density '${density}', expected 'segments' or 'tracks'`);
  if (y.length !== x.length || ids.length !== x.length) throw new Error('x, y and ids must have the same length');
  if (time != null && time.length !== x.length) throw new Error('time must match x in length');
  if (values != null && values.length !== x.length) throw new Error('values must match x in length');
  if (categories != null && categories.length !== x.length) throw new Error('categories must match x in length');
  const mod = await wasmModule();
  if (mod == null) throw new NotSupportedError('tracks', "anything but 'wasm' (import @holoviz/datashader-js/wasm)");
  const { ids: keys, labels } = trackIds(ids);
  const times = trackTimes(time);
  const gap = maxGap == null ? undefined : Number(maxGap);
  const jump = maxJump == null ? undefined : maxJump;
  const f64 = (a) => (a instanceof Float64Array ? a : Float64Array.from(a));
  const tracks = new mod.Tracks(f64(x), f64(y), keys, times ?? undefined, gap, jump, coordinates);
  try {
    if (values != null) tracks.setValues(f64(values));
    if (categories != null) {
      const codes = new Int32Array(categories.length);
      Points._writeCategoryCodes(categories, codes);
      tracks.setCategories(codes, ncat);
    }
  } catch (e) {
    tracks.free();
    throw e;
  }
  return new TrackPoints(mod, tracks, { hasValues: values != null, hasCats: categories != null, ncat: categories != null ? ncat : 0, density, labels, time });
}
