// The datashader-wasm CPU backend, shared by the datashader-js/wasm and datashader-js/wasm-inline
// entries. This module has no side effects and does not name the datashader-wasm module: each
// entry passes its own loader, so a bundler that links dynamic imports statically only sees
// the build that entry asked for.

import { axisScale } from './aggregate_wire.js';
import { DEFAULT_MEMORY_LIMIT, Points, Selection, registerBackend } from './datashader.js';
import { checkLabel } from './gpu_label.js';
import { checkWhereColumn, clearTail } from './selection.js';
import { columnWindow } from './time.js';

// setX and setY copy through a float64 buffer in WASM memory, which never shrinks; chunking
// keeps it small (as wasm_worker.js does).
const CHUNK = 1 << 20;

function setColumns(pts, x, y, start) {
  const part = (a, i, j) => (a.subarray ? a.subarray(i, j) : a.slice(i, j));
  for (let a = 0; a < x.length; a += CHUNK) {
    const b = Math.min(a + CHUNK, x.length);
    pts.setX(part(x, a, b), start + a);
    pts.setY(part(y, a, b), start + a);
  }
}

/**
 * Points resident in WASM memory: the same float32 offset columns and float64 origin as the
 * other backends, aggregated by datashader-core. Call `destroy()` to free the memory.
 *
 * With a `capacity` above the row count, the spare rows are allocated up front for
 * {@link Points#write}. datashader-wasm fills unwritten coordinates with NaN and unwritten
 * category codes with -1, so rows past `n` are never aggregated.
 */
export class WasmPoints extends Points {
  /**
   * @param {any} wasm The loaded datashader-wasm module.
   * @param {import('./datashader.js').NumericArray} x
   * @param {import('./datashader.js').NumericArray} y
   * @param {import('./datashader.js').NumericArray | null} values
   * @param {number} ox
   * @param {number} oy
   * @param {ArrayLike<number> | null} cats
   * @param {number} ncat
   * @param {number} capacity Rows to allocate, at least `x.length`.
   * @param {import('./datashader.js').Coordinates} [coordinates]
   */
  constructor(wasm, x, y, values, ox, oy, cats = null, ncat = 0, capacity = 0, coordinates = 'cartesian') {
    super({ backend: 'wasm', n: x.length, ox, oy, hasValues: values !== null, hasCats: cats !== null, ncat });
    this.capacity = Math.max(this.n, capacity);
    this.coordinates = coordinates;
    const geo = coordinates !== 'cartesian';
    const pts = new wasm.Points(this.capacity, geo ? 'float64' : 'float32', values !== null, cats ? ncat : 0, coordinates);
    pts.originX = ox;
    pts.originY = oy;
    if (geo) {
      setColumns(pts, x, y, 0);
    } else {
      pts.x().set(x);
      pts.y().set(y);
    }
    if (values) pts.values().set(values);
    // Int32 storage: codes outside int32 map to -1 before narrowing so they never wrap into [0, ncat).
    if (cats) Points._writeCategoryCodes(cats, pts.categories(), 0);
    /** @type {any} */
    this.wasm = pts;
    /** @type {any} */
    this.mod = wasm;
  }

  get writable() {
    return true;
  }

  get selectable() {
    return true;
  }

  get timed() {
    return true;
  }

  _writeTimes(start, times, unit) {
    this.live().setTimes(times, unit, start);
  }

  /**
   * @param {number} start
   * @param {import('./datashader.js').NumericArray} x
   * @param {import('./datashader.js').NumericArray} y
   * @param {import('./datashader.js').NumericArray | null} [values]
   * @param {import('./datashader.js').CategoryCodes | null} [categories]
   * @param {BigInt64Array | ArrayLike<number | Date | null> | null} [times]
   */
  write(start, x, y, values = null, categories = null, times = null) {
    const pts = this.live();
    if (this.coordinates === 'cartesian') {
      const { xf, yf, vf } = this._prepareWrite(start, x, y, values, categories);
      pts.x().set(xf, start);
      pts.y().set(yf, start);
      if (vf) pts.values().set(vf, start);
    } else {
      this._checkWrite(start, x, y, values, categories);
      setColumns(pts, x, y, start);
      if (this.hasValues) pts.values().set(values, start);
    }
    if (this.hasCats) Points._writeCategoryCodes(categories, pts.categories(), start);
    this.n = Math.max(this.n, start + x.length);
    this._writes = (this._writes ?? 0) + 1;
    this._writeRowTimes(start, x.length, times);
  }

  /** @returns {Float32Array | Float64Array} Live view of the stored x offsets (used for the default data range). */
  get x() {
    return this.live().x();
  }

  /** @returns {Float32Array | Float64Array} */
  get y() {
    return this.live().y();
  }

  /** @private */
  live() {
    if (!this.wasm) throw new Error('wasm points were destroyed');
    return this.wasm;
  }

  /**
   * @param {number} width
   * @param {number} height
   * @param {[number, number]} xRange
   * @param {[number, number]} yRange
   * @param {string} agg One of {@link REDUCTIONS}.
   * @param {import('./datashader.js').AggregateOptions} [opts]
   */
  aggregate(
    width,
    height,
    xRange,
    yRange,
    agg,
    { memoryLimit = DEFAULT_MEMORY_LIMIT, selection = null, selectionMode = 'selected', colors = null, timeWindow = null } = {},
  ) {
    const pts = this.live();
    if (agg === 'color_sum') pts.setColorKey(Uint8Array.from(colors.flat()));
    axisScale(xRange[0], xRange[1], width, 'x');
    axisScale(yRange[0], yRange[1], height, 'y');
    // count_cat is checked against memoryLimit by Canvas.points; the cap here also covers the
    // float64 working grid of the other reductions, so a huge canvas fails with a message
    // instead of exhausting WASM memory.
    const view = [xRange[0], xRange[1], yRange[0], yRange[1], width, height, memoryLimit];
    if (!selection && !timeWindow) return { data: pts.aggregate(agg, ...view), backend: 'wasm' };
    let sel = selection ? this.wasmSelection(selection) : null;
    try {
      if (selectionMode === 'split' && sel) return { data: pts.countSplit(sel, ...view), backend: 'wasm' };
      if (selectionMode === 'unselected') sel?.invert();
      if (timeWindow) {
        const rows = this._timeRows(timeWindow);
        if (sel) {
          rows.and(sel);
          sel.free();
        }
        sel = rows;
      }
      return { data: pts.aggregateSelected(sel, agg, ...view), backend: 'wasm' };
    } finally {
      sel?.free();
    }
  }

  /**
   * The rows of the `capacity` rows inside a time window, as a datashader-wasm Selection.
   * @private
   */
  _timeRows(window) {
    const w = columnWindow(window, this.timeUnit);
    const pts = this.live();
    return w ? pts.selectTime(w.start, w.end, this.timeUnit) : new this.mod.Selection(this.capacity);
  }

  async selectTime(window) {
    this._checkTimes();
    const sel = this._timeRows(window);
    try {
      return this._selection(sel.words());
    } finally {
      sel.free();
    }
  }

  async cellCounts(width, height, xRange, yRange, col, row) {
    this._checkCell(width, height, col, row);
    axisScale(xRange[0], xRange[1], width, 'x');
    axisScale(yRange[0], yRange[1], height, 'y');
    return this.live().cellCounts(xRange[0], xRange[1], yRange[0], yRange[1], width, height, col, row);
  }

  /**
   * `selection` (n rows) as a datashader-wasm Selection over the `capacity` rows of the WASM
   * columns. Rows past `n` hold NaN coordinates, so neither inverting it nor the unselected
   * side of a split ever counts them.
   * @param {import('./selection.js').Selection} selection
   * @private
   */
  wasmSelection(selection) {
    const words = new Uint32Array(2 * Math.ceil(this.capacity / 64));
    words.set(selection.words);
    return this.mod.Selection.fromWords(this.capacity, words);
  }

  // The selections run in datashader-core on the stored columns, with the spatial index built
  // by the first spatial query. They are synchronous but return promises like WebGPU's.

  /**
   * The first `n` rows of a bitmask over the allocated `capacity` rows: the spare rows hold
   * NaN coordinates and -1 codes, which predicates such as `notnan` on categories still pass.
   * @param {Uint32Array} words
   */
  _selection(words) {
    const out = new Selection(this.n);
    out.words.set(words.subarray(0, out.words.length));
    clearTail(out.words, this.n);
    return out;
  }

  async selectBox(xMin, xMax, yMin, yMax) {
    this._indexed();
    return this._selection(this.live().selectBox(xMin, xMax, yMin, yMax));
  }

  async selectRadius(cx, cy, r) {
    this._indexed();
    return this._selection(this.live().selectRadius(cx, cy, r));
  }

  async selectRadiusMeters(lon, lat, meters, coordinates = undefined) {
    this._indexed();
    return this._selection(this.live().selectRadiusMeters(lon, lat, meters, coordinates));
  }

  async selectGeometry(input, rangeCoordinates = 'cartesian') {
    this._indexed();
    return this._selection(this.live().selectGeometry(input, undefined, false, rangeCoordinates));
  }

  async selectPolygon(coords, ringOffsets = null) {
    this._indexed();
    return this._selection(this.live().selectPolygon(coords, ringOffsets));
  }

  async selectWhere(column, op, args = []) {
    checkWhereColumn(column);
    const sel = this.live().select(column, op, Array.from(args));
    try {
      return this._selection(sel.words());
    } finally {
      sel.free();
    }
  }

  async assignLabel(selection, label) {
    checkLabel(this, selection, label);
    const sel = this.wasmSelection(selection);
    try {
      this.live().assignLabel(sel, label);
    } finally {
      sel.free();
    }
  }

  async readCategories() {
    if (!this.hasCats) throw new RangeError('these points were uploaded without categories');
    return this.live().categories().slice(0, this.n);
  }

  /**
   * Rebuild the index when rows were written since it was built: writes go through the
   * column views, which do not drop it.
   * @private
   */
  _indexed() {
    if (this._indexedAt !== this._writes) {
      this.live().buildIndex();
      this._indexedAt = this._writes;
    }
  }

  destroy() {
    this.wasm?.free();
    this.wasm = null;
  }
}

/**
 * @typedef {object} WasmBackendOptions
 * @property {() => Promise<any>} [module] Loads the datashader-wasm module namespace. The
 *   default depends on the entry: `import('@holoviz/datashader-wasm')` for datashader-js/wasm, and the
 *   build with the .wasm embedded, `import('@holoviz/datashader-wasm/inline')` (no separate fetch;
 *   works in Node), for datashader-js/wasm-inline.
 * @property {any} [wasm] Where the .wasm comes from, passed to the module's `init` as
 *   `module_or_path`: a URL, Response, bytes or WebAssembly.Module. Defaults to the file next
 *   to the module (or the embedded bytes of the inline build).
 * @property {boolean} [auto=true] Let 'auto' pick this backend after WebGPU.
 */

/**
 * Register the 'wasm' backend with a loader for the datashader-wasm module. Nothing is loaded
 * until the backend is first used.
 * @param {WasmBackendOptions & {module: () => Promise<any>}} options
 */
export function registerWasm({ module, wasm, auto = true }) {
  /** @type {Promise<any> | null} */
  let loading = null;
  registerBackend(
    'wasm',
    async ({ explicit }) => {
      loading ??= (async () => {
        const mod = await module();
        await mod.default(wasm === undefined ? undefined : { module_or_path: wasm });
        return {
          upload: (x, y, v, ox, oy, cats, ncat, capacity) => new WasmPoints(mod, x, y, v, ox, oy, cats, ncat, capacity),
          uploadGeo: (...args) => new WasmPoints(mod, ...args),
          // For the datashader-core algorithms that run on the main thread (cluster labels).
          module: mod,
        };
      })().catch((error) => {
        loading = null;
        throw error;
      });
      try {
        return await loading;
      } catch (e) {
        if (explicit) throw new Error(`backend 'wasm' failed to load: ${e instanceof Error ? e.message : e}`);
        console.warn('datashader-wasm failed to load, using the next backend:', e);
        return null;
      }
    },
    { auto },
  );
}
