// The datashader-wasm CPU backend, shared by the datashader-js/wasm and datashader-js/wasm-inline
// entries. This module has no side effects and does not name the datashader-wasm module: each
// entry passes its own loader, so a bundler that links dynamic imports statically only sees
// the build that entry asked for.

import { DEFAULT_MEMORY_LIMIT, Points, Selection, registerBackend } from './datashader.js';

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
   * @param {Float32Array} x
   * @param {Float32Array} y
   * @param {Float32Array | null} values
   * @param {number} ox
   * @param {number} oy
   * @param {ArrayLike<number> | null} cats
   * @param {number} ncat
   * @param {number} capacity Rows to allocate, at least `x.length`.
   */
  constructor(wasm, x, y, values, ox, oy, cats = null, ncat = 0, capacity = 0) {
    super({ backend: 'wasm', n: x.length, ox, oy, hasValues: values !== null, hasCats: cats !== null, ncat });
    this.capacity = Math.max(this.n, capacity);
    const pts = new wasm.Points(this.capacity, 'float32', values !== null, cats ? ncat : 0);
    pts.originX = ox;
    pts.originY = oy;
    // The columns are already offsets, so they go straight into the views. Each view is taken
    // right before its write: an allocation in between could detach it.
    pts.x().set(x);
    pts.y().set(y);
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

  /**
   * @param {number} start
   * @param {import('./datashader.js').NumericArray} x
   * @param {import('./datashader.js').NumericArray} y
   * @param {import('./datashader.js').NumericArray | null} [values]
   * @param {import('./datashader.js').CategoryCodes | null} [categories]
   */
  write(start, x, y, values = null, categories = null) {
    const { k, xf, yf, vf, cats } = this._prepareWrite(start, x, y, values, categories);
    const pts = this.live();
    pts.x().set(xf, start);
    pts.y().set(yf, start);
    if (vf) pts.values().set(vf, start);
    if (cats) Points._writeCategoryCodes(cats, pts.categories(), start);
    this.n = Math.max(this.n, start + k);
    this._writes = (this._writes ?? 0) + 1;
  }

  /** @returns {Float32Array} Live view of the stored x offsets (used for the default data range). */
  get x() {
    return this.live().x();
  }

  /** @returns {Float32Array} */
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
  aggregate(width, height, xRange, yRange, agg, { memoryLimit = DEFAULT_MEMORY_LIMIT, selection = null, selectionMode = 'selected', colors = null } = {}) {
    const pts = this.live();
    if (agg === 'color_sum') pts.setColorKey(Uint8Array.from(colors.flat()));
    checkRange(xRange, width, 'x');
    checkRange(yRange, height, 'y');
    // count_cat is checked against memoryLimit by Canvas.points; the cap here also covers the
    // float64 working grid of the other reductions, so a huge canvas fails with a message
    // instead of exhausting WASM memory.
    const view = [xRange[0], xRange[1], yRange[0], yRange[1], width, height, memoryLimit];
    if (!selection) return { data: pts.aggregate(agg, ...view), backend: 'wasm' };
    const sel = this.wasmSelection(selection);
    try {
      if (selectionMode === 'split') return { data: pts.countSplit(sel, ...view), backend: 'wasm' };
      if (selectionMode === 'unselected') sel.invert();
      return { data: pts.aggregateSelected(sel, agg, ...view), backend: 'wasm' };
    } finally {
      sel.free();
    }
  }

  async cellCounts(width, height, xRange, yRange, col, row) {
    this._checkCell(width, height, col, row);
    checkRange(xRange, width, 'x');
    checkRange(yRange, height, 'y');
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
    const n = this.n;
    for (let k = Math.floor(n / 32); k < out.words.length; k++) {
      const bits = n - 32 * k;
      out.words[k] &= bits <= 0 ? 0 : (1 << bits) - 1;
    }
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

  async selectPolygon(coords, ringOffsets = null) {
    this._indexed();
    return this._selection(this.live().selectPolygon(coords, ringOffsets ?? undefined));
  }

  async selectWhere(column, op, args = []) {
    if (column !== 'values' && column !== 'categories') {
      throw new RangeError(`unknown column ${JSON.stringify(column)}, expected values or categories`);
    }
    const sel = this.live().select(column, op, Array.from(args));
    try {
      return this._selection(sel.words());
    } finally {
      sel.free();
    }
  }

  async assignLabel(selection, label) {
    if (!Number.isInteger(label) || label < -(2 ** 31) || label >= 2 ** 31) {
      throw new RangeError(`label ${label} is not an int32`);
    }
    if (!this.hasCats) throw new RangeError('these points were uploaded without categories');
    if (selection.length !== this.n) {
      throw new RangeError(`a selection of ${selection.length} rows cannot label ${this.n} points`);
    }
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

// Same check and message as the other backends.
function checkRange([lo, hi], n, name) {
  const scale = n / (hi - lo);
  if (!(Number.isFinite(lo) && Number.isFinite(hi) && Number.isFinite(scale) && scale > 0)) {
    throw new Error(`invalid ${name} range (${lo}, ${hi}): must be finite with lo < hi`);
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
          upload: (/** @type {any[]} */ ...args) => new WasmPoints(mod, ...args),
          // For the datashader-core algorithms that run on the main thread (cluster labels).
          module: mod,
        };
      })();
      try {
        return await loading;
      } catch (e) {
        // A failed load stays failed (no refetch per upload); 'auto' moves on to the CPU.
        if (explicit) throw new Error(`backend 'wasm' failed to load: ${e instanceof Error ? e.message : e}`);
        console.warn('datashader-wasm failed to load, using the next backend:', e);
        return null;
      }
    },
    { auto },
  );
}
