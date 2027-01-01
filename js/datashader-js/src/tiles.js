// The Web Mercator pixel grid of slippy-map tiles, the normalization tiles share, and a tile
// cache. The grid functions compute cell edges with the expression datashader-core's tiles
// module uses, in the same order, so a tile and an aligned view have bit-identical ranges on
// every backend. See docs/notes/basemap-alignment.md.

const EARTH_RADIUS = 6378137;
/** Half the width of the Web Mercator square in metres. */
export const HALF_WORLD = Math.PI * EARTH_RADIUS;
/** Width of the Web Mercator square in metres. */
export const WORLD = 2 * HALF_WORLD;
/** Deepest grid level. */
export const MAX_LEVEL = 30;
/** Deepest tile zoom. */
export const MAX_TILE_ZOOM = 24;
/** Distance to a cell edge, in cells, within which a range end counts as on the edge. */
export const EDGE_TOLERANCE = 1e-6;
const MAX_EXTENT_CELLS = 2 ** 53;
// Extents of at most this many cells are counted on a dense grid, larger ones by sorting keys.
const DENSE_CELLS = 2 ** 24;
const NBINS = 256 * 256;

/**
 * Side in metres of a cell of grid `level`: the square divided by 2^(level + 8), exact.
 * @param {number} level
 */
export const cellSize = (level) => WORLD / 2 ** (level + 8);

/**
 * Position in metres of cell edge `i` of `level` from the south-west corner of the square.
 * @param {number} level
 * @param {number} i
 */
export const edge = (level, i) => -HALF_WORLD + i * cellSize(level);

/**
 * The grid level whose cells are closest to `metresPerPixel` on a log scale, as deck.gl and
 * MapLibre round a fractional zoom to a tile zoom: floor(log2(WORLD / (256 m)) + 0.5).
 * @param {number} metresPerPixel
 */
export function gridLevel(metresPerPixel) {
  if (!(metresPerPixel > 0 && Number.isFinite(metresPerPixel))) {
    throw new Error(`metres per pixel must be finite and positive, got ${metresPerPixel}`);
  }
  const level = Math.floor(Math.log2(WORLD / (256 * metresPerPixel)) + 0.5);
  return Math.min(Math.max(level, 0), MAX_LEVEL);
}

function snapDown(v, level) {
  const q = (v + HALF_WORLD) / cellSize(level);
  const r = Math.round(q);
  return Math.abs(q - r) <= EDGE_TOLERANCE ? r : Math.floor(q);
}

function snapUp(v, level) {
  const q = (v + HALF_WORLD) / cellSize(level);
  const r = Math.round(q);
  return Math.abs(q - r) <= EDGE_TOLERANCE ? r : Math.ceil(q);
}

/**
 * Cells of one grid level: columns cols[0]..cols[1] and rows rows[0]..rows[1] (from the south),
 * with their ranges in metres and size.
 * @typedef {{level: number, cols: [number, number], rows: [number, number],
 *   xRange: [number, number], yRange: [number, number], width: number, height: number}} MapGrid
 */

function grid(level, cols, rows) {
  return {
    level,
    cols,
    rows,
    xRange: [edge(level, cols[0]), edge(level, cols[1])],
    yRange: [edge(level, rows[0]), edge(level, rows[1])],
    width: cols[1] - cols[0],
    height: rows[1] - rows[0],
  };
}

/**
 * The cells of `level` covering the ranges (metres), snapped outward to cell edges; an end
 * within EDGE_TOLERANCE cells of an edge stays on it.
 * @param {[number, number]} xRange
 * @param {[number, number]} yRange
 * @param {number} level
 * @returns {MapGrid}
 */
export function snapToLevel(xRange, yRange, level) {
  if (!(Number.isInteger(level) && level >= 0 && level <= MAX_LEVEL)) throw new Error(`level must be an integer between 0 and ${MAX_LEVEL}`);
  const ok = ([a, b]) => Number.isFinite(a) && Number.isFinite(b) && a < b;
  if (!ok(xRange) || !ok(yRange)) throw new Error('ranges must be finite and increasing');
  const c0 = snapDown(xRange[0], level), r0 = snapDown(yRange[0], level);
  const c1 = Math.max(snapUp(xRange[1], level), c0 + 1), r1 = Math.max(snapUp(yRange[1], level), r0 + 1);
  return grid(level, [c0, c1], [r0, r1]);
}

/**
 * The map's pixel grid for a view of the ranges (metres) drawn `width` x `height` device
 * pixels: the level closest to the coarser axis's resolution, snapped outward.
 * @param {[number, number]} xRange
 * @param {[number, number]} yRange
 * @param {number} width
 * @param {number} height
 * @returns {MapGrid}
 */
export function mapGrid(xRange, yRange, width, height) {
  if (!(width > 0 && height > 0)) throw new Error('width and height must be positive');
  const res = Math.max((xRange[1] - xRange[0]) / width, (yRange[1] - yRange[0]) / height);
  return snapToLevel(xRange, yRange, gridLevel(res));
}

function checkTile(z, x, y) {
  if (!(Number.isInteger(z) && z >= 0 && z <= MAX_TILE_ZOOM)) throw new Error(`tile zoom must be an integer between 0 and ${MAX_TILE_ZOOM}, got ${z}`);
  const n = 2 ** z;
  if (!(Number.isInteger(x) && Number.isInteger(y) && x >= 0 && y >= 0 && x < n && y < n)) {
    throw new Error(`tile ${z}/${x}/${y} is outside the ${n} x ${n} tiles of zoom ${z}`);
  }
}

/**
 * The grid level of a `tileSize`-pixel tile's pixels at zoom `z`.
 * @param {number} z
 * @param {number} tileSize 256 or 512
 */
export function tileLevel(z, tileSize = 256) {
  if (tileSize !== 256 && tileSize !== 512) throw new Error(`tileSize must be 256 or 512, got ${tileSize}`);
  return z + (tileSize === 512 ? 1 : 0);
}

/**
 * The cells of a `tileSize`-pixel XYZ tile (rows from the north), widened by `margin` cells.
 * @param {number} z
 * @param {number} x
 * @param {number} y
 * @param {number} [tileSize=256]
 * @param {number} [margin=0]
 * @returns {MapGrid}
 */
export function tileGrid(z, x, y, tileSize = 256, margin = 0) {
  checkTile(z, x, y);
  const level = tileLevel(z, tileSize);
  const south = 2 ** z - 1 - y;
  return grid(level, [x * tileSize - margin, (x + 1) * tileSize + margin], [south * tileSize - margin, (south + 1) * tileSize + margin]);
}

/**
 * Ranges in metres of XYZ tile z/x/y.
 * @returns {[[number, number], [number, number]]}
 */
export function tileBounds(z, x, y) {
  const g = tileGrid(z, x, y);
  return [g.xRange, g.yRange];
}

/**
 * Inclusive tile column and row ranges (rows from the north) at zoom `z` meeting the view, or
 * null when it misses the square.
 * @param {[number, number]} xRange
 * @param {[number, number]} yRange
 * @param {number} z
 * @returns {{x: [number, number], y: [number, number]} | null}
 */
export function tilesCovering(xRange, yRange, z) {
  z = Math.min(z, MAX_TILE_ZOOM);
  const n = 2 ** z;
  if (!(xRange[0] < xRange[1] && yRange[0] < yRange[1])) return null;
  const tile = (i) => Math.floor(i / 256);
  // At least one cell, as in snap(): a sliver on a tile edge snaps to an empty range.
  const x0 = snapDown(xRange[0], z), y0 = snapDown(yRange[0], z);
  const c0 = tile(x0), c1 = tile(Math.max(snapUp(xRange[1], z), x0 + 1) - 1);
  const s0 = tile(y0), s1 = tile(Math.max(snapUp(yRange[1], z), y0 + 1) - 1);
  if (c1 < 0 || s1 < 0 || c0 >= n || s0 >= n) return null;
  const clamp = (v) => Math.min(Math.max(v, 0), n - 1);
  return { x: [clamp(c0), clamp(c1)], y: [n - 1 - clamp(s1), n - 1 - clamp(s0)] };
}

/**
 * A tile as the u64 id its wire frame carries: z << 58 | x << 29 | y.
 * @returns {bigint}
 */
export function tileId(z, x, y) {
  checkTile(z, x, y);
  return (BigInt(z) << 58n) | (BigInt(x) << 29n) | BigInt(y);
}

/**
 * The tile of a tileId.
 * @param {bigint} id
 * @returns {[number, number, number]}
 */
export function tileOfId(id) {
  const z = Number(id >> 58n), x = Number((id >> 29n) & 0x1fffffffn), y = Number(id & 0x1fffffffn);
  checkTile(z, x, y);
  return [z, x, y];
}

/**
 * The colour normalization every tile of one grid level shades with: over the non-empty cells
 * of the whole dataset at that level, their number, the span of their values and the eq_hist
 * table (`step`: y at the last x at or below a value; otherwise interpolated like np.interp).
 * The same object datashader_rs.tiles returns as a dict.
 * @typedef {{level: number, cells: number, span: [number, number] | null,
 *   eq: {step: boolean, x: ArrayLike<number>, y: ArrayLike<number>} | null}} Normalization
 */

/**
 * The normalization of these non-empty cell values.
 * @param {number} level
 * @param {Float64Array} values
 * @param {boolean} integer Counts, whose eq_hist is exact below NBINS levels.
 * @returns {Normalization}
 */
export function normalizationOf(level, values, integer) {
  const n = values.length;
  if (n === 0) return { level, cells: 0, span: null, eq: null };
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  let eq;
  if (integer && hi - lo < NBINS) {
    const hist = new Float64Array(hi - lo + 1);
    for (let i = 0; i < n; i++) hist[values[i] - lo]++;
    const x = [], y = [];
    for (let k = 0, run = 0; k < hist.length; k++) {
      if (hist[k] > 0) {
        run += hist[k];
        x.push(lo + k);
        y.push(run / n);
      }
    }
    eq = { step: true, x, y };
  } else if (hi === lo) {
    eq = { step: true, x: [lo], y: [1] };
  } else {
    const width = (hi - lo) / NBINS;
    const hist = new Float64Array(NBINS);
    for (let i = 0; i < n; i++) hist[Math.min(Math.floor((values[i] - lo) / width), NBINS - 1)]++;
    const x = [], y = [];
    for (let k = 0, run = 0; k < NBINS; k++) {
      if (hist[k] > 0) {
        run += hist[k];
        x.push(lo + (k + 0.5) * width);
        y.push(run / n);
      }
    }
    eq = { step: false, x, y };
  }
  return { level, cells: n, span: [lo, hi], eq };
}

/**
 * The cumulative share a Normalization's eq_hist table gives `v`.
 * @param {NonNullable<Normalization['eq']>} eq
 * @param {number} v
 */
export function applyEq(eq, v) {
  const { x, y } = eq;
  const n = x.length;
  if (v !== v) return NaN;
  if (v <= x[0]) return y[0];
  if (v >= x[n - 1]) return y[n - 1];
  let a = 0, b = n - 1;
  while (b - a > 1) {
    const m = (a + b) >> 1;
    if (x[m] <= v) a = m;
    else b = m;
  }
  return eq.step ? y[a] : y[a] + ((y[a + 1] - y[a]) * (v - x[a])) / (x[a + 1] - x[a]);
}

// Bounds of the cells the kept rows fall in at `level` (inclusive), or null.
function extent(x, y, keep, level) {
  const inv = 1 / cellSize(level), cells = 2 ** (level + 8);
  let c0 = Infinity, c1 = -Infinity, r0 = Infinity, r1 = -Infinity;
  for (let i = 0; i < x.length; i++) {
    if (keep != null && !keep(i)) continue;
    const c = Math.floor((x[i] + HALF_WORLD) * inv), r = Math.floor((y[i] + HALF_WORLD) * inv);
    if (!(c >= 0 && r >= 0 && c < cells && r < cells)) continue;
    if (c < c0) c0 = c;
    if (c > c1) c1 = c;
    if (r < r0) r0 = r;
    if (r > r1) r1 = r;
  }
  return c0 > c1 ? null : [c0, c1, r0, r1];
}

/**
 * The Normalization of `reduction` at grid `level` over points in Web Mercator metres (only
 * the rows `keep(i)` accepts, when given): the values of the non-empty cells of the whole
 * square at that level, the same numbers datashader-core's `tiles::normalization` computes.
 * Extents past 2^53 cells at `level` are counted at the deepest level within that.
 * @param {ArrayLike<number>} x
 * @param {ArrayLike<number>} y
 * @param {ArrayLike<number> | null} values Needed for sum, mean, min and max.
 * @param {'count' | 'sum' | 'mean' | 'min' | 'max'} reduction
 * @param {number} level
 * @param {((i: number) => boolean) | null} [keep]
 * @returns {Normalization}
 */
export function normalization(x, y, values, reduction, level, keep = null) {
  if (!['count', 'sum', 'mean', 'min', 'max'].includes(reduction)) throw new Error(`no tile normalization for '${reduction}'`);
  if (reduction !== 'count' && values == null) throw new Error(`${reduction} needs a values column`);
  let box = extent(x, y, keep, level);
  if (box == null) return { level, cells: 0, span: null, eq: null };
  let [c0, c1, r0, r1] = box;
  while (level > 0 && (c1 - c0 + 1) * (r1 - r0 + 1) > MAX_EXTENT_CELLS) {
    level--;
    c0 = Math.floor(c0 / 2);
    c1 = Math.floor(c1 / 2);
    r0 = Math.floor(r0 / 2);
    r1 = Math.floor(r1 / 2);
  }
  const inv = 1 / cellSize(level), cells = 2 ** (level + 8);
  const w = c1 - c0 + 1, ncell = w * (r1 - r0 + 1);
  const n = x.length;
  // The key of each kept row's cell within the extent, -1 for the others.
  const key = (i) => {
    if (keep != null && !keep(i)) return -1;
    const c = Math.floor((x[i] + HALF_WORLD) * inv), r = Math.floor((y[i] + HALF_WORLD) * inv);
    if (!(c >= 0 && r >= 0 && c < cells && r < cells)) return -1;
    return (r - r0) * w + (c - c0);
  };
  const v = reduction === 'count' ? null : values;
  let count, acc;
  // Accumulated in row order, as the core adds after its stable sort.
  const add = (s, i) => {
    if (v == null) {
      count[s]++;
      return;
    }
    const val = v[i];
    if (val !== val) return;
    if (count[s] === 0) acc[s] = val;
    else if (reduction === 'sum' || reduction === 'mean') acc[s] += val;
    else if (reduction === 'min') acc[s] = Math.min(acc[s], val);
    else acc[s] = Math.max(acc[s], val);
    count[s]++;
  };
  if (ncell <= DENSE_CELLS) {
    count = new Uint32Array(ncell);
    acc = v == null ? null : new Float64Array(ncell);
    for (let i = 0; i < n; i++) {
      const k = key(i);
      if (k >= 0) add(k, i);
    }
  } else {
    // Sparse extents: an open-addressing table of the occupied cells' keys (below 2^53),
    // grown at half load. Which slot a cell lands in does not change the normalization.
    let cap = 1 << 16, used = 0;
    let keys = new Float64Array(cap).fill(-1);
    count = new Uint32Array(cap);
    acc = v == null ? null : new Float64Array(cap);
    const find = (k) => {
      let h = Math.imul((k >>> 0) ^ Math.imul((k / 4294967296) >>> 0, 0x27d4eb2d), 0x9e3779b1);
      h = (h ^ (h >>> 15)) & (cap - 1);
      while (keys[h] !== k && keys[h] !== -1) h = (h + 1) & (cap - 1);
      return h;
    };
    const grow = () => {
      const oldKeys = keys, oldCount = count, oldAcc = acc;
      cap *= 2;
      keys = new Float64Array(cap).fill(-1);
      count = new Uint32Array(cap);
      acc = oldAcc == null ? null : new Float64Array(cap);
      for (let j = 0; j < oldKeys.length; j++) {
        if (oldKeys[j] === -1) continue;
        const h = find(oldKeys[j]);
        keys[h] = oldKeys[j];
        count[h] = oldCount[j];
        if (acc != null) acc[h] = oldAcc[j];
      }
    };
    for (let i = 0; i < n; i++) {
      const k = key(i);
      if (k < 0) continue;
      let h = find(k);
      if (keys[h] === -1) {
        if (2 * (used + 1) > cap) {
          grow();
          h = find(k);
        }
        keys[h] = k;
        used++;
      }
      add(h, i);
    }
  }
  const ncells = count.length;
  let filled = 0;
  for (let s = 0; s < ncells; s++) if (count[s] > 0) filled++;
  const out = new Float64Array(filled);
  for (let s = 0, j = 0; s < ncells; s++) {
    if (count[s] === 0) continue;
    out[j++] = v == null ? count[s] : reduction === 'mean' ? acc[s] / count[s] : acc[s];
  }
  return normalizationOf(level, out, reduction === 'count');
}

/**
 * A least-recently-used map with a byte budget; `onEvict` gets every value it drops.
 */
export class TileCache {
  /**
   * @param {{maxBytes?: number, maxEntries?: number, onEvict?: (value: any, key: string) => void}} [options]
   */
  constructor({ maxBytes = 64 * 2 ** 20, maxEntries = 4096, onEvict = () => {} } = {}) {
    this.maxBytes = maxBytes;
    this.maxEntries = maxEntries;
    this.onEvict = onEvict;
    /** @type {Map<string, {value: any, bytes: number}>} */
    this.map = new Map();
    this.bytes = 0;
    this.stats = { hits: 0, misses: 0, evictions: 0 };
  }

  get size() {
    return this.map.size;
  }

  has(key) {
    return this.map.has(key);
  }

  get(key) {
    const e = this.map.get(key);
    if (e == null) {
      this.stats.misses++;
      return undefined;
    }
    this.map.delete(key);
    this.map.set(key, e);
    this.stats.hits++;
    return e.value;
  }

  /** The value without counting a hit or refreshing it. */
  peek(key) {
    return this.map.get(key)?.value;
  }

  set(key, value, bytes = 0) {
    const old = this.map.get(key);
    if (old != null) {
      this.map.delete(key);
      this.bytes -= old.bytes;
      if (old.value !== value) this.onEvict(old.value, key);
    }
    this.map.set(key, { value, bytes });
    this.bytes += bytes;
    while ((this.bytes > this.maxBytes || this.map.size > this.maxEntries) && this.map.size > 1) {
      const [k, e] = this.map.entries().next().value;
      this.map.delete(k);
      this.bytes -= e.bytes;
      this.stats.evictions++;
      this.onEvict(e.value, k);
    }
  }

  clear() {
    for (const [k, e] of this.map) this.onEvict(e.value, k);
    this.map.clear();
    this.bytes = 0;
  }
}

/**
 * A tile: zoom, column and row (from the north).
 * @typedef {{z: number, x: number, y: number}} Tile
 */

/**
 * Renders, shades and caches XYZ tiles. The host supplies `render`, which aggregates one tile
 * (its grid, margin included) and resolves to an aggregate on the CPU, and `normalize`, which
 * resolves to the Normalization of a grid level; the engine shades each tile with its zoom's
 * normalization (so tiles agree at their seams), crops the margin a spread needs, and keeps
 * images, aggregates and normalizations in LRU caches keyed by the tile and by `setKey`'s
 * aggregation key and `setStyle`'s shading. A new key or style makes new cache keys, so
 * tiles of a previous window or colormap are found again when it comes back; `invalidate`
 * drops everything (new data).
 */
export class TileEngine {
  /**
   * @param {{tileSize?: 256 | 512,
   *   render: (tile: Tile & {grid: MapGrid, margin: number, key: string}) => Promise<any>,
   *   normalize: (level: number, key: string) => Promise<Normalization>,
   *   shade: (agg: any, opts: any) => ImageData,
   *   present?: (image: ImageData, tile: Tile) => any, release?: (handle: any) => void,
   *   onTile?: (tile: Tile) => void, onError?: (error: unknown) => void,
   *   maxBytes?: number, aggregateBytes?: number, concurrency?: number}} options
   */
  constructor({ tileSize = 256, render, normalize, shade, present = (img) => img, release = () => {}, onTile = () => {}, onError = (e) => console.error(e),
    maxBytes = 96 * 2 ** 20, aggregateBytes = 64 * 2 ** 20, concurrency = 4 }) {
    this.tileSize = tileSize;
    this.renderTile = render;
    this.normalize = normalize;
    this.shadeFn = shade;
    this.present = present;
    this.release = release;
    this.onTile = onTile;
    this.onError = onError;
    this.concurrency = concurrency;
    this.images = new TileCache({ maxBytes, onEvict: (h) => release(h) });
    this.aggs = new TileCache({ maxBytes: aggregateBytes, onEvict: (a) => a?.destroy?.() });
    this.norms = new TileCache({ maxEntries: 64 });
    this.key = '';
    this.style = { opts: {}, key: '' };
    this.queue = [];
    this.inflight = new Map();
    this.rendering = new Map();
    // Image keys whose render failed: not asked again until invalidate().
    this.failures = new Set();
    this.destroyed = false;
    this.gen = 0;
    this.stats = { renders: 0, shades: 0, normalizations: 0, errors: 0 };
  }

  /** The aggregation key: data, reduction, columns and time window. */
  setKey(key) {
    if (key === this.key) return;
    this.key = key;
    this.queue = [];
  }

  /**
   * Shading options for datashader-js `shade`; `spread` (pixels) makes tiles render with a
   * margin of that many cells. dynspread, a per-image choice, is not applied.
   */
  setStyle(opts) {
    const key = JSON.stringify(opts);
    if (key === this.style.key) return;
    this.style = { opts, key };
    this.queue = [];
  }

  /** Drops every cached tile, aggregate and normalization. */
  invalidate() {
    this.gen++;
    this.images.clear();
    this.aggs.clear();
    this.norms.clear();
    this.rendering.clear();
    this.failures.clear();
    this.queue = [];
  }

  get margin() {
    const px = this.style.opts.spread?.px ?? 0;
    return Math.max(0, Math.min(64, Math.round(px)));
  }

  tileKey({ z, x, y }) {
    return `${z}/${x}/${y}@${this.tileSize}`;
  }

  imageKey(tile) {
    return `${this.key}|${this.style.key}|${this.tileKey(tile)}`;
  }

  /** The cached image of `tile` under the current key and style, or undefined. */
  image(tile) {
    return this.images.get(this.imageKey(tile));
  }

  /** Whether `tile` is cached without touching the LRU order. */
  cached(tile) {
    return this.images.has(this.imageKey(tile));
  }

  /** Whether rendering `tile` under the current key and style failed. */
  failed(tile) {
    return this.failures.has(this.imageKey(tile));
  }

  /**
   * The cached images of `tiles`, starting the missing ones (in the given order, the first
   * first); earlier requests not in `tiles` are dropped from the queue, while those already
   * rendering finish and are cached.
   * @param {Tile[]} tiles
   * @returns {Map<string, any>} Image handles by `z/x/y`.
   */
  request(tiles) {
    const out = new Map();
    const queue = [];
    for (const t of tiles) {
      const img = this.image(t);
      if (img !== undefined) out.set(`${t.z}/${t.x}/${t.y}`, img);
      else if (!this.inflight.has(this.imageKey(t)) && !this.failures.has(this.imageKey(t))) queue.push(t);
    }
    this.queue = queue;
    this.pump();
    return out;
  }

  /** Whether nothing is queued or rendering. */
  get idle() {
    return this.queue.length === 0 && this.inflight.size === 0;
  }

  pump() {
    while (!this.destroyed && this.inflight.size < this.concurrency && this.queue.length > 0) {
      const tile = /** @type {Tile} */ (this.queue.shift());
      const key = this.imageKey(tile);
      if (this.images.has(key) || this.inflight.has(key)) continue;
      const job = this.load(tile, key).finally(() => {
        this.inflight.delete(key);
        this.pump();
      });
      this.inflight.set(key, job);
    }
  }

  async normalizationFor(level, key) {
    const nk = `${key}|${level}`;
    let p = this.norms.get(nk);
    if (p === undefined) {
      this.stats.normalizations++;
      p = this.normalize(level, key);
      this.norms.set(nk, p);
      p.catch(() => this.norms.peek(nk) === p && this.norms.map.delete(nk));
    }
    return p;
  }

  // One render per aggregate: a style change while a tile renders queues the same tile under
  // a new image key, and both loads share the aggregate (and, on a server, its request).
  aggregateFor(ak, job) {
    let p = this.rendering.get(ak);
    if (p === undefined) {
      const gen = this.gen;
      this.stats.renders++;
      p = Promise.resolve(this.renderTile(job));
      const q = p;
      this.rendering.set(ak, q);
      const done = () => this.rendering.get(ak) === q && this.rendering.delete(ak);
      q.then((agg) => {
        done();
        if (gen !== this.gen || this.destroyed) agg?.destroy?.();
        else this.aggs.set(ak, agg, agg?.data?.byteLength ?? 0);
      }, done);
    }
    return p;
  }

  async load(tile, key) {
    const gen = this.gen;
    const aggKey = this.key, style = this.style;
    const margin = this.margin;
    try {
      const grid = tileGrid(tile.z, tile.x, tile.y, this.tileSize, margin);
      const ak = `${aggKey}|${this.tileKey(tile)}|${margin}`;
      let agg = this.aggs.get(ak);
      const normP = this.normalizationFor(grid.level, aggKey);
      if (agg === undefined) {
        agg = await this.aggregateFor(ak, { ...tile, grid, margin, key: aggKey });
        if (gen !== this.gen || this.destroyed) return;
      }
      const norm = await normP;
      if (gen !== this.gen || this.destroyed) return;
      const img = this.shadeFn(agg, { ...style.opts, normalization: norm });
      this.stats.shades++;
      const s = this.tileSize;
      const cropped = margin > 0 ? crop(img, margin, s) : img;
      const handle = await this.present(cropped, tile);
      if (gen !== this.gen || this.destroyed) return this.release(handle);
      this.images.set(`${aggKey}|${style.key}|${this.tileKey(tile)}`, handle, s * s * 4);
      if (key === this.imageKey(tile)) this.onTile(tile);
    } catch (error) {
      this.stats.errors++;
      if (gen === this.gen) this.failures.add(key);
      if (!this.destroyed) this.onError(error);
    }
  }

  destroy() {
    this.destroyed = true;
    this.queue = [];
    this.rendering.clear();
    this.images.clear();
    this.aggs.clear();
    this.norms.clear();
  }
}

function crop(img, margin, size) {
  const out = new Uint8ClampedArray(size * size * 4);
  const w = img.width;
  for (let r = 0; r < size; r++) {
    const src = ((r + margin) * w + margin) * 4;
    out.set(img.data.subarray(src, src + size * 4), r * size * 4);
  }
  return new ImageData(out, size, size);
}

/**
 * The tiles of zoom `z` covering a view, nearest the view's centre first.
 * @param {[number, number]} xRange
 * @param {[number, number]} yRange
 * @param {number} z
 * @param {number} [maxTiles=256]
 * @returns {Tile[]}
 */
export function visibleTiles(xRange, yRange, z, maxTiles = 256) {
  const cover = tilesCovering(xRange, yRange, z);
  if (cover == null) return [];
  const tiles = [];
  const cx = (cover.x[0] + cover.x[1]) / 2, cy = (cover.y[0] + cover.y[1]) / 2;
  for (let x = cover.x[0]; x <= cover.x[1]; x++) {
    for (let y = cover.y[0]; y <= cover.y[1]; y++) tiles.push({ z, x, y });
  }
  tiles.sort((a, b) => Math.hypot(a.x - cx, a.y - cy) - Math.hypot(b.x - cx, b.y - cy));
  return tiles.slice(0, maxTiles);
}

/**
 * The tile zoom whose `tileSize`-pixel tiles are closest to one tile pixel per device pixel
 * for a view of `metresPerPixel` (device pixels), as deck.gl's TileLayer rounds.
 * @param {number} metresPerPixel
 * @param {256 | 512} [tileSize=256]
 */
export function tileZoom(metresPerPixel, tileSize = 256) {
  return Math.max(0, Math.min(MAX_TILE_ZOOM, gridLevel(metresPerPixel) - (tileSize === 512 ? 1 : 0)));
}
