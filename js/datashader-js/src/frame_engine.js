// The interactive loop behind DatashaderLayer, with nothing of deck.gl in it: resident points,
// one frame per view (aggregated here or asked of a server), shading, selections and hover
// reads. A host gives it the view's ranges and device-pixel size and turns each shaded image into
// whatever it draws with (`present`); datashader-bokeh's DatashaderRenderer runs the same loop
// inside Bokeh, and the rules here (frame sizes, latest-wins rendering, request debounce, stale
// answers, selection layers, device-loss recovery) are the same as there.

import * as ds from './datashader.js';
import { PLANES, asBytes, readCpuCell } from './aggregate_wire.js';
import { parseHexRgb } from './gpu_spread.js';
import { Selection } from './selection.js';
import { uploadTracks } from './tracks.js';
import { normalization as tileNormalization } from './tiles.js';

export { parseHexRgb };

/**
 * Options and defaults, named as on datashader-bokeh's DatashaderRenderer.
 * @type {Readonly<Record<string, any>>}
 */
export const RENDER_DEFAULTS = Object.freeze({
  agg: 'count',
  how: 'eq_hist',
  cmap: 'viridis',
  color_key: null,
  color_baseline: null,
  shading: 'mix',
  lightness: [0.35, 0.9],
  alpha: 255,
  min_alpha: 40,
  spread: 0,
  shape: 'circle',
  dynspread: true,
  threshold: 0.5,
  max_px: 3,
  background: null,
  show_selection: true,
  selection_color: null,
  nonselection_color: null,
  nonselection_alpha: 0.2,
  backend: 'auto',
  max_client_bytes: null,
  max_server_pixels: 4_000_000,
  max_server_bytes: 64 * 2 ** 20,
  server_color_sum_categories: 8,
});

export const REQUEST_DEBOUNCE_MS = 50;
const MAX_LOSSES = 3;
const LOSS_WINDOW_MS = 10_000;
const NO_ID = 2n ** 64n - 1n;
const MAX_SAFE = BigInt(Number.MAX_SAFE_INTEGER);
const CELL_CACHE = 64;
// datashader-bokeh's default max_client_bytes, less on devices that report little memory.
const CLIENT_BYTES = 192 * 2 ** 20;
const CLIENT_BYTES_PER_GB = 24 * 2 ** 20;
// Python is trusted to send selections of its own dataset, so the bound is the format's.
const MAX_SELECTION_ROWS = 2 ** 32 - 1;

/** @typedef {{type: 'box', x_range: [number, number], y_range: [number, number]}
 *   | {type: 'polygon', polygon: [number, number][]}
 *   | {type: 'Polygon', coordinates: number[][][]}
 *   | {type: 'MultiPolygon', coordinates: number[][][][]}} Geometry */
/** @typedef {'replace' | 'append' | 'intersect' | 'subtract' | 'xor'} SelectMode */
/** @typedef {{xRange: [number, number], yRange: [number, number], width: number, height: number}} View */

/**
 * `current` combined with `next` as a Bokeh select tool's mode combines selections; `next` may
 * be modified.
 * @param {Selection | null} current
 * @param {Selection} next
 * @param {SelectMode} mode
 * @returns {Selection}
 */
export function combineSelections(current, next, mode) {
  if (mode === 'replace' || (current != null && current.length !== next.length)) return next;
  if (current == null) return mode === 'intersect' || mode === 'subtract' ? new Selection(next.length) : next;
  const out = current.clone();
  switch (mode) {
    case 'append':
      return out.or(next);
    case 'intersect':
      return out.and(next);
    case 'subtract':
      return out.andNot(next);
    case 'xor':
      return out.xor(next);
    default:
      throw new Error(`unknown selection mode '${mode}'`);
  }
}

const isNumber = (v) => typeof v === 'number' && Number.isFinite(v);

/**
 * GeoJSON polygons' rings under datashader-core's reader rules: arrays all the way down,
 * three or more vertices per ring and finite JSON numbers (no null, booleans or strings).
 * @param {any} polygons
 * @returns {number[][][]}
 */
function geoJsonRings(polygons) {
  const bad = () => new Error('expected a Polygon or MultiPolygon with finite coordinates');
  if (!Array.isArray(polygons)) throw bad();
  const rings = [];
  for (const polygon of polygons) {
    if (!Array.isArray(polygon)) throw bad();
    for (const ring of polygon) {
      if (!Array.isArray(ring) || ring.length < 3) throw bad();
      for (const p of ring) {
        if (!Array.isArray(p) || !isNumber(p[0]) || !isNumber(p[1])) throw bad();
      }
      rings.push(ring);
    }
  }
  return rings;
}

/**
 * The rows of `x`, `y` inside `geometry`, in float64, by datashader-core's rules: boxes include
 * their edges, polygons use the even-odd rule with core's crossing test. Edges are bucketed into horizontal bands, so each point tests only the
 * edges that cross its band, and a lasso of hundreds of vertices costs about what a box does.
 * @param {ArrayLike<number>} x
 * @param {ArrayLike<number>} y
 * @param {Geometry} geometry
 * @returns {Selection}
 */
export function selectRows(x, y, geometry) {
  const n = x.length;
  const sel = new Selection(n);
  const w = sel.words;
  if (geometry.type === 'box') {
    const [a, b] = geometry.x_range;
    const [c, d] = geometry.y_range;
    const x0 = Math.min(a, b), x1 = Math.max(a, b), y0 = Math.min(c, d), y1 = Math.max(c, d);
    for (let i = 0; i < n; i++) {
      const px = x[i], py = y[i];
      if (px >= x0 && px <= x1 && py >= y0 && py <= y1) w[i >>> 5] |= 1 << (i & 31);
    }
    return sel;
  }
  let rings;
  if (geometry.type === 'polygon') rings = [geometry.polygon];
  else if (geometry.type === 'Polygon') rings = geoJsonRings([geometry.coordinates]);
  else if (geometry.type === 'MultiPolygon') rings = geoJsonRings(geometry.coordinates);
  else throw new Error(`unknown geometry type '${/** @type {any} */ (geometry).type}'`);
  const m = rings.reduce((n, ring) => n + ring.length, 0);
  if (m < 3) return sel;
  // Close each ring independently, then count crossings across all edges together.
  const e = new Float64Array(4 * m);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  let offset = 0;
  for (const poly of rings) {
    for (let k = 0; k < poly.length; k++) {
      const j = k === 0 ? poly.length - 1 : k - 1;
      let ax = +poly[j][0], ay = +poly[j][1], bx = +poly[k][0], by = +poly[k][1];
      if (ay > by) [ax, ay, bx, by] = [bx, by, ax, ay];
      e.set([ax, ay, bx, by], offset);
      offset += 4;
      x0 = Math.min(x0, ax, bx);
      x1 = Math.max(x1, ax, bx);
      y0 = Math.min(y0, ay);
      y1 = Math.max(y1, by);
    }
  }
  if (!(y1 > y0) || !(x1 > x0)) return sel;
  const bands = Math.max(1, Math.min(1024, m));
  const bh = (y1 - y0) / bands;
  const bandOf = (v) => Math.min(bands - 1, Math.max(0, Math.floor((v - y0) / bh)));
  // Edges per band in CSR form.
  const counts = new Uint32Array(bands + 1);
  for (let k = 0; k < m; k++) {
    const b0 = bandOf(e[4 * k + 1]), b1 = bandOf(e[4 * k + 3]);
    for (let b = b0; b <= b1; b++) counts[b + 1]++;
  }
  for (let b = 0; b < bands; b++) counts[b + 1] += counts[b];
  const edges = new Uint32Array(counts[bands]);
  const fill = counts.slice(0, bands);
  for (let k = 0; k < m; k++) {
    const b0 = bandOf(e[4 * k + 1]), b1 = bandOf(e[4 * k + 3]);
    for (let b = b0; b <= b1; b++) edges[fill[b]++] = 4 * k;
  }
  for (let i = 0; i < n; i++) {
    const px = x[i], py = y[i];
    if (!(px >= x0 && px <= x1 && py >= y0 && py <= y1)) continue;
    const b = bandOf(py);
    let inside = false;
    for (let q = counts[b], end = counts[b + 1]; q < end; q++) {
      const o = edges[q];
      const ax = e[o], ay = e[o + 1], bx = e[o + 2], by = e[o + 3];
      // datashader-core's `crosses`: half-open in y, and the side decided by the sign of one
      // cross product, so this agrees with the server's index on points on an edge.
      if (ay <= py && py < by && (bx - ax) * (py - ay) - (px - ax) * (by - ay) > 0) inside = !inside;
    }
    if (inside) w[i >>> 5] |= 1 << (i & 31);
  }
  return sel;
}

/**
 * The largest size with the aspect of w x h whose pixels and bytes stay within the caps (the
 * rule of datashader-bokeh's capped_frame_size).
 * @param {number} w
 * @param {number} h
 * @param {number | null} maxPixels
 * @param {number | null} maxBytes
 * @param {number} bytesPerPixel
 * @returns {[number, number]}
 */
export function cappedFrameSize(w, h, maxPixels, maxBytes, bytesPerPixel) {
  let cap = Infinity;
  if (maxPixels != null && maxPixels > 0) cap = maxPixels;
  if (maxBytes != null && maxBytes > 0) cap = Math.min(cap, Math.floor(maxBytes / bytesPerPixel));
  if (w * h <= cap) return [w, h];
  const scale = Math.sqrt(cap / (w * h));
  let cw = Math.max(1, Math.floor(w * scale)), ch = Math.max(1, Math.floor(h * scale));
  while (cw * ch > cap && Math.max(cw, ch) > 1) {
    if (cw >= ch) cw--;
    else ch--;
  }
  return [cw, ch];
}

function defaultClientBytes() {
  const gb = typeof navigator !== 'undefined' ? /** @type {any} */ (navigator).deviceMemory : undefined;
  const bytes = gb != null && gb > 0 ? Math.min(CLIENT_BYTES, gb * CLIENT_BYTES_PER_GB) : CLIENT_BYTES;
  return Math.min(bytes, ds.DEFAULT_MEMORY_LIMIT);
}

// Bytes per pixel of an aggregate made here, the most any backend holds.
function clientBytesPerPixel(agg, ncat) {
  if (agg === 'color_sum') return 16;
  if (agg === 'predominance' || agg === 'entropy_count') return ds.SUMMARY_WORKING_WORDS[agg] * 4;
  if (agg === 'count_cat') return Math.max(1, ncat) * 4;
  if (agg === 'entropy' || agg === 'purity') return (Math.max(1, ncat) + 1) * 4;
  return agg === 'sum' || agg === 'mean' ? 20 : 4;
}

// Bytes per pixel of a server frame once decoded.
function frameBytesPerPixel(agg, ncat, summary) {
  if (summary === 'color_sum') return 16;
  if (summary === 'predominance') return 12;
  if (summary === 'entropy') return 8;
  return agg === 'count_cat' ? Math.max(1, ncat) * 4 : 4;
}

const COUNTED = new Set(['count', 'count_cat', 'color_sum', 'predominance', 'entropy_count']);
/** Reductions tile mode draws. */
export const TILE_AGGS = new Set(['count', 'sum', 'mean', 'min', 'max', 'count_cat']);

function rgbToHex(r, g, b) {
  return `#${[r, g, b].map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0')).join('')}`;
}

function parseColor(color) {
  if (color == null) return null;
  if (Array.isArray(color) || ArrayBuffer.isView(color)) {
    const c = /** @type {ArrayLike<number>} */ (color);
    return { hex: rgbToHex(c[0], c[1], c[2]), transparent: c.length >= 4 && Number(c[3]) === 0 };
  }
  const s = String(color).trim();
  if (s.toLowerCase() === 'transparent') return { hex: '#000000', transparent: true };
  let m = /^#([0-9a-f])([0-9a-f])([0-9a-f])([0-9a-f])?$/i.exec(s);
  if (m) {
    return {
      hex: `#${m[1]}${m[1]}${m[2]}${m[2]}${m[3]}${m[3]}`.toLowerCase(),
      transparent: m[4] != null && parseInt(m[4], 16) === 0,
    };
  }
  m = /^#([0-9a-f]{6})([0-9a-f]{2})?$/i.exec(s);
  if (m) {
    return {
      hex: `#${m[1]}`.toLowerCase(),
      transparent: m[2] != null && parseInt(m[2], 16) === 0,
    };
  }
  if (typeof OffscreenCanvas !== 'undefined' || typeof document !== 'undefined') {
    // Named colours and rgb() through the browser's own parser.
    const c = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(1, 1) : document.createElement('canvas');
    const ctx = /** @type {any} */ (c.getContext('2d'));
    ctx.fillStyle = '#000000';
    ctx.fillStyle = s;
    const v = String(ctx.fillStyle);
    if (v.startsWith('#')) return { hex: v.toLowerCase(), transparent: false };
    const rgb = /rgba?\(\s*(\d+)[,\s]+(\d+)[,\s]+(\d+)(?:[,\s/]+([\d.]+))?/.exec(v);
    if (rgb) {
      return {
        hex: rgbToHex(+rgb[1], +rgb[2], +rgb[3]),
        transparent: rgb[4] != null && Number(rgb[4]) === 0,
      };
    }
  }
  throw new Error(`unknown colour '${s}'`);
}

/** A '#rrggbb' colour from a CSS colour string or an [r, g, b(, a)] array of 0-255 values. */
export function hexColor(color) {
  return parseColor(color)?.hex ?? null;
}

function backgroundColor(color) {
  const parsed = parseColor(color);
  return parsed == null || parsed.transparent ? null : parsed.hex;
}

const rgbOf = (color) => parseHexRgb(/** @type {string} */ (hexColor(color)));

/**
 * Resident points, frames for the current view, selections and hover reads.
 *
 * `present(source, width, height)` turns a shaded image (a WebGPU canvas, valid until the next
 * shade, or ImageData) into a handle the host draws with, and `release(handle)` frees one; the
 * handles of a frame passed to `onFrame` belong to the host from then on.
 */
export class FrameEngine {
  /**
   * With `track` set in the data, rows are joined into one path per track id (see
   * {@link uploadTracks}): aggregation draws the paths as lines and selections select whole
   * tracks. Tracks need the 'wasm' backend.
   * @param {{present: (source: any, width: number, height: number) => any,
   *   release: (handle: any) => void, onFrame: (frame: any) => void,
   *   onError?: (error: unknown) => void}} host
   */
  constructor(host) {
    this.host = host;
    this.opts = { ...RENDER_DEFAULTS };
    /** @type {{x: ArrayLike<number>, y: ArrayLike<number>, values: ArrayLike<number> | null,
     *   categories: ArrayLike<number> | null, ncat: number, names: string[] | null,
     *   times?: any, timeUnit?: string, track?: ArrayLike<any> | null, maxGap?: number | null,
     *   maxJump?: number | null} | null} */
    this.data = null;
    /** The time window aggregated, as bigint bounds in one unit, or null for every row. */
    this.timeWindow = null;
    this.timeKey = null;
    this.dataGen = 0;
    /** @type {any} */
    this.source = null;
    /** @type {View | null} */
    this.view = null;
    this.viewAt = 0;
    this.stats = {
      uploads: 0, aggregations: 0, shades: 0, frames: 0, requests: 0, responses: 0, stale: 0,
      local_selections: 0, server_selections: 0, stale_selections: 0, cell_reads: 0, cell_cached: 0,
      device_losses: 0, gpu_errors: 0, backend: /** @type {string | null} */ (null),
      size: /** @type {[number, number] | null} */ (null),
      last_ms: /** @type {Record<string, number>} */ ({}),
    };
    this.busy = false;
    this.again = false;
    this.lastKey = null;
    this.points = null;
    this.pointsGen = -1;
    this.gpu = false;
    this.aggregate = null;
    this.aggKey = null;
    this.selAggs = null;
    this.gpuFrames = new Map();
    this.gpuFrameFailed = false;
    this.gpuLimit = null;
    this.clientBudget = 1;
    this.canvas = null;
    // Server mode.
    this.requestKey = null;
    /** @type {ReturnType<typeof setTimeout> | null} */
    this.requestTimer = null;
    this.nextId = 0;
    this.groupSeq = 0;
    this.drawnGroup = -1;
    /** @type {{all?: any, selected?: any, unselected?: any} | null} */
    this.serverAggs = null;
    this.serverSeq = 0;
    this.sending = 0;
    // Selections.
    /** @type {{sel: Selection | null, count: number, id: number} | null} */
    this.selection = null;
    this.selectionSeq = 0;
    this.selectId = 0;
    /** @type {{data: any, pts: any, dropped: boolean, ready: Promise<any>} | null} */
    this.index = null;
    // Hover reads, coalesced: while one is in flight, later positions only replace `cellNext`.
    this.cells = new Map();
    this.cellsOf = null;
    this.cellReading = false;
    this.cellNext = null;
    // Device loss.
    this.losses = [];
    this.lastLostGeneration = null;
    this.fallback = null;
    this.fallbackPending = false;
    this.destroyed = false;
    // Tile mode draws tiles instead: no frames for the view, no requests.
    this.paused = false;
    this.sourceSeq = 0;
    // The kept rows of the time window as a function of the row, for tile normalizations.
    this.windowRows = null;
    // Bumped by whatever drops the points or aggregates a render may be using (new data, another
    // backend or source, a device loss), so the render drops what it was making.
    this.epoch = 0;
    // Server frames replaced while a render may still shade them; destroyed by the next render.
    this.retiredFrames = [];
    this.stopLoss = ds.onDeviceLost((_info, ctx) => this.deviceLost(/** @type {any} */ (ctx).generation ?? null));
  }

  get backend() {
    return this.fallback ?? this.opts.backend;
  }

  /** Server mode: the frames come from `source`. */
  get server() {
    return this.source != null;
  }

  /** Whether frames, requests and reads are all settled (for tests and screenshots). */
  get idle() {
    return !this.busy && this.requestTimer == null && this.sending === 0 && !this.cellReading;
  }

  // ---------------------------------------------------------------- inputs

  setData(data) {
    // The local selection index and aggregation share the projected columns.
    this.data = data?.coordinates === 'lnglat'
      ? { ...data, ...ds.projectLngLat(data.x, data.y), coordinates: 'mercator' }
      : data;
    this.dataGen++;
    this.epoch++;
    this.selectId++;
    this.dropIndex();
    this.dropPoints();
    this.dropAggregate();
    if (this.selection != null && !this.server) this.selection = null;
    this.selectionSeq++;
    this.lastKey = null;
    this.update();
  }

  setOptions(opts) {
    const next = { ...RENDER_DEFAULTS, ...opts };
    const changed = (k) => JSON.stringify(next[k]) !== JSON.stringify(this.opts[k]);
    const reupload = changed('backend');
    this.opts = next;
    if (reupload) {
      this.epoch++;
      this.fallback = null;
      this.gpuFrameFailed = false;
      this.dropPoints();
      this.dropAggregate();
    }
    this.update();
  }

  setSource(source) {
    if (source === this.source) return;
    this.source = source ?? null;
    this.sourceSeq++;
    this.epoch++;
    if (this.source != null) this.dropIndex();
    this.selectId++;
    this.cancelRequest();
    this.requestKey = null;
    this.dropServerAggs();
    this.dropAggregate();
    this.selection = null;
    this.selectionSeq++;
    this.lastKey = null;
    // Responses to requests sent before the switch are dropped.
    this.drawnGroup = this.groupSeq;
    if (this.server) this.dropPoints();
    this.update();
  }

  /**
   * Only the rows whose time is inside `window` (see datashader.js TimeWindow) are drawn, on the
   * client as on the server; null draws every row.
   * @param {import('./time.js').TimeWindow | null} window
   */
  setTimeWindow(window) {
    const w = window == null ? null : ds.normalizeWindow(window);
    const key = w == null ? null : JSON.stringify([String(w.start), String(w.end), w.unit]);
    if (key === this.timeKey) return;
    this.timeWindow = w;
    this.timeKey = key;
    this.update();
  }

  /** @param {View} view */
  setView(view) {
    if (this.view && JSON.stringify(view) === JSON.stringify(this.view)) return;
    this.view = view;
    this.viewAt = performance.now();
    this.update();
  }

  update() {
    if (this.destroyed || this.paused) return;
    if (this.server) this.updateServer();
    this.schedule();
  }

  /** Stops (true) or resumes drawing frames of the view, as tile mode needs. */
  setPaused(paused) {
    if (paused === this.paused) return;
    this.paused = paused;
    if (paused) {
      this.cancelRequest();
      this.requestKey = null;
    } else {
      this.lastKey = null;
      this.update();
    }
  }

  // ---------------------------------------------------------------- tiles

  /** Why tile mode cannot draw the current data and options, or null. */
  tileProblem() {
    if (!TILE_AGGS.has(this.opts.agg)) return `tile mode draws ${[...TILE_AGGS].join(', ')}, not '${this.opts.agg}'`;
    if (this.opts.shading != null && this.opts.shading !== 'mix') return `shading '${this.opts.shading}' is not supported in tile mode`;
    if (!this.server && this.data?.track != null) return 'tile mode draws points, not tracks';
    if (!this.server && this.data?.coordinates === 'cartesian') return "tile mode needs 'lnglat' or 'mercator' coordinates";
    return null;
  }

  /** The aggregation key of tiles: data or source, reduction, columns and time window. */
  tileKey(tileSize) {
    const o = this.opts;
    const from = this.server ? ['server', this.sourceSeq] : ['client', this.dataGen, this.backend];
    return JSON.stringify([from, o.agg, o.values ?? null, o.category ?? null, o.categories ?? null, this.timeKey, tileSize]);
  }

  /**
   * The aggregate of one tile's grid (a tiles.js MapGrid) on the CPU: made here from the
   * resident points, or asked of the aggregateSource as `{tile, tile_size, tile_margin, ...}`.
   * @param {{z: number, x: number, y: number, grid: any, margin: number}} tile
   * @param {number} tileSize
   */
  async tileAggregate({ z, x, y, grid, margin }, tileSize) {
    const o = this.opts;
    if (this.server) {
      const request = {
        id: this.nextId++,
        tile: [z, x, y],
        tile_size: tileSize,
        tile_margin: margin,
        agg: o.agg,
        values: o.values ?? null,
        category: o.category ?? null,
        categories: o.categories ?? null,
        codecs: ['deflate'],
        ...this.windowRequest(),
      };
      this.stats.requests++;
      const buf = await this.source.request(request);
      this.stats.responses++;
      const agg = await ds.aggregateFromWire(buf, { worker: true });
      if (agg.width !== grid.width || agg.height !== grid.height) {
        throw new Error(`DatashaderLayer: tile ${z}/${x}/${y} came back ${agg.width}x${agg.height}, expected ${grid.width}x${grid.height}`);
      }
      return agg;
    }
    const points = await this.ensurePoints();
    const canvas = this.clientCanvas({ xRange: grid.xRange, yRange: grid.yRange }, [grid.width, grid.height]);
    const agg = await canvas.points(points, null, { agg: o.agg, timeWindow: this.timeWindow });
    this.stats.aggregations++;
    if (agg.data == null) await agg.read();
    return agg;
  }

  // time_window and time_unit of a request for the current window.
  windowRequest() {
    if (this.timeWindow == null) return {};
    const { start, end, unit } = this.timeWindow;
    const bound = (v) => (v == null ? null : -MAX_SAFE <= v && v <= MAX_SAFE ? Number(v) : String(v));
    return { time_window: [bound(start), bound(end)], time_unit: unit };
  }

  /**
   * The normalization of every tile of grid `level` (see tiles.js `normalization`): computed
   * here over the resident rows (those of the time window), or asked of the aggregateSource's
   * `normalization({level, agg, reduction, values, column, category, time_window, time_unit})`.
   * @param {number} level
   */
  async tileNormalization(level) {
    const o = this.opts;
    const reduction = o.agg === 'count_cat' ? 'count' : o.agg;
    if (this.server) {
      if (typeof this.source.normalization !== 'function') {
        throw new Error('DatashaderLayer: tile mode with an aggregateSource needs its normalization() method');
      }
      return this.source.normalization({
        level, agg: o.agg, reduction, values: o.values ?? null, column: o.values ?? null, category: o.category ?? null,
        ...this.windowRequest(),
      });
    }
    const data = /** @type {any} */ (this.data);
    if (data == null) return { level, cells: 0, span: null, eq: null };
    return tileNormalization(data.x, data.y, data.values, reduction, level, this.windowKeep());
  }

  // Whether each row is inside the time window, comparing the int64 times as word pairs.
  windowKeep() {
    const data = /** @type {any} */ (this.data);
    if (this.timeWindow == null || data?.times == null) return null;
    const key = `${this.dataGen}|${this.timeKey}`;
    if (this.windowRows?.key === key) return this.windowRows.keep;
    const unit = data.timeUnit ?? 'ms';
    const bounds = ds.windowBounds(this.timeWindow, unit);
    let keep;
    if (bounds == null) {
      keep = () => false;
    } else {
      const times = ds.toTimes(data.times, unit);
      const words = new Int32Array(times.buffer, times.byteOffset, times.length * 2);
      const split = (v) => [Number(BigInt.asIntN(32, v >> 32n)), Number(BigInt.asUintN(32, v))];
      const [lh, ll] = split(bounds[0]), [hh, hl] = split(bounds[1]);
      keep = (i) => {
        const h = words[2 * i + 1], l = words[2 * i] >>> 0;
        return (h > lh || (h === lh && l >= ll)) && (h < hh || (h === hh && l <= hl));
      };
    }
    this.windowRows = { key, keep };
    return keep;
  }

  // ---------------------------------------------------------------- shading options

  shadeOptions() {
    const o = this.opts;
    const key = o.color_key;
    let colorKey = null;
    if (Array.isArray(key)) colorKey = key.map((c) => hexColor(c));
    else if (key != null) colorKey = Object.fromEntries(Object.entries(key).map(([k, c]) => [k, hexColor(c)]));
    const cmap = typeof o.cmap === 'string' ? o.cmap : o.cmap.map(rgbOf);
    let spread = null;
    if (o.spread > 0) spread = { mode: 'spread', px: o.spread, shape: o.shape };
    else if (o.dynspread) spread = { mode: 'dynspread', threshold: o.threshold, maxPx: o.max_px, shape: o.shape };
    return {
      cmap,
      how: o.how,
      background: backgroundColor(o.background),
      colorKey,
      categoryNames: this.categoryNames(),
      alpha: o.alpha,
      minAlpha: o.min_alpha,
      colorBaseline: o.color_baseline,
      // datashader-js refuses the OKLab shadings for anything but count_cat.
      shading: o.agg === 'count_cat' ? o.shading : 'mix',
      lightness: o.lightness,
      spread,
    };
  }

  categoryNames() {
    return this.opts.categories ?? this.data?.names ?? null;
  }

  // count_cat shaded with the default colour mixing aggregates colour sums, and with
  // predominance or entropy shading just the planes those need (as DatashaderRenderer does).
  localAgg() {
    const { agg, shading, color_baseline } = this.opts;
    // Tracks aggregate count_cat only; it is shaded here.
    if (agg !== 'count_cat' || this.data?.track != null) return agg;
    if (shading !== 'mix') return shading === 'predominance' ? 'predominance' : 'entropy_count';
    return color_baseline != null && color_baseline > 0 ? agg : 'color_sum';
  }

  colorKeyRgb(ncat) {
    const { colorKey, categoryNames } = this.shadeOptions();
    try {
      return ds.resolveColorKey(colorKey ?? null, ncat, categoryNames);
    } catch {
      return null;
    }
  }

  // ---------------------------------------------------------------- rendering

  schedule() {
    if (this.destroyed) return;
    if (this.busy) {
      this.again = true;
      return;
    }
    void this.run();
  }

  async run() {
    this.busy = true;
    try {
      do {
        this.again = false;
        await this.renderOnce();
      } while (this.again && !this.destroyed);
    } finally {
      this.busy = false;
    }
  }

  frameKey() {
    const shade = JSON.stringify(this.shadeOptions());
    const sel = this.selectionStyle();
    if (this.server) return JSON.stringify(['server', this.serverSeq, shade, sel]);
    return JSON.stringify(['client', this.view, this.dataGen, this.localAgg(), this.opts.max_client_bytes, this.backend, shade, sel, this.timeKey, this.opts.track_density ?? 'segments']);
  }

  selectionStyle() {
    const o = this.opts;
    if (!o.show_selection || this.selection == null) return null;
    return [this.selectionSeq, o.selection_color, o.nonselection_color, o.nonselection_alpha];
  }

  async renderOnce() {
    if (this.destroyed || this.paused || (this.server ? this.serverAggs == null : this.view == null || this.data == null)) return;
    const key = this.frameKey();
    if (key === this.lastKey) return;
    const viewAt = this.viewAt;
    const epoch = this.epoch;
    const t0 = performance.now();
    for (const agg of this.retiredFrames) agg.destroy();
    this.retiredFrames = [];
    try {
      const { layers, agg } = this.server ? await this.serverFrame() : await this.clientFrame();
      if (this.destroyed || this.epoch !== epoch) {
        for (const l of layers) if (l.image != null) this.host.release(l.image);
        return;
      }
      const t2 = performance.now();
      this.lastKey = key;
      this.stats.frames++;
      this.stats.last_ms = { ...this.stats.last_ms, total: t2 - t0, view_to_frame: t2 - viewAt };
      this.host.onFrame({
        n: this.stats.frames,
        xRange: agg.xRange,
        yRange: agg.yRange,
        width: agg.width,
        height: agg.height,
        backend: this.server ? 'server' : this.points?.backend,
        layers,
        ms: { ...this.stats.last_ms },
      });
    } catch (error) {
      // setData already scheduled another pass for the newer data.
      if (error instanceof StaleError) return;
      if (error instanceof ds.DeviceLostError) {
        this.deviceLost(error.generation);
      } else if (error instanceof ds.GpuValidationError) {
        this.gpuFailed(error);
      } else if (this.destroyed || this.epoch !== epoch) {
        // The points or aggregate went away under the render; the next pass draws.
        return;
      } else {
        this.lastKey = key;
        this.host.onError?.(error);
      }
    }
  }

  // Throws StaleError, after destroying `made`, if the render's inputs were dropped meanwhile.
  checkEpoch(epoch, ...made) {
    if (this.epoch === epoch && !this.destroyed) return;
    for (const m of made) m?.destroy();
    throw new StaleError();
  }

  async clientFrame() {
    const view = /** @type {View} */ (this.view);
    const epoch = this.epoch;
    const points = await this.ensurePoints();
    const mask = this.displaySelection(points);
    const size = await this.clientSize(view, points, mask != null ? 3 : 1);
    const agg = this.localAgg();
    const { colorKey, categoryNames } = this.shadeOptions();
    const aggKey = JSON.stringify([view, size, agg, this.dataGen, agg === 'color_sum' ? [colorKey, categoryNames] : null, this.timeKey, this.opts.track_density ?? 'segments']);
    const t0 = performance.now();
    if (this.aggregate == null || this.aggKey !== aggKey) {
      this.dropAggregate();
      const made = await this.aggregatePoints(points, view, size);
      this.checkEpoch(epoch, made);
      this.aggregate = made;
      this.aggKey = aggKey;
      this.stats.aggregations++;
    }
    const o = this.opts;
    const selKey = JSON.stringify([aggKey, this.selectionSeq, o.selection_color, o.nonselection_color]);
    if (mask == null) {
      this.dropSelAggs();
    } else if (this.selAggs?.key !== selKey) {
      this.dropSelAggs();
      const layerKey = (color) => (color == null ? {} : { colorKey: this.uniformKey(points.ncat, color) });
      const selected = await this.aggregatePoints(points, view, size, { selection: mask, selectionMode: 'selected', ...layerKey(o.selection_color) });
      this.checkEpoch(epoch, selected);
      const unselected = await this.aggregatePoints(points, view, size, { selection: mask, selectionMode: 'unselected', ...layerKey(o.nonselection_color) });
      this.checkEpoch(epoch, selected, unselected);
      this.selAggs = { key: selKey, selected, unselected };
      this.stats.aggregations += 2;
    }
    const t1 = performance.now();
    this.stats.last_ms = { aggregate: t1 - t0 };
    const aggregate = /** @type {any} */ (this.aggregate);
    const layers = this.selAggs != null
      ? await this.shadeSelection(this.selAggs.selected, this.selAggs.unselected, this.shadeOptions())
      : [{ image: await this.shadeOne(aggregate, this.shadeOptions()), alpha: 1 }];
    this.stats.shades++;
    return { layers, agg: aggregate };
  }

  async resolveFallback() {
    this.fallbackPending = false;
    this.fallback = await ds.fallbackBackend();
  }

  async serverFrame() {
    if (this.fallbackPending) await this.resolveFallback();
    const aggs = /** @type {any} */ (this.serverAggs);
    const t0 = performance.now();
    const opts = this.shadeOptions();
    // Colour sums shade with the colours they were summed with.
    const optsFor = (a) => (a.agg === 'color_sum' ? { ...opts, colorKey: null } : opts);
    let layers;
    if (aggs.selected != null) {
      const selected = (await this.frameOnGpu(aggs.selected)) ?? aggs.selected;
      const unselected = (await this.frameOnGpu(aggs.unselected)) ?? aggs.unselected;
      layers = await this.shadeSelection(selected, unselected, optsFor(selected));
    } else {
      const all = (await this.frameOnGpu(aggs.all)) ?? aggs.all;
      layers = [{ image: await this.shadeOne(all, optsFor(all)), alpha: 1 }];
    }
    this.stats.shades++;
    this.stats.last_ms = { decode: this.stats.last_ms.decode ?? 0, shade: performance.now() - t0 };
    return { layers, agg: aggs.all ?? aggs.selected };
  }

  // The selected rows drawn over the others, which are drawn at nonselection_alpha (in
  // nonselection_color if set); the background is drawn once, under both.
  async shadeSelection(selected, unselected, opts) {
    const o = this.opts;
    const layerOpts = (agg, color) => {
      let lo = { ...opts, background: null };
      if (color != null) {
        const hex = /** @type {string} */ (hexColor(color));
        const rgb = parseHexRgb(hex);
        lo = agg.agg === 'count_cat' || agg.agg in PLANES
          ? { ...lo, colorKey: this.uniformKey(agg.ncat, hex) }
          : { ...lo, cmap: [rgb, rgb] };
      }
      return lo;
    };
    const layers = [];
    if (opts.background != null) layers.push({ color: opts.background, alpha: 1 });
    layers.push({ image: await this.shadeOne(unselected, layerOpts(unselected, o.nonselection_color)), alpha: o.nonselection_alpha });
    try {
      layers.push({ image: await this.shadeOne(selected, layerOpts(selected, o.selection_color)), alpha: 1 });
    } catch (error) {
      this.host.release(layers[layers.length - 1].image);
      throw error;
    }
    return layers;
  }

  uniformKey(ncat, color) {
    return new Array(Math.max(ncat, 1)).fill(hexColor(color));
  }

  async shadeOne(agg, opts) {
    const t0 = performance.now();
    let handle;
    if (agg.isGpu) {
      const ctx = agg.gpu.ctx;
      // A frame aggregated just before a loss lands after it.
      if (ctx?.lost != null) throw new ds.DeviceLostError('destroyed', 'aggregate from a lost device', ctx.generation);
      this.canvas ??= typeof document !== 'undefined' ? document.createElement('canvas') : new OffscreenCanvas(1, 1);
      await ds.shadeToCanvas(agg, this.canvas, opts);
      const t1 = performance.now();
      handle = this.host.present(this.canvas, agg.width, agg.height);
      this.addMs('shade', t1 - t0);
      this.addMs('present', performance.now() - t1);
    } else {
      const img = ds.shade(agg, opts);
      const t1 = performance.now();
      handle = this.host.present(img, img.width, img.height);
      this.addMs('shade', t1 - t0);
      this.addMs('present', performance.now() - t1);
    }
    return handle;
  }

  addMs(name, ms) {
    this.stats.last_ms[name] = (this.stats.last_ms[name] ?? 0) + ms;
  }

  // ---------------------------------------------------------------- client mode

  // A frame and a selection can both need the points; they share one upload.
  ensurePoints() {
    if (this.pointsLoading?.gen !== this.dataGen || this.pointsLoading?.epoch !== this.epoch) {
      const loading = { gen: this.dataGen, epoch: this.epoch, ready: this.loadPoints() };
      this.pointsLoading = loading;
      loading.ready.finally(() => {
        if (this.pointsLoading === loading) this.pointsLoading = null;
      }).catch(() => {});
    }
    return this.pointsLoading.ready;
  }

  async loadPoints() {
    if (this.fallbackPending) await this.resolveFallback();
    const lost = /** @type {any} */ (this.points)?.ctx?.lost != null;
    if (this.points != null && this.pointsGen === this.dataGen && !lost) return this.points;
    this.dropAggregate();
    this.points?.destroy();
    this.points = null;
    const data = /** @type {any} */ (this.data);
    const gen = this.dataGen;
    const epoch = this.epoch;
    const points = data.track != null
      ? await uploadTracks(data.x, data.y, data.track, {
        time: data.times,
        maxGap: data.maxGap,
        maxJump: data.maxJump,
        coordinates: data.coordinates,
        values: data.values,
        categories: data.categories,
        ncat: data.categories ? data.ncat : 0,
        density: this.opts.track_density ?? 'segments',
      })
      : await ds.upload(data.x, data.y, data.values, {
        backend: this.backend,
        coordinates: data.coordinates,
        categories: data.categories,
        ncat: data.categories ? data.ncat : 0,
        times: data.times ?? null,
        timeUnit: data.timeUnit ?? 'ms',
      });
    // New data, another backend or a server source arrived during the upload.
    this.checkEpoch(epoch, points);
    this.points = points;
    this.pointsGen = gen;
    this.gpu = points.backend === 'webgpu';
    this.stats.uploads++;
    this.stats.backend = points.backend;
    return points;
  }

  displaySelection(points) {
    const sel = this.selection?.sel;
    if (!this.opts.show_selection || sel == null) return null;
    if (!points.selectable || sel.length !== points.n) {
      if (!this.warnedMask) {
        this.warnedMask = true;
        console.warn(`DatashaderLayer: the ${points.backend} backend cannot draw selections; drawing all rows alike`);
      }
      return null;
    }
    return sel;
  }

  async clientSize(view, points, parts) {
    let budget = Math.floor((this.opts.max_client_bytes ?? defaultClientBytes()) / parts);
    if (points.backend === 'webgpu') {
      this.gpuLimit ??= ds.gpuInfo().then((info) => (info == null ? null : Math.min(info.maxStorageBufferBindingSize, info.maxBufferSize)));
      const limit = await this.gpuLimit;
      if (limit != null) budget = Math.min(budget, limit);
    }
    this.clientBudget = Math.max(1, budget);
    const size = cappedFrameSize(view.width, view.height, null, this.clientBudget, clientBytesPerPixel(this.localAgg(), points.ncat));
    this.stats.size = size;
    return size;
  }

  clientCanvas(view, [width, height]) {
    const memoryLimit = Math.max(ds.DEFAULT_MEMORY_LIMIT, this.opts.max_client_bytes ?? 0);
    return new ds.Canvas({ width, height, xRange: view.xRange, yRange: view.yRange, backend: this.backend, memoryLimit });
  }

  async aggregatePoints(points, view, size, extra = {}) {
    const canvas = this.clientCanvas(view, size);
    const { colorKey, categoryNames } = this.shadeOptions();
    const opts = { agg: this.localAgg(), keepOnGpu: this.gpu, colorKey, categoryNames, timeWindow: this.timeWindow, ...extra };
    if (points.tracks != null) points.density = this.opts.track_density ?? 'segments';
    const aggregate = await canvas.points(points, null, opts);
    // On the CPU, datashader's default color_baseline needs the counts once every pixel holds
    // every category.
    if (aggregate.agg === 'color_sum' && !aggregate.isGpu && ds.colorSumNeedsCounts(aggregate, this.opts.color_baseline) != null) {
      const [w, h] = cappedFrameSize(view.width, view.height, null, this.clientBudget, clientBytesPerPixel('count_cat', points.ncat));
      const counts = w === size[0] && h === size[1] ? canvas : this.clientCanvas(view, [w, h]);
      return counts.points(points, null, { ...opts, agg: 'count_cat' });
    }
    return aggregate;
  }

  // ---------------------------------------------------------------- server mode

  serverRequests(view) {
    const o = this.opts;
    const names = o.categories ?? null;
    const ncat = names?.length ?? 0;
    const hover = !!o.hover_counts;
    const sums = o.agg === 'count_cat' && o.shading === 'mix' && (o.color_baseline == null || o.color_baseline <= 0) &&
      o.server_color_sum_categories != null && ncat >= 1 && ncat >= o.server_color_sum_categories && !hover;
    const summary = sums ? 'color_sum' : o.agg === 'count_cat' && o.shading !== 'mix' && !hover ? o.shading : undefined;
    const bpp = frameBytesPerPixel(o.agg, ncat, summary);
    const [width, height] = cappedFrameSize(view.width, view.height, o.max_server_pixels, o.max_server_bytes, bpp);
    const base = {
      x_range: view.xRange,
      y_range: view.yRange,
      width,
      height,
      agg: o.agg,
      values: o.values ?? null,
      category: o.category ?? null,
      categories: names,
      codecs: ['deflate'],
    };
    if (summary != null) base.summary = summary;
    if (this.timeWindow != null) {
      // A bound past 2^53 (nanoseconds after April 1970) goes as a decimal string, which a
      // JSON number would round.
      const { start, end, unit } = this.timeWindow;
      const bound = (v) => (v == null ? null : -MAX_SAFE <= v && v <= MAX_SAFE ? Number(v) : String(v));
      base.time_window = [bound(start), bound(end)];
      base.time_unit = unit;
    }
    const key = sums ? this.colorKeyRgb(ncat) : null;
    if (sums) base.color_key = key;
    if (!o.show_selection || this.selection == null) return [base];
    const layer = (which, color) => {
      const r = { ...base, selection: which, selection_id: this.selection?.id };
      if (sums && color != null) {
        r.color_key = new Array(ncat).fill(rgbOf(color));
      }
      return r;
    };
    return [layer('selected', o.selection_color), layer('unselected', o.nonselection_color)];
  }

  updateServer() {
    if (this.view == null) return;
    const requests = this.serverRequests(this.view);
    const key = JSON.stringify(requests);
    if (key === this.requestKey) return;
    this.requestKey = key;
    if (this.requestTimer != null) clearTimeout(this.requestTimer);
    const viewAt = this.viewAt;
    this.requestTimer = setTimeout(() => {
      this.requestTimer = null;
      void this.sendRequests(requests, key, viewAt);
    }, REQUEST_DEBOUNCE_MS);
  }

  cancelRequest() {
    if (this.requestTimer != null) clearTimeout(this.requestTimer);
    this.requestTimer = null;
  }

  async sendRequests(requests, key, viewAt) {
    const source = this.source;
    if (this.destroyed || source == null || key !== this.requestKey) return;
    const group = ++this.groupSeq;
    this.sending++;
    const sent = performance.now();
    try {
      const reqs = requests.map((r) => ({ id: this.nextId++, ...r }));
      this.stats.requests += reqs.length;
      const bufs = await Promise.all(reqs.map((r) => source.request(r)));
      const arrived = performance.now();
      if (this.destroyed || source !== this.source || group <= this.drawnGroup) {
        this.stats.stale += reqs.length;
        return;
      }
      const aggs = await Promise.all(bufs.map((buf, i) => ds.aggregateFromWire(buf, { worker: true, colors: reqs[i].color_key ?? null })));
      for (const [i, a] of aggs.entries()) {
        const id = a.wire.id;
        if (id !== NO_ID && Number(id) !== reqs[i].id) throw new Error(`DatashaderLayer: the answer to request ${reqs[i].id} carries id ${id}`);
      }
      if (this.destroyed || source !== this.source || group <= this.drawnGroup) {
        this.stats.stale += reqs.length;
        return;
      }
      this.drawnGroup = group;
      this.stats.responses += reqs.length;
      // A render may be shading the previous frame's device copies.
      this.retiredFrames.push(...this.gpuFrames.values());
      this.gpuFrames.clear();
      this.dropServerAggs();
      this.serverAggs = reqs.length === 2 ? { selected: aggs[0], unselected: aggs[1] } : { all: aggs[0] };
      this.serverSeq++;
      this.stats.last_ms = { request: arrived - sent, decode: performance.now() - arrived };
      this.viewAt = viewAt;
      this.clearCells();
      this.schedule();
    } catch (error) {
      this.host.onError?.(error);
    } finally {
      this.sending--;
    }
  }

  // A device copy of a server frame, shaded on the GPU like a client aggregate; null without
  // WebGPU or with another backend chosen.
  async frameOnGpu(aggregate) {
    if (!(this.backend === 'auto' || this.backend === 'webgpu') || this.gpuFrameFailed) return null;
    const cached = this.gpuFrames.get(aggregate);
    if (cached != null && cached.gpu?.ctx?.lost == null) return cached;
    cached?.destroy();
    const epoch = this.epoch;
    let agg;
    try {
      agg = await ds.uploadAggregate(aggregate);
      if (agg == null) {
        this.gpuFrameFailed = true;
        return null;
      }
    } catch (error) {
      // A frame too large for the device does not keep smaller ones off it.
      if (!(error instanceof RangeError)) this.gpuFrameFailed = true;
      return null;
    }
    this.checkEpoch(epoch, agg);
    // Replaced by a newer answer meanwhile: shaded this once, then destroyed by the next render.
    if (this.serverAggs == null || !Object.values(this.serverAggs).includes(aggregate)) this.retiredFrames.push(agg);
    else this.gpuFrames.set(aggregate, agg);
    this.stats.backend = 'server';
    return agg;
  }

  dropServerAggs() {
    for (const agg of this.gpuFrames.values()) agg.destroy();
    this.gpuFrames.clear();
    this.serverAggs = null;
    this.clearCells();
  }

  // ---------------------------------------------------------------- selections

  /**
   * Selects the rows inside `geometry` (in the coordinates of the data given to setData, or
   * sent to the server), combined with the current selection by `mode`. Resolves to the
   * selection, or null if a later one replaced it first.
   * @param {Geometry} geometry
   * @param {SelectMode} [mode]
   */
  async select(geometry, mode = 'replace') {
    const id = ++this.selectId;
    if (this.server) {
      const answer = await this.source.select?.({ id, geometry, mode });
      if (answer === undefined) throw new Error('DatashaderLayer: the aggregateSource has no select()');
      if (id !== this.selectId || this.destroyed) {
        this.stats.stale_selections++;
        return null;
      }
      this.stats.server_selections++;
      return this.setSelection(id, serverSelection(answer));
    }
    if (this.data == null) return null;
    if (this.data.track != null) {
      const tracks = await this.ensurePoints();
      if (id !== this.selectId || this.destroyed) return null;
      const found = await trackSelect(tracks, geometry);
      if (id !== this.selectId || this.destroyed) return null;
      this.stats.local_selections++;
      const sel = combineSelections(this.selection?.sel ?? null, found, mode);
      return this.setSelection(id, { sel, count: sel.count() });
    }
    const pts = await this.selectionIndex();
    // setData and destroy bump selectId, so the index is still the current data's here.
    if (id !== this.selectId || this.destroyed) return null;
    const found = pts != null ? indexSelect(pts, this.data.x.length, geometry) : selectRows(this.data.x, this.data.y, geometry);
    this.stats.local_selections++;
    const sel = combineSelections(this.selection?.sel ?? null, found, mode);
    return this.setSelection(id, { sel, count: sel.count() });
  }

  /**
   * datashader-core's index over the client rows (float64 copies, no origin shift), when
   * datashader-wasm is loaded: the code the server selects with, so client and server
   * selections agree on every row, and after the first query much faster than selectRows.
   * Null without datashader-wasm (selectRows then applies the same rules) or in server mode.
   * @param {{build?: boolean}} [options] build: also build the grid index now, ahead of the
   *   first selection.
   * @returns {Promise<any>}
   */
  selectionIndex({ build = false } = {}) {
    const data = this.data;
    if (data == null || this.server || data.track != null) return Promise.resolve(null);
    if (this.index?.data !== data) {
      this.dropIndex();
      /** @type {{data: any, pts: any, dropped: boolean, ready: Promise<any>}} */
      const entry = { data, pts: null, dropped: false, ready: Promise.resolve(null) };
      entry.ready = ds.wasmModule().then((mod) => {
        if (mod == null || entry.dropped) return null;
        const pts = new mod.Points(data.x.length, 'float64');
        pts.setX(data.x);
        pts.setY(data.y);
        entry.pts = pts;
        return pts;
      }).catch(() => null);
      this.index = entry;
    }
    if (!build) return this.index.ready;
    const entry = this.index;
    return entry.ready.then((pts) => {
      if (pts != null && !entry.dropped && pts.indexByteLength === 0) pts.buildIndex();
      return pts;
    });
  }

  dropIndex() {
    if (this.index == null) return;
    this.index.dropped = true;
    this.index.pts?.free();
    this.index = null;
  }

  /** Clears the selection; server answers still in flight are dropped. */
  async clearSelection() {
    const id = ++this.selectId;
    this.setSelection(id, null);
    if (this.server) await this.source.select?.({ id, geometry: null, mode: 'replace' });
    return null;
  }

  /** Selects exactly the rows that were not selected (all rows without a selection). */
  async invertSelection() {
    const id = ++this.selectId;
    if (this.server) {
      const answer = await this.source.select?.({ id, geometry: null, mode: 'invert' });
      if (answer == null || id !== this.selectId) return null;
      return this.setSelection(id, serverSelection(answer));
    }
    if (this.data == null) return null;
    const current = this.selection?.sel;
    const sel = current != null ? current.clone().invert() : Selection.full(this.data.x.length);
    return this.setSelection(id, { sel, count: sel.count() });
  }

  setSelection(id, value) {
    this.selection = value == null ? null : { ...value, id };
    this.selectionSeq++;
    // clientFrame drops the selection's aggregates; a render may still be shading them.
    this.update();
    return this.selection;
  }

  // ---------------------------------------------------------------- hover

  hoverAggregates() {
    if (this.server) {
      const a = this.serverAggs;
      if (a == null) return null;
      return a.all != null ? [a.all] : [a.selected, a.unselected];
    }
    return this.aggregate == null ? null : [this.aggregate];
  }

  clearCells() {
    this.cells.clear();
    this.cellsOf = null;
  }

  cellsFor(agg) {
    if (this.cellsOf !== agg) {
      this.cells.clear();
      this.cellsOf = agg;
    }
  }

  /**
   * The cell under data point (x, y) if it is known without reading anything back: `{ready:
   * true, cell}` (cell null when empty or outside the frame), else `{ready: false}`.
   */
  peekCell(x, y) {
    const aggs = this.hoverAggregates();
    if (aggs == null) return { ready: true, cell: null };
    this.cellsFor(aggs[0]);
    const at = aggs[0].cellAt(x, y);
    if (at == null) return { ready: true, cell: null };
    const key = `${at.col},${at.row}`;
    if (this.cells.has(key)) {
      this.stats.cell_cached++;
      return { ready: true, cell: this.cells.get(key) };
    }
    // CPU aggregates answer at once, apart from colour sums and summaries counted from points.
    if (aggs.every((a) => a.data != null && !a.isGpu && !(a.cellCounts && a.agg in PLANES))) {
      const values = aggs.map((a) => readCpuCell(a, at.col, at.row));
      const cell = this.describeCell(aggs, values, at, x, y);
      this.remember(key, cell);
      return { ready: true, cell };
    }
    return { ready: false };
  }

  remember(key, cell) {
    if (this.cells.size >= CELL_CACHE) this.cells.delete(this.cells.keys().next().value);
    this.cells.set(key, cell);
  }

  /** Reads the cell under (x, y) back, then calls `done`; coalesced with other reads. */
  requestCell(x, y, done) {
    if (this.cellReading) {
      this.cellNext = [x, y, done];
      return;
    }
    this.cellReading = true;
    void this.readCell(x, y)
      .then((read) => {
        if (read) done();
      })
      .catch(() => {})
      .finally(() => {
        this.cellReading = false;
        const next = this.cellNext;
        this.cellNext = null;
        if (next != null && !this.destroyed) this.requestCell(...next);
      });
  }

  async readCell(x, y) {
    const aggs = this.hoverAggregates();
    if (aggs == null) return false;
    const at = aggs[0].cellAt(x, y);
    if (at == null) return false;
    const key = `${at.col},${at.row}`;
    if (this.cellsOf === aggs[0] && this.cells.has(key)) return false;
    const t0 = performance.now();
    const values = await Promise.all(aggs.map((a) => a.readCell(at.col, at.row)));
    this.stats.cell_reads++;
    this.stats.last_ms = { ...this.stats.last_ms, cell: performance.now() - t0 };
    const now = this.hoverAggregates();
    if (now == null || now[0] !== aggs[0]) return false;
    this.cellsFor(aggs[0]);
    this.remember(key, this.describeCell(aggs, values, at, x, y));
    return true;
  }

  describeCell(aggs, values, at, x, y) {
    const agg = aggs[0];
    const names = this.categoryNames();
    const counted = COUNTED.has(agg.agg);
    const cell = { col: at.col, row: at.row, x, y, agg: this.opts.agg };
    const perLayer = values.map((v) => (typeof v === 'number' ? v : Array.from(v)));
    const isCounts = Array.isArray(perLayer[0]);
    if (isCounts) {
      const counts = perLayer[0].map((_, k) => perLayer.reduce((s, v) => s + (/** @type {number[]} */ (v)[k] ?? 0), 0));
      const count = counts.reduce((s, c) => s + c, 0);
      if (count === 0) return null;
      Object.assign(cell, {
        count,
        counts,
        categories: Object.fromEntries(counts.map((c, k) => [names?.[k] ?? String(k), c])),
      });
    } else if (counted) {
      const count = perLayer.reduce((s, v) => s + /** @type {number} */ (v), 0);
      if (count === 0) return null;
      Object.assign(cell, { count });
    } else {
      const filled = perLayer.filter((v) => !Number.isNaN(v));
      if (filled.length === 0) return null;
      Object.assign(cell, { value: perLayer.length === 1 ? perLayer[0] : null });
    }
    if (aggs.length === 2) Object.assign(cell, { selected: perLayer[0], unselected: perLayer[1] });
    return cell;
  }

  // ---------------------------------------------------------------- lifecycle

  deviceLost(generation) {
    if (!(this.gpu || this.points?.backend === 'webgpu' || this.gpuFrames.size > 0)) return;
    if (generation == null || generation !== this.lastLostGeneration) {
      this.lastLostGeneration = generation;
      this.stats.device_losses++;
      const now = performance.now();
      this.losses = [...this.losses.filter((t) => now - t < LOSS_WINDOW_MS), now];
      const unstable = this.losses.length > MAX_LOSSES;
      this.fallbackPending ||= unstable;
      console.warn(`DatashaderLayer: WebGPU device lost, ${unstable ? 'switching to a CPU backend' : 'uploading again'}`);
    }
    this.epoch++;
    // Buffers on a lost device are gone; destroying them is a no-op.
    this.points = null;
    this.gpu = false;
    this.aggregate = null;
    this.aggKey = null;
    this.selAggs = null;
    this.gpuFrames.clear();
    this.gpuLimit = null;
    this.clearCells();
    this.lastKey = null;
    this.schedule();
  }

  gpuFailed(error) {
    this.stats.gpu_errors++;
    if (!this.fallbackPending && this.fallback == null) {
      console.warn('DatashaderLayer: WebGPU cannot draw here, switching to a CPU backend:', error.message);
    }
    this.fallbackPending = true;
    this.gpuFrameFailed = true;
    this.epoch++;
    this.dropPoints();
    this.dropAggregate();
    for (const agg of this.gpuFrames.values()) agg.destroy();
    this.gpuFrames.clear();
    this.lastKey = null;
    this.schedule();
  }

  dropPoints() {
    this.points?.destroy();
    this.points = null;
    this.pointsGen = -1;
    this.gpu = false;
  }

  dropAggregate() {
    this.aggregate?.destroy();
    this.aggregate = null;
    this.aggKey = null;
    this.dropSelAggs();
    this.clearCells();
  }

  dropSelAggs() {
    this.selAggs?.selected.destroy();
    this.selAggs?.unselected.destroy();
    this.selAggs = null;
  }

  destroy() {
    this.destroyed = true;
    this.epoch++;
    this.cancelRequest();
    for (const agg of this.retiredFrames) agg.destroy();
    this.retiredFrames = [];
    this.stopLoss();
    this.dropAggregate();
    this.dropServerAggs();
    this.dropPoints();
    this.dropIndex();
    this.data = null;
    this.source = null;
  }
}

class StaleError extends Error {}

// The rows inside `geometry` by a datashader-wasm Points index.
function indexSelect(pts, n, geometry) {
  if (geometry.type === 'box') {
    const [a, b] = geometry.x_range;
    const [c, d] = geometry.y_range;
    return Selection.fromWords(n, pts.selectBox(Math.min(a, b), Math.max(a, b), Math.min(c, d), Math.max(c, d)));
  }
  if (geometry.type === 'Polygon' || geometry.type === 'MultiPolygon') {
    return Selection.fromWords(n, pts.selectGeometry(geometry));
  }
  if (geometry.type !== 'polygon') throw new Error(`unknown geometry type '${/** @type {any} */ (geometry).type}'`);
  if (geometry.polygon.length < 3) return new Selection(n);
  const coords = new Float64Array(2 * geometry.polygon.length);
  geometry.polygon.forEach(([x, y], i) => {
    coords[2 * i] = x;
    coords[2 * i + 1] = y;
  });
  return Selection.fromWords(n, pts.selectPolygon(coords));
}

/**
 * Every row of every track with a segment inside `geometry`, by the resident TrackPoints.
 * @param {import('./tracks.js').TrackPoints} tracks
 * @param {any} geometry A Geometry, or `{type: 'circle', x, y, r}`.
 */
async function trackSelect(tracks, geometry) {
  if (geometry.type === 'box') {
    const [a, b] = geometry.x_range;
    const [c, d] = geometry.y_range;
    return tracks.selectBox(Math.min(a, b), Math.max(a, b), Math.min(c, d), Math.max(c, d));
  }
  if (geometry.type === 'circle') return tracks.selectRadius(geometry.x, geometry.y, geometry.r);
  if (geometry.type === 'Polygon' || geometry.type === 'MultiPolygon') {
    const polygons = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
    const coords = [];
    const ringOffsets = [0];
    for (const polygon of polygons) {
      for (const ring of polygon) {
        for (const [x, y] of ring) coords.push(x, y);
        ringOffsets.push(coords.length / 2);
      }
    }
    if (coords.length < 6) return new Selection(tracks.n);
    return tracks.selectPolygon(coords, ringOffsets);
  }
  if (geometry.type !== 'polygon') throw new Error(`unknown geometry type '${/** @type {any} */ (geometry).type}'`);
  if (geometry.polygon.length < 3) return new Selection(tracks.n);
  return tracks.selectPolygon(geometry.polygon.flat());
}

// A server's answer to a selection request: the selection's bitmask in the selection wire
// format, or {count, selection?} with the bitmask optional.
function serverSelection(answer) {
  if (answer == null) return null;
  if (answer instanceof ArrayBuffer || ArrayBuffer.isView(answer)) {
    const sel = Selection.decode(asBytes(answer), MAX_SELECTION_ROWS);
    return { sel, count: sel.count() };
  }
  const raw = answer.selection;
  const sel = raw != null ? Selection.decode(asBytes(raw), MAX_SELECTION_ROWS) : null;
  const count = Number(answer.count ?? sel?.count() ?? 0);
  return { sel, count };
}

export { StaleError };
