// Zonal aggregation: points per polygon, one value per zone, by datashader-core's zonal module
// through datashader-wasm. The exact boundary test needs float64, so it runs on the 'wasm'
// backend only (import '@holoviz/datashader-js/wasm' or '@holoviz/datashader-js/wasm-inline').

import { decodeAggregate } from './aggregate_wire.js';
import { Aggregate, NotSupportedError, Points, shade, wasmModule } from './datashader.js';
import { normalizeWindow } from './time.js';

/** @typedef {'count' | 'sum' | 'min' | 'max' | 'mean' | 'count_cat'} ZonalReduction */
/** @typedef {import('./datashader.js').Coordinates} Coordinates */

/** @type {readonly ZonalReduction[]} Reductions {@link Zones#aggregate} computes. */
export const ZONAL_REDUCTIONS = Object.freeze(['count', 'sum', 'min', 'max', 'mean', 'count_cat']);

const COUNTS = new Set(['count', 'count_cat']);

/**
 * GeoArrow polygon buffers: interleaved `coords` `[x0, y0, x1, y1, ...]`, `ringOffsets` into
 * the vertices, `polygonOffsets` into the rings and, for multipolygons, `multipolygonOffsets`
 * (one entry per zone plus one) into the polygons.
 * @typedef {object} ZoneBuffers
 * @property {ArrayLike<number>} coords
 * @property {ArrayLike<number>} ringOffsets
 * @property {ArrayLike<number>} polygonOffsets
 * @property {ArrayLike<number> | null} [multipolygonOffsets]
 */

/**
 * GeoJSON the zones are read from: a FeatureCollection, a Feature, a Polygon or MultiPolygon
 * geometry, or an array of Features and geometries. Each feature is one zone, in order; a
 * feature with a null or empty geometry is a zone that holds nothing.
 * @typedef {any} ZoneGeoJSON
 */

function isBuffers(input) {
  return input != null && typeof input === 'object' && !Array.isArray(input) && 'coords' in input && 'ringOffsets' in input;
}

/**
 * The zones of GeoJSON or GeoArrow buffers as GeoArrow multipolygon buffers, with the features
 * (one per zone, null for buffers). Pure JS: no WASM needed.
 * @param {ZoneGeoJSON | ZoneBuffers} input
 * @returns {{coords: Float64Array, ringOffsets: Int32Array, polygonOffsets: Int32Array,
 *   multipolygonOffsets: Int32Array, features: any[] | null, length: number}}
 */
export function zoneBuffers(input) {
  if (isBuffers(input)) {
    const ringOffsets = Int32Array.from(input.ringOffsets);
    const polygonOffsets = Int32Array.from(input.polygonOffsets);
    const multi = input.multipolygonOffsets == null
      ? Int32Array.from({ length: polygonOffsets.length }, (_, i) => i)
      : Int32Array.from(input.multipolygonOffsets);
    return {
      coords: input.coords instanceof Float64Array ? input.coords : Float64Array.from(input.coords),
      ringOffsets, polygonOffsets, multipolygonOffsets: multi, features: null, length: multi.length - 1,
    };
  }
  let items;
  if (Array.isArray(input)) items = input;
  else if (input?.type === 'FeatureCollection') items = input.features ?? [];
  else if (input?.type === 'Feature' || input?.type === 'Polygon' || input?.type === 'MultiPolygon') items = [input];
  else throw new TypeError('zones must be GeoJSON (a FeatureCollection, Features or Polygon and MultiPolygon geometries) or GeoArrow buffers');
  const coords = [];
  const rings = [0];
  const polygons = [0];
  const multi = [0];
  const addPolygon = (poly) => {
    const kept = (poly ?? []).filter((ring) => ring.length > 0);
    if (kept.length === 0) return;
    for (const ring of kept) {
      for (const p of ring) coords.push(+p[0], +p[1]);
      rings.push(coords.length / 2);
    }
    polygons.push(rings.length - 1);
  };
  items.forEach((item, k) => {
    const geometry = item?.type === 'Feature' ? item.geometry : item;
    if (geometry?.type === 'Polygon') addPolygon(geometry.coordinates);
    else if (geometry?.type === 'MultiPolygon') for (const poly of geometry.coordinates ?? []) addPolygon(poly);
    else if (geometry != null) throw new TypeError(`zone ${k} is a ${geometry.type ?? typeof geometry}, not a Polygon or MultiPolygon`);
    multi.push(polygons.length - 1);
  });
  return {
    coords: Float64Array.from(coords),
    ringOffsets: Int32Array.from(rings),
    polygonOffsets: Int32Array.from(polygons),
    multipolygonOffsets: Int32Array.from(multi),
    features: items,
    length: items.length,
  };
}

/**
 * @typedef {object} ZonalOptions
 * @property {ZonalReduction} [agg='count']
 * @property {import('./selection.js').Selection | null} [selection=null] Rows to aggregate.
 * @property {import('./time.js').TimeWindow | null} [timeWindow=null] Only the rows in this
 *   half-open window count.
 */

/**
 * Polygons resident in WASM memory with the raster of their ids, which {@link Zones#aggregate}
 * aggregates resident points into, one value per zone in zone order. A point exactly on an edge
 * belongs to the polygon on its right (or above a horizontal edge), so polygons sharing an edge
 * never both count it; a point in overlapping zones counts in each. Call `destroy()` to free
 * the memory.
 */
export class Zones {
  /**
   * @param {any} mod The loaded datashader-wasm module.
   * @param {any} zones A datashader-wasm Zones.
   * @param {any[] | null} features The GeoJSON features or geometries, one per zone.
   */
  constructor(mod, zones, features) {
    /** @type {any} */
    this.mod = mod;
    /** @type {any} */
    this.zones = zones;
    /** The GeoJSON features or geometries the zones were read from, null for buffers. */
    this.features = features;
  }

  /** @private */
  live() {
    if (!this.zones) throw new Error('zones were destroyed');
    return this.zones;
  }

  /** Number of zones. @returns {number} */
  get length() {
    return this.live().length;
  }

  /** What the vertices are: 'cartesian', 'lnglat' or 'mercator'. @returns {Coordinates} */
  get coordinates() {
    return this.live().coordinates;
  }

  /** `[x0, y0, x1, y1]` of all zones, null without a vertex. @returns {number[] | null} */
  get extent() {
    const e = this.live().extent;
    return e == null ? null : Array.from(e);
  }

  /** `[width, height]` of the id raster in cells. @returns {number[]} */
  get gridShape() {
    return Array.from(this.live().gridShape);
  }

  /** Raster cells whose points are tested against the zone boundaries. @returns {number} */
  get mixedCells() {
    return this.live().mixedCells;
  }

  /**
   * The zones containing a point given in the zones' coordinates.
   * @param {number} x
   * @param {number} y
   * @returns {number[]}
   */
  zonesAt(x, y) {
    return Array.from(this.live().zonesAt(x, y));
  }

  /** @private */
  wasmPoints(points, what) {
    if (!(points instanceof Points)) throw new TypeError(`${what} needs resident Points (see upload)`);
    const p = /** @type {any} */ (points);
    if (p.backend !== 'wasm' || p.wasm == null) {
      const hint = p.backend === 'wasm'
        ? 'tracks are not zonal points'
        : "zonal aggregation needs float64 and runs on datashader-wasm; upload the points with {backend: 'wasm'}";
      throw new NotSupportedError(what, p.tracks != null ? 'tracks' : p.backend, hint);
    }
    if (p.mod !== this.mod) throw new Error('the points and the zones come from different datashader-wasm modules');
    return p;
  }

  /**
   * One value per zone of the resident points: 'count' (of the points, or of the non-NaN
   * values when the points hold values), 'sum', 'min', 'max' and 'mean' of the values (NaN for
   * a zone without any), or 'count_cat', `points.ncat` counts per zone with the categories of
   * one zone contiguous. Only the rows of `selection` and of the half-open `timeWindow` count.
   * Points uploaded with 'lnglat' or 'mercator' coordinates land in 'lnglat' zones as their
   * longitude and latitude would. Needs points on the 'wasm' backend; others throw
   * {@link NotSupportedError}.
   * @param {Points} points
   * @param {ZonalOptions} [options]
   * @returns {Promise<Float64Array>}
   */
  async aggregate(points, { agg = 'count', selection = null, timeWindow = null } = {}) {
    if (!ZONAL_REDUCTIONS.includes(agg)) throw new Error(`unknown zonal agg '${agg}', expected one of ${ZONAL_REDUCTIONS.join(', ')}`);
    const p = this.wasmPoints(points, 'zonal aggregation');
    if (agg === 'count_cat' && !p.hasCats) throw new Error("agg 'count_cat' needs categories uploaded with the points");
    if (agg !== 'count' && agg !== 'count_cat' && !p.hasValues) throw new Error(`agg '${agg}' needs values uploaded with the points`);
    if (selection != null && selection.length !== p.n) {
      throw new RangeError(`the selection has ${selection.length} rows, the points ${p.n}`);
    }
    if (timeWindow != null) {
      normalizeWindow(timeWindow);
      p._checkTimes();
    }
    // Both are datashader-wasm Selections over the points' capacity; zonal() takes ownership of
    // the one passed, so only the other is freed here.
    const zones = this.live();
    let sel = selection == null ? null : p.wasmSelection(selection);
    try {
      if (timeWindow != null) {
        const rows = p._timeRows(timeWindow);
        if (sel != null) {
          rows.and(sel);
          sel.free();
        }
        sel = rows;
      }
      const passed = sel;
      sel = null;
      return p.live().zonal(zones, agg, passed ?? undefined);
    } finally {
      sel?.free();
    }
  }

  /**
   * The first zone (lowest index) containing each point, -1 for none.
   * @param {Points} points
   * @returns {Promise<Int32Array>}
   */
  async locate(points) {
    const p = this.wasmPoints(points, 'locating zones');
    return p.live().locateZones(this.live()).subarray(0, p.n);
  }

  destroy() {
    this.zones?.free();
    this.zones = null;
  }
}

/**
 * @typedef {object} ZoneOptions
 * @property {Coordinates} [coordinates] What the vertices are:
 *   'lnglat' degrees (the default for GeoJSON), 'mercator' metres, or 'cartesian', the units of
 *   the points (the default for buffers).
 * @property {number} [maxCells] Most cells of the id raster (2^23 by default, 32 MB).
 */

/**
 * Builds {@link Zones} from GeoJSON or GeoArrow buffers.
 * @example
 * import '@holoviz/datashader-js/wasm';
 * const zones = await uploadZones(await (await fetch('counties.geojson')).json());
 * const pts = await upload(lon, lat, fare, { backend: 'wasm', coordinates: 'lnglat', times });
 * const mean = await zones.aggregate(pts, { agg: 'mean', timeWindow: [start, end] });
 * @param {ZoneGeoJSON | ZoneBuffers} input
 * @param {ZoneOptions} [options]
 * @returns {Promise<Zones>}
 */
export async function uploadZones(input, { coordinates, maxCells } = {}) {
  const b = zoneBuffers(input);
  const mod = await wasmModule();
  if (mod == null) throw new NotSupportedError('zones', "anything but 'wasm'", 'import @holoviz/datashader-js/wasm or wasm-inline');
  const coords = coordinates ?? (b.features != null ? 'lnglat' : 'cartesian');
  const zones = new mod.Zones(b.coords, b.ringOffsets, b.polygonOffsets, b.multipolygonOffsets, coords, maxCells ?? undefined);
  return new Zones(mod, zones, b.features);
}

/**
 * A zonal frame from `datashader_rs.AggregationService.handle_zonal`, an aggregate frame of
 * height 1 with one column per zone, as {@link Zones#aggregate} returns its values: one value
 * per zone, or `ncat` per zone for count_cat. `id` is the request id the server echoed.
 * @param {ArrayBuffer | ArrayBufferView} buf
 * @returns {Promise<{values: Float64Array, agg: ZonalReduction, ncat: number, id: bigint, length: number}>}
 */
export async function decodeZonal(buf) {
  const d = await decodeAggregate(buf);
  if (d.height !== 1 || !ZONAL_REDUCTIONS.includes(d.reduction)) {
    throw new Error(`not a zonal frame: a ${d.reduction} aggregate of ${d.height}x${d.width}`);
  }
  return {
    values: Float64Array.from(d.data),
    agg: /** @type {ZonalReduction} */ (d.reduction),
    ncat: d.ncat,
    id: d.id,
    length: d.width,
  };
}

/**
 * @typedef {object} ZonalColorOptions
 * @property {ZonalReduction} [agg='count']
 * @property {number} [ncat=0] Categories per zone for count_cat.
 * @property {import('./datashader.js').How} [how='eq_hist']
 * @property {string | number[][]} [cmap='viridis']
 * @property {[number, number] | null} [span=null]
 * @property {import('./datashader.js').ColorKey | null} [colorKey=null] count_cat colours.
 * @property {string[] | null} [categoryNames=null]
 * @property {number} [alpha=255]
 * @property {number} [minAlpha=40]
 */

/**
 * The RGBA colour of each zone, shaded as {@link shade} shades a one-row aggregate: counts of
 * 0 and NaN values are empty (alpha 0), the rest go through `how` onto `cmap`, and count_cat
 * mixes the `colorKey` colours.
 * @param {ArrayLike<number>} values As {@link Zones#aggregate} returns them.
 * @param {ZonalColorOptions} [options]
 * @returns {Uint8ClampedArray} Four bytes per zone.
 */
export function zonalColors(values, { agg = 'count', ncat = 0, how = 'eq_hist', cmap = 'viridis', span = null, colorKey = null, categoryNames = null, alpha = 255, minAlpha = 40 } = {}) {
  const k = agg === 'count_cat' ? ncat : 1;
  if (!(k >= 1)) throw new Error('count_cat colours need ncat');
  const n = Math.floor(values.length / k);
  if (n === 0) return new Uint8ClampedArray(0);
  const data = COUNTS.has(agg) ? Uint32Array.from(values, (v) => Math.min(v, 2 ** 32 - 1)) : Float32Array.from(values);
  const a = new Aggregate({ width: n, height: 1, agg, ncat: agg === 'count_cat' ? ncat : 0, data, xRange: [0, n], yRange: [0, 1] });
  return shade(a, { how, cmap, span, colorKey, categoryNames, alpha, minAlpha }).data;
}
