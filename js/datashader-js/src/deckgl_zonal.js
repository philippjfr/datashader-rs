// The ZonalLayer class, a choropleth straight from points: each polygon is coloured by an
// aggregate of the points inside it (see zonal.js), computed here over resident points on
// datashader-wasm or asked of a server. Built from the deck.gl classes a host passes in, like
// DatashaderLayer, so this module imports no deck.gl at runtime.

import { NotSupportedError, Points, backends, upload } from './datashader.js';
import { categoryCodes, column } from './deckgl_columns.js';
import { metersToLngLat } from './projection.js';
import { normalizeWindow } from './time.js';
import { ZONAL_REDUCTIONS, decodeZonal, uploadZones, zonalColors, zoneBuffers } from './zonal.js';

const MAX_SAFE = BigInt(Number.MAX_SAFE_INTEGER);
const POINT_PROPS = ['points', 'x', 'y', 'values', 'category', 'categories', 'time', 'timeUnit', 'coordinates'];
const SHADE_PROPS = ['how', 'cmap', 'span', 'color_key', 'alpha', 'min_alpha', 'nullColor', 'categories'];

/**
 * What a ZonalLayer asks its `zonalSource` for, in the fields
 * `datashader_rs.AggregationService.handle_zonal` takes.
 * @typedef {object} ZonalRequest
 * @property {number} id Echoed in the frame's header; answers to older requests are dropped.
 * @property {string} zones The name the polygons were registered under (`add_zones`).
 * @property {string} reduction
 * @property {string | null} column The values column, or the category column for count_cat.
 * @property {(number | string | null)[]} [time_window]
 * @property {string} [time_unit]
 * @property {any[]} [predicates]
 * @property {string[]} codecs
 */

/**
 * `info.object` of a hover or click on a ZonalLayer: the zone's index and feature, and its
 * value (the total for count_cat, with `counts` and `categories` per category).
 * @typedef {object} ZonalHover
 * @property {number} index
 * @property {any} feature The GeoJSON feature or geometry, null for buffers.
 * @property {string} agg
 * @property {number | null} value Null until the values arrive.
 * @property {number[]} [counts]
 * @property {Record<string, number>} [categories]
 */

/**
 * @typedef {object} ZonalLayerProps
 * @property {any} [data] The zones: a GeoJSON FeatureCollection, an array of Features or of
 *   Polygon and MultiPolygon geometries (a feature with a null geometry is an empty zone), or
 *   GeoArrow buffers `{coords, ringOffsets, polygonOffsets, multipolygonOffsets}`.
 * @property {'lnglat' | 'mercator' | 'cartesian'} [zoneCoordinates='lnglat'] What the vertices are.
 * @property {number | null} [maxCells=null] Most cells of the zones' id raster.
 * @property {any} [points=null] The points: an object of columns (or deck.gl's
 *   `{length, attributes}`), uploaded to datashader-wasm once, or resident `Points` uploaded
 *   with `{backend: 'wasm'}`.
 * @property {string} [x='x']
 * @property {string} [y='y']
 * @property {string | null} [values=null] Values column for sum, mean, min and max.
 * @property {string | null} [category=null] Category column for count_cat (codes or labels).
 * @property {string[] | null} [categories=null] Category names, in code order.
 * @property {string | null} [time=null] Time column for `timeWindow`.
 * @property {import('./time.js').TimeUnit} [timeUnit='ms']
 * @property {'lnglat' | 'mercator' | 'cartesian'} [coordinates='lnglat'] What x and y are.
 * @property {import('./zonal.js').ZonalReduction} [agg='count']
 * @property {import('./time.js').TimeWindow | null} [timeWindow=null] Only the points in this
 *   half-open window count.
 * @property {import('./selection.js').Selection | null} [selection=null] Only these rows of the
 *   points count (client mode).
 * @property {((request: ZonalRequest) => Promise<ArrayBuffer | ArrayBufferView>) | null} [zonalSource=null]
 *   Server mode: answers with the frame of `AggregationService.handle_zonal`.
 * @property {string} [zonesName='zones'] The name of the zones on the server.
 * @property {any[] | null} [predicates=null] Sent with server requests (see `select_predicates`).
 * @property {import('./datashader.js').How} [how='eq_hist']
 * @property {string | number[][]} [cmap='viridis']
 * @property {[number, number] | null} [span=null]
 * @property {(string | number[])[] | Record<string, string | number[]> | null} [color_key=null]
 * @property {number} [alpha=255]
 * @property {number} [min_alpha=40]
 * @property {number[]} [nullColor=[128, 128, 128, 40]] Fill of zones without points or values.
 * @property {boolean} [stroked=true]
 * @property {number[]} [lineColor=[255, 255, 255, 96]]
 * @property {number} [lineWidth=1] In pixels.
 * @property {((result: {values: Float64Array, agg: string, ncat: number, source: 'client' | 'server', ms: number}) => void) | null} [onValues]
 * @property {((error: unknown) => void) | null} [onError]
 */

/** @type {any} */
const defaultProps = {
  zoneCoordinates: 'lnglat',
  maxCells: null,
  points: { type: 'object', value: null, compare: false },
  x: 'x',
  y: 'y',
  values: null,
  category: null,
  categories: null,
  time: null,
  timeUnit: 'ms',
  coordinates: 'lnglat',
  agg: 'count',
  timeWindow: { type: 'object', value: null, compare: true },
  selection: { type: 'object', value: null, compare: false },
  zonalSource: { type: 'function', value: null, compare: true },
  zonesName: 'zones',
  predicates: { type: 'object', value: null, compare: 3 },
  how: 'eq_hist',
  cmap: 'viridis',
  span: null,
  color_key: null,
  alpha: 255,
  min_alpha: 40,
  nullColor: [128, 128, 128, 40],
  stroked: true,
  lineColor: [255, 255, 255, 96],
  lineWidth: 1,
  onValues: { type: 'function', value: null },
  onError: { type: 'function', value: null },
};

/**
 * A ZonalLayer instance.
 * @typedef {import('@deck.gl/core').CompositeLayer<ZonalLayerProps> & {
 *   getValues(): {values: Float64Array, agg: string, ncat: number, source: 'client' | 'server'} | null,
 *   getStats(): {computations: number, requests: number, dropped: number, idle: boolean},
 * }} ZonalLayerInstance
 */

/**
 * The ZonalLayer class.
 * @typedef {{
 *   new (...props: Partial<ZonalLayerProps & Required<import('@deck.gl/core').CompositeLayerProps>>[]): ZonalLayerInstance,
 *   layerName: string,
 *   defaultProps: any,
 * }} ZonalLayerClass
 */

/**
 * The deck.gl classes ZonalLayer builds on, from the host's copy of deck.gl.
 * @typedef {object} ZonalDeckClasses
 * @property {any} CompositeLayer From `@deck.gl/core`.
 * @property {any} SolidPolygonLayer From `@deck.gl/layers`.
 * @property {any} PathLayer From `@deck.gl/layers`.
 */

// The fill polygons (one per part of a multipolygon) and outline rings of each zone, in the
// positions deck.gl draws: longitude and latitude on a map, data units for 'cartesian'.
function drawParts(b, coordinates) {
  const at = coordinates === 'mercator' ? (x, y) => metersToLngLat(x, y) : (x, y) => [x, y];
  const { coords, ringOffsets: rings, polygonOffsets: polys, multipolygonOffsets: multi } = b;
  const fills = [];
  const outlines = [];
  for (let z = 0; z + 1 < multi.length; z++) {
    for (let p = multi[z]; p < multi[z + 1]; p++) {
      const polygon = [];
      for (let r = polys[p]; r < polys[p + 1]; r++) {
        const ring = [];
        for (let v = rings[r]; v < rings[r + 1]; v++) ring.push(at(coords[2 * v], coords[2 * v + 1]));
        if (ring.length === 0) continue;
        polygon.push(ring);
        const [a, e] = [ring[0], ring[ring.length - 1]];
        outlines.push({ zone: z, path: a[0] === e[0] && a[1] === e[1] ? ring : [...ring, a] });
      }
      if (polygon.length > 0) fills.push({ zone: z, polygon });
    }
  }
  return { fills, outlines };
}

function windowKey(window) {
  if (window == null) return null;
  const w = normalizeWindow(window);
  return JSON.stringify([String(w.start), String(w.end), w.unit]);
}

const built = new WeakMap();

/**
 * ZonalLayer, a deck.gl choropleth that colours each polygon of `data` by an aggregate of the
 * points inside it ('count', or 'sum', 'min', 'max', 'mean' of `values`, or 'count_cat' of
 * `category`), shaded with `how` and `cmap` as DatashaderLayer shades pixels.
 *
 * In client mode the layer uploads `points` to datashader-wasm once and recomputes the values
 * when `agg`, `timeWindow` or `selection` change; the exact boundary test needs float64, so the
 * points always go to the 'wasm' backend (import '@holoviz/datashader-js/wasm' or use a -wasm
 * bundle). With `zonalSource` the values come from a server instead, as the frames of
 * `AggregationService.handle_zonal`.
 *
 * With `pickable: true`, `info.object` is the hovered zone ({@link ZonalHover}) and
 * `info.index` its index.
 * @param {ZonalDeckClasses} deck
 * @returns {ZonalLayerClass}
 */
export function createZonalLayer(deck) {
  const { CompositeLayer, SolidPolygonLayer, PathLayer } = deck ?? {};
  for (const [name, cls] of Object.entries({ CompositeLayer, SolidPolygonLayer, PathLayer })) {
    if (typeof cls !== 'function') throw new Error(`createZonalLayer: ${name} is missing from the deck.gl classes passed in`);
  }
  const cached = built.get(CompositeLayer);
  if (cached != null) return cached;

  class ZonalLayer extends CompositeLayer {
    static layerName = 'ZonalLayer';
    static defaultProps = defaultProps;

    initializeState() {
      this.state = {
        length: 0,
        features: null,
        buffers: null,
        fills: [],
        outlines: [],
        zones: null,
        points: null,
        windowKey: null,
        result: null,
        colors: new Uint8ClampedArray(0),
        colorVersion: 0,
        requestId: 0,
        pending: 0,
        finalized: false,
        stats: { computations: 0, requests: 0, dropped: 0 },
      };
    }

    shouldUpdateState({ changeFlags }) {
      return changeFlags.somethingChanged;
    }

    updateState({ props, oldProps, changeFlags }) {
      const { state } = this;
      let recompute = false;
      try {
        if (changeFlags.dataChanged || props.zoneCoordinates !== oldProps.zoneCoordinates || props.maxCells !== oldProps.maxCells) {
          this._dropZones();
          const b = props.data == null || (Array.isArray(props.data) && props.data.length === 0) ? zoneBuffers([]) : zoneBuffers(props.data);
          const { fills, outlines } = drawParts(b, props.zoneCoordinates);
          Object.assign(state, { buffers: b, features: b.features, length: b.length, fills, outlines, result: null });
          this._recolor();
          recompute = true;
        }
        if (POINT_PROPS.some((k) => props[k] !== oldProps[k])) {
          this._dropPoints();
          recompute = true;
        }
        const key = windowKey(props.timeWindow);
        if (key !== state.windowKey) {
          state.windowKey = key;
          recompute = true;
        }
        if (['agg', 'selection', 'zonalSource', 'zonesName', 'predicates'].some((k) => props[k] !== oldProps[k])) recompute = true;
        if (!ZONAL_REDUCTIONS.includes(props.agg)) throw new Error(`ZonalLayer: unknown agg '${props.agg}', expected one of ${ZONAL_REDUCTIONS.join(', ')}`);
      } catch (e) {
        this._onError(e);
        return;
      }
      if (recompute) this._compute();
      else if (SHADE_PROPS.some((k) => props[k] !== oldProps[k])) this._recolor();
    }

    finalizeState(context) {
      this.state.finalized = true;
      this.state.requestId++;
      this._dropZones();
      this._dropPoints();
      super.finalizeState(context);
    }

    /** @private */
    _dropZones() {
      const old = this.state.zones;
      this.state.zones = null;
      old?.then((z) => z.destroy()).catch(() => {});
    }

    /** @private */
    _dropPoints() {
      const old = this.state.points;
      this.state.points = null;
      old?.then((p) => p.owned && p.points.destroy()).catch(() => {});
    }

    /** @private */
    _zones() {
      const { state, props } = this;
      state.zones ??= uploadZones(state.buffers, { coordinates: props.zoneCoordinates, maxCells: props.maxCells ?? undefined });
      return state.zones;
    }

    /** @private */
    _points() {
      const { state, props } = this;
      state.points ??= (async () => {
        const data = props.points;
        if (data instanceof Points) return { points: data, owned: false, names: props.categories };
        if (!backends().includes('wasm')) {
          throw new NotSupportedError('ZonalLayer', 'webgpu or cpu', "zonal aggregation runs on datashader-wasm: import '@holoviz/datashader-js/wasm' or use a -wasm bundle");
        }
        const x = column(data, props.x);
        const y = column(data, props.y);
        if (x == null || y == null) throw new Error(`ZonalLayer: no columns '${props.x}' and '${props.y}' in points`);
        const values = column(data, props.values);
        const cat = column(data, props.category);
        const times = column(data, props.time);
        if (props.values != null && values == null) throw new Error(`ZonalLayer: no values column '${props.values}'`);
        if (props.category != null && cat == null) throw new Error(`ZonalLayer: no category column '${props.category}'`);
        if (props.time != null && times == null) throw new Error(`ZonalLayer: no time column '${props.time}'`);
        const cats = cat != null ? categoryCodes(cat, props.categories) : null;
        const points = await upload(x, y, values, {
          backend: 'wasm', coordinates: props.coordinates, categories: cats?.codes ?? null, ncat: cats?.ncat ?? 0, times, timeUnit: props.timeUnit,
        });
        return { points, owned: true, names: cats?.names ?? props.categories };
      })();
      return state.points;
    }

    /** @private */
    _request(id) {
      const { props } = this;
      const req = {
        id,
        zones: props.zonesName,
        reduction: props.agg,
        column: props.agg === 'count_cat' ? props.category : props.values,
        codecs: ['deflate'],
      };
      if (props.timeWindow != null) {
        // A bound past 2^53 goes as a decimal string, which a JSON number would round.
        const { start, end, unit } = normalizeWindow(props.timeWindow);
        const bound = (v) => (v == null ? null : -MAX_SAFE <= v && v <= MAX_SAFE ? Number(v) : String(v));
        req.time_window = [bound(start), bound(end)];
        req.time_unit = unit;
      }
      if (props.predicates != null) req.predicates = props.predicates;
      return req;
    }

    /** @private */
    async _compute() {
      const { state, props } = this;
      const id = ++state.requestId;
      const t0 = performance.now();
      state.pending++;
      try {
        let result;
        if (props.zonalSource != null) {
          state.stats.requests++;
          const bytes = await props.zonalSource(this._request(id));
          const d = await decodeZonal(bytes);
          if (Number(d.id) !== id || id !== state.requestId) {
            state.stats.dropped++;
            return;
          }
          if (d.length !== state.length) throw new Error(`ZonalLayer: the server sent ${d.length} zones, the layer has ${state.length}`);
          result = { values: d.values, agg: d.agg, ncat: d.ncat, names: props.categories, source: 'server' };
        } else if (props.points == null) {
          result = null;
        } else {
          const [zones, pts] = await Promise.all([this._zones(), this._points()]);
          // The zones and points of a superseded computation may be freed by now.
          if (id !== state.requestId) return;
          const values = await zones.aggregate(pts.points, { agg: props.agg, selection: props.selection, timeWindow: props.timeWindow });
          result = { values, agg: props.agg, ncat: props.agg === 'count_cat' ? pts.points.ncat : 0, names: pts.names, source: 'client' };
        }
        if (id !== state.requestId || state.finalized) return;
        state.result = result;
        state.stats.computations++;
        this._recolor();
        if (result != null) {
          const { values, agg, ncat, source } = result;
          (this.getCurrentLayer() ?? this).props.onValues?.({ values, agg, ncat, source, ms: performance.now() - t0 });
        }
      } catch (e) {
        if (id === state.requestId && !state.finalized) this._onError(e);
      } finally {
        state.pending--;
      }
    }

    /** @private */
    _recolor() {
      const layer = this.getCurrentLayer() ?? this;
      const { state } = layer;
      const { props } = layer;
      const n = state.length;
      const out = new Uint8ClampedArray(n * 4);
      const fill = props.nullColor ?? [0, 0, 0, 0];
      for (let z = 0; z < n; z++) out.set([fill[0], fill[1], fill[2], fill[3] ?? 255], 4 * z);
      const r = state.result;
      if (r != null) {
        try {
          const c = zonalColors(r.values, {
            agg: r.agg, ncat: r.ncat, how: props.how, cmap: props.cmap, span: props.span, colorKey: props.color_key,
            categoryNames: r.names ?? props.categories, alpha: props.alpha, minAlpha: props.min_alpha,
          });
          for (let z = 0; z < Math.min(n, c.length / 4); z++) if (c[4 * z + 3] > 0) out.set(c.subarray(4 * z, 4 * z + 4), 4 * z);
        } catch (e) {
          this._onError(e);
        }
      }
      layer.setState({ colors: out, colorVersion: state.colorVersion + 1 });
    }

    /** @private */
    _onError(error) {
      const onError = (this.getCurrentLayer() ?? this).props.onError;
      if (onError) onError(error);
      else console.error('ZonalLayer:', error);
    }

    renderLayers() {
      const { fills, outlines, colors, colorVersion } = this.state;
      const { stroked, lineColor, lineWidth } = this.props;
      const layers = [
        new SolidPolygonLayer(this.getSubLayerProps({
          id: 'fill',
          data: fills,
          getPolygon: (d) => d.polygon,
          getFillColor: (d) => colors.subarray(4 * d.zone, 4 * d.zone + 4),
          updateTriggers: { getFillColor: colorVersion },
        })),
      ];
      if (stroked) {
        layers.push(new PathLayer(this.getSubLayerProps({
          id: 'outline',
          data: outlines,
          getPath: (d) => d.path,
          getColor: lineColor,
          getWidth: lineWidth,
          widthUnits: 'pixels',
          pickable: false,
        })));
      }
      return layers;
    }

    getPickingInfo({ info }) {
      const zone = info.object?.zone;
      if (zone == null) return info;
      info.index = zone;
      info.object = this._hover(zone);
      return info;
    }

    /** @private */
    _hover(zone) {
      const { state, props } = this;
      const r = state.result;
      /** @type {ZonalHover} */
      const out = { index: zone, feature: state.features?.[zone] ?? null, agg: r?.agg ?? props.agg, value: null };
      if (r == null) return out;
      if (r.agg === 'count_cat') {
        const counts = Array.from(r.values.subarray(zone * r.ncat, (zone + 1) * r.ncat));
        out.value = counts.reduce((a, b) => a + b, 0);
        out.counts = counts;
        const names = r.names ?? props.categories;
        if (names != null) out.categories = Object.fromEntries(counts.map((c, i) => [names[i] ?? String(i), c]));
      } else {
        out.value = r.values[zone];
      }
      return out;
    }

    /**
     * The values of the zones as last computed or received, or null.
     * @returns {{values: Float64Array, agg: string, ncat: number, source: 'client' | 'server'} | null}
     */
    getValues() {
      const r = this.state.result;
      return r == null ? null : { values: r.values, agg: r.agg, ncat: r.ncat, source: r.source };
    }

    /** Counters for tests: values computed or received, server requests, dropped answers. */
    getStats() {
      return { ...this.state.stats, idle: this.state.pending === 0 };
    }
  }
  built.set(CompositeLayer, ZonalLayer);
  return /** @type {any} */ (ZonalLayer);
}
