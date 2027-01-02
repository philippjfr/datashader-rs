// The DatashaderLayer class, built from the deck.gl classes a host passes in, so this module
// imports no deck.gl at runtime. deck.gl checks layers with `instanceof`, so a host that bundles
// its own deck.gl (panel-deckgl, a page with deck.gl's standalone bundle) builds the layer from
// its copy: `createDatashaderLayer({...await import('@deck.gl/core'), ...await import('@deck.gl/layers')})`.
// @holoviz/datashader-js/deckgl does this with the deck.gl it imports.
//
// On every view change the layer aggregates the resident points over the visible Web Mercator
// bounds at the viewport's device-pixel size, shades them and draws the image as a BitmapLayer on
// those bounds, so pitch, bearing and basemap interleaving behave like any other deck.gl layer.
// The previous image stays up, on the ground where it was computed, until the next one is ready.

import { MAX_CATEGORIES, Points, shade } from './datashader.js';
import { FrameEngine, RENDER_DEFAULTS, StaleError, selectRows, combineSelections, parseHexRgb } from './frame_engine.js';

export { RENDER_DEFAULTS, selectRows, combineSelections };

import { MAX_LATITUDE, lngLatToMeters, metersToLngLat } from './projection.js';
export { lngLatToMeters, metersToLngLat, projectLngLat } from './projection.js';
import { TileEngine, WORLD, mapGrid, tileBounds, tileZoom, visibleTiles } from './tiles.js';
import { ArrowJSTable, ArrowTable, asArrowTable, isArrowJSTable } from './arrow.js';
import { pointGeometry } from './geoarrow.js';

// A pitched view's ground footprint is larger than the screen; its grid keeps the resolution at
// the view's centre but holds at most this many times the screen's device pixels.
const MAX_GRID_FACTOR = 4;
// A pointer must move at least this many CSS pixels before a select tool takes over from clicks.
const DRAG_THRESHOLD_PX = 4;
// Lasso points closer than this to the last one (CSS pixels) are dropped.
const LASSO_STEP_PX = 2;
const TEXTURE_USAGE = 0x04 | 0x02; // luma.gl Texture.SAMPLE | Texture.COPY_DST
const GESTURE_FILL = [128, 128, 128, 64];
// Most tiles requested for one view (a pitched view can see far more).
const MAX_TILES = 192;
// Cached ancestors drawn under a tile still loading are at most this many zooms up.
const PLACEHOLDER_ZOOMS = 6;
const GESTURE_LINE = [32, 32, 32, 220];

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const NARROW_INT_ARRAYS = [Int8Array, Uint8Array, Uint8ClampedArray, Int16Array, Uint16Array, Int32Array];

// A column of `data`: a plain object of columns, or deck.gl's binary form `{length, attributes:
// {name: {value}}}` (what panel-deckgl sends), with columns as typed arrays, arrays or `{value}`.
function column(data, name) {
  if (data == null || name == null) return null;
  const src = data.attributes ?? data;
  const col = src[name];
  if (col == null) return null;
  if (ArrayBuffer.isView(col) || Array.isArray(col)) return col;
  return col.value ?? null;
}

// x and y from an interleaved `getPosition` attribute of `size` values per row.
function positions(data) {
  const attr = data?.attributes?.getPosition ?? data?.getPosition;
  const value = attr?.value ?? (ArrayBuffer.isView(attr) ? attr : null);
  if (value == null) return null;
  const size = attr.size ?? 2;
  const stride = attr.stride ? attr.stride / value.BYTES_PER_ELEMENT : size;
  const offset = attr.offset ? attr.offset / value.BYTES_PER_ELEMENT : 0;
  const n = data.length ?? Math.floor((value.length - offset) / stride);
  const x = new Float64Array(n), y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = value[offset + i * stride];
    y[i] = value[offset + i * stride + 1];
  }
  return { x, y };
}

// Integer category codes and their names: narrow integer arrays as they are, labels through
// `names` (sorted labels without them), other numbers converted losslessly to int32; unknown
// or out-of-range values get -1 before deriving ncat.
function categoryCodes(col, names) {
  if (col.length > 0 && typeof col[0] === 'string') {
    const labels = names ?? [...new Set(Array.from(col))].sort();
    const index = new Map(labels.map((name, i) => [name, i]));
    return { codes: Int32Array.from(col, (v) => index.get(v) ?? -1), ncat: Math.max(labels.length, 1), names: labels };
  }
  let codes;
  if (NARROW_INT_ARRAYS.some((T) => col instanceof T)) {
    codes = col;
  } else {
    codes = new Int32Array(col.length);
    Points._writeCategoryCodes(col, codes);
  }
  let ncat = names?.length;
  if (ncat == null) {
    let hi = -1;
    for (let i = 0; i < codes.length; i++) hi = Math.max(hi, codes[i]);
    ncat = hi + 1;
  }
  return { codes, ncat: Math.max(ncat, 1), names };
}

function mapGeometry(geometry, f) {
  if (geometry.type === 'box') {
    const [x0, y0] = f(geometry.x_range[0], geometry.y_range[0]);
    const [x1, y1] = f(geometry.x_range[1], geometry.y_range[1]);
    return { type: 'box', x_range: [x0, x1], y_range: [y0, y1] };
  }
  if (geometry.type === 'polygon') {
    return { type: 'polygon', polygon: geometry.polygon.map(([x, y]) => f(x, y)) };
  }
  const projectRing = (ring) => ring.map(([x, y]) => f(x, y));
  if (geometry.type === 'Polygon') return { type: 'Polygon', coordinates: geometry.coordinates.map(projectRing) };
  if (geometry.type === 'MultiPolygon') {
    return { type: 'MultiPolygon', coordinates: geometry.coordinates.map((part) => part.map(projectRing)) };
  }
  throw new Error(`DatashaderLayer: unknown geometry type '${geometry.type}'`);
}

// `data` as an Arrow table: an ArrowTable, an apache-arrow Table or Arrow IPC bytes.
function isTable(data) {
  return data instanceof ArrowTable || data instanceof ArrowJSTable || isArrowJSTable(data)
    || data instanceof ArrayBuffer || ArrayBuffer.isView(data);
}

const DATA_PROPS = ['x', 'y', 'geometry', 'values', 'category', 'categories', 'coordinates', 'time', 'timeUnit', 'track', 'maxGap', 'maxJump'];
const OPTION_PROPS = [...Object.keys(RENDER_DEFAULTS), 'values', 'category', 'categories'];
// Hover finds the track within this many CSS pixels of the pointer.
const TRACK_HOVER_PX = 5;

/** @typedef {import('./frame_engine.js').Geometry} Geometry */
/** @typedef {import('./frame_engine.js').SelectMode} SelectMode */
/** @typedef {import('./selection.js').Selection} Selection */

/**
 * What the layer asks an aggregate source for: the aggregate of a view, in the fields of
 * datashader-bokeh's aggregate_request, which `datashader_rs.AggregationService.handle` takes.
 * Ranges are Web Mercator metres (data units for 'cartesian'); `width` and `height` are device
 * pixels. `selection` is set while a selection is drawn: the frame of the 'selected' rows or of
 * the others ('unselected'), as of the source's selection `selection_id`.
 * @typedef {object} AggregateRequest
 * @property {number} id Echoed in the frame's header; answers to older requests are dropped.
 * @property {[number, number]} x_range
 * @property {[number, number]} y_range
 * @property {number} width
 * @property {number} height
 * @property {string} agg
 * @property {string | null} values
 * @property {string | null} category
 * @property {string[] | null} categories
 * @property {'predominance' | 'entropy' | 'color_sum'} [summary]
 * @property {[number, number, number][]} [color_key]
 * @property {('zstd' | 'deflate')[]} codecs
 * @property {'selected' | 'unselected'} [selection]
 * @property {number} [selection_id]
 */

/**
 * A selection request: the rows inside `geometry` (Web Mercator metres, the format
 * `AggregationService.select` takes) combined with the source's current selection by `mode`.
 * `geometry` null with mode 'replace' clears the selection; with mode 'invert' it inverts it.
 * @typedef {object} SelectionRequest
 * @property {number} id
 * @property {Geometry | null} geometry
 * @property {SelectMode | 'invert'} mode
 */

/**
 * A host's connection to a server that holds the rows: `request` answers with an aggregate in
 * the aggregate wire format, `select` with the selection's bitmask in the selection wire format,
 * or `{count, selection?}`.
 * @typedef {object} AggregateSource
 * @property {(request: AggregateRequest) => Promise<ArrayBuffer | ArrayBufferView>} request
 * @property {(request: SelectionRequest) => Promise<ArrayBuffer | ArrayBufferView |
 *   {count: number, selection?: ArrayBuffer | ArrayBufferView | null}>} [select]
 * @property {(request: {level: number, agg: string, reduction: string, values: string | null,
 *   column: string | null, category: string | null, time_window?: any[], time_unit?: string})
 *   => Promise<import('./tiles.js').Normalization>} [normalization]
 *   For `tileMode`: the normalization of a grid level, as
 *   `datashader_rs.AggregationService.normalization(request).to_dict()` returns it. Tile requests
 *   carry `tile: [z, x, y]`, `tile_size` and `tile_margin` instead of ranges and a size.
 */

/**
 * What onSelect receives for each selection (null once it is cleared).
 * @typedef {object} SelectionReport
 * @property {number} id
 * @property {number} count Rows selected.
 * @property {Geometry | null} geometry In the layer's coordinates; null for an inversion.
 * @property {SelectMode | 'invert'} mode
 * @property {'client' | 'server'} source
 * @property {Selection | null} selection The rows as a bitmask, when known here.
 * @property {() => Uint32Array | null} indices The selected row numbers.
 * @property {() => Uint8Array | null} encode The selection wire format, for a server.
 * @property {() => any[] | null} trackIds With `track` set, the ids of the selected tracks.
 */

/**
 * `info.object` of a hover or click on the layer: the cell under the pointer. `count` for count
 * reductions, `counts` and `categories` per category for count_cat, `value` otherwise;
 * `selected` and `unselected` hold the two frames' values while a server draws a selection.
 * @typedef {object} HoverCell
 * @property {number} col
 * @property {number} row
 * @property {number} x
 * @property {number} y
 * @property {string} agg
 * @property {number} [count]
 * @property {number[]} [counts]
 * @property {Record<string, number>} [categories]
 * @property {number | null} [value]
 * @property {TrackHover | null} [track] With `track` set, the track nearest the pointer.
 */

/**
 * The track under the pointer: its id, rows, parts (pieces between gaps and jumps), first and
 * last rows in time order, the time column there and its length in metres on a map (data units
 * for 'cartesian').
 * @typedef {object} TrackHover
 * @property {number} track
 * @property {any} id
 * @property {number} points
 * @property {number} parts
 * @property {number} first
 * @property {number} last
 * @property {any} start
 * @property {any} end
 * @property {number} length
 */

/**
 * @typedef {object} DatashaderLayerProps
 * @property {any} [data] Columns: an object of arrays, or `{length, attributes: {name: {value}}}`;
 *   or an Arrow table with a GeoArrow point column: an `ArrowTable`, Arrow IPC bytes
 *   (ArrayBuffer or typed array) or an apache-arrow `Table`. A table's points come from
 *   `geometry`, and `values`, `category`, `time` and `track` name its columns.
 * @property {string} [x='x']
 * @property {string} [y='y']
 * @property {string | null} [geometry=null] The GeoArrow point column (geoarrow.point, or
 *   geoarrow.wkb holding points) of a table in `data`; null takes its first GeoArrow column.
 * @property {string | null} [values=null] Values column for sum, mean, min and max.
 * @property {string | null} [category=null] Category column (integer codes or labels).
 * @property {string | null} [time=null] Time column for `timeWindow`, and the order of each
 *   track with `track`: a BigInt64Array, or numbers or Dates (see datashader.js `toTimes`),
 *   counted in `timeUnit` since the epoch.
 * @property {import('./time.js').TimeUnit} [timeUnit='ms']
 * @property {import('./time.js').TimeWindow | null} [timeWindow=null] Draws only the rows whose
 *   time is in this half-open window `[start, end)`, e.g. `[Date, Date]` or `{start, end, unit}`;
 *   null draws every row. Changing it re-aggregates the resident points (on WebGPU the window
 *   runs on the GPU) or, with an `aggregateSource`, sends `time_window` and `time_unit` in the
 *   requests. Not on the JS CPU backend.
 * @property {string[] | null} [categories=null] Category names, in code order.
 * @property {'lnglat' | 'mercator' | 'cartesian' | null} [coordinates=null] What x and y hold.
 *   null (the default) means 'lnglat' for columns and, for a GeoArrow table, what the
 *   geometry column's CRS says: 'lnglat' for EPSG:4326 and OGC:CRS84, 'mercator' for
 *   EPSG:3857, 'cartesian' without a CRS (other CRSs throw). A value given here wins over the
 *   CRS.
 * @property {string | null} [track=null] Track id column (integers or labels): rows with the
 *   same id are joined into a path in `time` order (row order without `time`), drawn as lines,
 *   and selections select whole tracks. Needs the 'wasm' backend; client data only, and no
 *   `timeWindow` yet.
 * @property {number | null} [maxGap=null] Breaks a track where consecutive rows are more than
 *   this apart in `time` (in its unit).
 * @property {number | null} [maxJump=null] Breaks a track where consecutive rows are more than
 *   this apart on the ground (Web Mercator metres; data units for 'cartesian').
 * @property {'segments' | 'tracks'} [trackDensity='segments'] What agg 'count' counts per pixel
 *   for tracks: the segments crossing it, or the tracks (each once).
 * @property {import('./datashader.js').Reduction} [agg='count']
 * @property {import('./datashader.js').How} [how='eq_hist']
 * @property {string | (string | number[])[]} [cmap='viridis']
 * @property {(string | number[])[] | Record<string, string | number[]> | null} [color_key=null]
 * @property {number | null} [color_baseline=null]
 * @property {'mix' | 'predominance' | 'entropy'} [shading='mix']
 * @property {[number, number]} [lightness=[0.35, 0.9]]
 * @property {number} [alpha=255]
 * @property {number} [min_alpha=40]
 * @property {number} [spread=0]
 * @property {'circle' | 'square'} [shape='circle']
 * @property {boolean} [dynspread=true]
 * @property {number} [threshold=0.5]
 * @property {number} [max_px=3]
 * @property {string | number[] | null} [background=null]
 * @property {boolean} [show_selection=true]
 * @property {string | number[] | null} [selection_color=null]
 * @property {string | number[] | null} [nonselection_color=null]
 * @property {number} [nonselection_alpha=0.2]
 * @property {string} [backend='auto']
 * @property {number | null} [max_client_bytes=null]
 * @property {number | null} [max_server_pixels=4000000]
 * @property {number | null} [max_server_bytes=67108864]
 * @property {number | null} [server_color_sum_categories=8]
 * @property {boolean} [alignToMap=true] On a flat (unpitched, unrotated) map, snap the
 *   aggregate to the map's pixel grid: the ranges widen to the edges of the tile pixels of the
 *   zoom closest to the view's device-pixel resolution, so each cell is one tile pixel (one
 *   device pixel at integer zoom) and lines up with raster basemap tiles.
 * @property {boolean} [tileMode=false] On a map, draw XYZ tiles instead of one image of the
 *   view: each tile is aggregated (or asked of the aggregateSource), shaded with the
 *   normalization of its zoom, so that tiles agree at their seams, and cached; panning and
 *   zooming back draw cached tiles without aggregating again. Draws count, sum, mean, min, max
 *   and count_cat of points (not tracks), without selections or dynspread (spread applies).
 * @property {256 | 512 | null} [tileSize=null] Tile size in pixels; null picks 512 at a
 *   device-pixel ratio of 1.5 or more, 256 otherwise.
 * @property {AggregateSource | null} [aggregateSource=null]
 * @property {'box' | 'lasso' | null} [selectionTool=null]
 * @property {SelectMode} [selectionMode='replace']
 * @property {Geometry | null} [selectionGeometry] Selects these rows by `selectionMode` (null clears)
 *   when it differs from the last value passed; undefined leaves the selection to the tools.
 * @property {((selection: SelectionReport | null) => void) | null} [onSelect]
 * @property {((frame: {n: number, bounds: number[], width: number, height: number, backend: string, ms: Record<string, number>}) => void) | null} [onFrame]
 * @property {((error: unknown) => void) | null} [onError]
 */

/** @type {any} */
const defaultProps = {
  x: 'x',
  y: 'y',
  geometry: null,
  values: null,
  category: null,
  categories: null,
  coordinates: null,
  track: null,
  time: null,
  timeUnit: 'ms',
  timeWindow: { type: 'object', value: null, compare: true },
  maxGap: null,
  maxJump: null,
  trackDensity: 'segments',
  alignToMap: true,
  tileMode: false,
  tileSize: null,
  ...RENDER_DEFAULTS,
  aggregateSource: null,
  selectionTool: null,
  selectionMode: 'replace',
  selectionGeometry: undefined,
  onSelect: { type: 'function', value: null },
  onFrame: { type: 'function', value: null },
  onError: { type: 'function', value: null },
};

/**
 * A DatashaderLayer instance: a deck.gl CompositeLayer with selection methods.
 * @typedef {import('@deck.gl/core').CompositeLayer<DatashaderLayerProps> & {
 *   select(geometry: Geometry, mode?: SelectMode): Promise<SelectionReport | null>,
 *   clearSelection(): Promise<void>,
 *   invertSelection(): Promise<SelectionReport | null>,
 *   getSelection(): SelectionReport | null,
 *   getStats(): Record<string, any>,
 * }} DatashaderLayerInstance
 */

/**
 * The DatashaderLayer class.
 * @typedef {{
 *   new (...props: Partial<DatashaderLayerProps & Required<import('@deck.gl/core').CompositeLayerProps>>[]): DatashaderLayerInstance,
 *   layerName: string,
 *   defaultProps: any,
 * }} DatashaderLayerClass
 */

/**
 * The deck.gl classes the layer builds on, from the host's copy of deck.gl.
 * @typedef {object} DeckClasses
 * @property {any} CompositeLayer From `@deck.gl/core`.
 * @property {any} BitmapLayer From `@deck.gl/layers`.
 * @property {any} PathLayer From `@deck.gl/layers`.
 * @property {any} SolidPolygonLayer From `@deck.gl/layers`.
 */

const built = new WeakMap();

/**
 * DatashaderLayer, a deck.gl layer that aggregates and shades large point sets with
 * datashader-js, built on the deck.gl classes passed in.
 *
 * Data comes as binary columns in `data` (a plain object of columns, or deck.gl's
 * `{length, attributes: {name: {value}}}`), named by `x`, `y`, `values` and `category`;
 * `coordinates` says whether x and y are longitude and latitude ('lnglat', projected to Web
 * Mercator once at upload), Web Mercator metres ('mercator') or plain data units for an
 * OrthographicView ('cartesian'). The shading options take the names and defaults of
 * datashader-bokeh's DatashaderRenderer (agg, how, cmap, color_key, shading, ...).
 *
 * With `aggregateSource` the frames come from a server instead: the layer asks
 * `aggregateSource.request(request)` for the aggregate of each view in the aggregate wire
 * format, and `aggregateSource.select(request)` for selections. Every range and geometry sent
 * to the source is in Web Mercator metres (plain units for 'cartesian').
 *
 * Built once per CompositeLayer class: calling this again with the same deck.gl returns the
 * same class.
 * @param {DeckClasses} deck
 * @returns {DatashaderLayerClass}
 */
export function createDatashaderLayer(deck) {
  const { CompositeLayer, BitmapLayer, PathLayer, SolidPolygonLayer } = deck ?? {};
  for (const [name, cls] of Object.entries({ CompositeLayer, BitmapLayer, PathLayer, SolidPolygonLayer })) {
    if (typeof cls !== 'function') throw new Error(`createDatashaderLayer: ${name} is missing from the deck.gl classes passed in`);
  }
  const cached = built.get(CompositeLayer);
  if (cached != null) return cached;
  class DatashaderLayer extends CompositeLayer {
    static layerName = 'DatashaderLayer';
    static defaultProps = defaultProps;

    initializeState() {
      const layer = () => /** @type {DatashaderLayer} */ (this.getCurrentLayer() ?? this);
      this.state = {
        frame: null,
        retired: [],
        textures: 0,
        columns: null,
        gesture: null,
        gestures: null,
        appliedGeometry: undefined,
        engine: new FrameEngine({
          present: (source, width, height) => layer()._present(source, width, height),
          release: (texture) => layer()._release(texture),
          onFrame: (frame) => layer()._onFrame(frame),
          onError: (error) => layer()._onError(error),
        }),
      };
    }

    shouldUpdateState({ changeFlags }) {
      return changeFlags.somethingChanged;
    }

    updateState({ props, oldProps, changeFlags }) {
      const { engine } = this.state;
      const hadSelection = engine.selection != null;
      const source = props.aggregateSource ?? null;
      const toClient = source == null && oldProps.aggregateSource != null;
      engine.setSource(source);
      // Tiles of the old data or source are never drawn again: free them now, not on eviction.
      if (source !== (oldProps.aggregateSource ?? null)) this.state.tiles?.engine.invalidate();
      if (source == null && (toClient || changeFlags.dataChanged || DATA_PROPS.some((k) => props[k] !== oldProps[k]))) {
        this._loadData();
      }
      // New data or another source drop the selection.
      if (hadSelection && engine.selection == null) this._selectionCleared();
      const opts = {};
      for (const k of OPTION_PROPS) opts[k] = props[k];
      opts.hover_counts = !!props.pickable;
      const density = props.trackDensity ?? 'segments';
      if (density !== 'segments' && density !== 'tracks') {
        throw new Error(`DatashaderLayer: unknown trackDensity '${density}', expected 'segments' or 'tracks'`);
      }
      opts.track_density = density;
      engine.setOptions(opts);
      const geo = this.context.viewport?.isGeospatial;
      const coordinates = this._coordinates();
      if (!this.state.warnedCoordinates && geo != null && geo === (coordinates === 'cartesian')) {
        this.state.warnedCoordinates = true;
        const expected = geo ? "'lnglat' or 'mercator' for a map" : "'cartesian' for a non-geospatial view";
        console.warn(`DatashaderLayer: coordinates '${coordinates}' do not match the view. Use ${expected}.`);
      }
      try {
        engine.setTimeWindow(props.timeWindow ?? null);
      } catch (e) {
        this._onError(e);
      }
      this._syncMode();
      this._updateGestures();
      // A geometry or null applies when it differs from the last one passed; undefined leaves the
      // selection to the tools and methods, so passing null again later clears again.
      const geom = props.selectionGeometry;
      if (geom === undefined) {
        this.state.appliedGeometry = undefined;
      } else if (JSON.stringify(geom) !== JSON.stringify(this.state.appliedGeometry)) {
        this.state.appliedGeometry = geom;
        if (geom == null) this.clearSelection().catch((e) => this._onError(e));
        else this.select(geom, props.selectionMode).catch((e) => this._onError(e));
      }
    }

    finalizeState(context) {
      const { engine, frame, retired, gestures } = this.state;
      gestures?.detach();
      this._dropTiles();
      engine.destroy();
      for (const l of frame?.layers ?? []) if (l.image != null) this._release(l.image);
      for (const t of retired) this._release(t);
      this.state.frame = null;
      this.state.retired = [];
      super.finalizeState(context);
    }

    // ---------------------------------------------------------------- data

    // The coordinates of the layer's points and geometries: the prop, else the CRS of a
    // GeoArrow table in `data`, else 'lnglat'.
    /** @private */
    _coordinates() {
      const { props } = this;
      if (props.coordinates != null) return props.coordinates;
      if (props.aggregateSource == null && this.state?.tableCoordinates != null) return this.state.tableCoordinates;
      return 'lnglat';
    }

    // The columns of a table in `data`, read once per table and set of column props.
    /** @private */
    _tableColumns(props) {
      const key = [props.data, props.geometry, props.coordinates, props.values, props.category, props.time, props.track];
      const memo = this.state.tableMemo;
      if (memo != null && memo.key.every((v, i) => v === key[i])) return memo.columns;
      const table = asArrowTable(props.data);
      const g = pointGeometry(table, props.geometry ?? null, props.coordinates ?? null, 'DatashaderLayer');
      const t = props.time != null ? table.times(props.time) : null;
      const columns = {
        x: g.x,
        y: g.y,
        coordinates: g.coordinates,
        values: props.values != null ? table.column(props.values) : null,
        cat: props.category != null ? table.rawCodes(props.category) : null,
        names: props.category != null ? table.categories(props.category) : null,
        track: props.track != null ? table.column(props.track) : null,
        times: t?.times ?? null,
        timeUnit: t?.unit ?? null,
      };
      this.state.tableMemo = { key, columns };
      return columns;
    }

    /** @private */
    _loadData() {
      const { props } = this;
      const { data } = props;
      let x, y, values, cat, track, times;
      let names = null;
      let timeUnit = props.timeUnit;
      let coordinates = props.coordinates ?? 'lnglat';
      if (isTable(data)) {
        const c = this._tableColumns(props);
        ({ x, y, values, cat, track, times } = c);
        names = c.names;
        timeUnit = c.timeUnit ?? timeUnit;
        coordinates = c.coordinates;
        this.state.tableCoordinates = c.coordinates;
      } else {
        this.state.tableCoordinates = null;
        this.state.tableMemo = null;
        x = column(data, props.x);
        y = column(data, props.y);
        if (x == null || y == null) {
          const p = positions(data);
          if (p != null) ({ x, y } = p);
        }
        values = column(data, props.values);
        cat = column(data, props.category);
        track = column(data, props.track);
        times = column(data, props.time);
      }
      const signature = [x, y, values, cat, coordinates, JSON.stringify(props.categories), times, timeUnit, track, props.maxGap, props.maxJump];
      const prev = this.state.columns;
      const same = prev != null && prev.length === signature.length && prev.every((v, i) => v === signature[i]);
      if (x == null || y == null) {
        // Also after server mode, whose last frame would otherwise stay up.
        if (!same) this.state.engine.setData(null);
        this.state.columns = signature;
        this._clearFrame();
        return;
      }
      if (same) return;
      if (x.length !== y.length) throw new Error(`DatashaderLayer: x has ${x.length} rows and y ${y.length}`);
      if (values != null && values.length !== x.length) {
        throw new Error(`DatashaderLayer: values has ${values.length} rows and x ${x.length}`);
      }
      if (cat != null && cat.length !== x.length) {
        throw new Error(`DatashaderLayer: category has ${cat.length} rows and x ${x.length}`);
      }
      if (times != null && times.length !== x.length) {
        throw new Error(`DatashaderLayer: time has ${times.length} rows and x ${x.length}`);
      }
      if (coordinates !== 'lnglat' && coordinates !== 'mercator' && coordinates !== 'cartesian') {
        throw new Error(`DatashaderLayer: unknown coordinates '${coordinates}', expected 'lnglat', 'mercator' or 'cartesian'`);
      }
      if (props.track != null && track == null) throw new Error(`DatashaderLayer: no track column '${props.track}'`);
      if (track != null && track.length !== x.length) throw new Error(`DatashaderLayer: track has ${track.length} rows and x ${x.length}`);
      if (props.time != null && times == null) throw new Error(`DatashaderLayer: no time column '${props.time}'`);
      const cats = cat != null ? categoryCodes(cat, props.categories ?? names) : null;
      if (cats != null && !(cats.ncat >= 1 && cats.ncat <= MAX_CATEGORIES)) {
        throw new Error(`DatashaderLayer: ncat must be between 1 and ${MAX_CATEGORIES}, got ${cats.ncat}`);
      }
      this.state.engine.setData({
        x, y, coordinates,
        values: values ?? null,
        categories: cats?.codes ?? null,
        ncat: cats?.ncat ?? 0,
        names: cats?.names ?? null,
        track,
        times: times ?? null,
        timeUnit,
        maxGap: props.maxGap,
        maxJump: props.maxJump,
      });
      this.state.tiles?.engine.invalidate();
      this.state.columns = signature;
    }

    // ---------------------------------------------------------------- view and frames

    // The view to aggregate: the bounding box of the visible ground in the aggregation's units,
    // and its size at the view's device-pixel resolution.
    /** @private */
    _view() {
      const { viewport, device } = this.context;
      if (viewport == null || !(viewport.width > 0 && viewport.height > 0)) return null;
      const dpr = device?.canvasContext?.cssToDeviceRatio?.() ?? globalThis.devicePixelRatio ?? 1;
      const screen = viewport.width * dpr * viewport.height * dpr;
      const maxDim = Math.min(device?.limits?.maxTextureDimension2D ?? 8192, 16384);
      let xRange, yRange, w, h;
      if (viewport.isGeospatial) {
        const [west, s, east, n] = viewport.getBounds();
        const south = clamp(s, -MAX_LATITUDE, MAX_LATITUDE), north = clamp(n, -MAX_LATITUDE, MAX_LATITUDE);
        const [x0, y0] = lngLatToMeters(west, south), [x1, y1] = lngLatToMeters(east, north);
        xRange = [x0, x1];
        yRange = [y0, y1];
        const p0 = viewport.projectFlat([west, south]), p1 = viewport.projectFlat([east, north]);
        w = Math.abs(p1[0] - p0[0]) * viewport.scale * dpr;
        h = Math.abs(p1[1] - p0[1]) * viewport.scale * dpr;
      } else {
        const [x0, y0, x1, y1] = viewport.getBounds();
        xRange = [x0, x1];
        yRange = [y0, y1];
        w = viewport.width * dpr;
        h = viewport.height * dpr;
      }
      if (!(xRange[1] > xRange[0] && yRange[1] > yRange[0])) return null;
      w = Math.round(w);
      h = Math.round(h);
      if (viewport.isGeospatial && this.props.alignToMap && !(viewport.pitch > 0) && !viewport.bearing && w > 0 && h > 0) {
        const g = mapGrid(xRange, yRange, w, h);
        if (g.width * g.height <= MAX_GRID_FACTOR * screen) {
          ({ xRange, yRange, width: w, height: h } = g);
        }
      }
      if (w * h > MAX_GRID_FACTOR * screen) {
        const k = Math.sqrt((MAX_GRID_FACTOR * screen) / (w * h));
        w = Math.floor(w * k);
        h = Math.floor(h * k);
      }
      const width = clamp(w, 1, maxDim), height = clamp(h, 1, maxDim);
      return { xRange, yRange, width, height };
    }

    // ---------------------------------------------------------------- tiles

    // Tiles draw every row alike, so while a selection is shown the view image is drawn and the
    // tiles are kept, hidden, for when it is cleared.
    /** @private */
    _syncMode() {
      const { engine } = this.state;
      if (engine.destroyed || this.context == null) return;
      const tiles = this._tilesWanted();
      const shown = tiles && engine.selectionStyle() == null;
      engine.setPaused(shown);
      const hidden = tiles && !shown;
      if (hidden !== !!this.state.tilesHidden) this.setState({ tilesHidden: hidden });
      if (shown) {
        this._updateTiles();
      } else {
        if (!tiles) this._dropTiles();
        const view = this._view();
        if (view != null) engine.setView(view);
      }
    }

    /** @private */
    _tilesWanted() {
      const { viewport } = this.context;
      if (!this.props.tileMode || !viewport?.isGeospatial || this._coordinates() === 'cartesian') return false;
      const problem = this.state.engine.tileProblem();
      if (problem != null) {
        if (this.state.tileWarned !== problem) {
          this.state.tileWarned = problem;
          console.warn(`DatashaderLayer: ${problem}; drawing the view instead`);
        }
        return false;
      }
      return true;
    }

    /** @private */
    _dpr() {
      const { device } = this.context;
      return device?.canvasContext?.cssToDeviceRatio?.() ?? globalThis.devicePixelRatio ?? 1;
    }

    /** @private */
    _tileSize() {
      const size = this.props.tileSize ?? (this._dpr() >= 1.5 ? 512 : 256);
      if (size !== 256 && size !== 512) throw new Error(`DatashaderLayer: tileSize must be 256 or 512, got ${size}`);
      return size;
    }

    /** @private */
    _tileStyle() {
      const o = this.state.engine.shadeOptions();
      // dynspread picks its radius per image, which tiles cannot share.
      const spread = o.spread?.mode === 'spread' ? o.spread : null;
      return { ...o, spread, colorBaseline: o.colorBaseline ?? 0 };
    }

    /** @private */
    _updateTiles() {
      const { engine } = this.state;
      const size = this._tileSize();
      let tiles = this.state.tiles;
      if (tiles == null || tiles.size !== size) {
        this._dropTiles();
        const layer = () => /** @type {DatashaderLayer} */ (this.getCurrentLayer() ?? this);
        const te = new TileEngine({
          tileSize: size,
          render: (tile) => engine.tileAggregate(tile, size),
          normalize: (level) => engine.tileNormalization(level),
          shade,
          present: (img) => layer()._present(img, img.width, img.height),
          // A texture the current sublayers may still draw goes with the next update; after
          // finalizeState there is none, so it goes now.
          release: (texture) => {
            const l = layer();
            if (l.state.engine.destroyed) l._release(texture);
            else l.state.retired.push(texture);
          },
          onTile: () => {
            const l = layer();
            if (l.state.tiles?.engine === te) l.setState({ tileTick: (l.state.tileTick ?? 0) + 1 });
          },
          onError: (error) => layer()._onError(error),
        });
        tiles = { engine: te, size, z: 0, list: [] };
        this.state.tiles = tiles;
        this._clearFrame();
      }
      const te = tiles.engine;
      te.setKey(engine.tileKey(size));
      te.setStyle(this._tileStyle());
      const { viewport } = this.context;
      if (viewport == null || !(viewport.width > 0)) return;
      const [west, s, east, n] = viewport.getBounds();
      const [x0, y0] = lngLatToMeters(west, clamp(s, -MAX_LATITUDE, MAX_LATITUDE));
      const [x1, y1] = lngLatToMeters(east, clamp(n, -MAX_LATITUDE, MAX_LATITUDE));
      if (!(x1 > x0 && y1 > y0)) return;
      // deck.gl's zoom draws the world 512 * 2^zoom CSS pixels wide.
      const res = WORLD / (512 * 2 ** viewport.zoom) / this._dpr();
      const z = tileZoom(res, size);
      tiles.z = z;
      tiles.list = visibleTiles([x0, x1], [y0, y1], z, MAX_TILES);
      te.request(tiles.list);
    }

    /** @private */
    _dropTiles() {
      const tiles = this.state.tiles;
      if (tiles == null) return;
      this.state.tiles = null;
      tiles.engine.destroy();
    }

    /** @private */
    _tileLayers() {
      const tiles = this.state.tiles;
      if (tiles == null || this.state.tilesHidden) return [];
      const te = tiles.engine;
      const bounds = ({ z, x, y }) => {
        const [[mx0, mx1], [my0, my1]] = tileBounds(z, x, y);
        const [w, s] = metersToLngLat(mx0, my0), [e, n] = metersToLngLat(mx1, my1);
        return [w, s, e, n];
      };
      const bitmap = (id, tile, image) => new BitmapLayer(this.getSubLayerProps({
        id, image, bounds: bounds(tile), opacity: this.props.opacity, pickable: false,
      }));
      const under = new Map();
      const over = [];
      for (const t of tiles.list) {
        const image = te.image(t);
        if (image !== undefined) {
          over.push(bitmap(`tile-${t.z}-${t.x}-${t.y}`, t, image));
          continue;
        }
        for (let dz = 1; dz <= PLACEHOLDER_ZOOMS && t.z - dz >= 0; dz++) {
          const p = { z: t.z - dz, x: Math.floor(t.x / 2 ** dz), y: Math.floor(t.y / 2 ** dz) };
          const k = `${p.z}-${p.x}-${p.y}`;
          if (under.has(k)) break;
          if (te.cached(p)) {
            under.set(k, bitmap(`under-${k}`, p, te.image(p)));
            break;
          }
        }
      }
      return [...[...under.entries()].sort((a, b) => Number(a[0].split('-')[0]) - Number(b[0].split('-')[0])).map((e) => e[1]), ...over];
    }

    /** @private */
    _present(source, width, height) {
      const texture = this.context.device.createTexture({
        width,
        height,
        format: 'rgba8unorm',
        mipLevels: 1,
        usage: TEXTURE_USAGE,
        sampler: { minFilter: 'nearest', magFilter: 'nearest', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' },
      });
      texture.copyExternalImage({ image: source, width, height });
      this.state.textures++;
      return texture;
    }

    /** @private */
    _release(texture) {
      if (texture.destroyed) return;
      texture.destroy();
      this.state.textures--;
    }

    /** @private */
    _onFrame(frame) {
      if (this.state.engine.destroyed) {
        for (const l of frame.layers) if (l.image != null) this._release(l.image);
        return;
      }
      const old = this.state.frame;
      for (const l of old?.layers ?? []) if (l.image != null) this.state.retired.push(l.image);
      this.setState({ frame });
      this.props.onFrame?.({
        n: frame.n,
        bounds: this._bounds(frame),
        width: frame.width,
        height: frame.height,
        backend: frame.backend,
        ms: frame.ms,
      });
      if (this.props.pickable) this._refreshHover();
    }

    // Takes the image down: its textures go with the next update, like a replaced frame's.
    /** @private */
    _clearFrame() {
      const { frame } = this.state;
      if (frame == null) return;
      for (const l of frame.layers) if (l.image != null) this.state.retired.push(l.image);
      this.setState({ frame: null });
    }

    /** @private */
    _onError(error) {
      if (error instanceof StaleError) return;
      if (this.props.onError) this.props.onError(error);
      else console.error('DatashaderLayer:', error);
    }

    // [west, south, east, north] of a frame, in degrees (or data units for 'cartesian').
    /** @private */
    _bounds(frame) {
      const [x0, x1] = frame.xRange, [y0, y1] = frame.yRange;
      if (this._coordinates() === 'cartesian') return [x0, y0, x1, y1];
      const [w, s] = metersToLngLat(x0, y0), [e, n] = metersToLngLat(x1, y1);
      return [w, s, e, n];
    }

    /** @returns {import('@deck.gl/core').Layer[]} */
    renderLayers() {
      const { frame, gesture, retired } = this.state;
      if (retired.length > 0) {
        // The sublayers drop the old textures in this update, before the frame is drawn.
        this.state.retired = [];
        setTimeout(() => {
          for (const t of retired) this._release(t);
        }, 0);
      }
      const layers = this._tileLayers();
      if (frame != null && (this.state.tiles == null || this.state.tilesHidden)) {
        const bounds = this._bounds(frame);
        const [w, s, e, n] = bounds;
        frame.layers.forEach((l, i) => {
          if (l.color != null) {
            layers.push(new SolidPolygonLayer(this.getSubLayerProps({
              id: 'background',
              data: [[[w, s], [e, s], [e, n], [w, n]]],
              getPolygon: (d) => d,
              getFillColor: parseHexRgb(l.color),
              pickable: false,
            })));
          } else {
            layers.push(new BitmapLayer(this.getSubLayerProps({
              id: `image-${i}`,
              image: l.image,
              bounds,
              opacity: this.props.opacity * l.alpha,
            })));
          }
        });
      }
      if (gesture != null && gesture.length >= 2) {
        layers.push(new SolidPolygonLayer(this.getSubLayerProps({
          id: 'selection-fill',
          data: [gesture],
          getPolygon: (d) => d,
          getFillColor: GESTURE_FILL,
          pickable: false,
        })));
        layers.push(new PathLayer(this.getSubLayerProps({
          id: 'selection-outline',
          data: [[...gesture, gesture[0]]],
          getPath: (d) => d,
          getColor: GESTURE_LINE,
          getWidth: 1,
          widthUnits: 'pixels',
          pickable: false,
        })));
      }
      return layers;
    }

    // ---------------------------------------------------------------- hover

    getPickingInfo({ info, mode }) {
      const engine = this.state?.engine;
      if (engine == null || info.coordinate == null) return info;
      const [gx, gy] = info.coordinate;
      // info.coordinate is longitude and latitude on a map, whatever the layer's coordinates.
      const ground = this._coordinates() === 'cartesian';
      const [mx, my] = ground ? [gx, gy] : lngLatToMeters(gx, clamp(gy, -MAX_LATITUDE, MAX_LATITUDE));
      const peek = engine.peekCell(mx, my);
      let cell = null;
      if (peek.ready) cell = peek.cell;
      else if (mode === 'hover') engine.requestCell(mx, my, () => this.getCurrentLayer()?._refreshHover());
      const [x, y] = this._coordinates() === 'mercator' ? [mx, my] : [gx, gy];
      const track = this._trackAt(mx, my);
      info.object = cell == null && track == null ? null : { ...cell, x, y, ...(track != null && { track }) };
      info.index = info.object == null ? -1 : (track?.first ?? 0);
      return info;
    }

    // The track nearest the pointer, within a few pixels, when the data has tracks.
    /** @private */
    _trackAt(mx, my) {
      const { engine } = this.state;
      const points = /** @type {any} */ (engine.points);
      const view = engine.view;
      if (points?.tracks == null || view == null || engine.server) return null;
      const viewport = this.context.viewport;
      const dpr = view.width / Math.max(viewport?.width ?? view.width, 1);
      const perPx = ((view.xRange[1] - view.xRange[0]) / view.width) * dpr;
      return points.nearest(mx, my, TRACK_HOVER_PX * perPx);
    }

    // deck.gl re-picks only when the pointer moves; a cell read back asynchronously or a new frame
    // under a still pointer re-runs the hover pick, with the mock event @deck.gl/mapbox also uses.
    /** @private */
    _refreshHover() {
      const deck = this.context.deck;
      const pos = this.context.mousePosition;
      if (deck == null || pos == null || !(pos.x >= 0 && pos.y >= 0) || this.state.gestures?.active) return;
      /** @type {any} */ (deck)._onPointerMove?.({
        type: 'pointermove',
        offsetCenter: { x: pos.x, y: pos.y },
        srcEvent: null,
        leftButton: false,
        rightButton: false,
      });
    }

    // ---------------------------------------------------------------- selections

    // Aggregation units (Web Mercator metres, or data units) of a point in layer coordinates.
    /** @private */
    _toAggregate(x, y) {
      return this._coordinates() === 'lnglat' ? lngLatToMeters(x, clamp(y, -MAX_LATITUDE, MAX_LATITUDE)) : [x, y];
    }

    /** @private */
    _geometryToAggregate(geometry) {
      return geometry == null ? null : mapGeometry(geometry, (x, y) => this._toAggregate(x, y));
    }

    /**
     * Selects the rows inside `geometry`, in the layer's coordinates (`{type: 'box', x_range,
     * y_range}`, `{type: 'polygon', polygon: [[x, y], ...]}`, or a GeoJSON Polygon or MultiPolygon), combined with the current selection
     * by `mode` ('replace', 'append', 'intersect', 'subtract' or 'xor'). Resolves to what onSelect
     * receives, or null when a later selection replaced this one first.
     * @param {Geometry} geometry
     * @param {SelectMode} [mode]
     * @returns {Promise<SelectionReport | null>}
     */
    async select(geometry, mode = 'replace') {
      const { engine } = this.state;
      const result = await engine.select(this._geometryToAggregate(geometry), mode);
      if (result == null) return null;
      return this._report(result, geometry, mode);
    }

    /**
     * Clears the selection; onSelect receives null.
     * @returns {Promise<void>}
     */
    async clearSelection() {
      const { engine } = this.state;
      const id = engine.selectId + 1;
      await engine.clearSelection();
      // A selection made while the server was told to clear reports itself.
      if (engine.selectId === id) this._selectionCleared();
    }

    /**
     * Selects the rows that were not selected.
     * @returns {Promise<SelectionReport | null>}
     */
    async invertSelection() {
      const result = await this.state.engine.invertSelection();
      return result == null ? null : this._report(result, null, 'invert');
    }

    /**
     * The current selection as onSelect last reported it, or null.
     * @returns {SelectionReport | null}
     */
    getSelection() {
      return this.state.selection ?? null;
    }

    /**
     * Counters of the engine and live textures (for tests and leak checks).
     * @returns {Record<string, any>}
     */
    getStats() {
      const tiles = this.state.tiles;
      const stats = { ...this.state.engine.stats, textures: this.state.textures, idle: this.state.engine.idle };
      if (tiles != null) {
        const te = tiles.engine;
        stats.tiles = { zoom: tiles.z, size: tiles.size, visible: tiles.list.length, cached: te.images.size, hidden: !!this.state.tilesHidden, ...te.stats, cache: { ...te.images.stats } };
        if (!this.state.tilesHidden) stats.idle = te.idle;
      }
      return stats;
    }

    /** @private */
    _selectionCleared() {
      const layer = /** @type {DatashaderLayer} */ (this.getCurrentLayer() ?? this);
      layer.state.selection = null;
      layer._syncMode();
      layer.props.onSelect?.(null);
    }

    /** @private */
    _report(result, geometry, mode) {
      const sel = result.sel;
      const points = /** @type {any} */ (this.state.engine.points);
      const report = {
        id: result.id,
        count: result.count,
        geometry,
        mode,
        source: this.state.engine.server ? 'server' : 'client',
        selection: sel,
        indices: () => (sel == null ? null : sel.toIndices()),
        encode: () => (sel == null ? null : sel.encode()),
        trackIds: () => (sel == null || points?.tracks == null || points.n !== sel.length ? null : points.selectedIds(sel)),
      };
      this.state.selection = report;
      const layer = /** @type {DatashaderLayer} */ (this.getCurrentLayer() ?? this);
      layer._syncMode();
      layer.props.onSelect?.(report);
      return report;
    }

    // ---------------------------------------------------------------- gestures

    /** @private */
    _updateGestures() {
      const tool = this.props.selectionTool;
      if (tool != null && tool !== 'box' && tool !== 'lasso') {
        throw new Error(`DatashaderLayer: unknown selectionTool '${tool}', expected 'box', 'lasso' or null`);
      }
      if (tool == null) {
        this.state.gestures?.detach();
        this.state.gestures = null;
        return;
      }
      if (this.state.gestures == null && typeof window !== 'undefined') {
        this.state.gestures = new SelectionGestures(() => /** @type {DatashaderLayer} */ (this.getCurrentLayer()));
      }
      // The first selection through datashader-wasm builds its index; with a tool set, build it
      // ahead of the first drag.
      const { engine } = this.state;
      if (engine.data != null && !engine.server && engine.index?.data !== engine.data) {
        void engine.selectionIndex();
        const idle = globalThis.requestIdleCallback ?? ((/** @type {() => void} */ f) => setTimeout(f, 0));
        idle(() => {
          if (!engine.destroyed) void engine.selectionIndex({ build: true });
        });
      }
    }

    /** @private */
    _canvas() {
      const deck = /** @type {any} */ (this.context.deck);
      return deck?.getCanvas?.() ?? this.context.device?.canvasContext?.canvas ?? null;
    }

    // Layer coordinates of a point on the canvas (CSS pixels from its top left).
    /** @private */
    _unproject(px, py) {
      const { viewport } = this.context;
      return viewport.unproject([px - (viewport.x ?? 0), py - (viewport.y ?? 0)]);
    }

    /** @private */
    _gestureEnded(points, kind, mode) {
      this.setState({ gesture: null });
      if (points.length < 2) return;
      const { viewport } = this.context;
      const flat = !viewport.isGeospatial || (!(viewport.pitch > 0) && !viewport.bearing);
      const corners = (a, b) => [[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]];
      let ground;
      let geometry;
      if (kind === 'box') {
        const a = points[0], b = points[points.length - 1];
        if (a[0] === b[0] || a[1] === b[1]) return;
        ground = corners(a, b).map(([x, y]) => this._unproject(x, y));
        if (flat) {
          const xs = ground.map((p) => p[0]), ys = ground.map((p) => p[1]);
          const box = { type: 'box', x_range: [Math.min(...xs), Math.max(...xs)], y_range: [Math.min(...ys), Math.max(...ys)] };
          geometry = this._fromGround(box);
        }
      } else {
        if (points.length < 3) return;
        ground = points.map(([x, y]) => this._unproject(x, y));
      }
      geometry ??= this._fromGround({ type: 'polygon', polygon: ground.map((p) => [p[0], p[1]]) });
      this.select(geometry, mode).catch((e) => this._onError(e));
    }

    // A geometry in the viewport's coordinates (degrees on a map) in the layer's coordinates.
    /** @private */
    _fromGround(geometry) {
      return this._coordinates() !== 'mercator' ? geometry : mapGeometry(geometry, lngLatToMeters);
    }
  }

  built.set(CompositeLayer, DatashaderLayer);
  return /** @type {any} */ (DatashaderLayer);
}

// Let deck.gl pick on pointerdown. Once a drag starts, intercept moves in the capture phase
// before deck.gl's pointer handlers and MapLibre's mouse and touch handlers can pan the map.
class SelectionGestures {
  constructor(layer) {
    this.layer = layer;
    this.pending = null;
    this.active = null;
    this.held = null;
    const canvas = layer()._canvas();
    const parent = canvas?.parentElement;
    this.container = parent && (typeof document === 'undefined' || parent !== document.body) ? parent : canvas;
    this.onDown = this.onDown.bind(this);
    this.onMove = this.onMove.bind(this);
    this.onUp = this.onUp.bind(this);
    this.onKey = this.onKey.bind(this);
    this.onMapMove = this.onMapMove.bind(this);
    window.addEventListener('pointerdown', this.onDown, true);
    window.addEventListener('pointermove', this.onMove, true);
    window.addEventListener('pointerup', this.onUp, true);
    window.addEventListener('pointercancel', this.onUp, true);
    this.container?.addEventListener('keydown', this.onKey, true);
    window.addEventListener('mousemove', this.onMapMove, true);
    window.addEventListener('touchmove', this.onMapMove, true);
  }

  detach() {
    window.removeEventListener('pointerdown', this.onDown, true);
    window.removeEventListener('pointermove', this.onMove, true);
    window.removeEventListener('pointerup', this.onUp, true);
    window.removeEventListener('pointercancel', this.onUp, true);
    this.container?.removeEventListener('keydown', this.onKey, true);
    window.removeEventListener('mousemove', this.onMapMove, true);
    window.removeEventListener('touchmove', this.onMapMove, true);
    this.pending = null;
    this.active = null;
    this.held = null;
  }

  // The canvas the map is drawn on, or null when the event is not on it (controls, popups).
  target(event) {
    const layer = this.layer();
    const canvas = layer?._canvas();
    if (canvas == null || layer.props.selectionTool == null || !layer.props.visible) return null;
    const t = event.target;
    const onMap = t === canvas || (t instanceof HTMLCanvasElement && canvas.parentElement?.contains(t));
    return onMap ? canvas : null;
  }

  point(event, canvas) {
    const r = canvas.getBoundingClientRect();
    return [event.clientX - r.left, event.clientY - r.top];
  }

  stop(event) {
    event.preventDefault();
    event.stopPropagation();
    event.stopImmediatePropagation();
  }

  onDown(event) {
    // A held pointer whose pointerup was lost would otherwise swallow every later move.
    if (this.held != null && event.isPrimary !== false) this.held = null;
    const cur = this.pending ?? this.active;
    if (cur != null && event.isPrimary !== false && cur.id !== event.pointerId) this._cancel();
    if (this.pending != null || this.active != null || event.button !== 0 || event.isPrimary === false) return;
    const canvas = this.target(event);
    if (canvas == null) return;
    const layer = this.layer();
    const props = layer.props;
    const mod = event.ctrlKey || event.metaKey;
    // Bokeh's select tools: shift appends, ctrl intersects, both subtract.
    const mode = event.shiftKey && mod ? 'subtract' : mod ? 'intersect' : event.shiftKey ? 'append' : props.selectionMode;
    // Suppress compat mousedown only when shift is held so basemaps (e.g. MapLibre's
    // shift+drag box zoom) do not arm; plain presses keep mousedown so MapLibre updates
    // its click reference point (onMapMove still blocks panning while pending or active).
    if (event.shiftKey) event.preventDefault();
    /** @type {HTMLElement | null} */ (event.target)?.focus?.({ preventScroll: true });
    this.pending = { id: event.pointerId, canvas, down: event, kind: props.selectionTool, mode, points: [this.point(event, canvas)] };
  }

  // With hold, keep swallowing the pointer's moves until release: a basemap such as MapLibre
  // saw the plain press's mousedown and would otherwise pan for the rest of the press.
  _cancel(hold = false) {
    const p = this.pending;
    const a = this.active;
    this.pending = null;
    this.active = null;
    if (p != null) p.down.target?.dispatchEvent?.(new PointerEvent('pointercancel', p.down));
    else if (a?.down.target?.hasPointerCapture?.(a.id)) a.down.target.releasePointerCapture(a.id);
    // Set after the synthetic pointercancel, which passes through onUp and would clear it.
    if (hold) this.held = (p ?? a)?.id ?? null;
    this.layer()?.setState({ gesture: null });
  }

  onMove(event) {
    if (this.held != null && event.pointerId === this.held) {
      if (event.buttons != null && (event.buttons & 1) === 0) this.held = null;
      else this.stop(event);
      return;
    }
    const a = this.active ?? this.pending;
    if (a == null || event.pointerId !== a.id) return;
    // Drop a stale gesture if the browser lost its pointerup (e.g. context menu or window blur).
    if (event.buttons != null && (event.buttons & 1) === 0) {
      this._cancel();
      return;
    }
    // Hold moves back while pending so deck.gl's pan recognizer (1 px threshold) does not start
    // panning before the drag threshold is reached.
    this.stop(event);
    const p = this.point(event, a.canvas);
    if (this.pending != null) {
      const [x, y] = a.points[0];
      if (Math.hypot(p[0] - x, p[1] - y) < DRAG_THRESHOLD_PX) return;
      this.pending = null;
      // deck.gl saw the down but won't see the up. Cancel at the original position
      // because its pan recognizer also checks distance on pointercancel.
      a.down.target?.dispatchEvent?.(new PointerEvent('pointercancel', a.down));
      a.down.target?.setPointerCapture?.(a.id);
      this.active = a;
    }
    if (a.kind === 'box') {
      a.points = [a.points[0], p];
    } else {
      const last = a.points[a.points.length - 1];
      if (Math.hypot(p[0] - last[0], p[1] - last[1]) < LASSO_STEP_PX) return;
      a.points.push(p);
    }
    const layer = this.layer();
    if (layer == null) return;
    const screen = a.kind === 'box'
      ? [a.points[0], [p[0], a.points[0][1]], p, [a.points[0][0], p[1]]]
      : a.points;
    layer.setState({ gesture: screen.map(([x, y]) => layer._unproject(x, y).slice(0, 2)) });
  }

  onUp(event) {
    if (this.held === event.pointerId) this.held = null;
    if (this.pending?.id === event.pointerId) this.pending = null;
    const a = this.active;
    if (a == null || event.pointerId !== a.id) return;
    this.stop(event);
    this.active = null;
    const target = /** @type {Element} */ (event.target);
    if (target.hasPointerCapture?.(event.pointerId)) target.releasePointerCapture(event.pointerId);
    if (event.type === 'pointercancel') {
      this.layer()?.setState({ gesture: null });
      return;
    }
    this.layer()?._gestureEnded(a.points, a.kind, a.mode);
  }

  onKey(event) {
    if (event.key !== 'Escape' || this.layer()?.props.selectionTool == null) return;
    const t = /** @type {HTMLElement | null} */ (event.target);
    if (t != null && (t.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName))) return;
    if (this.active != null || this.pending != null) {
      this._cancel(true);
      return;
    }
    const layer = this.layer();
    if (layer != null) layer.clearSelection().catch((e) => layer._onError(e));
  }

  onMapMove(event) {
    if (this.active != null || this.pending != null || this.held != null) event.stopPropagation();
  }
}
