import * as ds from "@holoviz/datashader-js"
import type {Aggregate, How, Points, Reduction, ShadeOptions} from "@holoviz/datashader-js"
// Registers the wasm backend from the build with the .wasm embedded, so saved HTML needs no
// extra request. It is compiled and instantiated only when the backend is first used.
import "@holoviz/datashader-js/wasm-inline"

import {Renderer, RendererView} from "@bokehjs/models/renderers/renderer"
import type {PlotView} from "@bokehjs/models/plots/plot"
import {ColumnDataSource} from "@bokehjs/models/sources/column_data_source"
import {GlyphRenderer, GlyphRendererView} from "@bokehjs/models/renderers/glyph_renderer"
import type {Glyph} from "@bokehjs/models/glyphs/glyph"
import {auto_ranged} from "@bokehjs/models/ranges/data_range1d"
import type {Context2d} from "@bokehjs/core/util/canvas"
import type {Color, Dict, Rect} from "@bokehjs/core/types"
import {color2css, color2hexrgb, color2rgba} from "@bokehjs/core/util/color"
import {ndarray} from "@bokehjs/core/util/ndarray"
import type * as p from "@bokehjs/core/properties"
import type {Arrayable} from "@bokehjs/core/types"
import {ColumnsStreamedEvent} from "@bokehjs/document/events"
import {TileRenderer} from "@bokehjs/models/tiles/tile_renderer"
import {MercatorTileSource} from "@bokehjs/models/tiles/mercator_tile_source"
import type {DocumentEvent} from "@bokehjs/document/events"
import {Reset, SelectionGeometry} from "@bokehjs/core/bokeh_events"
import type {PointGeometry} from "@bokehjs/core/geometry"
import type {Fill, Line} from "@bokehjs/core/visuals"

import {REQUEST_DEBOUNCE_MS, bar_layout, bin_plan, stale_response, y_extent} from "./histogram"
import type {Bars} from "./histogram"
import {LogScale} from "@bokehjs/models/scales/log_scale"
import {ordered_box, simplify_polygon, tap_bin} from "./selection_geometry"
import type {SelectionReport} from "./selection_geometry"
import {FrameBudget, MIN_CAP_GAIN, min_cap} from "./frame_budget"
import {bin_rows, colormap_lut, density_alpha, density_levels, overlap, overlap_of, quantise_alpha} from "./points_density"
import type {Stage} from "./frame_budget"
import {legend_layer, matching_rows, split_predicates} from "./highlight"
import type {Predicate} from "./highlight"
import {DEFAULT_ROW_RADIUS, LocalIndex, MAX_HOVER_ROWS, ServerQueries, combine, plain_geometry, tool_selecting} from "./row_queries"
import type {CellRequest, Geometry, HoverRequest, HoverRows, SelectMode, SelectionRequest, TimeWindow} from "./row_queries"
import {TILE_AGGS, TileLayer, TileRequests, to_plain} from "./tile_layer"
import type {TileJob, TileRequest} from "./tile_layer"

type View = {xr: [number, number], yr: [number, number], w: number, h: number, dpr: number}
// x0, x1, y0, y1 in data coordinates.
type Region = [number, number, number, number]
type Frame = {bitmap: ImageBitmap, xr: [number, number], yr: [number, number], n: number}
// The cell of the kept aggregate under a screen point, for DatashaderHoverTool. x and y are the
// point's data coordinates.
export type HoverCell = {aggregate: Aggregate, col: number, row: number, x: number, y: number}
export type CategoryCodes = Int8Array | Uint8Array | Int16Array | Uint16Array | Int32Array | Uint32Array
// One source.stream() call: rows added and its rollover. k is null until the document event
// that carries the streamed data has been seen.
type Stream = {k: number | null, rollover: number | null}
// Where the source's rows live in the resident buffers. Rows are appended in order until
// `rows` reaches the rollover; from then on the buffers are a ring of `ring` slots whose
// oldest row is at `start`, and each stream overwrites the oldest rows. Aggregation does
// not depend on the order of the points, so the ring never has to be rotated.
type Resident = {rows: number, start: number, ring: number | null, ncat: number}
// What the browser asks the server to aggregate in server mode. width and height are in device
// pixels; id grows with every request, and the response echoes it.
export type AggregateRequest = {
  id: number
  x_range: [number, number]
  y_range: [number, number]
  width: number
  height: number
  agg: Reduction
  values: string | null
  category: string | null
  categories: string[] | null
  // Set on count_cat requests shaded with predominance or entropy: what that shading needs
  // of each pixel is enough. A server may still answer with the full aggregate. "color_sum"
  // on count_cat shaded with mix when uses_color_sums expects colour sums: the colours to sum
  // in color_key, and in hover whether a DatashaderHoverTool will ask for a pixel's counts.
  summary?: "predominance" | "entropy" | "color_sum"
  color_key?: ds.RGB[]
  hover?: boolean
  // The time window [start, end) in milliseconds since the epoch, as time_window holds it.
  time_window?: TimeWindow
  time_unit?: "ms"
  // Wire codecs this browser can decode, in preference order. "zstd" is listed only when
  // the renderer opts in (server_codec) and the datashader-wasm decoder has loaded.
  codecs?: ("zstd" | "deflate")[]
}

export type RenderStats = {
  uploads: number
  // Streams written into the resident buffers without a full upload, and the rows written.
  appends: number
  appended_rows: number
  aggregations: number
  // GPU device losses this view recovered from.
  device_losses: number
  // Frames WebGPU failed to draw with a validation error, which moves the view off the GPU.
  gpu_errors: number
  shades: number
  // Server mode: requests sent, responses drawn and responses dropped as older than the one
  // drawn last.
  requests: number
  responses: number
  stale: number
  frames: number
  // The frame count of the last frame drawn onto Bokeh's canvas.
  drawn: number
  last_ms: {aggregate?: number, shade_and_snapshot?: number, total?: number}
  // Wall time from a server frame's arrival until it was decoded (off the main thread).
  decode_ms: number | null
  // Selections computed here on resident points, asked of the server, answered by it, and
  // server answers dropped as older than the selection made last; the same for row hovers.
  local_selections: number
  selection_requests: number
  server_selections: number
  stale_selections: number
  local_hovers: number
  hover_requests: number
  server_hovers: number
  // Server mode: frames drawn from a preview (an aggregate whose ranges are not the request's,
  // such as the server's pyramid cells) and, per request, the ms from sending it to drawing its
  // first and its exact frame (the last STAGE_TRACE requests).
  previews: number
  stages: StageTrace[]
  // Server mode: the link's measured throughput in Mbit/s (null before a frame large enough to
  // time it) and the pixel caps it set on the last view's frames while moving and at rest.
  link_mbps: number | null
  frame_caps: {move: number | null, rest: number | null}
  // Client mode: width and height of the aggregate made last, and the bytes it had to fit in.
  client_size: [number, number] | null
  client_limit: number | null
  // Zoom-to-points: switches between the aggregate and points_renderer, updates of its
  // source, the rows shown as markers, and the ms of the last visible-rows pass and of the last switch (from the paint
  // that started it to the frame that showed the other state).
  points_switches: number
  points_fills: number
  points_rows: number
  points_pass_ms: number | null
  points_switch_ms: number | null
  // The markers' density alpha for the last view (a factor on the glyph's own, null when off),
  // the overlap it came from, and the ms of the pass that found it and the density colours.
  points_alpha: number | null
  points_overlap: number | null
  points_density_ms: number | null
  // Tile mode: the zoom and size of the visible tiles, how many there are and how many of
  // them are drawn, the tile engine's counters and the tile requests sent to the server.
  tiles: {zoom: number, size: number, visible: number, drawn: number, renders: number, shades: number,
    normalizations: number, errors: number, requests: number, cache: {hits: number, misses: number, evictions: number}} | null
}

// The user's alpha of one property of a glyph and the one this view set on it last.
type AlphaBase = {base: number, set: number}
const ALPHA_PROPS = ["fill_alpha", "line_alpha"] as const
// The column of the markers' density colours in the source of points_renderer, which the
// browser fills; the glyph's colours point at it while they are on.
const DENSITY_COLOR = "__ds_density_color"
const COLOR_PROPS = ["fill_color", "line_color"] as const
// A colour property's spec, as the glyph holds it.
type ColorValue = {value?: unknown, field?: string, transform?: unknown}
type PointsDensity = {alpha: number | null, selected_alpha: number | null, colors: Uint32Array | null}

type StageTrace = {id: number, first_ms: number | null, exact_ms: number | null}
type Sent = {
  t: number
  xr: [number, number]
  yr: [number, number]
  trace: StageTrace
  colors: ds.RGB[] | null
  wire_base: string
  decoded_bpp: number
  stage: Stage
  time_window: TimeWindow | null
}

export class DatashaderRendererView extends RendererView implements Record<typeof auto_ranged, true> {
  declare model: DatashaderRenderer

  readonly [auto_ranged] = true

  // Counters read by the tests.
  readonly stats: RenderStats = {
    uploads: 0, appends: 0, appended_rows: 0, aggregations: 0, device_losses: 0, gpu_errors: 0, shades: 0,
    requests: 0, responses: 0, stale: 0, frames: 0, drawn: 0, last_ms: {}, decode_ms: null,
    local_selections: 0, selection_requests: 0, server_selections: 0, stale_selections: 0,
    local_hovers: 0, hover_requests: 0, server_hovers: 0, previews: 0, stages: [],
    link_mbps: null, frame_caps: {move: null, rest: null},
    client_size: null, client_limit: null,
    points_switches: 0, points_fills: 0, points_rows: 0, points_pass_ms: null, points_switch_ms: null,
    points_alpha: null, points_overlap: null, points_density_ms: null, tiles: null,
  }

  busy = false
  private gpu = false
  private readonly gpu_canvas = document.createElement("canvas")
  private gpu_frame: {src: ds.Aggregate, agg: ds.Aggregate} | null = null
  private gpu_frame_failed = false
  private gpu_limit: Promise<number | null> | null = null
  private client_budget = 1
  // Device-loss recovery: each loss drops what was resident on the device and the next frame
  // uploads again. More than MAX_LOSSES within LOSS_WINDOW_MS means the GPU is unstable, and
  // the view stays on datashader-js's fallback backend for the rest of its life.
  private losses: number[] = []
  private last_lost_generation: number | null = null
  private fallback: string | null = null
  private fallback_pending = false
  private stop_loss_listener: (() => boolean) | null = null
  private points: Points | null = null
  private data_dirty = true
  private streams: Stream[] = []
  // Set once the source streams: later full uploads reserve room to append into.
  private streaming = false
  private resident: Resident | null = null
  // The last aggregate is kept so that style changes re-shade it without aggregating again.
  private aggregate: Aggregate | null = null
  private histogram: Awaited<ReturnType<typeof ds.uploadHistogram>> | null = null
  private histogram_ncat = 1
  private histogram_names: string[] | null = null
  private bars: Bars | null = null
  private bar_extent: {start: number, end: number} | null = null
  private agg_key: string | null = null
  // With a selection shown: the aggregates of the selected and of the other rows, drawn over
  // each other. `aggregate` stays the aggregate of all rows, for hover.
  private sel_aggs: {key: string, selected: Aggregate, unselected: Aggregate} | null = null
  // The selection decoded for drawing, and a counter of selection changes for the frame key.
  private shown_mask: {buf: ArrayBuffer, sel: ds.Selection | null} | null = null
  private selection_seq = 0
  private base_layer: {grid: Aggregate, key: string, bitmap: ImageBitmap} | null = null
  private server_overlay: {id: number, grid: Aggregate} | null = null
  private client_overlay: {key: string, grid: Aggregate} | null = null
  private legend_cache: {source: Aggregate, key: string, grid: Aggregate} | null = null
  private row_mask: {key: string, mask: ds.Selection} | null = null
  private data_revision = 0
  private result: Frame | null = null
  // The widest server frame drawn with the current agg and shading, drawn under the last frame where
  // that does not reach, so zooming out or panning past its edge shows coarse data instead of nothing.
  private overview: (Frame & {key: string}) | null = null
  private overview_gen = 0
  // Server mode: when each request was sent and the ranges it asked for, until its exact frame.
  private readonly sent = new Map<number, Sent>()
  private last_key: string | null = null
  private _bounds: Rect | null = null
  // Server mode. The request for the current view is sent REQUEST_DEBOUNCE_MS after the view
  // last changed; responses older than the one drawn last are dropped.
  private request_key: string | null = null
  private request_timer: ReturnType<typeof setTimeout> | null = null
  private next_request_id = 0
  // With server_pixel_ratio below the device's: the view asked for again at full resolution
  // once it has rested REFINE_MS, and the timer that does it.
  private refined_view: string | null = null
  private refine_view: string | null = null
  private refine_timer: ReturnType<typeof setTimeout> | null = null
  // The refine timer fired and the paint that asks for the view at rest has not run yet.
  private refine_due = false
  // The link's throughput and the frames' wire bytes, which cap the size of server frames on
  // slow links, and the sizes asked for the current view while it moves and once it rests. They
  // are kept while the view and the settings stay, so a new estimate does not ask again.
  private readonly budget = new FrameBudget()
  private frame_plan: {key: string, move: [number, number], rest: [number, number]} | null = null
  // The aggregate_timing a frame was last timed with: one answer time times one frame.
  private timing_used: unknown = null
  // When aggregate_timing last arrived, and whether that was in the message being applied now
  // (then the frame came with it, in one patch, and its arrival says nothing of the frame's).
  private timing_arrived = -Infinity
  private timing_in_task = false
  // The codec of the server's latest frame (the header's codec byte): with server_codec="zstd"
  // a browser without a zstd decoder or a server without an encoder gets deflate frames.
  private served_codec: number | null = null
  // Responses to requests sent before the last switch between the server and the resident
  // region are dropped.
  private min_response_id = 0
  // Server mode with a resident_region that contains the view: the view is aggregated here from
  // the source's points. Set by each paint.
  private local = false
  // ensure_points calls run one after another: a box's chunks are uploaded in server mode while
  // the view still draws server frames, and the first local frame waits for the last chunk.
  private points_queue: Promise<unknown> = Promise.resolve()
  private prefills = 0
  // The last upload of a box failed: the view goes local anyway, and its frame reports the error.
  private prefill_failed = false
  private requested_id = -1
  private received_id = -1
  private decoding = 0
  // Whether datashader-wasm's zstd decoder loaded (null until probed in server mode).
  private zstd_ready: boolean | null = null
  private zstd_probe: Promise<boolean> | null = null
  private request_sending = false
  // Counts accepted server aggregates, so that each one is shaded once.
  private server_seq = 0
  private shade_pending = false
  // The server's last aggregate after a switch to client mode, read by hover until the first
  // client aggregate replaces it.
  private handoff: Aggregate | null = null
  private received_timer: ReturnType<typeof setTimeout> | null = null
  private received_replaced = false
  // Selections and row hovers: local on resident points, otherwise asked of the server.
  private readonly local_index = new LocalIndex(() => [this.column(this.model.x), this.column(this.model.y)])
  private readonly selections = new ServerQueries<ArrayBuffer>()
  private region_visuals?: {fill: Fill, line: Line}
  private readonly taps = new ServerQueries<HoverRows>()
  private readonly hovers = new ServerQueries<HoverRows>()
  // Per-category counts of one pixel of a colour-sum frame, asked of the server.
  private readonly cell_hovers = new ServerQueries<Uint32Array>()
  // The selection this view made or accepted last, written back if an older answer lands.
  private current_selection: {id: number, buf: ArrayBuffer | null} | null = null
  // Timing of the answers to the latest aggregate requests: each aggregate and any rows sent with
  // it, reported as `transfer` so the server can plan with the throughput this page receives.
  private readonly transfer_samples = new Map<number, {t0: number, bytes: number, last: number}>()
  private readonly transfer_dirty = new Set<number>()
  private transfer_timer: ReturnType<typeof setTimeout> | null = null
  // The request whose aggregate arrived last: rows replacing the source next answer it, even
  // when a newer request was sent meanwhile.
  private rows_answer: number | null = null
  private torn_down = false
  // Zoom-to-points: whether points_renderer draws the visible rows instead of the image, the
  // rows it draws (read by the tests), and the source this view last filled with them.
  private points_mode = false
  points_shown: Int32Array | null = null
  private points_filled: ColumnDataSource | null = null
  private points_warned = false
  private points_fill_key: string | null = null
  // The box the shown rows cover: it holds no other rows.
  private points_box: Region | null = null
  // The glyphs of points_renderer whose alphas the density alpha changed, to restore them.
  private readonly alpha_bases = new Map<Glyph, Map<string, AlphaBase>>()
  // The colours the density colours replaced, per glyph of points_renderer, to restore them.
  private readonly color_bases = new Map<Glyph, Map<string, ColorValue>>()
  private lut_cache: {key: string, lut: Uint32Array} | null = null
  private switch_t0: number | null = null
  // Tile mode: the tile layer and, in server mode, the tile requests waiting for answers.
  private tile_layer: TileLayer | null = null
  private tile_requests: TileRequests | null = null

  override connect_signals(): void {
    super.connect_signals()
    this.stop_loss_listener = ds.onDeviceLost((_info, ctx) => {
      this.device_lost((ctx as {generation?: number}).generation ?? null)
    })
    this.model.document?.on_change(this._on_document_change)
    void this.report_capabilities()
    const {properties: pr} = this.model
    this.connect_source(this.model.source)
    this.connect(pr.source.change, () => {
      this.connect_source(this.model.source)
      this.data_changed()
    })
    for (const prop of [pr.x, pr.y, pr.values, pr.category, pr.categories, pr.backend, pr.origin, pr.time]) {
      this.connect(prop.change, () => {
        this.drop_overview()
        this.data_changed()
      })
    }
    this.connect(pr.aggregation.change, () => this.aggregation_changed())
    // A new window re-aggregates the resident points (or asks the server), with no upload.
    this.connect(pr.time_window.change, () => {
      this.drop_overview()
      this.points_box = null
      this.request_paint()
    })
    for (const prop of [pr.points_renderer, pr.points_threshold, pr.points_density_alpha, pr.points_density_color]) {
      this.connect(prop.change, () => {
        if (prop === pr.points_renderer) {
          this.restore_points_density()
        }
        this.last_key = null
        this.points_box = null
        this.request_paint()
      })
    }
    // Bokeh does not paint a hidden renderer, so its markers are taken down here.
    this.connect(pr.visible.change, () => {
      if (!this.model.visible) {
        this.leave_points(null)
      }
      this.last_key = null
      this.request_paint()
    })
    this.connect(pr.resident_region.change, () => this.request_paint())
    for (const prop of [pr.tile_mode, pr.tile_size, pr.align_to_map, pr.tile_server]) {
      this.connect(prop.change, () => {
        this.last_key = null
        this.request_paint()
      })
    }
    this.connect(pr.tile_response.change, () => {
      const buf = this.model.tile_response
      if (buf != null) {
        this.tile_requests?.on_response(buf)
      }
    })
    this.connect(pr.tile_normalization.change, () => {
      const answer = this.model.tile_normalization
      if (answer != null) {
        this.tile_requests?.on_normalization(to_plain(answer) as Parameters<TileRequests["on_normalization"]>[0])
      }
    })
    this.connect(pr.max_client_bytes.change, () => this.request_paint())
    this.connect(pr.server_codec.change, () => {
      this.served_codec = null
      this.request_key = null
      this.request_paint()
    })
    this.report_received()
    this.connect(pr.overlay_response.change, () => void this.on_overlay())
    this.connect(pr.highlight_predicates.change, () => {
      this.drop_overview()
      this.request_paint()
    })
    this.connect(pr.aggregate_timing.change, () => {
      this.timing_arrived = performance.now()
      this.timing_in_task = true
      queueMicrotask(() => {
        this.timing_in_task = false
      })
    })
    this.connect(pr.aggregate_response.change, () => void this.on_response())
    this.connect(pr.static_aggregate.change, () => void this.on_response(this.model.static_aggregate))
    if (this.model.static_aggregate != null) {
      void this.on_response(this.model.static_aggregate)
    }
    this.connect(pr.selection_geometry.change, () => this.request_paint())
    this.connect(pr.geometry_clear_id.change, () => this.model.report_geometry(null))
    this.connect(pr.selection_policy.change, () => {
      this.clear_selection()
      this.request_paint()
    })
    this.connect(pr.selection.change, () => {
      this.on_selection(false)
      this.selection_seq++
      this.request_paint()
    })
    this.connect(pr.selection_id.change, () => this.on_selection(true))
    this.connect(pr.hover_response.change, () => this.on_hover_response())
    // Select tools only hit-test glyph renderers, but every one of them reports its final
    // geometry on the plot; on_event needs the plot subscribed to the document's events.
    const plot = this.plot_view.model
    plot.on_event(SelectionGeometry, (event: SelectionGeometry) => {
      if (!this.torn_down && event.final && (event.geometry.type == "rect" || event.geometry.type == "poly") &&
          !(tool_selecting.renderers?.has(this.model) ?? false)) {
        void this.select_geometry(event.geometry as Geometry)
      }
    })
    // PlotView.reset() clears only the selections of glyph renderers' sources.
    plot.on_event(Reset, () => {
      if (!this.torn_down && plot.reset_policy == "standard") {
        this.clear_selection()
      }
    })
    this.model.document?.event_manager.subscribed_models.add(plot)
    this.connect(pr.data_bounds.change, () => {
      this._bounds = null
    })
    // agg only needs a new upload when the resident points lack its column.
    this.connect(pr.agg.change, () => {
      const pts = this.points
      const {agg} = this.model
      const by_cat = agg == "count_cat" || agg == "entropy" || agg == "purity"
      if (pts != null && (by_cat ? !pts.hasCats : agg != "count" && !pts.hasValues)) {
        this.data_changed()
      } else {
        this.request_paint()
      }
    })
    for (const prop of [pr.bins, pr.bin_px, pr.normalize, pr.how, pr.cmap, pr.background, pr.color_key, pr.alpha, pr.min_alpha, pr.color_baseline,
                        pr.shading, pr.lightness, pr.spread, pr.shape, pr.dynspread, pr.threshold, pr.max_px, pr.show_selection,
                        pr.selection_color, pr.nonselection_color, pr.nonselection_alpha]) {
      this.connect(prop.change, () => this.request_paint())
    }
  }

  // Probed once per model, so the server can decide whether to send points or aggregates.
  private async report_capabilities(): Promise<void> {
    const {model} = this
    if (model.capabilities != null) {
      return
    }
    try {
      const caps = await ds.capabilities({bandwidthUrl: model.bandwidth_probe ?? undefined})
      if (model.capabilities == null) {
        model.capabilities = caps as unknown as Dict<unknown>
      }
    } catch (error) {
      console.warn("DatashaderRenderer: capability probe failed", error)
    }
  }

  private _source: ColumnDataSource | null = null
  private readonly _on_data = () => {
    this.count_received_rows()
    this.data_changed()
    this.received_replaced = true
    this.report_received()
  }
  private readonly _on_stream = () => this.stream_changed()

  private connect_source(source: ColumnDataSource): void {
    const old = this._source
    if (old != null) {
      this.disconnect(old.change, this._on_data)
      this.disconnect(old.streaming, this._on_stream)
      this.disconnect(old.patching, this._on_data)
    }
    this._source = source
    this.connect(source.change, this._on_data)
    this.connect(source.streaming, this._on_stream)
    this.connect(source.patching, this._on_data)
  }

  // source.streaming carries no arguments; the number of rows and the rollover come from the
  // ColumnsStreamedEvent the source triggers on its document right after the signal.
  private readonly _on_document_change = (event: DocumentEvent) => {
    if (event instanceof ColumnsStreamedEvent && event.model === this._source && event.attr == "data") {
      const last = this.streams[this.streams.length - 1]
      if (last != null && last.k == null) {
        const col = event.data instanceof Map ? event.data.get(this.model.x) : event.data[this.model.x]
        last.k = col?.length ?? null
        last.rollover = event.rollover ?? null
      }
      this.report_received()
    }
  }

  // Tells the server how many rows the source holds, so it can send the next chunk of a
  // progressive start or switch to client mode. Deferred: a change made while the document
  // applies the server's patch would not be sent back.
  private report_received(): void {
    if (this.received_timer != null) {
      return
    }
    this.received_timer = setTimeout(() => {
      this.received_timer = null
      const n = this.model.source.get_length() ?? 0
      // New data with as many rows as the data it replaced (a successor progressive start) must
      // still reach the server as a change, or it never sees the acknowledgement.
      if (this.received_replaced && this.model.received_rows === n) {
        this.model.received_rows = null
      }
      this.received_replaced = false
      if (this.model.received_rows !== n) {
        this.model.received_rows = n
      }
    }, 0)
  }

  private stream_changed(): void {
    if (this.model.histogram) {
      this.data_changed()
      return
    }
    this.data_revision++
    if (this.model.aggregation == "server") {
      this.budget.link.note(performance.now())
    }
    this.local_index.invalidate()
    this.points_fill_key = null
    this.streaming = true
    this.streams.push({k: null, rollover: null})
    this._bounds = null
    this.prefill()
    this.request_paint()
  }

  // Whether rows arriving in server mode are a box to upload as they come (ViewportHybrid).
  private get prefilling(): boolean {
    return this.model.aggregation == "server" && this.model.incoming_rows != null
  }

  // Uploads the source's rows in server mode, so that the view can turn local as soon as the
  // box is complete. Runs after the current stream's document event has given its size.
  private prefill(): void {
    if (!this.prefilling || (this.model.source.get_length() ?? 0) == 0) {
      return
    }
    this.prefills++
    this.ensure_points().catch((error) => {
      if (error instanceof ds.DeviceLostError) {
        this.device_lost(error.generation)
      } else {
        this.prefill_failed = true
        console.error("DatashaderRenderer: upload failed:", error)
      }
    }).finally(() => {
      this.prefills--
      this.request_paint()
    })
  }

  // Every row of the source is in the resident buffers.
  private get box_resident(): boolean {
    return this.points != null && this.resident != null && !this.data_dirty && this.streams.length == 0 &&
      this.resident.rows == (this.model.source.get_length() ?? 0) && !this.on_lost_device()
  }

  // The view is inside resident_region but still drawn from server frames: the box's rows are
  // still uploading, or the paint that switches to them has not run yet.
  private get local_due(): boolean {
    if (this.model.aggregation != "server" || this.local) {
      return false
    }
    const [x_range, y_range] = this.coordinates.ranges
    const view = {xr: [x_range.start, x_range.end] as [number, number], yr: [y_range.start, y_range.end] as [number, number], w: 0, h: 0, dpr: 1}
    return inside(view, this.model.resident_region)
  }

  // Whether the current view is drawn from server aggregates.
  private get server(): boolean {
    return this.model.aggregation == "server" && !this.local
  }

  // Switches between server aggregates and the points of the resident region as the view
  // enters or leaves it. The last frame stays on screen until the next one replaces it.
  private update_local(view: View): void {
    const held = this.model.aggregation == "server" && inside(view, this.model.resident_region)
    // A box without rows has nothing to upload.
    const empty = (this.model.source.get_length() ?? 0) == 0
    const ready = !this.prefilling || empty || this.box_resident || this.prefill_failed
    if (held && !ready && this.prefills == 0) {
      this.prefill()
    }
    const local = held && ready
    if (local == this.local) {
      return
    }
    this.local = local
    this.cancel_request()
    this.request_key = null
    this.min_response_id = this.next_request_id
    this.last_key = null
    this.drop_handoff()
    if (local) {
      // The server's aggregate answers hover until the first local frame.
      this.hand_off()
      if (this.points != null && this.model.active_backend != this.points.backend) {
        this.model.active_backend = this.points.backend
      }
    } else {
      this.drop_aggregate()
    }
  }

  private cancel_queries(): void {
    this.selections.cancel()
    this.taps.cancel()
    this.hovers.cancel()
    this.cell_hovers.cancel()
    this.cancel_request()
  }

  private drop_points(): void {
    this.points?.destroy()
    this.points = null
    this.resident = null
  }

  private hand_off(): void {
    this.handoff = this.aggregate
    this.aggregate = null
    this.agg_key = null
  }

  private aggregation_changed(): void {
    this.drop_overview()
    this.local = false
    this.local_index.invalidate()
    this.cancel_queries()
    this.request_key = null
    this.drop_handoff()
    if (this.server) {
      this.drop_aggregate()
    } else {
      // The last frame stays on screen until the first client frame replaces it; its aggregate
      // keeps answering hover meanwhile.
      this.hand_off()
      // Rows streamed in server mode are uploaded at once; only later streams grow the buffers.
      this.streams = []
      this.streaming = false
    }
    this.last_key = null
    if (this.server) {
      this.histogram?.destroy()
      this.histogram = null
      this.histogram_names = null
      // Resident points are not used in server mode; free them, and upload again on return.
      this.drop_points()
    }
    this.data_changed()
  }

  private data_changed(): void {
    this.data_revision++
    this.tile_layer?.engine.invalidate()
    if (this.model.histogram) {
      // The old bars stay drawn until the new rows are binned. An in-flight answer can still have the previous frame's categories or weights.
      this.min_response_id = this.next_request_id
      this.request_key = null
      this.cancel_request()
    }
    this.prefill_failed = false
    this.points_fill_key = null
    if (this.prefilling) {
      this.local_index.invalidate()
      this.data_dirty = true
      this._bounds = null
      this.prefill()
      this.request_paint()
      return
    }
    if (this.server && !this.busy && this.points != null) {
      // New rows for a resident region: the old ones are not drawn again.
      this.drop_points()
    }
    this.local_index.invalidate()
    this.data_dirty = true
    this._bounds = null
    this.request_paint()
  }

  bounds(): Rect {
    const {data_bounds} = this.model
    if (data_bounds != null) {
      const [x0, x1, y0, y1] = data_bounds
      return {x0, x1, y0, y1}
    }
    if (this._bounds == null) {
      const [x0, x1] = minmax(this.model.source.get_column(this.model.x) ?? [])
      const [y0, y1] = minmax(this.model.source.get_column(this.model.y) ?? [])
      this._bounds = {x0, x1, y0, y1}
    }
    return this._bounds
  }

  log_bounds(): Rect {
    return this.bounds()
  }

  private column(name: string): Float32Array | Float64Array {
    return float_column(this.model.source, name)
  }

  // Times in milliseconds, with a missing time (null in a plain list, where Float64Array.from
  // would read 0) as NaN, which is in no window.
  private time_column(name: string): Float64Array | Float32Array {
    const col = raw_column(this.model.source, name)
    if (col instanceof Float32Array || col instanceof Float64Array) {
      return col
    }
    return Float64Array.from(col as ArrayLike<number | null>, (v) => v ?? NaN)
  }

  // Integer codes, category count and names. Python sends codes; string columns (from a
  // JS-side change or a stream of names) are mapped through `categories` (or sorted labels).
  private category_codes(): {codes: CategoryCodes, ncat: number, names: string[] | null} {
    const {category, categories} = this.model
    const col = category == null ? null : this.model.source.get_column(category)
    if (col == null) {
      throw new Error(`DatashaderRenderer: the source has no category column '${category}'`)
    }
    return category_column(col, categories)
  }

  // The cell of the kept aggregate under screen point (sx, sy). The aggregate is the one drawn
  // last, or for a few milliseconds the one whose frame is being shaded.
  hover_cell(sx: number, sy: number): HoverCell | null {
    const aggregate = this.aggregate ?? this.handoff
    if (aggregate == null) {
      return null
    }
    const {x_scale, y_scale} = this.coordinates
    const x = x_scale.invert(sx)
    const y = y_scale.invert(sy)
    // A server's summary has no per-category counts to show.
    if (aggregate.agg in ds.SUMMARY_PLANES && aggregate.cellCounts == null) {
      return null
    }
    const cell = aggregate.cellAt(x, y)
    return cell == null ? null : {aggregate, x, y, ...cell}
  }

  // Whether points_renderer draws the rows in view instead of the image.
  get showing_points(): boolean {
    return this.points_mode
  }

  // The marker nearest to screen point (sx, sy) within `radius` screen pixels: its row and
  // its screen position. Only while the markers are shown.
  nearest_marker(sx: number, sy: number, radius: number): {row: number, sx: number, sy: number} | null {
    const rows = this.points_mode ? this.points_shown : null
    if (rows == null) {
      return null
    }
    const xs = this.column(this.model.x), ys = this.column(this.model.y)
    const {x_scale, y_scale} = this.coordinates
    let best: {row: number, sx: number, sy: number} | null = null
    let best_d = radius*radius
    for (const row of rows) {
      const px = x_scale.compute(xs[row]), py = y_scale.compute(ys[row])
      const d = (px - sx)**2 + (py - sy)**2
      if (d <= best_d && (best == null || d < best_d)) {
        best = {row, sx: px, sy: py}
        best_d = d
      }
    }
    return best
  }

  // Whether the source holds the rows, so selections and row hovers run here.
  // Never in server mode: the rows of a resident region are not the dataset's rows.
  get rows_resident(): boolean {
    if (this.model.aggregation == "server") {
      return false
    }
    const x = this.model.source.get_column(this.model.x)
    return x != null && x.length > 0
  }

  // Selects the rows inside a select tool's geometry (data coordinates), combined with the
  // current selection by `mode`, and sets `selection`: here on resident points, otherwise
  // through selection_request (Python combines the answer). Resolves to the selection, or
  // null if a later one replaced it first.
  async select_geometry(geometry: Geometry, mode: SelectMode = "replace",
                        visuals?: {fill: Fill, line: Line}): Promise<ds.Selection | null> {
    if (this.model.selection_policy == "geometry") {
      const {x_scale, y_scale} = this.coordinates
      let region: Geometry | null
      if (geometry.type == "rect") {
        const box = ordered_box(geometry)
        if (box == null) {
          return null
        }
        region = {type: "rect", ...box}
      } else if (geometry.type == "poly") {
        region = simplify_polygon(geometry, (x) => x_scale.compute(x), (y) => y_scale.compute(y))
        if (region == null && mode != "replace") {
          return null
        }
      } else {
        region = geometry
      }
      this.region_visuals = visuals
      this.model.report_geometry(region, mode)
      return null
    }
    geometry = plain_geometry(geometry)
    if (this.rows_resident) {
      const id = this.selections.reserve()
      const found = await this.local_index.select(geometry)
      if (id != this.selections.last_id) {
        return null
      }
      this.stats.local_selections++
      const sel = combine(this.decoded_selection(), found, mode)
      this.set_local_selection(id, sel)
      return sel
    }
    this.stats.selection_requests++
    const buf = await this.selections.request((id) => {
      this.model.selection_request = {id, geometry, mode} satisfies SelectionRequest
    })
    return buf == null ? null : ds.Selection.decode(new Uint8Array(buf), MAX_SELECTION_ROWS)
  }

  // Clears the selection (a select tool's clear or Escape). Server answers still in flight are
  // dropped.
  clear_selection(): void {
    this.model.report_geometry(null)
    const id = this.selections.reserve()
    if (this.model.selection_policy == "mask" || this.model.selection != null) {
      this.set_local_selection(id, null)
    }
  }

  // Selects exactly the rows that were not selected. Without a selection, all rows when they
  // are resident; otherwise there is nothing to invert.
  invert_selection(): void {
    if (this.model.selection_policy == "geometry") {
      return
    }
    const current = this.decoded_selection()
    const n = this.rows_resident ? this.model.source.get_length() ?? 0 : null
    if (current == null && n == null) {
      return
    }
    const sel = current != null ? current.invert() : ds.Selection.full(n!)
    this.set_local_selection(this.selections.reserve(), sel)
  }

  private decoded_selection(): ds.Selection | null {
    const buf = this.model.selection
    if (buf == null) {
      return null
    }
    try {
      return ds.Selection.decode(new Uint8Array(buf), MAX_SELECTION_ROWS)
    } catch (error) {
      console.warn("DatashaderRenderer: ignoring an invalid selection:", error)
      return null
    }
  }

  private set_local_selection(id: number, sel: ds.Selection | null): void {
    let buf: ArrayBuffer | null = null
    if (sel != null) {
      const bytes = sel.encode()
      buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer
    }
    this.current_selection = {id, buf}
    this.model.setv({selection_id: id, selection: buf})
  }

  // A selection set by Python: an answer to selection_request, or with id -1 one made there.
  // Python sets selection before selection_id, and every answer has a new id, so the id's
  // change marks an answer even when its bytes equal the previous selection's.
  private on_selection(id_changed: boolean): void {
    const {selection: buf, selection_id: id} = this.model
    const current = this.current_selection
    if (current != null && current.id == id && current.buf === buf) {
      return
    }
    if (id < 0) {
      this.current_selection = buf == null ? null : {id, buf}
      return
    }
    if (!id_changed || buf == null) {
      return
    }
    if (this.selections.answer(id, buf)) {
      this.stats.server_selections++
      this.current_selection = {id, buf}
    } else if (current != null && id < current.id) {
      // An answer that a later selection overtook: put the later one back.
      this.stats.stale_selections++
      this.model.setv({selection_id: current.id, selection: current.buf})
    }
  }

  // The index measures Euclidean distance in data units, so take the larger axis extent.
  row_distance(sx: number, sy: number, radius: number): number {
    const {x_scale, y_scale} = this.coordinates
    const dx = Math.abs(x_scale.invert(sx + radius) - x_scale.invert(sx))
    const dy = Math.abs(y_scale.invert(sy + radius) - y_scale.invert(sy))
    return Math.max(dx, dy)
  }

  // A tap with selection_policy "mask": the rows within DEFAULT_ROW_RADIUS screen pixels,
  // which a server can widen (to whole tracks, say).
  async select_tap_rows({sx, sy}: PointGeometry, mode: SelectMode): Promise<void> {
    const {x_scale, y_scale} = this.coordinates
    const x = x_scale.invert(sx), y = y_scale.invert(sy)
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      return
    }
    const radius = this.row_distance(sx, sy, DEFAULT_ROW_RADIUS)
    await this.select_geometry({type: "Circle", coordinates: [x, y], radius}, mode)
  }

  async select_tap({sx, sy}: PointGeometry, mode: SelectMode): Promise<void> {
    const {x_scale, y_scale} = this.coordinates
    const x = x_scale.invert(sx), y = y_scale.invert(sy)
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      return
    }
    const bin = tap_bin(this.aggregate ?? this.handoff, x, y)
    const id = ++this.model.geometry_id
    const hit = await this.nearest_rows(x, y, this.row_distance(sx, sy, DEFAULT_ROW_RADIUS), 1, "tap")
    if (hit == null || this.torn_down || id != this.model.geometry_id) {
      return
    }
    const row = hit.rows[0] ?? null
    const keys = row == null ? {} : Object.fromEntries(
      Object.entries(hit.data).map(([name, values]) => [name, values[0]]),
    )
    this.model.selection_geometry = {id, mode, geometry: {type: "tap", x, y, bin, row, keys}}
  }

  // The rows nearest to data point (x, y) within max_dist, nearest first, with the values of
  // hover_columns: from resident points, otherwise asked of the server. Null when a later
  // request replaced this one or the server didn't reply in time.
  async nearest_rows(x: number, y: number, max_dist: number, k: number = 1,
                     kind: "hover" | "tap" = "hover"): Promise<HoverRows | null> {
    k = Math.max(1, Math.min(MAX_HOVER_ROWS, Math.floor(k)))
    const columns = this.model.hover_columns ?? []
    if (this.rows_resident) {
      const rows = await this.local_index.nearest(x, y, k, max_dist)
      this.stats.local_hovers++
      const data: Dict<unknown[]> = {}
      for (const c of columns) {
        const col = this.model.source.get_column(c)
        if (col != null) {
          data[c] = rows.map((r) => col[r])
        }
      }
      return {rows, data}
    }
    this.stats.hover_requests++
    // The hover tool waits for this; without an answer (no on_hover_request callback, or one
    // that failed) it would never show another tooltip.
    const queries = kind == "tap" ? this.taps : this.hovers
    return queries.request((id) => {
      const request: HoverRequest = {id, x, y, max_dist, k}
      if (kind == "tap") {
        request.tap = true
      }
      this.model.hover_request = request
    }, HOVER_TIMEOUT_MS)
  }

  private on_hover_response(): void {
    const response = this.model.hover_response
    if (response == null) {
      return
    }
    const plain = (o: unknown): Record<string, unknown> =>
      o instanceof Map ? Object.fromEntries(o.entries()) : (o ?? {}) as Record<string, unknown>
    const fields = plain(response)
    const rows = {
      rows: Array.from((fields.rows ?? []) as ArrayLike<number>),
      data: plain(fields.data) as Dict<unknown[]>,
    }
    if ("counts" in fields) {
      const counts = fields.counts as ArrayLike<number> | null
      if (counts != null && this.cell_hovers.answer(fields.id as number, Uint32Array.from(counts))) {
        this.stats.server_hovers++
      }
      return
    }
    const queries = fields.tap === true ? this.taps : this.hovers
    if (queries.answer(fields.id as number, rows)) {
      this.stats.server_hovers++
    }
  }

  // The resident points and the backend holding them, for DatashaderLabels: "server" in server
  // mode, where the browser does not hold the rows, and "pending" until the points are
  // uploaded and current (labels never trigger an upload of their own).
  label_points(): {points: Points, backend: string} | "server" | "pending" {
    if (this.server) {
      return "server"
    }
    if (this.points == null || this.data_dirty || this.streams.length > 0) {
      return "pending"
    }
    return {points: this.points, backend: this.backend}
  }

  category_names(ncat: number): string[] {
    const names = this.model.categories ?? []
    return Array.from({length: ncat}, (_, k) => names[k] ?? String(k))
  }

  // The categories' shading colours as CSS colours.
  category_colors(ncat: number): (string | null)[] {
    try {
      const key = ds.resolveColorKey(this.shade_options().colorKey ?? null, ncat, this.model.categories)
      return key.map(([r, g, b]) => `rgb(${r}, ${g}, ${b})`)
    } catch {
      return new Array(ncat).fill(null)
    }
  }

  private get background(): string | null {
    const {background} = this.model
    return background == null ? null : color2hexrgb(background)
  }

  private shade_options(): ShadeOptions {
    const {model} = this
    const key = model.color_key
    let colorKey: ShadeOptions["colorKey"] = null
    if (Array.isArray(key)) {
      colorKey = key.map((c) => color2hexrgb(c))
    } else if (key != null) {
      const entries = key instanceof Map ? [...key.entries()] : Object.entries(key)
      colorKey = Object.fromEntries(entries.map(([k, c]) => [k, color2hexrgb(c)]))
    }
    return {
      cmap: typeof model.cmap == "string" ? model.cmap : model.cmap.map((c) => {
        const [r, g, b] = color2rgba(c)
        return [r, g, b] as [number, number, number]
      }),
      how: model.how,
      background: this.background,
      colorKey,
      categoryNames: model.categories,
      alpha: model.alpha,
      minAlpha: model.min_alpha,
      colorBaseline: model.color_baseline,
      // datashader-js refuses the OKLab shadings for anything but a count_cat aggregate.
      shading: model.agg == "count_cat" ? model.shading : "mix",
      lightness: model.lightness,
      spread: this.spread_spec(),
    }
  }

  private spread_spec(): ShadeOptions["spread"] {
    const {spread, shape, dynspread, threshold, max_px} = this.model
    if (spread > 0) {
      return {mode: "spread", px: spread, shape}
    }
    return dynspread ? {mode: "dynspread", threshold, maxPx: max_px, shape} : null
  }

  histogram_hover(sx: number) {
    const bars = this.bars
    if (bars == null) return null
    const {xr, bins, ncat, data} = bars
    const x = this.plot_view.frame.x_scale.invert(sx)
    if (x < xr[0] || x > xr[1]) return null
    const step = (xr[1] - xr[0])/bins
    const i = Math.min(bins-1, Math.floor((x-xr[0])/step))
    const counts = Array.from({length: ncat}, (_, j) => data[i*ncat+j])
    const end = i == bins-1 ? xr[1]+"]" : (xr[0]+(i+1)*step)+")"
    const names = this.model.category == null
      ? null
      : (this.model.categories ?? bars.names ?? Array.from({length: ncat}, (_, j) => String(j)))
    return {x, i, counts, names, interval: "["+(xr[0]+i*step)+", "+end}
  }

  private paint_histogram(ctx: Context2d): void {
    const {bbox, x_scale, y_scale, x_range, y_range} = this.plot_view.frame
    const {model, bars} = this
    const xr: [number, number] = [Math.min(x_range.start, x_range.end), Math.max(x_range.start, x_range.end)]
    const {range, bins: w} = bin_plan(xr, bbox.width, model.bin_px, model.bins, this.integer_x())
    if (this.server) {
      this.paint_server({xr: range, yr: [0, 1], w, h: 1, dpr: 1})
    } else {
      const key = JSON.stringify([range, w])
      if (key != this.last_key || this.data_dirty) {
        this._has_finished = false
        if (!this.busy) void this.rebin(range, w, key, xr)
      } else {
        this.mark_finished()
      }
    }
    if (bars == null) return
    const log = y_scale instanceof LogScale
    const layout = bar_layout(bars, model.agg == "mean", model.normalize, log)
    const {heights} = layout
    let {start, end} = layout
    this.bar_extent = {start, end}
    // Every layer must set the same range, or each paint schedules another one.
    const others: {y0: number, y1: number, padded?: boolean}[] = []
    for (const view of this.plot_view.renderer_views.values()) {
      if (view === this || !view.model.visible) continue
      if (view instanceof DatashaderRendererView) {
        if (view.bar_extent != null) others.push({y0: view.bar_extent.start, y1: view.bar_extent.end, padded: true})
      } else if (view instanceof GlyphRendererView) {
        const {y0, y1} = view.glyph.bounds()
        others.push({y0, y1})
      }
    }
    ;[start, end] = y_extent({start, end}, others, log, model.y_limits)
    if (y_range.start != start || y_range.end != end) y_range.setv({start, end})
    const {bins, ncat} = bars
    const {cmap} = this.shade_options()
    const palette = typeof cmap == "string" ? ds.CMAPS[cmap] : cmap
    const colors = model.category != null ? this.color_key_rgb(ncat, model.categories ?? bars.names ?? null) : [palette?.[Math.floor(palette.length*0.65)]]
    const dx = (bars.xr[1]-bars.xr[0])/bins
    ctx.save()
    ctx.globalAlpha = model.alpha/255
    for (let i = 0; i < bins; i++) {
      const x = x_scale.compute(bars.xr[0]+i*dx)
      const width = x_scale.compute(bars.xr[0]+(i+1)*dx)-x
      let pos = 0, neg = 0
      for (let j = 0; j < ncat; j++) {
        const h = heights[i*ncat+j]
        if (h == 0 || (log && h < 0)) continue
        const base = h > 0 ? pos : neg
        if (h > 0) pos += h
        else neg += h
        const y = y_scale.compute(log && base == 0 ? start : base)
        ctx.fillStyle = "rgb("+(colors?.[j] ?? [31, 119, 180]).join(",")+")"
        ctx.fillRect(x, y, width-Math.sign(width)*Math.min(1, Math.abs(width)*0.15), y_scale.compute(base+h)-y)
      }
    }
    ctx.restore()
    this.stats.drawn = this.stats.frames
  }

  private integer_x(): boolean {
    const {integer_x} = this.model
    if (integer_x != null) return integer_x
    const col = this.model.source.get_column(this.model.x)
    return col != null && ArrayBuffer.isView(col) && !(col instanceof Float32Array || col instanceof Float64Array)
  }

  private async rebin(xr: [number, number], bins: number, key: string, view: [number, number]): Promise<void> {
    this.busy = true
    const {model} = this
    try {
      if (this.data_dirty || this.histogram == null) {
        this.histogram?.destroy()
        this.histogram = null
        this.histogram_names = null
        this.data_dirty = false
        const cat = model.category == null ? null : this.category_codes()
        const ncat = cat?.ncat ?? 1
        const names = cat?.names ?? null
        const categories = cat == null ? null : Int32Array.from(cat.codes)
        const weights = model.values == null ? null : Float64Array.from(this.column(model.values))
        const backend = this.fallback_pending ? "wasm" : this.backend
        const h = await ds.uploadHistogram(this.column(model.x), {backend, categories, ncat, weights})
        if (this.torn_down || this.server) { h.destroy(); return }
        this.histogram = h
        this.histogram_ncat = ncat
        this.histogram_names = names
        this.gpu = h.backend == "webgpu"
        model.active_backend = h.backend
        this.stats.uploads++
      }
      const data = await this.histogram.rebin(bins, ...xr)
      const {x_range} = this.plot_view.frame
      if (this.data_dirty || view[0] != Math.min(x_range.start, x_range.end) || view[1] != Math.max(x_range.start, x_range.end)) {
        this.stats.stale++
        return
      }
      this.bars = {xr, bins, data, ncat: this.histogram_ncat, names: this.histogram_names}
      this.stats.aggregations++
      this.stats.frames++
      this.last_key = key
    } catch (error) {
      if (error instanceof ds.DeviceLostError) this.device_lost(error.generation)
      else {
        console.error("Histogram failed:", error)
        this.last_key = key
      }
    } finally {
      this.busy = false
      this.request_paint()
      this.notify_finished_after_paint()
    }
  }

  private paint_region(ctx: Context2d): void {
    const g = this.model.selection_geometry?.geometry
    if (!this.model.show_selection || (g?.type != "rect" && g?.type != "poly")) {
      return
    }
    const {x_scale, y_scale} = this.coordinates
    ctx.save()
    ctx.beginPath()
    if (g.type == "rect") {
      const x = x_scale.compute(g.x0), y = y_scale.compute(g.y0)
      ctx.rect(x, y, x_scale.compute(g.x1) - x, y_scale.compute(g.y1) - y)
    } else {
      for (let i = 0; i < g.x.length; i++) {
        ctx.lineTo(x_scale.compute(g.x[i]), y_scale.compute(g.y[i]))
      }
      ctx.closePath()
    }
    const {selection_color} = this.model
    if (selection_color == null && this.region_visuals != null) {
      this.region_visuals.fill.apply(ctx, "evenodd")
      this.region_visuals.line.apply(ctx)
    } else {
      const color = selection_color ?? "#3399ff"
      ctx.fillStyle = color2css(color, 0.12)
      ctx.fill("evenodd")
      ctx.strokeStyle = color2css(color)
      ctx.lineWidth = 2
      ctx.stroke()
    }
    ctx.restore()
  }

  protected _paint(ctx: Context2d): void {
    if (this.model.histogram) return this.paint_histogram(ctx)
    const {bbox} = this.plot_view.frame
    const {x_source: x_range, y_source: y_range, x_scale, y_scale} = this.coordinates
    const dpr = this.canvas.pixel_ratio
    const screen: View = {
      xr: [x_range.start, x_range.end],
      yr: [y_range.start, y_range.end],
      w: Math.max(1, Math.round(bbox.width*dpr)),
      h: Math.max(1, Math.round(bbox.height*dpr)),
      dpr,
    }
    if (this.tiles_wanted(screen)) {
      this.tiles_hidden = false
      // Markers shown while a selection held the tiles back give way to the tiles.
      this.leave_points(null)
      this.paint_tiles(ctx, screen)
      return
    }
    // A shown selection is drawn on the view; the tiles are kept for when it is cleared.
    const held = this.tile_layer != null && this.selection_shown()
    if (held && !this.tiles_hidden) {
      this.last_key = null
    }
    this.tiles_hidden = held
    if (!held) {
      this.drop_tiles()
    }
    const view = this.map_aligned(screen)

    if (this.switch_t0 != null) {
      this.stats.points_switch_ms = performance.now() - this.switch_t0
      this.switch_t0 = null
    }
    // Draw the last frame stretched to the current range, so panning never flashes. In points
    // mode points_renderer draws the rows instead.
    const hide = this.points_mode || this.model.pending_curve != null
    const r = hide ? null : this.result
    if (!hide && !held) {
      this.paint_overview(ctx, r)
    }
    if (r != null) {
      const l = x_scale.compute(r.xr[0]), rr = x_scale.compute(r.xr[1])
      const b = y_scale.compute(r.yr[0]), t = y_scale.compute(r.yr[1])
      ctx.save()
      ctx.imageSmoothingEnabled = false
      // Blit in whole device pixels: Bokeh's ctx is scaled by the pixel ratio and shifted by
      // half a pixel for crisp lines, either of which would resample a 1:1 image.
      ctx.setTransform(1, 0, 0, 1, 0, 0)
      const d0 = Math.round(Math.min(l, rr)*dpr), d1 = Math.round(Math.max(l, rr)*dpr)
      const e0 = Math.round(Math.min(b, t)*dpr), e1 = Math.round(Math.max(b, t)*dpr)
      ctx.drawImage(r.bitmap, d0, e0, d1 - d0, e1 - e0)
      ctx.restore()
      this.stats.drawn = r.n
    }

    this.paint_region(ctx)
    this.update_local(view)
    if (this.server) {
      // Server aggregates come without the rows, so there are no markers to draw.
      this.leave_points(null)
      this.paint_server(view)
      return
    }

    const {points_renderer, points_threshold} = this.model
    const key = JSON.stringify([view, this.model.agg, this.model.max_client_bytes, this.shade_options(), this.selection_style_key(),
                                points_renderer?.id ?? null, points_threshold, this.model.time_window])
    if (key == this.last_key && !this.data_dirty && this.streams.length == 0) {
      this.mark_finished()
      return
    }
    // Hold has_finished() back until the frame in flight has landed. While one is in flight,
    // further paints only redraw; the render requests a repaint when it finishes, which
    // starts the next one for the latest range.
    this._has_finished = false
    if (!this.busy) {
      void this.ds_render(view, key)
    }
  }

  // ---------------------------------------------------------------- map grid and tiles

  // Whether the plot shows a Web Mercator basemap (a TileRenderer with a Mercator tile
  // source), which align_to_map="auto" and tile mode need.
  private on_map(): boolean {
    const {align_to_map} = this.model
    if (align_to_map !== "auto") {
      return align_to_map
    }
    return this.plot_view.model.renderers.some((r) => r instanceof TileRenderer && r.tile_source instanceof MercatorTileSource)
  }

  // The view snapped outward to the tile pixels of the grid level nearest its resolution (see
  // docs/notes/basemap-alignment.md), so the image's cells are the basemap's pixels. Views
  // with flipped or log axes, and the histogram, keep their ranges.
  private map_aligned(view: View): View {
    if (!this.on_map() || this.x_scale_is_log() || this.y_scale_is_log()) {
      return view
    }
    const [x0, x1] = view.xr, [y0, y1] = view.yr
    if (!(x1 > x0 && y1 > y0)) {
      return view
    }
    const g = ds.mapGrid(view.xr, view.yr, view.w, view.h)
    if (g.width*g.height > 4*view.w*view.h) {
      return view
    }
    return {...view, xr: g.xRange, yr: g.yRange, w: g.width, h: g.height}
  }

  private x_scale_is_log(): boolean {
    return this.coordinates.x_scale instanceof LogScale
  }

  private y_scale_is_log(): boolean {
    return this.coordinates.y_scale instanceof LogScale
  }

  // Tile mode draws whole XYZ tiles on a Web Mercator map for the reductions whose tiles share
  // a normalization, when no selection or highlight is shown; otherwise the view is drawn.
  private tiles_wanted(view: View): boolean {
    const {model} = this
    if (!model.tile_mode || model.histogram || !this.on_map() || this.x_scale_is_log() || this.y_scale_is_log()) {
      return false
    }
    const problem = !TILE_AGGS.has(model.agg) ? `agg '${model.agg}' has no shared tile normalization` :
      model.agg == "count_cat" && model.shading != "mix" ? `shading '${model.shading}' is not supported in tile mode` :
      this.selection_shown() ? null :
      model.aggregation == "server" && !model.tile_server ? "the server does not answer tile requests (on_tile_request)" :
      !(view.xr[1] > view.xr[0] && view.yr[1] > view.yr[0]) ? null : ""
    if (problem == null) {
      return false
    }
    if (problem != "") {
      if (this.tile_warned != problem) {
        this.tile_warned = problem
        console.warn(`DatashaderRenderer: ${problem}; drawing the view instead`)
      }
      return false
    }
    return true
  }
  private tile_warned: string | null = null
  private tiles_hidden = false

  private selection_shown(): boolean {
    const {model} = this
    return model.show_selection && (model.selection != null || (model.highlight_predicates?.length ?? 0) > 0)
  }

  // What the tiles' aggregates depend on: data, reduction, columns and time window.
  private tile_spec(): Record<string, unknown> {
    const {agg, values, category, categories, time_window} = this.model
    const spec: Record<string, unknown> = {agg, values, category, categories}
    if (time_window != null) {
      spec.time_window = time_window
      spec.time_unit = "ms"
    }
    return spec
  }

  private tile_style(): ds.ShadeOptions {
    const o = this.shade_options()
    // dynspread picks its radius per image, which tiles cannot share.
    const spread = o.spread?.mode == "spread" ? o.spread : null
    return {...o, spread, colorBaseline: o.colorBaseline ?? 0}
  }

  private paint_tiles(ctx: Context2d, view: View): void {
    const {model} = this
    const server = model.aggregation == "server"
    const size = (model.tile_size ?? (view.dpr >= 1.5 ? 512 : 256)) as 256 | 512
    let layer = this.tile_layer
    if (layer == null || layer.size != size || (this.tile_requests != null) != server) {
      this.drop_tiles()
      this.result?.bitmap.close()
      this.result = null
      this.drop_aggregate()
      if (server) {
        this.tile_requests = new TileRequests((request: TileRequest) => {
          model.tile_request = request
        }, size)
      }
      const repaint = () => {
        this.request_paint()
        this.notify_finished_after_paint()
      }
      layer = this.tile_layer = new TileLayer(size, (job) => this.render_tile(job, size), (level, key) => this.tile_normalization(level, key), repaint)
    }
    if (model.active_backend != (server ? "server" : this.points?.backend ?? model.active_backend)) {
      model.active_backend = server ? "server" : this.points!.backend
    }
    const spec = this.tile_spec()
    const key = JSON.stringify([this.data_revision, server, this.backend, spec])
    const res = Math.max((view.xr[1] - view.xr[0])/view.w, (view.yr[1] - view.yr[0])/view.h)
    layer.update(key, this.tile_style(), view.xr, view.yr, res)

    const {bbox} = this.plot_view.frame
    const {x_scale, y_scale} = this.coordinates
    const {dpr} = view
    ctx.save()
    ctx.beginPath()
    ctx.rect(bbox.x, bbox.y, bbox.width, bbox.height)
    ctx.clip()
    ctx.imageSmoothingEnabled = false
    ctx.setTransform(1, 0, 0, 1, 0, 0)
    const drawn = layer.draw(ctx, (x) => x_scale.compute(x)*dpr, (y) => y_scale.compute(y)*dpr)
    ctx.restore()
    this.paint_region(ctx)
    const e = layer.engine
    this.stats.tiles = {zoom: layer.z, size, visible: layer.list.length, drawn, ...e.stats,
      requests: this.tile_requests?.sent ?? 0, cache: {...e.images.stats}}
    if (layer.complete) {
      this.mark_finished()
    }
  }

  private async render_tile(job: TileJob, size: number): Promise<Aggregate> {
    const {model} = this
    if (this.tile_requests != null) {
      const buf = await this.tile_requests.tile(job, this.tile_spec())
      const agg = await ds.aggregateFromWire(buf)
      if (agg.width != job.grid.width || agg.height != job.grid.height) {
        throw new Error(`the server answered tile ${job.z}/${job.x}/${job.y} with a ${agg.width}x${agg.height} aggregate, ` +
          `expected ${job.grid.width}x${job.grid.height} (tile_size ${size})`)
      }
      this.stats.responses++
      return agg
    }
    const points = await this.ensure_points()
    const g = job.grid
    const memoryLimit = Math.max(ds.DEFAULT_MEMORY_LIMIT, model.max_client_bytes ?? 0)
    const canvas = new ds.Canvas({width: g.width, height: g.height, xRange: g.xRange, yRange: g.yRange, backend: this.backend, memoryLimit})
    const {colorKey, categoryNames} = this.shade_options()
    const agg = await canvas.points(points, null, {agg: model.agg, colorKey, categoryNames, timeWindow: this.time_window(points)})
    if (agg.data == null) {
      await agg.read()
    }
    this.stats.aggregations++
    return agg
  }

  // The normalization every tile of one grid level shades with: computed here over the
  // source's columns, or asked of the server.
  private async tile_normalization(level: number, key: string): Promise<ds.Normalization> {
    const {model} = this
    if (this.tile_requests != null) {
      return this.tile_requests.normalization(level, key, this.tile_spec())
    }
    const reduction = model.agg == "count_cat" ? "count" : model.agg as "count" | "sum" | "mean" | "min" | "max"
    const values = reduction == "count" ? null : this.column(model.values!)
    return ds.tileNormalization(this.column(model.x), this.column(model.y), values, reduction, level, this.time_filter())
  }

  private drop_tiles(): void {
    this.tile_requests?.destroy()
    this.tile_requests = null
    this.tiles_hidden = false
    if (this.tile_layer != null) {
      this.tile_layer.destroy()
      this.tile_layer = null
      this.stats.tiles = null
      this.last_key = null
    }
  }

  private paint_overview(ctx: Context2d, r: Frame | null): void {
    const o = this.overview
    if (o == null || o === r || !this.server || o.key != this.overview_key()) {
      return
    }
    const {x_scale, y_scale} = this.coordinates
    const dpr = this.canvas.pixel_ratio
    const rect = (f: Frame): [number, number, number, number] => {
      const l = x_scale.compute(f.xr[0])*dpr, rr = x_scale.compute(f.xr[1])*dpr
      const b = y_scale.compute(f.yr[0])*dpr, t = y_scale.compute(f.yr[1])*dpr
      const x0 = Math.round(Math.min(l, rr)), y0 = Math.round(Math.min(b, t))
      return [x0, y0, Math.round(Math.max(l, rr)) - x0, Math.round(Math.max(b, t)) - y0]
    }
    ctx.save()
    ctx.setTransform(1, 0, 0, 1, 0, 0)
    ctx.imageSmoothingEnabled = false
    if (r != null) {
      // Only outside the last frame: its empty pixels are transparent and must stay empty.
      ctx.beginPath()
      ctx.rect(0, 0, ctx.canvas.width, ctx.canvas.height)
      ctx.rect(...rect(r))
      ctx.clip("evenodd")
    }
    ctx.drawImage(o.bitmap, ...rect(o))
    ctx.restore()
  }

  // The frame drawn for the latest request is a preview, and the server's exact frame follows.
  private awaiting_exact(): boolean {
    const sent = this.sent.get(this.requested_id)
    return !this.local && sent != null && sent.trace.first_ms != null && sent.trace.exact_ms == null
  }

  private overview_key(): string {
    return JSON.stringify([this.model.agg, this.shade_options(), this.highlight_key(), this.model.time_window ?? null])
  }

  private window_key(): string {
    return JSON.stringify(this.model.time_window ?? null)
  }

  private drop_overview(): void {
    this.overview_gen++
    this.overview?.bitmap.close()
    this.overview = null
  }

  // A server frame was drawn: keep it as the overview if it is the widest, and time its request.
  private server_frame_drawn(frame: Frame, id: number): void {
    const key = this.overview_key()
    const area = (f: Frame) => Math.abs((f.xr[1] - f.xr[0])*(f.yr[1] - f.yr[0]))
    const o = this.overview
    // A frame asked for before the window moved shows another window's points.
    const sent = this.sent.get(id)
    const stale = sent != null && JSON.stringify(sent.time_window) != this.window_key()
    if (!stale && (o == null || o.key != key || area(frame) >= area(o))) {
      const gen = this.overview_gen
      void createImageBitmap(frame.bitmap).then((bitmap) => {
        // Torn down, or the data, agg or shading changed while the copy was made.
        if (this.torn_down || gen != this.overview_gen || key != this.overview_key()) {
          bitmap.close()
          return
        }
        this.overview?.bitmap.close()
        this.overview = {...frame, bitmap, key}
      })
    }
    this.note_drawn(frame, id)
  }

  private note_drawn(frame: Pick<Frame, "xr" | "yr">, id: number): void {
    const sent = this.sent.get(id)
    if (sent == null) {
      return
    }
    const ms = performance.now() - sent.t
    const exact = frame.xr[0] == sent.xr[0] && frame.xr[1] == sent.xr[1] &&
      frame.yr[0] == sent.yr[0] && frame.yr[1] == sent.yr[1]
    sent.trace.first_ms ??= ms
    if (exact) {
      sent.trace.exact_ms = ms
      this.sent.delete(id)
    } else {
      this.stats.previews++
    }
  }

  // Server mode: asks for the aggregate of a changed view, and shades a newly received
  // aggregate or the current one again after a style change.
  private paint_server(view: View): void {
    if (this.model.active_backend != "server") {
      this.model.active_backend = "server"
    }
    if (this.model.server_codec == "zstd") {
      void this.probe_zstd()
    }
    const {agg, values, category, categories} = this.model
    const view_key = JSON.stringify([view.xr, view.yr, view.w, view.h])
    const {server_color_sum_categories} = this.model
    const ncat = categories?.length ?? 0
    const counts = this.model.highlight_predicates != null
    const color_key = !this.model.histogram && !counts && this.offers_color_sums() &&
      uses_color_sums(ncat, server_color_sum_categories)
      ? this.color_key_rgb(ncat) : null
    const sums = color_key != null
    const summary = sums ? "color_sum" : !counts && this.wants_summary() ? this.model.shading as "predominance" | "entropy" : undefined
    const decoded_bpp = this.model.histogram && values != null ? 16*Math.max(ncat, 1) : frame_bytes_per_pixel(agg, ncat, summary)
    const wire_base = JSON.stringify([agg, values, category, ncat, summary ?? null])
    this.refine_due = false
    const plan = this.plan_frames(view, view_key, wire_base, decoded_bpp)
    const coarse = this.model.static_aggregate == null && this.refined_view != view_key &&
      plan.move[0]*plan.move[1] < plan.rest[0]*plan.rest[1]
    const [w, h] = coarse ? plan.move : plan.rest
    if (coarse) {
      if (this.refine_view != view_key) {
        this.cancel_refine()
        this.refine_view = view_key
        this.refine_timer = setTimeout(() => {
          this.refine_timer = null
          this.refine_due = true
          this.refined_view = view_key
          this.request_paint()
        }, REFINE_MS)
      }
    }
    const request: Omit<AggregateRequest, "id"> = {x_range: view.xr, y_range: view.yr, width: w, height: h, agg, values, category, categories}
    if (summary != null) {
      request.summary = summary
    }
    if (color_key != null) {
      request.color_key = color_key
      request.hover = this.hover_shows_counts()
    }
    if (this.model.time_window != null) {
      request.time_window = this.model.time_window
      request.time_unit = "ms"
    }
    const request_key = JSON.stringify(request)
    if (this.model.static_aggregate == null && request_key != this.request_key) {
      this.request_key = request_key
      this.schedule_request(request, wire_base, decoded_bpp, coarse ? "move" : "rest")
    }
    if (this.model.histogram) return
    const key = JSON.stringify([this.server_seq, this.shade_options(), this.highlight_key()])
    this.shade_pending = this.aggregate != null && key != this.last_key
    if (this.shade_pending && !this.busy) {
      void this.ds_render(view, key)
    }
  }

  // The sizes of the frames asked for a view: while it moves, at server_pixel_ratio and under
  // the cap that server_move_transfer_ms sets on this link, and once it rests, at the device's
  // ratio under server_rest_transfer_ms's cap; both also under max_server_pixels and
  // max_server_bytes. Planned once per view and settings, so that a frame which changes the
  // estimates (or shows the server's codec) does not make the view ask again.
  private plan_frames(view: View, view_key: string, wire_base: string, decoded_bpp: number): {move: [number, number], rest: [number, number]} {
    const {server_pixel_ratio, max_server_pixels, max_server_bytes, server_move_transfer_ms, server_rest_transfer_ms} = this.model
    const key = JSON.stringify([view_key, wire_base, view.dpr, server_pixel_ratio, max_server_pixels, max_server_bytes,
      server_move_transfer_ms, server_rest_transfer_ms])
    if (this.frame_plan?.key == key) {
      return this.frame_plan
    }
    const wire_key = wire_key_of(wire_base, this.served_codec ?? (this.model.server_codec == "zstd" ? 2 : 1))
    const rest_cap = this.budget.cap("rest", wire_key, decoded_bpp, server_rest_transfer_ms)
    const move_cap = min_cap(this.budget.cap("move", wire_key, decoded_bpp, server_move_transfer_ms), rest_cap)
    let mw = view.w, mh = view.h
    if (server_pixel_ratio != null && server_pixel_ratio < view.dpr) {
      mw = Math.max(1, Math.round(view.w*server_pixel_ratio/view.dpr))
      mh = Math.max(1, Math.round(view.h*server_pixel_ratio/view.dpr))
    }
    const rate = this.budget.link.rate
    this.stats.link_mbps = rate == null ? null : rate*8/1000
    this.stats.frame_caps = {move: move_cap, rest: rest_cap}
    const rest = capped_frame_size(view.w, view.h, min_cap(max_server_pixels, rest_cap), max_server_bytes, decoded_bpp)
    const uncapped = capped_frame_size(mw, mh, min_cap(max_server_pixels, rest_cap), max_server_bytes, decoded_bpp)
    let move = capped_frame_size(mw, mh, min_cap(max_server_pixels, move_cap), max_server_bytes, decoded_bpp)
    // A cut that small would cost a second request at rest for a frame barely larger.
    if (move[0]*move[1]*MIN_CAP_GAIN > uncapped[0]*uncapped[1]) {
      move = uncapped
    }
    this.frame_plan = {key, move, rest}
    return this.frame_plan
  }

  // Predominance needs only each pixel's total, dominant category and count outside it, and
  // entropy the total and the entropy; the server sends those instead of every category's
  // count. The full count_cat aggregate is asked for when a DatashaderHoverTool shows this
  // renderer's per-category counts.
  private wants_summary(): boolean {
    const {agg, shading} = this.model
    if (agg != "count_cat" || shading == "mix") {
      return false
    }
    return !this.hover_shows_counts()
  }

  private hover_shows_counts(): boolean {
    const tools = this.plot_view.model.toolbar.tools as {type: string, renderers?: unknown}[]
    return tools.some((t) => t.type.endsWith("DatashaderHoverTool") &&
      (t.renderers == "auto" || (Array.isArray(t.renderers) && t.renderers.includes(this.model))))
  }

  // Colour sums shade count_cat exactly where the default colour mixing weighs the counts
  // linearly: shading mix and no positive color_baseline (see datashader-js color_sum).
  private offers_color_sums(): boolean {
    const {agg, shading, color_baseline, server_color_sum_categories} = this.model
    return agg == "count_cat" && shading == "mix" && (color_baseline == null || color_baseline <= 0) &&
      server_color_sum_categories != null
  }

  // The categories' colours as [r, g, b], what a colour-sum frame is summed with; null for a
  // color_key that does not name every category, which shading reports.
  private color_key_rgb(ncat: number, names: string[] | null = null): ds.RGB[] | null {
    const {colorKey, categoryNames} = this.shade_options()
    try {
      return ds.resolveColorKey(colorKey ?? null, ncat, names ?? categoryNames ?? this.model.categories)
    } catch {
      return null
    }
  }

  // The per-category counts of one pixel of a colour-sum frame from the server; its total when
  // the server does not answer. Empty pixels need no question.
  private async server_cell_counts(aggregate: ds.Aggregate, col: number, row: number,
                                   time_window: TimeWindow | null): Promise<Uint32Array | number> {
    const total = aggregate.data![row*aggregate.width + col]
    if (total == 0) {
      return new Uint32Array(aggregate.ncat)
    }
    const cell = {x_range: aggregate.xRange, y_range: aggregate.yRange, width: aggregate.width, height: aggregate.height, col, row}
    this.stats.hover_requests++
    const counts = await this.cell_hovers.request((id) => {
      this.model.hover_request = (time_window == null ? {id, cell} : {id, cell, time_window}) satisfies CellRequest
    }, HOVER_TIMEOUT_MS)
    return counts ?? total
  }

  // RendererView.paint() marks the view finished after every paint; in server mode it is
  // not finished while a request is debounced or unanswered or a received aggregate is not
  // drawn yet.
  override has_finished(): boolean {
    if (!super.has_finished()) {
      return false
    }
    if (this.tile_layer != null && !this.tiles_hidden) {
      return this.tile_layer.complete
    }
    return !this.server || !(this.busy || this.shade_pending || this.local_due || this.request_timer != null ||
      this.request_sending || this.refine_timer != null || this.refine_due || this.decoding > 0 ||
      this.received_id < this.requested_id || this.awaiting_exact())
  }

  private probe_zstd(): Promise<boolean> {
    if (this.zstd_probe == null) {
      this.zstd_probe = ds.wasmModule().then(
        (mod) => {
          this.zstd_ready = mod != null && typeof mod.decompressZstd == "function"
          return this.zstd_ready
        },
        () => {
          this.zstd_ready = false
          return false
        },
      )
    }
    return this.zstd_probe
  }

  private schedule_request(request: Omit<AggregateRequest, "id">, wire_base: string, decoded_bpp: number, stage: Stage): void {
    if (this.request_timer != null) {
      clearTimeout(this.request_timer)
    }
    const key = this.request_key
    this.request_timer = setTimeout(() => {
      this.request_timer = null
      void this.send_request(request, key, wire_base, decoded_bpp, stage)
    }, REQUEST_DEBOUNCE_MS)
  }

  private async send_request(request: Omit<AggregateRequest, "id">, key: string | null, wire_base: string,
      decoded_bpp: number, stage: Stage): Promise<void> {
    this.request_sending = true
    try {
      const has_zstd = this.model.server_codec == "zstd" && (this.zstd_ready ?? await this.probe_zstd())
      if (this.torn_down || !this.server || this.request_key != key) {
        return
      }
      const id = this.next_request_id++
      this.requested_id = id
      this.stats.requests++
      this.transfer_samples.set(id, {t0: performance.now(), bytes: 0, last: 0})
      for (const old of this.transfer_samples.keys()) {
        if (old > id - TRANSFER_SAMPLES) {
          break
        }
        this.transfer_samples.delete(old)
      }
      const trace: StageTrace = {id, first_ms: null, exact_ms: null}
      this.stats.stages.push(trace)
      if (this.stats.stages.length > STAGE_TRACE) {
        this.stats.stages.shift()
      }
      for (const old of this.sent.keys()) {
        if (old < id - STAGE_TRACE) {
          this.sent.delete(old)
        }
      }
      this.sent.set(id, {t: performance.now(), xr: request.x_range, yr: request.y_range, trace, colors: request.color_key ?? null,
        wire_base, decoded_bpp, stage, time_window: request.time_window ?? null})
      const codecs: ("zstd" | "deflate")[] = has_zstd ? ["zstd", "deflate"] : ["deflate"]
      this.model.aggregate_request = {id, ...request, codecs}
    } finally {
      this.request_sending = false
    }
  }

  private cancel_request(): void {
    if (this.request_timer != null) {
      clearTimeout(this.request_timer)
      this.request_timer = null
    }
    this.cancel_refine()
  }

  private cancel_refine(): void {
    if (this.refine_timer != null) {
      clearTimeout(this.refine_timer)
      this.refine_timer = null
    }
    this.refine_due = false
    this.refine_view = null
  }

  // Overlay and base are decoded independently. Either can finish first; only
  // draw them together when the wire ids match. A clear also supersedes a decode.
  private async on_overlay(): Promise<void> {
    const buf = this.model.overlay_response
    this.decoding++
    try {
      const grid = buf == null ? null : await ds.aggregateFromWire(buf, {worker: true})
      if (buf !== this.model.overlay_response || this.torn_down || !this.server) {
        return
      }
      this.server_overlay = grid == null ? null : {id: Number(grid.wire.id), grid}
      this.server_seq++
    } catch (error) {
      console.error("DatashaderRenderer: invalid highlight overlay:", error)
    } finally {
      this.decoding--
      this.request_paint()
      this.notify_finished_after_paint()
    }
  }

  // An aggregate from the server. The response to the latest request may overtake an older
  // one; the older one is then dropped. A response with the id drawn last replaces it (the
  // server's data changed).
  private async on_response(buf: ArrayBuffer | null = this.model.aggregate_response): Promise<void> {
    if (buf == null) {
      return
    }
    // Read before decoding, which yields: the rows sent after this aggregate may arrive meanwhile.
    const header_id = buf.byteLength >= 32 ? new DataView(buf).getBigUint64(24, true) : NO_ID
    this.rows_answer = header_id == NO_ID ? null : Number(header_id)
    if (!this.server) {
      return
    }
    const arrived = performance.now()
    const sent = header_id == NO_ID ? null : this.sent.get(Number(header_id))
    this.time_frame(buf, header_id, sent ?? null, arrived)
    this.decoding++
    try {
      // Colour sums are summed with the colours of their request; a push has none and takes the
      // current ones.
      const colors = sent?.colors ?? this.color_key_rgb(this.model.categories?.length ?? 0)
      // Inflated in a worker: a large frame would block the main thread for 100 ms or more.
      const aggregate = await ds.aggregateFromWire(buf, {worker: true, colors})
      if (aggregate.agg == "color_sum") {
        // server_cell_counts falls back to the pixel total on timeout; Aggregate.readCell
        // accepts either result while keeping the published cellCounts typedef as Uint32Array.
        const target: {cellCounts?: ((col: number, row: number) => Promise<Uint32Array | number>) | null} = aggregate
        const window = sent != null ? sent.time_window : this.model.time_window ?? null
        target.cellCounts = (col, row) => this.server_cell_counts(aggregate, col, row, window)
      }
      this.stats.decode_ms = performance.now() - arrived
      // u64::MAX means no request id: a push from the server, drawn like the latest response.
      const wire_id = aggregate.wire.id
      const id = wire_id == NO_ID ? this.received_id : Number(wire_id)
      if (stale_response(id, this.received_id, this.min_response_id, wire_id == NO_ID) || !this.server) {
        this.stats.stale++
        return
      }
      this.received_id = id
      if (wire_id != NO_ID) {
        this.count_received(id, buf.byteLength, arrived)
      }
      this.drop_aggregate()
      this.aggregate = aggregate
      this.server_seq++
      this.stats.responses++
      if (this.model.histogram && aggregate.data != null) {
        const {width: bins, xRange: xr, yRange: yr, data} = aggregate
        const ncat = aggregate.ncat > 0 ? aggregate.ncat : Math.max(1, Math.floor(aggregate.height / 2))
        this.bars = {xr, bins, data, ncat, names: this.model.categories}
        this.stats.frames++
        this.note_drawn({xr, yr}, id)
      }
    } catch (error) {
      console.error("DatashaderRenderer: invalid aggregate from the server:", error)
    } finally {
      this.decoding--
      this.request_paint()
      this.notify_finished_after_paint()
    }
  }

  // Times a server frame on arrival, before decoding (which may transfer the buffer away): its
  // time on the link with the answer time the server set in aggregate_timing just before it, and
  // for an exact frame (not a preview) its wire bytes per pixel. A frame without its answer time
  // (a push, an answer sent again after the request's exact frame was drawn) is only noted.
  private time_frame(buf: ArrayBuffer, header_id: bigint, sent: Sent | null, arrived: number): void {
    const dv = buf.byteLength >= 96 ? new DataView(buf) : null
    const timing = this.model.aggregate_timing
    const field = (name: string): unknown => timing instanceof Map ? timing.get(name) : timing?.[name]
    const ms = field("ms")
    const fresh = timing != null && timing !== this.timing_used && typeof ms == "number" && Number.isFinite(ms) &&
      header_id != NO_ID && field("id") === Number(header_id)
    if (fresh) {
      this.timing_used = timing
    }
    if (sent == null || !fresh) {
      this.budget.link.note(arrived)
      return
    }
    this.budget.link.sample(buf.byteLength, sent.t, ms, arrived, this.timing_in_task ? null : this.timing_arrived)
    if (dv == null) {
      return
    }
    const exact = dv.getFloat64(32, true) == sent.xr[0] && dv.getFloat64(40, true) == sent.xr[1] &&
      dv.getFloat64(48, true) == sent.yr[0] && dv.getFloat64(56, true) == sent.yr[1]
    if (exact) {
      // Previews keep the codec they were stored with, so only exact frames tell the codec in use.
      this.served_codec = dv.getUint8(10)
      this.budget.wire.add(wire_key_of(sent.wire_base, this.served_codec), sent.stage, buf.byteLength,
        dv.getUint32(12, true)*dv.getUint32(16, true), sent.decoded_bpp)
    }
  }

  // Rows replacing the source in server mode answer the request whose aggregate arrived just
  // before them (ViewportHybrid ships them right after its aggregate).
  private count_received_rows(): void {
    const id = this.rows_answer
    this.rows_answer = null
    if (this.model.aggregation != "server") {
      return
    }
    this.budget.link.note(performance.now())
    if (id == null) {
      return
    }
    let bytes = 0
    for (const name of this.model.source.columns()) {
      const col = this.model.source.get_column(name) as ArrayLike<unknown> | null
      if (col != null) {
        bytes += ArrayBuffer.isView(col) ? col.byteLength : 8 * col.length
      }
    }
    this.count_received(id, bytes, performance.now())
  }

  private count_received(id: number, bytes: number, at: number): void {
    const sample = this.transfer_samples.get(id)
    if (sample == null || bytes <= 0) {
      return
    }
    sample.bytes += bytes
    sample.last = Math.max(sample.last, at)
    this.transfer_dirty.add(id)
    // Deferred, so that an aggregate and the rows sent with it make one report.
    if (this.transfer_timer == null) {
      this.transfer_timer = setTimeout(() => {
        this.transfer_timer = null
        for (const i of this.transfer_dirty) {
          const s = this.transfer_samples.get(i)
          if (s != null && !this.torn_down) {
            this.model.transfer = {id: i, bytes: s.bytes, ms: Math.max(s.last - s.t0, 0.1)}
          }
        }
        this.transfer_dirty.clear()
      }, 0)
    }
  }

  private get backend(): string {
    return this.fallback ?? this.model.backend
  }

  // Called by the device's loss listener (also when idle) and by a frame that failed with
  // DeviceLostError; both report the same loss, which is counted once per device generation.
  private device_lost(generation: number | null): void {
    if (!(this.gpu || this.points?.backend == "webgpu")) {
      return
    }
    if (generation == null || generation != this.last_lost_generation) {
      this.last_lost_generation = generation
      this.stats.device_losses++
      const now = performance.now()
      this.losses = [...this.losses.filter((t) => now - t < LOSS_WINDOW_MS), now]
      const unstable = this.losses.length > MAX_LOSSES
      this.fallback_pending ||= unstable
      console.warn(`DatashaderRenderer: WebGPU device lost, ${unstable ? "switching to a CPU backend" : "uploading again"}`)
    }
    // Buffers on a lost device are gone; destroying them is a no-op in datashader-js.
    this.points = null
    this.resident = null
    if (!this.server) {
      this.aggregate = null
      this.agg_key = null
    }
    this.gpu = false
    this.data_changed()
  }

  // A frame WebGPU could not draw though the device is alive (an unusable canvas texture, for
  // one). Drawing again fails the same way, so the view moves to the fallback backend at once
  // and server frames shade on the CPU.
  private gpu_failed(error: Error): void {
    this.stats.gpu_errors++
    if (!this.fallback_pending && this.fallback == null) {
      console.warn("DatashaderRenderer: WebGPU cannot draw here, switching to a CPU backend:", error.message)
    }
    this.fallback_pending = true
    this.gpu_frame_failed = true
    this.drop_points()
    if (this.server) {
      this.drop_gpu_frame()
      this.drop_sel_aggs()
    } else {
      this.drop_aggregate()
    }
    this.gpu = false
    this.data_changed()
  }

  // Inspect the GPU context of the extension bundle, not a second copy of datashader-js.
  _gpu_stats() {
    return ds.gpuStats()
  }

  // Test hook: destroys the shared WebGPU device to simulate a loss.
  async _force_device_loss(): Promise<boolean> {
    return ds.forceDeviceLoss()
  }

  private on_lost_device(): boolean {
    const ctx = (this.points as {ctx?: {lost?: unknown}} | null)?.ctx
    return ctx?.lost != null
  }

  private drop_aggregate(): void {
    this.drop_gpu_frame()
    this.aggregate?.destroy()
    this.aggregate = null
    this.agg_key = null
    this.base_layer?.bitmap.close()
    this.base_layer = null
    this.client_overlay?.grid.destroy()
    this.client_overlay = null
    this.drop_legend()
    this.drop_sel_aggs()
  }

  private drop_gpu_frame(): void {
    this.gpu_frame?.agg.destroy()
    this.gpu_frame = null
  }

  // A device copy of a server frame, which shades on the GPU like a client aggregate does;
  // null without WebGPU or with another backend chosen, which shade on the CPU.
  private async frame_on_gpu(aggregate: ds.Aggregate): Promise<ds.Aggregate | null> {
    if (!(this.backend == "auto" || this.backend == "webgpu") || this.gpu_frame_failed) {
      return null
    }
    const cached = this.gpu_frame
    const ctx = (cached?.agg.gpu as unknown as {ctx?: {lost: unknown}} | null)?.ctx
    if (cached?.src === aggregate && ctx?.lost == null) {
      return cached.agg
    }
    this.drop_gpu_frame()
    try {
      const agg = await ds.uploadAggregate(aggregate)
      if (agg == null) {
        this.gpu_frame_failed = true
        return null
      }
      this.gpu_frame = {src: aggregate, agg}
      return agg
    } catch (error) {
      console.warn("DatashaderRenderer: shading server frames on the CPU:", error)
      // A frame too large for the device does not stop smaller ones from using it.
      if (!(error instanceof RangeError)) {
        this.gpu_frame_failed = true
      }
      return null
    }
  }

  private drop_sel_aggs(): void {
    this.sel_aggs?.selected.destroy()
    this.sel_aggs?.unselected.destroy()
    this.sel_aggs = null
  }

  private highlight_key(): unknown[] | null {
    const m = this.model
    if (m.highlight_predicates == null) {
      return null
    }
    // Dim immediately on the first brush. Later row changes repaint on overlay receipt.
    const {rows, legend} = split_predicates(m)
    const style = this.server ? [rows.length != 0, legend] : m.highlight_predicates
    return [style, m.show_selection, m.selection_color, m.nonselection_color, m.nonselection_alpha]
  }

  private selection_style_key(): unknown[] | null {
    const {model} = this
    if (model.highlight_predicates != null) {
      return this.highlight_key()
    }
    if (!model.show_selection || model.selection == null) {
      return null
    }
    return [this.selection_seq, model.selection_color, model.nonselection_color, model.nonselection_alpha]
  }

  // The selection to draw over `points`, or null to draw all rows alike: no selection, or one
  // that does not map onto the resident rows (server mode, a ring of streamed rows, another
  // row count) or a backend that cannot mask (JS CPU).
  private display_selection(points: Points): ds.Selection | null {
    const {model} = this
    const buf = model.selection
    if (model.highlight_predicates != null || !model.show_selection || buf == null || model.aggregation == "server" || this.resident?.ring != null ||
        !points.selectable) {
      return null
    }
    if (this.shown_mask?.buf !== buf) {
      let sel: ds.Selection | null = null
      try {
        sel = ds.Selection.decode(new Uint8Array(buf), points.n)
      } catch {}
      if (sel != null && sel.length != points.n) {
        sel = null
      }
      if (sel == null) {
        console.warn(`DatashaderRenderer: the selection does not match the ${points.n} rows drawn; drawing them unselected`)
      }
      this.shown_mask = {buf, sel}
    }
    return this.shown_mask.sel
  }

  // Shades the selected rows over the others, which are drawn at nonselection_alpha (in
  // nonselection_color if set). The background is filled once, under both.
  private async shade_selection(selected: Aggregate | null, unselected: Aggregate, opts: ShadeOptions): Promise<ImageBitmap> {
    const {model} = this
    // As with Bokeh glyphs, nonselection_alpha replaces the layer's alpha rather than scaling it: the
    // unselected rows are shaded opaque and drawn at nonselection_alpha. Scaling it would dim a layer
    // that is already faint (a linked selection's base layer, sparse pixels near min_alpha) to nothing.
    const layer = async (aggregate: Aggregate, color: Color | null, solid: boolean = false): Promise<ImageBitmap> => {
      let layer_opts: ShadeOptions = {...opts, background: null, ...(solid ? {alpha: 255, minAlpha: 255} : {})}
      if (color != null) {
        const [r, g, b] = color2rgba(color)
        const rgb: [number, number, number] = [r, g, b]
        layer_opts = aggregate.agg == "count_cat" || aggregate.agg == "color_sum" || aggregate.agg in ds.SUMMARY_PLANES
          ? {...layer_opts, colorKey: this.uniform_key(aggregate.ncat, color)}
          : {...layer_opts, cmap: [rgb, rgb]}
      }
      if (aggregate.isGpu) {
        await ds.shadeToCanvas(aggregate, this.gpu_canvas, layer_opts)
        return createImageBitmap(this.gpu_canvas)
      }
      return createImageBitmap(ds.shade(aggregate, layer_opts))
    }
    const cache = model.highlight_predicates != null
    const key = JSON.stringify([opts, model.nonselection_color])
    const cached = this.base_layer
    const below = cache && cached?.grid === unselected && cached.key == key
      ? cached.bitmap : await layer(unselected, model.nonselection_color, true)
    if (cache && below !== cached?.bitmap) {
      cached?.bitmap.close()
      this.base_layer = {grid: unselected, key, bitmap: below}
    }
    const above = selected != null ? await layer(selected, model.selection_color) : null
    const canvas = new OffscreenCanvas(Math.max(above?.width ?? 0, below.width), Math.max(above?.height ?? 0, below.height))
    const ctx = canvas.getContext("2d")!
    if (opts.background != null) {
      ctx.fillStyle = opts.background
      ctx.fillRect(0, 0, canvas.width, canvas.height)
    }
    ctx.globalAlpha = model.nonselection_alpha
    // A layer that fell back to counts on the CPU may have been aggregated smaller.
    ctx.drawImage(below, 0, 0, canvas.width, canvas.height)
    if (above != null) {
      ctx.globalAlpha = 1
      ctx.drawImage(above, 0, 0, canvas.width, canvas.height)
      above.close()
    }
    if (!cache) {
      below.close()
    }
    return createImageBitmap(canvas)
  }

  private uniform_key(ncat: number, color: Color): string[] {
    return new Array(Math.max(ncat, 1)).fill(color2hexrgb(color))
  }

  // count_cat shaded with the default colour mixing aggregates colour sums (datashader-js
  // color_sum), and with predominance or entropy shading just the summary planes those need,
  // built one category at a time: a few words per pixel whatever the number of categories,
  // where the counts take one per category. The counts are aggregated only for a positive
  // color_baseline.
  private local_agg(): Reduction {
    const {agg, shading, color_baseline} = this.model
    if (agg != "count_cat" || this.model.highlight_predicates != null) {
      return agg
    }
    if (shading != "mix") {
      return shading == "predominance" ? "predominance" : "entropy_count"
    }
    const clips = color_baseline != null && color_baseline > 0
    return clips ? agg : "color_sum"
  }

  // Colour sums depend on the colour key, so a new key aggregates again.
  private local_agg_key(view: View, size: [number, number] | null): string {
    const agg = this.local_agg()
    const {colorKey, categoryNames} = this.shade_options()
    return JSON.stringify([view, size, agg, agg == "color_sum" ? [colorKey, categoryNames] : null, this.model.time_window])
  }

  // The window the aggregation takes: time_window, for points uploaded with times.
  private time_window(points: Points | null): [number | null, number | null] | null {
    const w = this.model.time_window
    return w == null || points == null || points.timeUnit == null ? null : w
  }

  private async aggregate_points(points: Points, view: View, size: [number, number],
      extra: {selection?: ds.Selection, selectionMode?: "selected" | "unselected", colorKey?: string[]} = {}): Promise<Aggregate> {
    const canvas = this.client_canvas(view, size)
    const {colorKey, categoryNames} = this.shade_options()
    const opts = {agg: this.local_agg(), keepOnGpu: this.gpu, colorKey, categoryNames, timeWindow: this.time_window(points), ...extra}
    const aggregate = await canvas.points(points, null, opts)
    // Shading on the CPU takes datashader's default color_baseline, the smallest count of any
    // pixel and category, which the sums only know once a pixel lacks a category.
    if (aggregate.agg == "color_sum" && !aggregate.isGpu && ds.colorSumNeedsCounts(aggregate, this.model.color_baseline) != null) {
      // The counts take ncat words per pixel where the sums took four, so they may need a
      // smaller canvas to stay within the same budget.
      const [w, h] = capped_frame_size(view.w, view.h, null, this.client_budget, client_bytes_per_pixel("count_cat", points.ncat))
      const counts = w == size[0] && h == size[1] ? canvas : this.client_canvas(view, [w, h])
      return counts.points(points, null, {...opts, agg: "count_cat"})
    }
    return aggregate
  }

  private async matching(predicates: Predicate[]): Promise<{key: string, mask: ds.Selection}> {
    const key = JSON.stringify([this.data_revision, predicates])
    if (this.row_mask?.key != key) {
      this.row_mask = {key, mask: await matching_rows(this.model, this.local_index, predicates)}
    }
    return this.row_mask
  }

  private async aggregate_matches(points: Points, view: View, size: [number, number], mask: ds.Selection): Promise<Aggregate> {
    if (points.selectable && this.resident?.ring == null) {
      return this.aggregate_points(points, view, size, {selection: mask})
    }
    // The JS CPU backend has no mask kernel, and a rollover ring stores the
    // rows out of source order. Gather only matches, preserving the base origin.
    const {x, y, values, category} = this.model
    const rows = mask.toIndices()
    const take = (a: ArrayLike<number>) => Float64Array.from(rows, (i) => a[i])
    const codes = category == null ? null : this.category_codes().codes
    const selected = await ds.upload(take(this.column(x)), take(this.column(y)), values == null ? null : take(this.column(values)), {
      backend: "cpu", origin: [points.ox, points.oy], ncat: points.ncat,
      categories: codes == null ? null : Int32Array.from(rows, (i) => codes[i]),
    })
    try {
      return await this.aggregate_points(selected, view, size)
    } finally {
      selected.destroy()
    }
  }

  private drop_legend(): void {
    this.legend_cache?.grid.destroy()
    this.legend_cache = null
  }

  private async highlight(base: Aggregate, points: Points | null, view: View, size: [number, number] | null): Promise<Aggregate | null> {
    const {rows, legend} = split_predicates(this.model)
    let source = base
    if (rows.length != 0) {
      if (points == null) {
        const overlay = this.server_overlay
        if (overlay == null || overlay.id != this.received_id || overlay.grid.width != base.width ||
            overlay.grid.height != base.height || overlay.grid.xRange.some((x, i) => x != base.xRange[i]) ||
            overlay.grid.yRange.some((y, i) => y != base.yRange[i])) {
          return null
        }
        source = overlay.grid
      } else {
        const {key, mask} = await this.matching(rows)
        if (this.client_overlay?.key != key) {
          this.client_overlay?.grid.destroy()
          this.client_overlay = {key, grid: await this.aggregate_matches(points, view, size!, mask)}
          this.stats.aggregations++
        }
        source = this.client_overlay.grid
      }
    }
    if (legend.length != 0 && source.agg == "count_cat") {
      const names = this.model.categories
      const key = JSON.stringify([names, legend])
      if (this.legend_cache?.source !== source || this.legend_cache.key != key) {
        this.drop_legend()
        this.legend_cache = {source, key, grid: await legend_layer(source, names, legend)}
      }
      return this.legend_cache.grid
    }
    this.drop_legend()
    return source == base ? null : source
  }

  private drop_handoff(): void {
    this.handoff?.destroy()
    this.handoff = null
  }

  private ensure_points(): Promise<Points> {
    const run = this.points_queue.then(() => this.upload_points())
    this.points_queue = run.catch(() => undefined)
    return run
  }

  private async upload_points(): Promise<Points> {
    const {model} = this
    if (this.fallback_pending) {
      this.fallback_pending = false
      this.fallback = await ds.fallbackBackend()
    }
    const streams = this.streams
    this.streams = []
    const intact = !this.data_dirty && this.points != null && !this.on_lost_device()
    if (intact && (streams.length == 0 || this.append(streams))) {
      return this.points!
    }
    // In server mode (a box uploaded as it arrives) the aggregate is the server's, still drawn.
    if (!this.server) {
      this.drop_aggregate()
    }
    this.drop_points()
    this.data_dirty = false
    const x = this.column(model.x)
    const n = x.length
    const values = model.values != null ? this.column(model.values) : null
    const cats = model.category != null ? this.category_codes() : null
    // Bokeh sends datetime columns as float milliseconds.
    const times = model.time != null ? ds.toTimes(this.time_column(model.time), "ms") : null
    const opts = {backend: this.backend, categories: cats?.codes ?? null, ncat: cats?.ncat ?? 0, origin: model.origin, times, timeUnit: "ms" as const}
    // A streaming source gets room to grow: twice the rows, but no more than the rollover.
    const rollover = streams[streams.length - 1]?.rollover ?? null
    const incoming = this.prefilling ? model.incoming_rows : null
    const capacity = incoming != null ? Math.max(n, incoming) :
      !this.streaming ? n : rollover != null ? Math.max(n, Math.min(rollover, 2*n)) : 2*n
    try {
      this.points = await ds.upload(x, this.column(model.y), values, {...opts, capacity})
    } catch (error) {
      if (capacity == n || error instanceof ds.DeviceLostError) {
        throw error
      }
      // The reserve can exceed a device buffer limit that the rows alone fit in.
      this.points = await ds.upload(x, this.column(model.y), values, opts)
    }
    this.resident = {rows: n, start: 0, ring: rollover != null && n == rollover ? rollover : null, ncat: opts.ncat}
    this.stats.uploads++
    this.gpu = this.points.backend == "webgpu"
    if (!this.server && model.active_backend != this.points.backend) {
      model.active_backend = this.points.backend
    }
    return this.points
  }

  // Writes the rows added by `streams` into the resident buffers, overwriting the oldest rows
  // when a rollover drops them. Returns false when that is not possible (unknown stream sizes,
  // a rollover that changed or truncated the old rows, no capacity, a backend without write),
  // and a full upload follows.
  private append(streams: Stream[]): boolean {
    const pts = this.points
    const res = this.resident
    if (pts == null || res == null || !pts.writable) {
      return false
    }
    const r = streams[0].rollover
    if (streams.some((st) => st.k == null || st.rollover !== r)) {
      return false
    }
    const k = streams.reduce((sum, st) => sum + st.k!, 0)
    const {rows} = res
    const total = this.model.source.get_length() ?? 0
    let slots: number
    if (r == null) {
      if (res.ring != null || total != rows + k) {
        return false
      }
      slots = rows + k
    } else {
      if ((res.ring != null && res.ring != r) || rows > r || total != Math.min(rows + k, r)) {
        return false
      }
      slots = Math.min(rows + k, r)
    }
    if (slots > pts.capacity) {
      return false
    }
    // The last m source rows are new; row j of them goes to slot (start + rows + k - m + j) mod r.
    const m = Math.min(k, total)
    const first = r == null ? rows : res.start + rows + k - m
    const segments: [number, number, number][] = []  // [slot, source row, count]
    for (let j = 0; j < m;) {
      const slot = r == null ? first + j : (first + j) % r
      const count = r == null ? m - j : Math.min(m - j, r - slot)
      segments.push([slot, total - m + j, count])
      j += count
    }
    const {model} = this
    const cats_ok = (codes: CategoryCodes | null) => codes != null && (model.categories != null || max_code(codes) < res.ncat)
    const writes = []
    for (const [slot, row, count] of segments) {
      const end = row + count
      const codes = pts.hasCats ? this.slice_codes(row, end) : null
      if (pts.hasCats && !cats_ok(codes)) {
        return false
      }
      writes.push(() => pts.write(
        slot,
        this.slice(model.x, row, end),
        this.slice(model.y, row, end),
        pts.hasValues && model.values != null ? this.slice(model.values, row, end) : null,
        codes,
        pts.timeUnit != null && model.time != null ? this.slice(model.time, row, end) : null,
      ))
    }
    for (const write of writes) {
      write()
    }
    if (r != null && rows + k >= r) {
      res.start = (res.start + rows + k) % r
      res.ring = r
    }
    res.rows = slots
    if (!this.server) {
      this.drop_aggregate()
    }
    this.stats.appends++
    this.stats.appended_rows += m
    return true
  }

  private slice(name: string, start: number, end: number): ArrayLike<number> {
    return rows(raw_column(this.model.source, name), start, end) as ArrayLike<number>
  }

  private slice_codes(start: number, end: number): CategoryCodes | null {
    const {category, categories} = this.model
    const col = category == null ? null : this.model.source.get_column(category)
    if (col == null) {
      return null
    }
    const part = rows(col, start, end)
    if (part.length > 0 && typeof part[0] == "string") {
      // Without names the codes would depend on the labels seen so far.
      return categories == null ? null : to_codes(part, categories)
    }
    return to_codes(part, null)
  }


  // The source of points_renderer, which this view fills with the rows in view, or null when
  // zoom-to-points is off. It cannot be this renderer's source: drawing a few rows of a large
  // source would cost Bokeh a pass over all of them on every change.
  private points_source(): ColumnDataSource | null {
    const {points_renderer, points_threshold, source} = this.model
    if (points_renderer == null || points_threshold <= 0) {
      return null
    }
    const target = points_renderer.data_source
    if (!(target instanceof ColumnDataSource) || target === source) {
      if (!this.points_warned) {
        this.points_warned = true
        console.warn("DatashaderRenderer: points_renderer needs a ColumnDataSource of its own")
      }
      return null
    }
    return target
  }

  // The rows to draw as markers when the view holds few enough, else null: those of a box
  // around the view (grown by POINTS_PADDING per side, less where that holds more than
  // points_threshold rows), so that zooming in and panning within it need no new rows. Once
  // markers are shown they stay until the view holds more than POINTS_HYSTERESIS times the
  // threshold, so a view at the boundary does not flip between the two.
  private visible_points(view: View): {rows: Int32Array, box: Region} | null {
    const threshold = this.model.points_threshold
    if (this.points_source() == null) {
      return null
    }
    const box = this.points_box
    if (this.points_mode && box != null && this.points_shown != null && this.points_fill_key != null && inside(view, box)) {
      return {rows: this.points_shown, box}
    }
    const x = this.column(this.model.x), y = this.column(this.model.y)
    const keep = this.time_filter()
    const limit = this.points_mode ? Math.floor(threshold*POINTS_HYSTERESIS) : threshold
    const t0 = performance.now()
    let found: {rows: Int32Array, box: Region} | null = null
    const rows = rows_in_view(x, y, view.xr, view.yr, limit, keep)
    if (rows != null) {
      found = {rows, box: [...view.xr, ...view.yr]}
      for (const pad of POINTS_PADDING) {
        // Skipped when the view's density says the box would hold too many rows.
        const grown = (1 + 2*pad)**2
        if (rows.length*grown > 2*threshold) {
          continue
        }
        const [x0, x1] = grow(view.xr, pad), [y0, y1] = grow(view.yr, pad)
        const padded = rows_in_view(x, y, [x0, x1], [y0, y1], threshold, keep)
        if (padded != null) {
          found = {rows: padded, box: [x0, x1, y0, y1]}
          break
        }
      }
    }
    this.stats.points_pass_ms = performance.now() - t0
    return found
  }

  // Whether a row's time is in time_window, for the markers, by the rule the aggregation uses
  // on the times floored to milliseconds; null without a window.
  private time_filter(): ((i: number) => boolean) | null {
    const {time, time_window} = this.model
    if (time == null || time_window == null) {
      return null
    }
    const t = this.time_column(time)
    const b = ds.windowBounds(time_window, "ms")
    if (b == null) {
      return () => false
    }
    const lo = Number(b[0]), hi = Number(b[1])
    return (i) => {
      const v = Math.floor(t[i])
      return v >= lo && v <= hi
    }
  }

  private show_points(rows: Int32Array, box: Region, view: View, size: [number, number], started: number): void {
    const target = this.points_source()!
    if (this.points_filled != null && this.points_filled !== target) {
      this.fill_points(this.points_filled, null)
    }
    if (!this.points_mode) {
      this.points_mode = true
      this.stats.points_switches++
      this.switch_t0 = started
    }
    const fill_key = JSON.stringify([target.id, this.selection_style_key()])
    const refill = !(this.points_filled === target && fill_key == this.points_fill_key && same_rows(this.points_shown, rows))
    // The selected positions among `rows`: a refill selects them anew, otherwise the markers
    // hold them (without the sentinel past the rows).
    const selected = refill ? this.points_selection(rows) :
      Array.from(target.selected.indices).filter((j) => j < rows.length)
    // For every view, not once per fill: the shown rows are kept while zooming inside their box,
    // and how much the markers overlap changes with the zoom.
    const density = this.points_density(rows, view, size, selected)
    if (refill) {
      this.points_shown = rows
      this.points_box = box
      this.points_fill_key = fill_key
      this.stats.points_rows = rows.length
      this.fill_points(target, rows, density?.colors ?? null, selected)
    }
    this.apply_points_density(target, density, refill)
  }

  // How the markers show the density the image showed (points_density.ts), for the view: an
  // alpha that fades them by how much they overlap in its dense parts, the alpha of the
  // selected markers' own overlap (at least that of all, so they stay emphasised), and for a
  // count aggregate a colour per marker, the one the image would have around it. Null when
  // neither is on.
  private points_density(rows: Int32Array, view: View, size: [number, number],
                         selected: ArrayLike<number> | null): PointsDensity | null {
    const renderer = this.model.points_renderer
    const gv = renderer != null ? this.plot_view.views.find_one(renderer) : null
    const {model} = this
    const stops = this.density_stops(gv)
    if (gv == null || (!model.points_density_alpha && stops == null)) {
      this.stats.points_alpha = this.stats.points_overlap = this.stats.points_density_ms = null
      return null
    }
    const t0 = performance.now()
    const {bbox} = this.plot_view.frame
    const {x_scale, y_scale} = this.coordinates
    const grid = {
      width: bbox.width, height: bbox.height, marker: marker_size(gv), xr: view.xr, yr: view.yr,
      log_x: x_scale instanceof LogScale, log_y: y_scale instanceof LogScale,
      pixels: stops != null ? size : undefined,
    }
    const x = this.column(model.x), y = this.column(model.y)
    const binned = bin_rows(x, y, rows, grid)
    let alpha: number | null = null, selected_alpha: number | null = null, k: number | null = null
    if (model.points_density_alpha) {
      k = overlap_of(binned)
      alpha = quantise_alpha(density_alpha(k))
      selected_alpha = selected == null || selected.length == 0 ? alpha :
        Math.max(alpha, quantise_alpha(density_alpha(overlap(x, y, rows, grid, selected).k)))
    }
    let colors: Uint32Array | null = null
    if (stops != null) {
      const how = model.how
      const levels = density_levels(binned, (agg) => ds.normalize(agg, how))
      const lut = this.density_lut(stops)
      colors = new Uint32Array(levels.length)
      for (let j = 0; j < levels.length; j++) {
        colors[j] = lut[levels[j]]
      }
    }
    this.stats.points_alpha = alpha
    this.stats.points_overlap = k
    this.stats.points_density_ms = performance.now() - t0
    return {alpha, selected_alpha, colors}
  }

  // The colormap stops the markers are coloured with by their local count, or null to keep the
  // glyph's colours: only for a count aggregate, and only while the glyph has one colour of its
  // own (the default one; a colour the user picked turns points_density_color off in Python).
  private density_stops(gv: GlyphRendererView | null): ArrayLike<ArrayLike<number>> | null {
    const {model} = this
    if (gv == null || !model.points_density_color || model.agg != "count") {
      return null
    }
    if (this.base_color(gv.model.glyph) == null) {
      return null
    }
    const {cmap} = model
    return typeof cmap == "string" ? ds.CMAPS[cmap] ?? null :
      cmap.length == 0 ? null : cmap.map((c) => color2rgba(c).slice(0, 3))
  }

  private density_lut(stops: ArrayLike<ArrayLike<number>>): Uint32Array {
    const key = JSON.stringify(Array.from(stops, (s) => Array.from(s)))
    if (this.lut_cache?.key != key) {
      this.lut_cache = {key, lut: colormap_lut(stops)}
    }
    return this.lut_cache.lut
  }

  // Sets what points_density found on the glyphs of points_renderer, silently, and updates only
  // their visuals: a change event would send the browser's values to the server and make Bokeh
  // set the glyphs' data again. The hover glyph keeps the user's alpha and colour. `filled` says
  // the colours came with new rows.
  private apply_points_density(target: ColumnDataSource, density: PointsDensity | null, filled: boolean): void {
    const renderer = this.model.points_renderer
    const gv = renderer != null ? this.plot_view.views.find_one(renderer) : null
    if (gv == null) {
      this.restore_points_density()
      return
    }
    const alpha = density?.alpha ?? null
    const selected_alpha = density?.selected_alpha ?? null
    let changed = false
    for (const [glyph, factor] of [
      [gv.glyph, alpha], [gv.nonselection_glyph, alpha], [gv.muted_glyph, alpha], [gv.selection_glyph, selected_alpha],
    ] as const) {
      changed = this.scale_alpha(glyph.model, factor) || changed
    }
    const colors = density?.colors ?? null
    if (colors != null && !filled) {
      changed = this.set_density_colors(target, colors) || changed
    }
    changed = this.swap_colors(gv, colors != null) || changed
    if (changed) {
      void gv.set_visuals().then(() => gv.request_paint())
    }
  }

  // Replaces the markers' colour column with `colors` (one per shown row) unless it holds them
  // already, without a change event, and says whether it did.
  private set_density_colors(target: ColumnDataSource, colors: Uint32Array): boolean {
    const n = target.get_length() ?? 0
    const current = target.get_column(DENSITY_COLOR) as ArrayLike<number> | null
    if (current != null && current.length == n && colors.every((c, j) => current[j] == c)) {
      return false
    }
    target.set(DENSITY_COLOR, color_column(colors, n))
    return true
  }

  // Points the colours of the glyphs of points_renderer that are the glyph's own colour at the
  // markers' colour column (`on`), or back to that colour, and says whether any changed. A
  // colour other than the column was set by the user (or Python) since, and becomes the user's.
  private swap_colors(gv: GlyphRendererView, on: boolean): boolean {
    const own = on ? this.base_color(gv.model.glyph) : null
    let changed = false
    for (const view of [gv.glyph, gv.nonselection_glyph, gv.muted_glyph, gv.selection_glyph]) {
      const glyph = view.model
      let bases = this.color_bases.get(glyph)
      const attrs: Dict<unknown> = {}
      for (const attr of COLOR_PROPS) {
        if (!(attr in glyph.properties)) {
          continue
        }
        const current = glyph.property(attr).get_value() as ColorValue | null
        const density = is_density_color(current)
        if (!density) {
          bases?.delete(attr)
        }
        const base = density ? bases?.get(attr) : current
        const want = own != null && base != null && same_color(base, own)
        if (want && !density) {
          bases ??= new Map()
          bases.set(attr, current!)
          this.color_bases.set(glyph, bases)
          attrs[attr] = {field: DENSITY_COLOR}
        } else if (!want && density && base !== undefined) {
          bases?.delete(attr)
          attrs[attr] = base
        }
      }
      if (bases != null && bases.size == 0) {
        this.color_bases.delete(glyph)
      }
      if (Object.keys(attrs).length > 0) {
        glyph.setv(attrs, {silent: true})
        changed = true
      }
    }
    return changed
  }

  // The single colour of `glyph`'s fill, the user's, or null for colours per marker.
  private base_color(glyph: Glyph): ColorValue | null {
    if (!("fill_color" in glyph.properties)) {
      return null
    }
    const current = glyph.property("fill_color").get_value() as ColorValue | null
    const base = is_density_color(current) ? this.color_bases.get(glyph)?.get("fill_color") ?? null : current
    return base != null && "value" in base && base.transform == null ? base : null
  }

  // Sets the fill and line alphas of `glyph` to the user's times `factor`, or back to the user's
  // with null, and says whether any changed. A numeric alpha other than the one set here last
  // was set by the user (or Python) since, and becomes the user's.
  private scale_alpha(glyph: Glyph, factor: number | null): boolean {
    let bases = this.alpha_bases.get(glyph)
    const attrs: Dict<number> = {}
    for (const attr of ALPHA_PROPS) {
      // A field, an expression or a transform is the user's alpha per marker: left alone.
      const current = spec_number(glyph, attr)
      if (current == null) {
        bases?.delete(attr)
        continue
      }
      let entry = bases?.get(attr)
      if (entry == null || entry.set != current) {
        entry = {base: current, set: current}
      }
      const want = factor == null ? entry.base : entry.base*factor
      if (want != current) {
        attrs[attr] = want
        entry.set = want
      }
      if (factor == null) {
        bases?.delete(attr)
      } else {
        bases ??= new Map()
        bases.set(attr, entry)
        this.alpha_bases.set(glyph, bases)
      }
    }
    if (bases != null && bases.size == 0) {
      this.alpha_bases.delete(glyph)
    }
    if (Object.keys(attrs).length == 0) {
      return false
    }
    glyph.setv(attrs, {silent: true})
    return true
  }

  // Gives the glyphs of points_renderer their user's colours back, without updating their
  // visuals, and says whether any changed.
  private restore_colors(): boolean {
    let changed = false
    for (const [glyph, bases] of this.color_bases) {
      const attrs: Dict<unknown> = {}
      for (const [attr, base] of bases) {
        if (is_density_color(glyph.property(attr).get_value() as ColorValue | null)) {
          attrs[attr] = base
        }
      }
      if (Object.keys(attrs).length > 0) {
        glyph.setv(attrs, {silent: true})
        changed = true
      }
    }
    this.color_bases.clear()
    return changed
  }

  // Gives the glyphs the density alpha and colour changed their user's alphas and colours back.
  private restore_points_density(): void {
    let changed = this.restore_colors()
    for (const glyph of [...this.alpha_bases.keys()]) {
      changed = this.scale_alpha(glyph, null) || changed
    }
    this.alpha_bases.clear()
    const renderer = this.model.points_renderer
    const gv = changed && renderer != null && !this.torn_down ? this.plot_view.views.find_one(renderer) : null
    if (gv != null) {
      void gv.set_visuals().then(() => gv.request_paint())
    }
  }

  // Back to the image once the frame that replaces the markers is ready (`started` is when its
  // paint began), or at once with null.
  private leave_points(started: number | null): void {
    if (this.points_filled != null) {
      this.fill_points(this.points_filled, null)
    }
    if (!this.points_mode) {
      return
    }
    this.points_mode = false
    this.points_shown = null
    this.points_box = null
    this.restore_points_density()
    this.stats.points_switches++
    this.stats.points_rows = 0
    this.switch_t0 = started
  }

  // Copies `rows` of every column of the source into `target`, with the selected ones as its
  // selection and `colors` as the density colours; null empties it. Not synced: the rows follow
  // the view, and Python has them.
  private fill_points(target: ColumnDataSource, rows: Int32Array | null, colors: Uint32Array | null = null,
                      selected: number[] | null = this.points_selection(rows)): void {
    const {source} = this.model
    // Bokeh draws an empty selection as no selection. When none of the markers is selected, one
    // more row with NaN coordinates, which is never drawn, is selected so that every marker is
    // drawn as not selected.
    const sentinel = rows != null && rows.length > 0 && selected != null && selected.length == 0
    let taken = rows ?? EMPTY_ROWS
    if (sentinel) {
      taken = new Int32Array(rows.length + 1)
      taken.set(rows)
      taken[rows.length] = rows[0]
    }
    const data: Dict<Arrayable<unknown>> = {}
    for (const name of source.columns()) {
      const col = source.get_column(name)
      if (col != null) {
        data[name] = take(col, taken)
      }
    }
    if (sentinel) {
      for (const name of [this.model.x, this.model.y]) {
        const col = data[name]
        if (col != null) {
          const coords = col instanceof Float64Array || col instanceof Float32Array ? col : Float64Array.from(col as ArrayLike<number>)
          coords[coords.length - 1] = NaN
          data[name] = coords
        }
      }
    }
    if (colors != null && rows != null) {
      data[DENSITY_COLOR] = color_column(colors, taken.length)
    } else {
      // Before the glyphs read the new data, which has no colour column (the data change
      // updates their visuals).
      this.restore_colors()
    }
    this.points_filled = rows == null ? null : target
    if (rows != null) {
      this.stats.points_fills++
    }
    target.setv({data}, {sync: false})
    target.selected.setv({indices: sentinel ? [rows.length] : selected ?? []}, {sync: false})
  }

  // The selection on the markers: their positions among `rows` of the selected rows, or null
  // without a selection to draw.
  private points_selection(rows: Int32Array | null): number[] | null {
    if (rows == null || !this.model.show_selection) {
      return null
    }
    // A box of the dataset's rows: the selection is over the dataset, found through row_column.
    const linked = this.model.highlight_predicates
    const ids = linked == null && this.model.aggregation == "server" ? this.dataset_rows() : null
    const sel = linked != null ? (linked.length == 0 ? null : this.row_mask?.mask) :
      ids != null || this.rows_resident ? this.decoded_selection() : null
    if (sel == null || (ids == null && sel.length != (this.model.source.get_length() ?? 0))) {
      return null
    }
    const indices: number[] = []
    for (let j = 0; j < rows.length; j++) {
      const row = ids != null ? ids[rows[j]] : rows[j]
      if (row < sel.length && sel.get(row)) {
        indices.push(j)
      }
    }
    return indices
  }

  // The row_column of the source: each row's position in the whole dataset, or null.
  dataset_rows(): ArrayLike<number> | null {
    const name = this.model.row_column
    const col = name != null ? this.model.source.get_column(name) : null
    return col != null && col.length == (this.model.source.get_length() ?? 0) ? col as ArrayLike<number> : null
  }

  // Client mode: the aggregate size for the view, its device pixels shrunk with their aspect
  // only as far as needed for `parts` aggregates to fit in max_client_bytes together (a shown
  // selection keeps three: all rows, selected and unselected) and, on WebGPU, for each to fit
  // in one storage buffer, whose limit is often far lower on mobile GPUs. Drawn scaled up, a
  // smaller aggregate costs resolution instead of failing.
  private async client_size(view: View, points: Points, parts: number): Promise<[number, number]> {
    let budget = Math.floor((this.model.max_client_bytes ?? default_client_bytes())/parts)
    if (points.backend == "webgpu") {
      this.gpu_limit ??= ds.gpuInfo().then((info) => info == null ? null : Math.min(info.maxStorageBufferBindingSize, info.maxBufferSize))
      const limit = await this.gpu_limit
      if (limit != null) {
        budget = Math.min(budget, limit)
      }
    }
    this.client_budget = Math.max(1, budget)
    this.stats.client_limit = budget
    return capped_frame_size(view.w, view.h, null, this.client_budget, client_bytes_per_pixel(this.local_agg(), points.ncat))
  }

  private client_canvas(view: View, [width, height]: [number, number]): ds.Canvas {
    // The size already fits max_client_bytes, which may be set above datashader-js's limit.
    const memoryLimit = Math.max(ds.DEFAULT_MEMORY_LIMIT, this.model.max_client_bytes ?? 0)
    const canvas = new ds.Canvas({width, height, xRange: view.xr, yRange: view.yr, backend: this.backend, memoryLimit})
    this.stats.client_size = [width, height]
    return canvas
  }

  // Not `render`, which DOMView already defines.
  private async ds_render(view: View, key: string): Promise<void> {
    this.busy = true
    const started = performance.now()
    const {model} = this
    try {
      // In server mode the aggregate is the one received last, for the view it was requested for.
      const points = this.server ? null : await this.ensure_points()
      const shown = points != null ? this.visible_points(view) : null
      const mask = points != null ? this.display_selection(points) : null
      // Reserve both layers up front, so the first brush never resizes the base.
      const parts = model.highlight_predicates != null ? 2 : mask != null ? 3 : 1
      const size = points != null ? await this.client_size(view, points, parts) : null
      const agg_key = this.local_agg_key(view, size)
      if (shown != null) {
        if (model.show_selection && model.highlight_predicates?.length) {
          await this.matching(model.highlight_predicates)
        }
        this.show_points(shown.rows, shown.box, view, size!, started)
        // The markers need no aggregate, and DatashaderHoverTool reads their rows instead.
        if (this.agg_key != agg_key) {
          this.drop_aggregate()
        }
        this.drop_sel_aggs()
        this.drop_handoff()
        this.last_key = key
        return
      }
      const t0 = performance.now()
      if (points != null && (this.aggregate == null || this.agg_key != agg_key)) {
        this.drop_aggregate()
        this.aggregate = await this.aggregate_points(points, view, size!)
        this.agg_key = agg_key
        this.stats.aggregations++
      }
      let aggregate = this.aggregate
      // A summary only shades with the shading it was asked for, and colour sums only with mix
      // and no positive color_baseline: the aggregate asked for after the change replaces them.
      const summary_shading = aggregate?.agg == "predominance" ? "predominance" : aggregate?.agg == "entropy_count" ? "entropy" : null
      const sums_unshadable = aggregate?.agg == "color_sum" &&
        (model.shading != "mix" || (model.color_baseline != null && model.color_baseline > 0))
      if (aggregate == null || sums_unshadable || (summary_shading != null && model.shading != summary_shading)) {
        return
      }
      const highlighting = model.show_selection && (model.highlight_predicates?.length ?? 0) > 0
      const highlight = highlighting ? await this.highlight(aggregate, points, view, size) : null
      if (!highlighting) {
        this.drop_legend()
      }
      if (this.server) {
        aggregate = await this.frame_on_gpu(aggregate) ?? aggregate
      }
      const sel_key = JSON.stringify([agg_key, this.selection_seq, model.selection_color, model.nonselection_color])
      if (mask == null) {
        this.drop_sel_aggs()
      } else if (this.sel_aggs?.key != sel_key) {
        this.drop_sel_aggs()
        // Colour sums of a layer drawn in one colour are summed with that colour.
        const layer_key = (color: Color | null) => color == null ? {} : {colorKey: this.uniform_key(points!.ncat, color)}
        const selected = await this.aggregate_points(points!, view, size!,
          {selection: mask, selectionMode: "selected", ...layer_key(model.selection_color)})
        const unselected = await this.aggregate_points(points!, view, size!,
          {selection: mask, selectionMode: "unselected", ...layer_key(model.nonselection_color)})
        this.sel_aggs = {key: sel_key, selected, unselected}
        this.stats.aggregations += 2
      }
      const t1 = performance.now()
      // A server's colour sums shade with the colours they were summed with, until the frame
      // asked for with a new color_key replaces them.
      const opts = this.server && aggregate.agg == "color_sum" ? {...this.shade_options(), colorKey: null} : this.shade_options()
      let bitmap: ImageBitmap
      if (highlighting) {
        // A new server base may arrive before its overlay. Draw only the dimmed layer until they match.
        bitmap = await this.shade_selection(highlight, aggregate, opts)
      } else if (this.sel_aggs != null) {
        const {selected, unselected} = this.sel_aggs
        for (const a of [selected, unselected]) {
          throw_if_lost(a)
        }
        bitmap = await this.shade_selection(selected, unselected, opts)
      } else if (aggregate.isGpu) {
        // A frame that was aggregated just before the loss landed after it.
        throw_if_lost(aggregate)
        // Shade straight onto a WebGPU canvas, then snapshot it: the next frame overwrites the
        // canvas, and the snapshot can be redrawn stretched while that frame is in flight.
        const target = this.gpu_canvas
        await ds.shadeToCanvas(aggregate, target, opts)
        bitmap = await createImageBitmap(target)
      } else {
        bitmap = await createImageBitmap(ds.shade(aggregate, opts))
      }
      this.stats.shades++
      if (!this.server) {
        this.drop_handoff()
      }
      const t2 = performance.now()
      this.stats.last_ms = {aggregate: t1 - t0, shade_and_snapshot: t2 - t1, total: t2 - t0}
      this.result?.bitmap.close()
      this.stats.frames++
      this.result = {bitmap, xr: aggregate.xRange, yr: aggregate.yRange, n: this.stats.frames}
      this.last_key = key
      this.leave_points(started)
      const wire_id = (aggregate as {wire?: {id: bigint}}).wire?.id
      if (this.server && wire_id != null && wire_id != NO_ID) {
        const pending = model.pending_curve
        if (pending != null && pending.id == Number(wire_id)) {
          model.pending_curve = null
          for (const source of pending.sources) {
            const data = Object.fromEntries(source.columns().map(name => [name, []]))
            source.setv({data}, {sync: false})
          }
        }
        this.server_frame_drawn(this.result, Number(wire_id))
      }
    } catch (error) {
      if (error instanceof ds.DeviceLostError) {
        // The repaint below renders again on a new device or the fallback backend.
        this.device_lost(error.generation)
      } else if (error instanceof ds.GpuValidationError) {
        this.gpu_failed(error)
      } else {
        console.error("DatashaderRenderer failed:", error)
        this.last_key = key
        // The markers belong to a view this frame left; the last image is drawn instead.
        this.leave_points(null)
      }
    } finally {
      this.busy = false
      this.request_paint()
      this.mark_finished()
      this.notify_finished_after_paint()
    }
  }

  override remove(): void {
    this.torn_down = true
    this.drop_tiles()
    this.histogram?.destroy()
    this.local_index.invalidate()
    this.cancel_queries()
    if (this.received_timer != null) {
      clearTimeout(this.received_timer)
    }
    this.drop_handoff()
    this.leave_points(null)
    this.stop_loss_listener?.()
    this.model.document?.remove_on_change(this._on_document_change)
    this.drop_aggregate()
    this.points?.destroy()
    this.result?.bitmap.close()
    this.overview?.bitmap.close()
    super.remove()
  }
}

const MAX_LOSSES = 3
// Bokeh's default marker size, for a glyph whose size is not a single number of pixels.
const DEFAULT_MARKER_SIZE = 4

function throw_if_lost(agg: Aggregate): void {
  const ctx = (agg.gpu as unknown as {ctx?: {lost: unknown, generation: number}} | null)?.ctx
  if (agg.isGpu && ctx?.lost != null) {
    throw new ds.DeviceLostError("destroyed", "aggregate from a lost device", ctx.generation)
  }
}

export function plot_datashader_renderers(plot_view: PlotView): DatashaderRenderer[] {
  return plot_view.model.renderers.filter((r): r is DatashaderRenderer => r instanceof DatashaderRenderer)
}

function raw_column(source: ColumnDataSource, name: string, prefix = "DatashaderRenderer"): Arrayable<unknown> {
  const col = source.get_column(name)
  if (col == null) {
    throw new Error(`${prefix}: the source has no column '${name}'`)
  }
  return col
}

export function float_column(source: ColumnDataSource, name: string, prefix = "DatashaderRenderer"): Float32Array | Float64Array {
  const col = raw_column(source, name, prefix)
  return col instanceof Float32Array || col instanceof Float64Array ? col : Float64Array.from(col as ArrayLike<number>)
}

export function category_column(col: ArrayLike<unknown>, names: string[] | null): {codes: CategoryCodes, ncat: number, names: string[] | null} {
  let given = names
  if (given == null && col.length > 0 && typeof col[0] == "string") {
    given = [...new Set(Array.from(col as ArrayLike<string>))].sort()
  }
  const codes = to_codes(col, given)
  const ncat = Math.max(given?.length ?? max_code(codes) + 1, 1)
  return {codes, ncat, names: given}
}

function is_density_color(spec: ColorValue | null): boolean {
  return spec != null && spec.field == DENSITY_COLOR
}

function same_color(a: ColorValue, b: ColorValue): boolean {
  return a.transform == null && b.transform == null && "value" in a && "value" in b &&
    JSON.stringify(a.value) == JSON.stringify(b.value)
}

// The packed colours `colors` as a column of `n` rows (a fill's never drawn sentinel row past
// them takes the first colour), in the form Bokeh reads without converting each colour.
function color_column(colors: Uint32Array, n: number): Arrayable<number> {
  const column = new Uint32Array(n)
  column.set(colors.subarray(0, n))
  if (n > colors.length && colors.length > 0) {
    column.fill(colors[0], colors.length)
  }
  return ndarray(column, {dtype: "uint32", shape: [n]})
}

// The number a glyph's property holds, or null for a field, an expression, a transform or none.
function spec_number(glyph: Glyph, attr: string): number | null {
  if (!(attr in glyph.properties)) {
    return null
  }
  const prop = glyph.property(attr)
  if (prop.is_unset) {
    return null
  }
  const value = prop.get_value() as {value?: unknown, transform?: unknown} | null
  return value != null && typeof value.value == "number" && value.transform == null ? value.value : null
}

// The markers' diameter in CSS pixels: the glyph's size, the largest of a size per marker, or
// Bokeh's default.
function marker_size(gv: GlyphRendererView): number {
  const size = spec_number(gv.model.glyph, "size")
  if (size != null) {
    return size
  }
  const max = (gv.glyph as {max_size?: number}).max_size
  return max != null && Number.isFinite(max) && max > 0 ? max : DEFAULT_MARKER_SIZE
}
const POINTS_HYSTERESIS = 1.25
// How far the box of rows drawn as markers reaches past each side of the view, as a share of
// the view's size: the first that holds at most points_threshold rows is used, else the view.
const POINTS_PADDING = [0.5, 0.25]
// How long a view rests at server_pixel_ratio before it is asked for at full resolution.
const REFINE_MS = 300
const STAGE_TRACE = 200

// The key of an aggregation's wire bytes per pixel: what decides them apart from the size and
// the data (reduction, values, categories, summary), and the frame header's codec byte.
function wire_key_of(base: string, codec: number): string {
  return `${base}/${codec}`
}

// Bytes per pixel of a server frame once decoded: a 4-byte plane per category of a full
// count_cat, per plane of colour sums or a summary, and one otherwise (datashader-js shades
// floats as f32).
function frame_bytes_per_pixel(agg: string, ncat: number, summary?: "predominance" | "entropy" | "color_sum"): number {
  if (summary == "color_sum") {
    return 4*4
  }
  if (summary == "predominance") {
    return 3*4
  }
  if (summary == "entropy") {
    return 2*4
  }
  return agg == "count_cat" ? Math.max(1, ncat)*4 : 4
}

// Default for max_client_bytes: well under datashader-js's hard limit, since the aggregate is
// one allocation next to the points and the page, and less on devices that report little memory
// (navigator.deviceMemory, Chromium only, in GB rounded and capped at 8).
const CLIENT_BYTES = 192*2**20
const CLIENT_BYTES_PER_GB = 24*2**20

function default_client_bytes(): number {
  const gb = (navigator as {deviceMemory?: number}).deviceMemory
  const bytes = gb != null && gb > 0 ? Math.min(CLIENT_BYTES, gb*CLIENT_BYTES_PER_GB) : CLIENT_BYTES
  return Math.min(bytes, ds.DEFAULT_MEMORY_LIMIT)
}

// Bytes per pixel of an aggregate made in the browser, the largest any backend holds: the four
// planes of colour sums, the working planes of a summary, ncat counters of a count_cat, plus a
// float for entropy and purity, and five words of a WebGPU sum or mean.
function client_bytes_per_pixel(agg: Reduction, ncat: number): number {
  if (agg == "color_sum") {
    return 4*4
  }
  if (agg == "predominance" || agg == "entropy_count") {
    return ds.SUMMARY_WORKING_WORDS[agg]*4
  }
  if (agg == "count_cat") {
    return Math.max(1, ncat)*4
  }
  if (agg == "entropy" || agg == "purity") {
    return (Math.max(1, ncat) + 1)*4
  }
  return agg == "sum" || agg == "mean" ? 5*4 : 4
}

// Whether a count_cat frame of ncat categories comes as colour sums: with at least
// min_categories categories. Below that, counts are smaller on the wire, which matters more than
// the larger frame sums would allow under max_bytes. DatashaderRenderer.uses_color_sums in Python
// is the same rule.
function uses_color_sums(ncat: number, min_categories: number | null): boolean {
  return min_categories != null && ncat >= 1 && ncat >= min_categories
}

// The largest size with the aspect of w x h whose pixels and bytes stay within the caps;
// DatashaderRenderer.capped_frame_size in Python is the same rule.
function capped_frame_size(w: number, h: number, max_pixels: number | null, max_bytes: number | null,
    bytes_per_pixel: number): [number, number] {
  let cap = Infinity
  if (max_pixels != null && max_pixels > 0) {
    cap = max_pixels
  }
  if (max_bytes != null && max_bytes > 0) {
    cap = Math.min(cap, Math.floor(max_bytes/bytes_per_pixel))
  }
  if (w*h <= cap) {
    return [w, h]
  }
  const scale = Math.sqrt(cap/(w*h))
  let cw = Math.max(1, Math.floor(w*scale)), ch = Math.max(1, Math.floor(h*scale))
  // Rounding in the square root can leave the product a pixel row or column over the cap.
  while (cw*ch > cap && Math.max(cw, ch) > 1) {
    if (cw >= ch) {
      cw--
    } else {
      ch--
    }
  }
  return [cw, ch]
}
const HOVER_TIMEOUT_MS = 1000
const NO_ID = 2n**64n - 1n
// Latest aggregate requests whose answers are still timed.
const TRANSFER_SAMPLES = 4
// Python is trusted to send selections of its own dataset, so the bound is the format's.
const MAX_SELECTION_ROWS = 2**32 - 1
const LOSS_WINDOW_MS = 10_000

const TYPED_ARRAYS = [Float32Array, Float64Array, Int8Array, Uint8Array, Int16Array, Uint16Array, Int32Array, Uint32Array]

// Rows [start, end) of a column without copying typed arrays. BokehJS's NDArray columns
// subclass the typed arrays with another constructor signature, so subarray() on them does
// not slice; the view is made with the plain typed array class instead.
function rows(col: Arrayable<unknown>, start: number, end: number): ArrayLike<unknown> {
  for (const Typed of TYPED_ARRAYS) {
    if (col instanceof Typed) {
      return new Typed(col.buffer as ArrayBuffer, col.byteOffset + start*Typed.BYTES_PER_ELEMENT, end - start)
    }
  }
  return Array.prototype.slice.call(col, start, end)
}

const INT32_MIN_BIG = -0x80000000n
const INT32_MAX_BIG = 0x7fffffffn

function to_int32_code(v: unknown): number {
  if (typeof v == "number") {
    const c = v | 0
    return c === v ? c : -1
  }
  if (typeof v == "bigint") {
    return v >= INT32_MIN_BIG && v <= INT32_MAX_BIG ? Number(v) : -1
  }
  return -1
}

// Integer codes for a category column: narrow int arrays as they are, labels through `names`
// (unknown ones get -1, which is not counted), wider numeric arrays normalized losslessly to
// int32 (out-of-range, non-integer or non-finite values get -1 before narrowing).
export function to_codes(col: ArrayLike<unknown>, names: string[] | null): CategoryCodes {
  if (is_narrow_int_array(col)) {
    return col
  }
  if (col.length > 0 && typeof col[0] == "string") {
    const index = new Map((names ?? []).map((name, i) => [name, i]))
    return Int32Array.from(col as ArrayLike<string>, (v) => index.get(v) ?? -1)
  }
  // Plain number lists, float arrays, Uint32Array and int64 (BigInt64Array/BigUint64Array) columns.
  const out = new Int32Array(col.length)
  for (let i = 0; i < col.length; i++) {
    out[i] = to_int32_code(col[i])
  }
  return out
}

export function max_code(codes: CategoryCodes): number {
  let hi = -1
  for (let i = 0; i < codes.length; i++) hi = Math.max(hi, codes[i])
  return hi
}

function is_narrow_int_array(a: unknown): a is CategoryCodes {
  return a instanceof Int8Array || a instanceof Uint8Array || a instanceof Uint8ClampedArray ||
    a instanceof Int16Array || a instanceof Uint16Array || a instanceof Int32Array
}

// Whether the view lies within region (x0, x1, y0, y1).
function inside(view: View, region: [number, number, number, number] | null): boolean {
  if (region == null) {
    return false
  }
  const [x0, x1, y0, y1] = region
  const {xr, yr} = view
  return Math.min(x0, x1) <= Math.min(...xr) && Math.max(...xr) <= Math.max(x0, x1) &&
    Math.min(y0, y1) <= Math.min(...yr) && Math.max(...yr) <= Math.max(y0, y1)
}

// The rows with x in xr and y in yr, in order, or null when there are more than `limit`. Stops
// at the first row over the limit, so a wide view costs little.
function rows_in_view(x: ArrayLike<number>, y: ArrayLike<number>, xr: [number, number], yr: [number, number],
    limit: number, keep: ((i: number) => boolean) | null = null): Int32Array | null {
  const x0 = Math.min(xr[0], xr[1]), x1 = Math.max(xr[0], xr[1])
  const y0 = Math.min(yr[0], yr[1]), y1 = Math.max(yr[0], yr[1])
  const out = new Int32Array(limit)
  let k = 0
  const n = Math.min(x.length, y.length)
  for (let i = 0; i < n; i++) {
    const xi = x[i], yi = y[i]
    if (xi >= x0 && xi <= x1 && yi >= y0 && yi <= y1 && (keep == null || keep(i))) {
      if (k == limit) {
        return null
      }
      out[k++] = i
    }
  }
  return out.slice(0, k)
}

const EMPTY_ROWS = new Int32Array(0)

function same_rows(a: Int32Array | null, b: Int32Array): boolean {
  if (a === b) {
    return true
  }
  if (a == null || a.length != b.length) {
    return false
  }
  for (let i = 0; i < a.length; i++) {
    if (a[i] != b[i]) {
      return false
    }
  }
  return true
}

// `rows` of a column, in plain typed arrays for typed columns (see rows()).
function take(col: Arrayable<unknown>, rows: Int32Array): Arrayable<unknown> {
  for (const Typed of TYPED_ARRAYS) {
    if (col instanceof Typed) {
      const out = new Typed(rows.length)
      for (let j = 0; j < rows.length; j++) {
        out[j] = col[rows[j]] as number
      }
      return out
    }
  }
  return Array.from(rows, (i) => col[i])
}

function grow([a, b]: [number, number], pad: number): [number, number] {
  const lo = Math.min(a, b), hi = Math.max(a, b), d = (hi - lo)*pad
  return [lo - d, hi + d]
}

function minmax(a: ArrayLike<unknown>): [number, number] {
  let lo = Infinity, hi = -Infinity
  for (let i = 0; i < a.length; i++) {
    const v = a[i] as number
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  return [lo, hi]
}

export namespace DatashaderRenderer {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Renderer.Props & {
    histogram: p.Property<boolean>
    bins: p.Property<number | null>
    bin_px: p.Property<number>
    normalize: p.Property<boolean>
    integer_x: p.Property<boolean | null>
    y_limits: p.Property<[number | null, number | null] | null>
    source: p.Property<ColumnDataSource>
    x: p.Property<string>
    y: p.Property<string>
    values: p.Property<string | null>
    category: p.Property<string | null>
    time: p.Property<string | null>
    time_window: p.Property<[number | null, number | null] | null>
    categories: p.Property<string[] | null>
    agg: p.Property<Reduction>
    how: p.Property<How>
    cmap: p.Property<string | Color[]>
    background: p.Property<Color | null>
    color_key: p.Property<Color[] | Dict<Color> | Map<string, Color> | null>
    alpha: p.Property<number>
    min_alpha: p.Property<number>
    color_baseline: p.Property<number | null>
    shading: p.Property<"mix" | "predominance" | "entropy">
    lightness: p.Property<[number, number]>
    spread: p.Property<number>
    shape: p.Property<"circle" | "square">
    dynspread: p.Property<boolean>
    threshold: p.Property<number>
    max_px: p.Property<number>
    backend: p.Property<string>
    active_backend: p.Property<string | null>
    aggregation: p.Property<"client" | "server">
    aggregate_request: p.Property<AggregateRequest | null>
    static_aggregate: p.Property<ArrayBuffer | null>
    aggregate_response: p.Property<ArrayBuffer | null>
    highlight_predicates: p.Property<Predicate[] | null>
    overlay_response: p.Property<ArrayBuffer | null>
    aggregate_timing: p.Property<Dict<unknown> | null>
    resident_region: p.Property<[number, number, number, number] | null>
    incoming_rows: p.Property<number | null>
    server_pixel_ratio: p.Property<number | null>
    max_server_pixels: p.Property<number | null>
    max_server_bytes: p.Property<number | null>
    server_move_transfer_ms: p.Property<number | null>
    server_rest_transfer_ms: p.Property<number | null>
    server_color_sum_categories: p.Property<number | null>
    server_codec: p.Property<"deflate" | "zstd">
    max_client_bytes: p.Property<number | null>
    data_bounds: p.Property<[number, number, number, number] | null>
    origin: p.Property<[number, number] | null>
    bandwidth_probe: p.Property<string | null>
    capabilities: p.Property<Dict<unknown> | null>
    received_rows: p.Property<number | null>
    transfer: p.Property<Dict<unknown> | null>
    selection_policy: p.Property<"mask" | "geometry">
    selection_geometry: p.Property<SelectionReport | null>
    geometry_clear_id: p.Property<number>
    selection: p.Property<ArrayBuffer | null>
    selection_id: p.Property<number>
    selection_request: p.Property<SelectionRequest | null>
    show_selection: p.Property<boolean>
    selection_color: p.Property<Color | null>
    nonselection_color: p.Property<Color | null>
    nonselection_alpha: p.Property<number>
    hover_request: p.Property<HoverRequest | CellRequest | null>
    hover_response: p.Property<unknown>
    hover_columns: p.Property<string[] | null>
    points_renderer: p.Property<GlyphRenderer | null>
    points_threshold: p.Property<number>
    points_density_alpha: p.Property<boolean>
    points_density_color: p.Property<boolean>
    row_column: p.Property<string | null>
    align_to_map: p.Property<boolean | "auto">
    tile_mode: p.Property<boolean>
    tile_size: p.Property<number | null>
    tile_server: p.Property<boolean>
    tile_request: p.Property<TileRequest | null>
    tile_response: p.Property<ArrayBuffer | null>
    tile_normalization: p.Property<unknown>
  }
}

export interface DatashaderRenderer extends DatashaderRenderer.Attrs {}

export class DatashaderRenderer extends Renderer {
  declare properties: DatashaderRenderer.Props
  declare __view_type__: DatashaderRendererView

  static override __module__ = "datashader_bokeh"

  constructor(attrs?: Partial<DatashaderRenderer.Attrs>) {
    super(attrs)
  }

  // Client-only handoff from downsampled lines to their first shaded frame.
  pending_curve: {id: number, sources: ColumnDataSource[]} | null = null

  // Reserve the id before a nearest-row lookup so another gesture (including clear) wins.
  geometry_id = 0

  report_geometry(geometry: SelectionReport["geometry"] | null, mode: SelectMode = "replace"): void {
    const id = ++this.geometry_id
    this.selection_geometry = geometry == null ? null : {id, geometry, mode}
  }

  select_category(category: string): void {
    if (this.selection_policy == "geometry" && this.category != null && (this.categories?.includes(category) ?? true)) {
      this.report_geometry({type: "legend", column: this.category, category})
    }
  }

  static {
    this.prototype.default_view = DatashaderRendererView

    this.define<DatashaderRenderer.Props>(({Bool, Str, Int, Float, List, Dict, Or, Nullable, Color, Ref, Enum, Any, Bytes, Tuple, Unknown}) => ({
      histogram:      [ Bool, false ],
      bins:           [ Nullable(Int), null ],
      bin_px:         [ Float, 4 ],
      normalize:      [ Bool, false ],
      integer_x:      [ Nullable(Bool), null ],
      y_limits:       [ Nullable(Tuple(Nullable(Float), Nullable(Float))), null ],
      source:         [ Ref(ColumnDataSource) ],
      x:              [ Str ],
      y:              [ Str ],
      values:         [ Nullable(Str), null ],
      category:       [ Nullable(Str), null ],
      time:           [ Nullable(Str), null ],
      time_window:    [ Nullable(Tuple(Nullable(Float), Nullable(Float))), null ],
      categories:     [ Nullable(List(Str)), null ],
      agg:            [ Enum("count", "sum", "mean", "min", "max", "count_cat", "entropy", "purity"), "count" ],
      how:            [ Enum("linear", "log", "cbrt", "eq_hist"), "eq_hist" ],
      cmap:           [ Or(Str, List(Color)), "viridis" ],
      background:     [ Nullable(Color), null ],
      color_key:      [ Nullable(Or(List(Color), Dict(Color))), null ],
      alpha:          [ Int, 255 ],
      min_alpha:      [ Int, 40 ],
      color_baseline: [ Nullable(Float), null ],
      shading:        [ Enum("mix", "predominance", "entropy"), "mix" ],
      lightness:      [ Tuple(Float, Float), [0.35, 0.9] ],
      spread:         [ Int, 0 ],
      shape:          [ Enum("circle", "square"), "circle" ],
      dynspread:      [ Bool, true ],
      threshold:      [ Float, 0.5 ],
      max_px:         [ Int, 3 ],
      backend:        [ Str, "auto" ],
      active_backend: [ Nullable(Str), null ],
      aggregation:    [ Enum("client", "server"), "client" ],
      aggregate_request:  [ Nullable(Any), null ],
      static_aggregate: [ Nullable(Bytes), null ],
      aggregate_response: [ Nullable(Bytes), null ],
      highlight_predicates: [ Nullable(List(Any)), null ],
      overlay_response: [ Nullable(Bytes), null ],
      aggregate_timing:   [ Nullable(Dict(Unknown)), null ],
      resident_region: [ Nullable(Tuple(Float, Float, Float, Float)), null ],
      incoming_rows:   [ Nullable(Int), null ],
      server_pixel_ratio: [ Nullable(Float), null ],
      max_server_pixels: [ Nullable(Int), 4_000_000 ],
      max_server_bytes: [ Nullable(Int), 64*2**20 ],
      server_move_transfer_ms: [ Nullable(Float), 150 ],
      server_rest_transfer_ms: [ Nullable(Float), 1000 ],
      server_color_sum_categories: [ Nullable(Int), 8 ],
      server_codec: [ Enum("deflate", "zstd"), "deflate" ],
      max_client_bytes: [ Nullable(Int), null ],
      data_bounds:    [ Nullable(Tuple(Float, Float, Float, Float)), null ],
      origin:         [ Nullable(Tuple(Float, Float)), null ],
      bandwidth_probe: [ Nullable(Str), null ],
      capabilities:   [ Nullable(Dict(Unknown)), null ],
      received_rows:  [ Nullable(Int), null ],
      transfer:       [ Nullable(Dict(Unknown)), null ],
      selection_policy: [ Enum("mask", "geometry"), "mask" ],
      selection_geometry: [ Nullable(Any), null ],
      geometry_clear_id: [ Int, 0 ],
      selection:      [ Nullable(Bytes), null ],
      selection_id:   [ Int, -1 ],
      selection_request: [ Nullable(Any), null ],
      show_selection: [ Bool, true ],
      selection_color: [ Nullable(Color), null ],
      nonselection_color: [ Nullable(Color), null ],
      nonselection_alpha: [ Float, 0.2 ],
      hover_request:  [ Nullable(Any), null ],
      hover_response: [ Nullable(Any), null ],
      hover_columns:  [ Nullable(List(Str)), null ],
      points_renderer: [ Nullable(Ref(GlyphRenderer)), null ],
      points_threshold: [ Int, 0 ],
      points_density_alpha: [ Bool, true ],
      points_density_color: [ Bool, true ],
      row_column:     [ Nullable(Str), null ],
      align_to_map:   [ Or(Bool, Enum("auto")), "auto" ],
      tile_mode:      [ Bool, false ],
      tile_size:      [ Nullable(Int), null ],
      tile_server:    [ Bool, false ],
      tile_request:   [ Nullable(Any), null ],
      tile_response:  [ Nullable(Bytes), null ],
      tile_normalization: [ Nullable(Any), null ],
    }))

    this.override<DatashaderRenderer.Props>({level: "glyph"})
  }
}
