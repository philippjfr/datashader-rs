import {Renderer, RendererView} from "@bokehjs/models/renderers/renderer"
import {ColumnDataSource} from "@bokehjs/models/sources/column_data_source"
import type {Data} from "@bokehjs/core/types"
import type * as p from "@bokehjs/core/properties"

import {DatashaderRenderer} from "./datashader_renderer"
import {MAX_REQUEST_PX, REQUEST_DEBOUNCE_MS, stale_response} from "./histogram"

export type DownsampleRequest = {
  id: number
  x_range: [number, number]
  y_range?: [number, number]
  width?: number
  height?: number
  extent_px?: number
  dense?: boolean
  n_out: number
  algorithm: string
  minmax_ratio: number
  generation: number
}

export type DownsampleResponse = {
  id: number
  data: Data | Data[] | ArrayBuffer
  generation?: number
}

export type CurveStats = {
  requests: number
  responses: number
  stale: number
  last_ms: number | null
  last_response_id: number
}

export class DatashaderCurveView extends RendererView {
  declare model: DatashaderCurve

  readonly stats: CurveStats = {requests: 0, responses: 0, stale: 0, last_ms: null, last_response_id: -1}

  private request_timer: ReturnType<typeof setTimeout> | null = null
  private request_key: string | null = null
  private next_request_id = 0
  private received_id = -1
  private min_response_id = 0
  private readonly sent = new Map<number, number>()
  private torn_down = false

  override connect_signals(): void {
    super.connect_signals()
    const {properties: pr} = this.model
    const {frame} = this.plot_view
    const x_range = frame.x_ranges.get(this.model.x_range_name) ?? frame.x_range
    const y_range = frame.y_ranges.get(this.model.y_range_name) ?? frame.y_range
    this.connect(x_range.change, () => this.on_view_change())
    this.connect(y_range.change, () => this.on_view_change())
    const opts_changed = () => {
      // Any in-flight response was for the previous algorithm, point budget, axis or data generation.
      this.min_response_id = this.next_request_id
      this.request_key = null
      this.on_view_change()
    }
    this.connect(pr.algorithm.change, opts_changed)
    this.connect(pr.n_out.change, opts_changed)
    this.connect(pr.minmax_ratio.change, opts_changed)
    this.connect(pr.invert_axes.change, opts_changed)
    this.connect(pr.generation.change, opts_changed)
    this.connect(pr.downsample_response.change, () => this.on_response())
  }

  override remove(): void {
    this.torn_down = true
    this.cancel_request()
    super.remove()
  }

  protected _paint(): void {
    this.on_view_change()
  }

  private current_view(): Pick<DownsampleRequest, "x_range" | "y_range" | "width" | "height" | "extent_px" | "n_out"> | null {
    const {frame} = this.plot_view
    const {x_source, y_source} = this.coordinates
    const [r, other] = this.model.invert_axes ? [y_source, x_source] : [x_source, y_source]
    const start = r.start
    const end = r.end
    if (!(Number.isFinite(start) && Number.isFinite(end) && start != end)) {
      return null
    }
    const lo = Math.min(start, end)
    const hi = Math.max(start, end)
    const extent_px = Math.min(
      MAX_REQUEST_PX,
      Math.round(this.model.invert_axes ? this.plot_view.frame.bbox.height : this.plot_view.frame.bbox.width),
    )
    if (!(extent_px > 0)) {
      return null
    }
    const target = this.model.n_out ?? extent_px
    const n_out = Math.min(MAX_REQUEST_PX, Math.max(2, Math.round(target)))
    if (this.model.aggregate_renderer == null) {
      return {x_range: [lo, hi], n_out}
    }
    const {start: a, end: b} = other
    const dpr = this.canvas.pixel_ratio
    const width = Math.min(MAX_REQUEST_PX, Math.max(1, Math.round(frame.bbox.width * dpr)))
    const height = Math.min(MAX_REQUEST_PX, Math.max(1, Math.round(frame.bbox.height * dpr)))
    if (!Number.isFinite(a) || !Number.isFinite(b) || a == b || frame.bbox.width <= 0 || frame.bbox.height <= 0) {
      return null
    }
    return {x_range: [lo, hi], y_range: [Math.min(a, b), Math.max(a, b)], width, height, extent_px, n_out}
  }

  private on_view_change(): void {
    if (this.torn_down || !this.model.server) {
      return
    }
    const view = this.current_view()
    if (view == null) {
      return
    }
    const {algorithm, minmax_ratio, generation, invert_axes} = this.model
    const key = JSON.stringify([view, algorithm, minmax_ratio, generation, invert_axes])
    if (key == this.request_key) {
      return
    }
    // Invalidate any in-flight response for the previous viewport immediately, before the
    // debounce timer fires, so a late reply cannot overwrite or blank the new viewport.
    this.min_response_id = this.next_request_id
    this.request_key = key
    this._has_finished = false
    this.schedule_request({
      ...view,
      algorithm,
      minmax_ratio,
      generation,
    }, key)
  }

  private schedule_request(request: Omit<DownsampleRequest, "id">, key: string): void {
    this.cancel_request()
    this.request_timer = setTimeout(() => {
      this.request_timer = null
      if (this.torn_down || !this.model.server || this.request_key != key) {
        return
      }
      const id = this.next_request_id++
      this.stats.requests++
      this.sent.set(id, performance.now())
      if (this.sent.size > 64) {
        for (const old of this.sent.keys()) {
          if (old < id - 32) this.sent.delete(old)
          else break
        }
      }
      const grid = this.model.aggregate_renderer
      if (grid != null) request.dense = grid.visible
      this.model.downsample_request = {id, ...request}
    }, REQUEST_DEBOUNCE_MS)
  }

  private cancel_request(): void {
    if (this.request_timer != null) {
      clearTimeout(this.request_timer)
      this.request_timer = null
    }
  }

  private on_response(): void {
    const resp = this.model.downsample_response
    if (resp == null || this.torn_down) {
      return
    }
    if (resp.generation != null && resp.generation !== this.model.generation) {
      this.stats.stale++
      return
    }
    const push = resp.id < 0
    const id = push ? this.received_id : resp.id
    if (stale_response(id, this.received_id, this.min_response_id, push)) {
      this.stats.stale++
      return
    }
    this.received_id = id
    this.stats.responses++
    this.stats.last_response_id = id
    const t0 = push ? undefined : this.sent.get(id)
    if (t0 !== undefined) {
      this.stats.last_ms = performance.now() - t0
      this.sent.delete(id)
    }
    const {source, extra_sources, aggregate_renderer: grid} = this.model
    const sources = [source, ...extra_sources]
    if (resp.data instanceof ArrayBuffer) {
      if (grid == null) return
      // Keep the lines until the renderer has decoded and shaded their replacement.
      if (!grid.visible || grid.pending_curve != null) {
        grid.pending_curve = {id, sources}
      } else {
        for (const s of sources) {
          if ((s.get_length() ?? 0) > 0) {
            const data = Object.fromEntries(s.columns().map(name => [name, []]))
            s.setv({data}, {sync: false})
          }
        }
      }
      grid.setv({static_aggregate: resp.data, visible: true}, {sync: false})
    } else {
      if (grid != null) {
        grid.pending_curve = null
        grid.setv({visible: false}, {sync: false})
      }
      const lines = Array.isArray(resp.data) ? resp.data : [resp.data]
      sources.forEach((s, i) => s.setv({data: lines[i]}, {sync: false}))
    }
    if (this.request_timer == null && id >= this.next_request_id - 1) {
      this._has_finished = true
      this.notify_finished()
    }
  }
}

export namespace DatashaderCurve {
  export type Attrs = p.AttrsOf<Props>

  export type Props = Renderer.Props & {
    source: p.Property<ColumnDataSource>
    extra_sources: p.Property<ColumnDataSource[]>
    aggregate_renderer: p.Property<DatashaderRenderer | null>
    server: p.Property<boolean>
    algorithm: p.Property<string>
    n_out: p.Property<number | null>
    minmax_ratio: p.Property<number>
    invert_axes: p.Property<boolean>
    generation: p.Property<number>
    downsample_request: p.Property<DownsampleRequest | null>
    downsample_response: p.Property<DownsampleResponse | null>
  }
}

export interface DatashaderCurve extends DatashaderCurve.Attrs {}

export class DatashaderCurve extends Renderer {
  declare properties: DatashaderCurve.Props
  declare __view_type__: DatashaderCurveView

  static override __module__ = "datashader_bokeh"

  constructor(attrs?: Partial<DatashaderCurve.Attrs>) {
    super(attrs)
  }

  static {
    this.prototype.default_view = DatashaderCurveView
    this.define<DatashaderCurve.Props>(({Any, Bool, Int, List, Nullable, Ref, Str}) => ({
      source: [Ref(ColumnDataSource), () => new ColumnDataSource()],
      extra_sources: [List(Ref(ColumnDataSource)), []],
      aggregate_renderer: [Nullable(Ref(DatashaderRenderer)), null],
      server: [Bool, true],
      algorithm: [Str, "lttb"],
      n_out: [Nullable(Int), null],
      minmax_ratio: [Int, 4],
      invert_axes: [Bool, false],
      generation: [Int, 0],
      downsample_request: [Nullable(Any), null],
      downsample_response: [Nullable(Any), null],
    }))
  }
}
