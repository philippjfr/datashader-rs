import {Renderer, RendererView} from "@bokehjs/models/renderers/renderer"
import {ColumnDataSource} from "@bokehjs/models/sources/column_data_source"
import type {Data} from "@bokehjs/core/types"
import type * as p from "@bokehjs/core/properties"

import {stale_response} from "./histogram"

// Same debounce interval as DatashaderRenderer's server path (points and histograms).
const REQUEST_DEBOUNCE_MS = 50
// Hard cap matching datashader_bokeh.renderer.MAX_REQUEST_PX.
const MAX_REQUEST_PX = 16384

export type DownsampleAlgorithm = "lttb" | "minmax" | "m4" | "minmax-lttb"

export type DownsampleRequest = {
  id: number
  x_range: [number, number]
  n_out: number
  algorithm: string
  minmax_ratio: number
}

export type DownsampleResponse = {
  id: number
  data: Data
}

export type CurveStats = {
  requests: number
  responses: number
  stale: number
  last_ms: number | null
}

export class DatashaderCurveView extends RendererView {
  declare model: DatashaderCurve

  readonly stats: CurveStats = {requests: 0, responses: 0, stale: 0, last_ms: null}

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
    const x_range = this.x_range()
    this.connect(x_range.change, () => this.on_view_change())
    const opts_changed = () => {
      // Any in-flight response was for the previous algorithm or point budget.
      this.min_response_id = this.next_request_id
      this.request_key = null
      this.on_view_change()
    }
    this.connect(pr.algorithm.change, opts_changed)
    this.connect(pr.n_out.change, opts_changed)
    this.connect(pr.minmax_ratio.change, opts_changed)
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

  private x_range() {
    const {frame} = this.plot_view
    return frame.x_ranges.get(this.model.x_range_name) ?? frame.x_range
  }

  private current_view(): {x_range: [number, number], n_out: number} | null {
    const xr = this.x_range()
    const start = xr.start
    const end = xr.end
    if (!(Number.isFinite(start) && Number.isFinite(end) && start != end)) {
      return null
    }
    const lo = Math.min(start, end)
    const hi = Math.max(start, end)
    const width = Math.round(this.plot_view.frame.bbox.width)
    if (!(width > 0)) {
      return null
    }
    const target = this.model.n_out ?? width
    const n_out = Math.min(MAX_REQUEST_PX, Math.max(2, Math.round(target)))
    return {x_range: [lo, hi], n_out}
  }

  private on_view_change(): void {
    if (this.torn_down || !this.model.server) {
      return
    }
    const view = this.current_view()
    if (view == null) {
      return
    }
    const {algorithm, minmax_ratio} = this.model
    const key = `${view.x_range[0]}:${view.x_range[1]}:${view.n_out}:${algorithm}:${minmax_ratio}`
    if (key == this.request_key) {
      return
    }
    this.request_key = key
    this._has_finished = false
    this.schedule_request({
      x_range: view.x_range,
      n_out: view.n_out,
      algorithm,
      minmax_ratio,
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
    const push = resp.id < 0
    const id = push ? this.received_id : resp.id
    if (stale_response(id, this.received_id, this.min_response_id, push)) {
      this.stats.stale++
      return
    }
    this.received_id = id
    this.stats.responses++
    const t0 = push ? undefined : this.sent.get(id)
    if (t0 !== undefined) {
      this.stats.last_ms = performance.now() - t0
      this.sent.delete(id)
    }
    this.model.source.data = resp.data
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
    server: p.Property<boolean>
    algorithm: p.Property<string>
    n_out: p.Property<number | null>
    minmax_ratio: p.Property<number>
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
    this.define<DatashaderCurve.Props>(({Any, Bool, Int, Nullable, Ref, Str}) => ({
      source: [Ref(ColumnDataSource), () => new ColumnDataSource()],
      server: [Bool, true],
      algorithm: [Str, "lttb"],
      n_out: [Nullable(Int), null],
      minmax_ratio: [Int, 4],
      downsample_request: [Nullable(Any), null],
      downsample_response: [Nullable(Any), null],
    }))
  }
}
