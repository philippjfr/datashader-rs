import * as ds from "datashader-js"
import type {Aggregate, How, Points, Reduction} from "datashader-js"

import {Renderer, RendererView} from "@bokehjs/models/renderers/renderer"
import {ColumnDataSource} from "@bokehjs/models/sources/column_data_source"
import {auto_ranged} from "@bokehjs/models/ranges/data_range1d"
import type {Context2d} from "@bokehjs/core/util/canvas"
import type {Color, Rect} from "@bokehjs/core/types"
import {color2hexrgb} from "@bokehjs/core/util/color"
import type * as p from "@bokehjs/core/properties"

type View = {xr: [number, number], yr: [number, number], w: number, h: number, dpr: number}
type Frame = {bitmap: ImageBitmap, xr: [number, number], yr: [number, number], n: number}

export type RenderStats = {
  uploads: number
  aggregations: number
  shades: number
  frames: number
  // The frame count of the last frame drawn onto Bokeh's canvas.
  drawn: number
  last_ms: {aggregate?: number, shade_and_snapshot?: number, total?: number}
}

export class DatashaderRendererView extends RendererView implements Record<typeof auto_ranged, true> {
  declare model: DatashaderRenderer

  readonly [auto_ranged] = true

  // Counters read by the tests.
  readonly stats: RenderStats = {uploads: 0, aggregations: 0, shades: 0, frames: 0, drawn: 0, last_ms: {}}

  busy = false
  private gpu = false
  private readonly gpu_canvas = document.createElement("canvas")
  private points: Points | null = null
  private data_dirty = true
  private result: Frame | null = null
  private last_key: string | null = null
  private _bounds: Rect | null = null

  override connect_signals(): void {
    super.connect_signals()
    const {properties: pr} = this.model
    this.connect_source(this.model.source)
    this.connect(pr.source.change, () => {
      this.connect_source(this.model.source)
      this.data_changed()
    })
    for (const prop of [pr.x, pr.y, pr.values, pr.agg, pr.backend]) {
      this.connect(prop.change, () => this.data_changed())
    }
    for (const prop of [pr.how, pr.cmap, pr.background]) {
      this.connect(prop.change, () => {
        this.last_key = null
        this.request_paint()
      })
    }
  }

  private _source: ColumnDataSource | null = null
  private readonly _on_data = () => this.data_changed()

  private connect_source(source: ColumnDataSource): void {
    const old = this._source
    if (old != null) {
      this.disconnect(old.change, this._on_data)
      this.disconnect(old.streaming, this._on_data)
      this.disconnect(old.patching, this._on_data)
    }
    this._source = source
    this.connect(source.change, this._on_data)
    this.connect(source.streaming, this._on_data)
    this.connect(source.patching, this._on_data)
  }

  private data_changed(): void {
    this.data_dirty = true
    this._bounds = null
    this.last_key = null
    this.request_paint()
  }

  bounds(): Rect {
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
    const col = this.model.source.get_column(name)
    if (col == null) {
      throw new Error(`DatashaderRenderer: the source has no column '${name}'`)
    }
    return col instanceof Float32Array || col instanceof Float64Array ? col : Float64Array.from(col as ArrayLike<number>)
  }

  private get background(): string | null {
    const {background} = this.model
    return background == null ? null : color2hexrgb(background)
  }

  protected _paint(ctx: Context2d): void {
    const {frame} = this.plot_view
    const {bbox, x_range, y_range, x_scale, y_scale} = frame
    const dpr = this.canvas.pixel_ratio
    const view: View = {
      xr: [x_range.start, x_range.end],
      yr: [y_range.start, y_range.end],
      w: Math.max(1, Math.round(bbox.width*dpr)),
      h: Math.max(1, Math.round(bbox.height*dpr)),
      dpr,
    }

    // Draw the last frame stretched to the current range, so panning never flashes.
    const r = this.result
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

    const {how, cmap, agg} = this.model
    const key = JSON.stringify([view, how, cmap, this.background, agg])
    if (key == this.last_key && !this.data_dirty) {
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

  // Not `render`, which DOMView already defines.
  private async ds_render(view: View, key: string): Promise<void> {
    this.busy = true
    const {model} = this
    try {
      if (this.data_dirty || this.points == null) {
        this.points?.destroy()
        this.points = null
        this.data_dirty = false
        const values = model.values != null ? this.column(model.values) : null
        this.points = await ds.upload(this.column(model.x), this.column(model.y), values, {backend: model.backend})
        this.stats.uploads++
        this.gpu = this.points.backend == "webgpu"
        if (model.active_backend != this.points.backend) {
          model.active_backend = this.points.backend
        }
      }
      const t0 = performance.now()
      const canvas = new ds.Canvas({width: view.w, height: view.h, xRange: view.xr, yRange: view.yr, backend: model.backend})
      const aggregate: Aggregate = await canvas.points(this.points, null, {agg: model.agg, keepOnGpu: this.gpu})
      this.stats.aggregations++
      const t1 = performance.now()
      const opts = {cmap: model.cmap, how: model.how, background: this.background}
      let bitmap: ImageBitmap
      if (aggregate.isGpu) {
        // Shade straight onto a WebGPU canvas, then snapshot it: the next frame overwrites the
        // canvas, and the snapshot can be redrawn stretched while that frame is in flight.
        await ds.shadeToCanvas(aggregate, this.gpu_canvas, opts)
        bitmap = await createImageBitmap(this.gpu_canvas)
        aggregate.destroy()
      } else {
        bitmap = await createImageBitmap(ds.shade(aggregate, opts))
      }
      this.stats.shades++
      const t2 = performance.now()
      this.stats.last_ms = {aggregate: t1 - t0, shade_and_snapshot: t2 - t1, total: t2 - t0}
      this.result?.bitmap.close()
      this.stats.frames++
      this.result = {bitmap, xr: view.xr, yr: view.yr, n: this.stats.frames}
      this.last_key = key
    } catch (error) {
      console.error("DatashaderRenderer failed:", error)
      this.last_key = key
    } finally {
      this.busy = false
      this.request_paint()
      this.mark_finished()
      this.notify_finished_after_paint()
    }
  }

  override remove(): void {
    this.points?.destroy()
    this.result?.bitmap.close()
    super.remove()
  }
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
    source: p.Property<ColumnDataSource>
    x: p.Property<string>
    y: p.Property<string>
    values: p.Property<string | null>
    agg: p.Property<Reduction>
    how: p.Property<How>
    cmap: p.Property<string>
    background: p.Property<Color | null>
    backend: p.Property<string>
    active_backend: p.Property<string | null>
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

  static {
    this.prototype.default_view = DatashaderRendererView

    this.define<DatashaderRenderer.Props>(({Str, Nullable, Color, Ref, Enum}) => ({
      source:         [ Ref(ColumnDataSource) ],
      x:              [ Str ],
      y:              [ Str ],
      values:         [ Nullable(Str), null ],
      agg:            [ Enum("count", "sum", "mean", "min", "max"), "count" ],
      how:            [ Enum("linear", "log", "cbrt", "eq_hist"), "eq_hist" ],
      cmap:           [ Str, "viridis" ],
      background:     [ Nullable(Color), null ],
      backend:        [ Str, "auto" ],
      active_backend: [ Nullable(Str), null ],
    }))

    this.override<DatashaderRenderer.Props>({level: "image"})
  }
}
