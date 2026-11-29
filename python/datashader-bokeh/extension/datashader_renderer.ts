import * as ds from "datashader-js"
import type {Aggregate, How, Points, Reduction, ShadeOptions} from "datashader-js"

import {Renderer, RendererView} from "@bokehjs/models/renderers/renderer"
import {ColumnDataSource} from "@bokehjs/models/sources/column_data_source"
import {auto_ranged} from "@bokehjs/models/ranges/data_range1d"
import type {Context2d} from "@bokehjs/core/util/canvas"
import type {Color, Dict, Rect} from "@bokehjs/core/types"
import {color2hexrgb} from "@bokehjs/core/util/color"
import type * as p from "@bokehjs/core/properties"

type View = {xr: [number, number], yr: [number, number], w: number, h: number, dpr: number}
type Frame = {bitmap: ImageBitmap, xr: [number, number], yr: [number, number], n: number}
type CategoryCodes = Int8Array | Uint8Array | Int16Array | Uint16Array | Int32Array | Uint32Array

export type RenderStats = {
  uploads: number
  aggregations: number
  // GPU device losses this view recovered from.
  device_losses: number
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
  readonly stats: RenderStats = {uploads: 0, aggregations: 0, device_losses: 0, shades: 0, frames: 0, drawn: 0, last_ms: {}}

  busy = false
  private gpu = false
  // datashader-js configures a canvas for the first device that shades onto it, so a new
  // device (after a loss) gets a new canvas.
  private gpu_canvas = document.createElement("canvas")
  private gpu_canvas_ctx: unknown = null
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
  // The last aggregate is kept so that style changes re-shade it without aggregating again.
  private aggregate: Aggregate | null = null
  private agg_key: string | null = null
  private result: Frame | null = null
  private last_key: string | null = null
  private _bounds: Rect | null = null

  override connect_signals(): void {
    super.connect_signals()
    this.stop_loss_listener = ds.onDeviceLost((_info, ctx) => {
      this.device_lost((ctx as {generation?: number}).generation ?? null)
    })
    const {properties: pr} = this.model
    this.connect_source(this.model.source)
    this.connect(pr.source.change, () => {
      this.connect_source(this.model.source)
      this.data_changed()
    })
    for (const prop of [pr.x, pr.y, pr.values, pr.category, pr.categories, pr.backend]) {
      this.connect(prop.change, () => this.data_changed())
    }
    // agg only needs a new upload when the resident points lack its column.
    this.connect(pr.agg.change, () => {
      const pts = this.points
      const {agg} = this.model
      if (pts != null && (agg == "count_cat" ? !pts.hasCats : agg != "count" && !pts.hasValues)) {
        this.data_changed()
      } else {
        this.request_paint()
      }
    })
    for (const prop of [pr.how, pr.cmap, pr.background, pr.color_key, pr.alpha, pr.min_alpha, pr.color_baseline,
                        pr.spread, pr.shape, pr.dynspread, pr.threshold, pr.max_px]) {
      this.connect(prop.change, () => this.request_paint())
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

  // Integer codes and the number of categories. Python sends codes; string columns (from a
  // JS-side change or a stream of names) are mapped through `categories`.
  private category_codes(): {codes: CategoryCodes, ncat: number} {
    const {category, categories} = this.model
    const col = category == null ? null : this.model.source.get_column(category)
    if (col == null) {
      throw new Error(`DatashaderRenderer: the source has no category column '${category}'`)
    }
    let codes: CategoryCodes
    if (is_int_array(col)) {
      codes = col
    } else if (col.length > 0 && typeof col[0] == "string") {
      const names = categories ?? [...new Set(Array.from(col as ArrayLike<string>))].sort()
      const index = new Map(names.map((name, i) => [name, i]))
      codes = Int32Array.from(col as ArrayLike<string>, (v) => index.get(v) ?? -1)
    } else {
      // Plain number lists, float arrays and int64 (BigInt64Array) columns.
      codes = Int32Array.from(col as ArrayLike<number | bigint>, (v) => {
        const k = Number(v)
        return Number.isFinite(k) ? k : -1
      })
    }
    let ncat = categories?.length ?? 0
    if (ncat == 0) {
      for (let i = 0; i < codes.length; i++) ncat = Math.max(ncat, codes[i] + 1)
    }
    return {codes, ncat: Math.max(ncat, 1)}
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
      cmap: model.cmap,
      how: model.how,
      background: this.background,
      colorKey,
      categoryNames: model.categories,
      alpha: model.alpha,
      minAlpha: model.min_alpha,
      colorBaseline: model.color_baseline,
      spread: this.spread_spec(),
    }
  }

  private spread_spec(): ShadeOptions["spread"] {
    const {spread, shape, dynspread, threshold, max_px} = this.model
    if (dynspread) {
      return {mode: "dynspread", threshold, maxPx: max_px, shape}
    }
    return spread > 0 ? {mode: "spread", px: spread, shape} : null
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

    const key = JSON.stringify([view, this.model.agg, this.shade_options()])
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
    this.aggregate = null
    this.agg_key = null
    this.gpu = false
    this.data_changed()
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
    this.aggregate?.destroy()
    this.aggregate = null
    this.agg_key = null
  }

  private async ensure_points(): Promise<Points> {
    const {model} = this
    if (this.fallback_pending) {
      this.fallback_pending = false
      this.fallback = await ds.fallbackBackend()
    }
    if (this.data_dirty || this.points == null || this.on_lost_device()) {
      this.drop_aggregate()
      this.points?.destroy()
      this.points = null
      this.data_dirty = false
      const values = model.values != null ? this.column(model.values) : null
      const cats = model.category != null ? this.category_codes() : null
      this.points = await ds.upload(this.column(model.x), this.column(model.y), values, {
        backend: this.backend,
        categories: cats?.codes ?? null,
        ncat: cats?.ncat ?? 0,
      })
      this.stats.uploads++
      this.gpu = this.points.backend == "webgpu"
      if (model.active_backend != this.points.backend) {
        model.active_backend = this.points.backend
      }
    }
    return this.points
  }

  // Not `render`, which DOMView already defines.
  private async ds_render(view: View, key: string): Promise<void> {
    this.busy = true
    const {model} = this
    try {
      const points = await this.ensure_points()
      const t0 = performance.now()
      const agg_key = JSON.stringify([view, model.agg])
      if (this.aggregate == null || this.agg_key != agg_key) {
        this.drop_aggregate()
        const canvas = new ds.Canvas({width: view.w, height: view.h, xRange: view.xr, yRange: view.yr, backend: this.backend})
        this.aggregate = await canvas.points(points, null, {agg: model.agg, keepOnGpu: this.gpu})
        this.agg_key = agg_key
        this.stats.aggregations++
      }
      const aggregate = this.aggregate
      const t1 = performance.now()
      const opts = this.shade_options()
      let bitmap: ImageBitmap
      if (aggregate.isGpu) {
        const {ctx} = aggregate.gpu as unknown as {ctx: {lost: unknown, generation: number}}
        if (ctx.lost != null) {
          // A frame that was aggregated just before the loss landed after it.
          throw new ds.DeviceLostError("destroyed", "aggregate from a lost device", ctx.generation)
        }
        if (ctx !== this.gpu_canvas_ctx) {
          this.gpu_canvas = document.createElement("canvas")
          this.gpu_canvas_ctx = ctx
        }
        // Shade straight onto a WebGPU canvas, then snapshot it: the next frame overwrites the
        // canvas, and the snapshot can be redrawn stretched while that frame is in flight.
        const target = this.gpu_canvas
        await ds.shadeToCanvas(aggregate, target, opts)
        bitmap = await createImageBitmap(target)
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
      if (error instanceof ds.DeviceLostError) {
        // The repaint below renders again on a new device or the fallback backend.
        this.device_lost(error.generation)
      } else {
        console.error("DatashaderRenderer failed:", error)
        this.last_key = key
      }
    } finally {
      this.busy = false
      this.request_paint()
      this.mark_finished()
      this.notify_finished_after_paint()
    }
  }

  override remove(): void {
    this.stop_loss_listener?.()
    this.drop_aggregate()
    this.points?.destroy()
    this.result?.bitmap.close()
    super.remove()
  }
}

const MAX_LOSSES = 3
const LOSS_WINDOW_MS = 10_000

function is_int_array(a: unknown): a is CategoryCodes {
  return a instanceof Int8Array || a instanceof Uint8Array || a instanceof Int16Array ||
    a instanceof Uint16Array || a instanceof Int32Array || a instanceof Uint32Array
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
    category: p.Property<string | null>
    categories: p.Property<string[] | null>
    agg: p.Property<Reduction>
    how: p.Property<How>
    cmap: p.Property<string>
    background: p.Property<Color | null>
    color_key: p.Property<Color[] | Dict<Color> | Map<string, Color> | null>
    alpha: p.Property<number>
    min_alpha: p.Property<number>
    color_baseline: p.Property<number | null>
    spread: p.Property<number>
    shape: p.Property<"circle" | "square">
    dynspread: p.Property<boolean>
    threshold: p.Property<number>
    max_px: p.Property<number>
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

    this.define<DatashaderRenderer.Props>(({Bool, Str, Int, Float, List, Dict, Or, Nullable, Color, Ref, Enum}) => ({
      source:         [ Ref(ColumnDataSource) ],
      x:              [ Str ],
      y:              [ Str ],
      values:         [ Nullable(Str), null ],
      category:       [ Nullable(Str), null ],
      categories:     [ Nullable(List(Str)), null ],
      agg:            [ Enum("count", "sum", "mean", "min", "max", "count_cat"), "count" ],
      how:            [ Enum("linear", "log", "cbrt", "eq_hist"), "eq_hist" ],
      cmap:           [ Str, "viridis" ],
      background:     [ Nullable(Color), null ],
      color_key:      [ Nullable(Or(List(Color), Dict(Color))), null ],
      alpha:          [ Int, 255 ],
      min_alpha:      [ Int, 40 ],
      color_baseline: [ Nullable(Float), null ],
      spread:         [ Int, 0 ],
      shape:          [ Enum("circle", "square"), "circle" ],
      dynspread:      [ Bool, false ],
      threshold:      [ Float, 0.5 ],
      max_px:         [ Int, 3 ],
      backend:        [ Str, "auto" ],
      active_backend: [ Nullable(Str), null ],
    }))

    this.override<DatashaderRenderer.Props>({level: "image"})
  }
}
