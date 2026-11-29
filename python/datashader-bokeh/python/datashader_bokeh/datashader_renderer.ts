// @ts-nocheck
import {Renderer, RendererView} from "@bokehjs/models/renderers/renderer"
import {ColumnDataSource} from "@bokehjs/models/sources/column_data_source"

// Where datashader.js is loaded from, in order: the model's module_url, window.DATASHADER_JS_URL,
// then /datashader.js on the page's origin (what the static demo.html serves).
const DEFAULT_URL = "/datashader.js"

const ds_promises = new Map<string, Promise<any>>()
function load_ds(module_url: string | null): Promise<any> {
  const url = new URL(module_url ?? (globalThis as any).DATASHADER_JS_URL ?? DEFAULT_URL, document.baseURI).href
  let p = ds_promises.get(url)
  if (p == null) {
    // Bokeh's module wrapper rewrites import(); a Function body is left alone.
    p = new Function("u", "return import(u)")(url) as Promise<any>
    ds_promises.set(url, p)
  }
  return p
}

export class DatashaderRendererView extends RendererView {
  declare model: DatashaderRenderer

  // Counters exposed for tests (window-visible via view.stats).
  stats: any = {uploads: 0, aggregations: 0, shades: 0, frames: 0, last_ms: {}}

  private ds: any = null
  private gpu = false
  private gpu_canvas: HTMLCanvasElement = document.createElement("canvas")
  private points: any = null
  private data_dirty = true
  private busy = false
  private pending = false
  private result: any = null // {bitmap, xr, yr, w, h, dpr}
  private last_key: string | null = null
  private agg_key: string | null = null
  private agg: any = null
  private backend: string = (globalThis as any).DATASHADER_BACKEND ?? "auto"

  override connect_signals(): void {
    super.connect_signals()
    const {source} = this.model
    const dirty = () => { this.data_dirty = true; this.points_stale(); this.request_paint() }
    this.connect(source.change, dirty)
    this.connect(source.streaming, dirty)
    this.connect(source.patching, dirty)
    const style = () => { this.last_key = null; this.request_paint() }
    const {properties: pr} = this.model
    for (const n of ["x", "y", "values", "agg", "how", "cmap", "background"]) {
      this.connect(pr[n].change, n == "x" || n == "y" || n == "values" || n == "agg" ? dirty : style)
    }
  }

  private points_stale(): void {
    this.agg_key = null
    this.last_key = null
  }

  override async lazy_initialize(): Promise<void> {
    await super.lazy_initialize()
    this.ds = await load_ds(this.model.module_url)
  }

  bounds() {
    const {source, x, y} = this.model
    const xs = source.get_column(x)
    const ys = source.get_column(y)
    const [x0, x1] = minmax(xs)
    const [y0, y1] = minmax(ys)
    return {x0, x1, y0, y1}
  }

  log_bounds() {
    return this.bounds()
  }

  private column(name: string): Float32Array | Float64Array {
    const col = this.model.source.get_column(name)
    if (col == null) throw new Error(`datashader renderer: no column '${name}'`)
    return col instanceof Float32Array || col instanceof Float64Array ? col : Float64Array.from(col)
  }

  protected _paint(ctx: any): void {
    const {frame} = this.plot_view
    const bbox = frame.bbox
    const xr = frame.x_range
    const yr = frame.y_range
    const dpr = this.canvas.pixel_ratio
    const w = Math.max(1, Math.round(bbox.width*dpr))
    const h = Math.max(1, Math.round(bbox.height*dpr))
    const view = {xr: [xr.start, xr.end], yr: [yr.start, yr.end], w, h, dpr}

    // Draw whatever frame we have, stretched to the current range, so panning never flashes.
    const r = this.result
    if (r != null) {
      const sx = frame.x_scale, sy = frame.y_scale
      const l = sx.compute(r.xr[0]), rr = sx.compute(r.xr[1])
      const b = sy.compute(r.yr[0]), t = sy.compute(r.yr[1])
      ctx.save()
      ctx.imageSmoothingEnabled = false
      // Blit in whole device pixels: Bokeh's ctx is scaled by the pixel ratio and shifted by
      // half a pixel for crisp lines, either of which would resample a 1:1 image.
      ctx.setTransform(1, 0, 0, 1, 0, 0)
      const d0 = Math.round(Math.min(l, rr)*dpr), d1 = Math.round(Math.max(l, rr)*dpr)
      const e0 = Math.round(Math.min(b, t)*dpr), e1 = Math.round(Math.max(b, t)*dpr)
      ctx.drawImage(r.bitmap, d0, e0, d1 - d0, e1 - e0)
      ctx.restore()
    }

    const key = JSON.stringify([view, this.model.how, this.model.cmap, this.model.background, this.model.agg])
    if (this.ds == null || key == this.last_key && !this.data_dirty) {
      this.mark_finished()
      return
    }
    if (this.busy) {
      this.pending = true
      this._defer_finish()
      return
    }
    this._defer_finish()
    void this.ds_render(view, key)
  }

  // Hold has_finished() back until the in-flight frame has landed.
  private _defer_finish(): void {
    this._has_finished = false
  }

  private async ds_render(view: any, key: string): Promise<void> {
    this.busy = true
    try {
      const ds = this.ds
      const {model} = this
      if (this.data_dirty || this.points == null) {
        this.points?.destroy?.()
        const vals = model.values != null ? this.column(model.values) : null
        this.points = await ds.upload(this.column(model.x), this.column(model.y), vals, {backend: this.backend})
        this.data_dirty = false
        this.stats.uploads++
        this.gpu = this.points.backend !== "cpu"
        const name = this.gpu ? "webgpu" : "cpu"
        if (model.backend !== name) model.backend = name
      }
      const t0 = performance.now()
      const canvas = new ds.Canvas({width: view.w, height: view.h, xRange: view.xr, yRange: view.yr, backend: this.backend})
      const agg = await canvas.points(this.points, null, {agg: model.agg, keepOnGpu: this.gpu})
      this.stats.aggregations++
      const t1 = performance.now()
      let bitmap: ImageBitmap
      if (this.gpu) {
        // Shade straight onto a WebGPU canvas, then snapshot it: the next frame overwrites the
        // canvas, and the snapshot can be redrawn stretched while that frame is in flight.
        await ds.shadeToCanvas(agg, this.gpu_canvas, {cmap: model.cmap, how: model.how, background: model.background})
        bitmap = await createImageBitmap(this.gpu_canvas)
        agg.destroy()
      } else {
        const img = ds.shade(agg, {cmap: model.cmap, how: model.how, background: model.background})
        bitmap = await createImageBitmap(img)
      }
      this.stats.shades++
      const t2 = performance.now()
      this.stats.last_ms = {aggregate: t1 - t0, shade_and_snapshot: t2 - t1, total: t2 - t0}
      this.result?.bitmap?.close?.()
      this.result = {bitmap, xr: view.xr, yr: view.yr, w: view.w, h: view.h, dpr: view.dpr}
      this.last_key = key
      this.stats.frames++
    } catch (e) {
      console.error("datashader renderer failed:", e)
      this.last_key = key
    } finally {
      this.busy = false
      this.pending = false
      // Always repaint: either to draw the new frame or to start the next (latest range wins).
      this.request_paint()
      this.mark_finished()
      this.notify_finished_after_paint()
    }
  }
}

function minmax(a: ArrayLike<number>): [number, number] {
  let lo = Infinity, hi = -Infinity
  for (let i = 0; i < a.length; i++) {
    const v = a[i]
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  return [lo, hi]
}

export class DatashaderRenderer extends Renderer {
  declare properties: any
  declare __view_type__: DatashaderRendererView
  constructor(attrs?: any) { super(attrs) }
  static {
    this.prototype.default_view = DatashaderRendererView
    this.define(({Str, Nullable, Color, Ref}: any) => ({
      source:     [ Ref(ColumnDataSource) ],
      x:          [ Str ],
      y:          [ Str ],
      values:     [ Nullable(Str), null ],
      agg:        [ Str, "count" ],
      how:        [ Str, "eq_hist" ],
      cmap:       [ Str, "viridis" ],
      background: [ Nullable(Color), null ],
      module_url: [ Nullable(Str), null ],
      backend:    [ Nullable(Str), null ],
    }))
    this.override({level: "image"})
  }
}
