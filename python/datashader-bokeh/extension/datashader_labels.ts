import * as ds from "@holoviz/datashader-js"
import type {LabelAnchor, Points} from "@holoviz/datashader-js"

import {Renderer, RendererView} from "@bokehjs/models/renderers/renderer"
import type {ColumnDataSource} from "@bokehjs/models/sources/column_data_source"
import type {Context2d} from "@bokehjs/core/util/canvas"
import type {Color} from "@bokehjs/core/types"
import {color2css} from "@bokehjs/core/util/color"
import type * as p from "@bokehjs/core/properties"

import {DatashaderRenderer, max_code, to_codes} from "./datashader_renderer"
import type {CategoryCodes, DatashaderRendererView} from "./datashader_renderer"

// A placed label: its anchor in data coordinates and its box relative to the anchor in CSS
// pixels, so it follows pans and zooms until the next layout replaces it.
type Label = {
  text: string
  color: string
  level: number
  category: number
  ax: number
  ay: number
  dx: number
  dy: number
  width: number
  height: number
  offset: number
  size: number
}

type Column = {codes: CategoryCodes, ncat: number, names: string[]}

// The server's anchors for a label_request (DatashaderLabels.on_label_request in Python).
type LabelResponse = {
  id: number
  error?: boolean
  level: number[]
  category: number[]
  x: number[]
  y: number[]
  count: number[]
  cells: number[]
  previous: number[]
  parents: number[] | null
}

export type LabelStats = {
  layouts: number
  errors: number
  grid: [number, number]
  source?: "client" | "server"
  last_ms: {grid?: number, anchors?: number, place?: number, total?: number}
}

// Shortest time between two layouts while the view keeps changing.
const THROTTLE_MS = 80
// Longest wait for the server's anchors before the layout gives up; the next paint asks again.
const SERVER_TIMEOUT_MS = 15000
// Consecutive retries for the same view after a transient layout error before waiting for a change.
const MAX_RETRIES = 3

export class DatashaderLabelsView extends RendererView {
  declare model: DatashaderLabels

  readonly label_stats: LabelStats = {layouts: 0, errors: 0, grid: [0, 0], last_ms: {}}

  private labels: Label[] = []
  private previous: LabelAnchor[] = []
  private previous_offsets = new Map<number, number>()
  // Points uploaded for a label column that the DatashaderRenderer's resident points lack.
  private readonly own = new Map<string, {backend: string, points: Points}>()
  private parents: {key: string, value: Int32Array} | null = null
  private data_version = 0
  // Bumped by changes that alter the server's anchors: the label columns, the renderer's data
  // and a refreshed answer. The rows of a box streaming into the source do not.
  private server_version = 0
  private next_request_id = 0
  private pending: {id: number, resolve: (r: LabelResponse) => void, reject: (e: Error) => void,
                    timer: ReturnType<typeof setTimeout>} | null = null
  private last_server_id: number | null = null
  // Bumped by changes to the colours, which are resolved per layout.
  private color_version = 0
  private wanted: string | null = null
  private laid_out: string | null = null
  private running = false
  private timer: ReturnType<typeof setTimeout> | null = null
  private retry: ReturnType<typeof setTimeout> | null = null
  private failed: {key: string, count: number} | null = null
  private last_run = 0
  private readonly measure = document.createElement("canvas").getContext("2d")!

  override connect_signals(): void {
    super.connect_signals()
    const {properties: pr} = this.model
    this.connect_points(this.model.points)
    this.connect(pr.points.change, () => {
      this.connect_points(this.model.points)
      this.color_version++
      this._on_props()
    })
    for (const prop of [pr.by, pr.fine_by, pr.categories, pr.fine_categories, pr.server_labels]) {
      this.connect(prop.change, this._on_props)
    }
    this.connect(pr.label_response.change, () => this.on_label_response())
    for (const prop of [pr.font_size, pr.min_font_size, pr.font_weight, pr.font_family, pr.max_labels, pr.cell_size, pr.smooth,
                        pr.threshold, pr.min_share, pr.min_count, pr.min_purity, pr.fine_coverage, pr.gap,
                        pr.halo_color, pr.halo_width, pr.leader_lines]) {
      this.connect(prop.change, () => this.request_paint())
    }
    for (const prop of [pr.text_color, pr.category_colors]) {
      this.connect(prop.change, this._on_color)
    }
  }

  private _points: DatashaderRenderer | null = null
  private _source: ColumnDataSource | null = null
  private readonly _on_data = () => {
    this.drop_own()
    this.data_version++
    this.request_paint()
  }
  private readonly _on_props = () => {
    this.server_version++
    this._on_data()
  }
  private readonly _on_points_source = () => {
    this.connect_source(this.model.points.source)
    this._on_props()
  }
  private readonly _on_color = () => {
    this.color_version++
    this.request_paint()
  }

  private connect_points(points: DatashaderRenderer): void {
    const old = this._points
    if (old != null) {
      this.disconnect(old.properties.source.change, this._on_points_source)
      for (const prop of [old.properties.x, old.properties.y, old.properties.category,
                          old.properties.categories, old.properties.aggregation]) {
        this.disconnect(prop.change, this._on_props)
      }
      this.disconnect(old.properties.color_key.change, this._on_color)
    }
    this._points = points
    this.connect_source(points.source)
    this.connect(points.properties.source.change, this._on_points_source)
    for (const prop of [points.properties.x, points.properties.y, points.properties.category,
                        points.properties.categories, points.properties.aggregation]) {
      this.connect(prop.change, this._on_props)
    }
    this.connect(points.properties.color_key.change, this._on_color)
  }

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

  // The renderer view of `points`, which holds the resident points.
  private get points_view(): DatashaderRendererView | null {
    return this.plot_view.views.find_one(this.model.points) as DatashaderRendererView | null
  }

  // Fonts are in CSS pixels: Bokeh scales the canvas by the device pixel ratio, so text stays
  // the same size on screen at any zoom and is drawn at the device's resolution.
  private font(size: number): string {
    const {font_weight, font_family} = this.model
    return `${font_weight} ${size}px ${font_family}`
  }

  // From min_font_size for the label with the fewest visible points to font_size for the one
  // with the most, by the square root of the share, so area follows the count.
  private sizes(counts: number[]): number[] {
    const {font_size, min_font_size} = this.model
    const lo = Math.min(min_font_size ?? font_size, font_size)
    const top = Math.max(...counts, 1)
    return counts.map((c) => Math.round(2*(lo + (font_size - lo)*Math.sqrt(c/top)))/2)
  }

  protected _paint(ctx: Context2d): void {
    this.draw(ctx)
    const {bbox, x_range, y_range} = this.plot_view.frame
    const m = this.model
    const server = this.points_view?.label_points() == "server"
    this.wanted = JSON.stringify([
      x_range.start, x_range.end, y_range.start, y_range.end, bbox.width, bbox.height,
      server ? `server:${this.server_version}` : this.data_version,
      m.font_size, m.min_font_size, m.font_weight, m.font_family, m.max_labels, m.cell_size, m.smooth,
      m.threshold, m.min_share, m.min_count, m.min_purity, m.fine_coverage, m.gap,
      m.points.agg, m.points.aggregation, this.color_version,
    ])
    if (this.wanted != this.laid_out && !this.running && this.timer == null) {
      if (this.retry != null && this.failed != null && this.failed.key != this.wanted) {
        clearTimeout(this.retry)
        this.retry = null
        this.failed = null
      }
      if (this.retry == null) {
        const wait = Math.max(0, this.last_run + THROTTLE_MS - performance.now())
        this.timer = setTimeout(() => {
          this.timer = null
          void this.lay_out()
        }, wait)
      }
    }
  }

  override has_finished(): boolean {
    return super.has_finished() && !this.running && this.timer == null && this.retry == null &&
      this.wanted == this.laid_out
  }

  private draw(ctx: Context2d): void {
    const {bbox, x_scale, y_scale} = this.plot_view.frame
    if (this.labels.length == 0) {
      return
    }
    const {model} = this
    ctx.save()
    ctx.beginPath()
    ctx.rect(bbox.left, bbox.top, bbox.width, bbox.height)
    ctx.clip()
    ctx.textAlign = "center"
    ctx.textBaseline = "middle"
    ctx.lineJoin = "round"
    const halo = this.halo_color()
    for (const l of this.labels) {
      const ax = x_scale.compute(l.ax), ay = y_scale.compute(l.ay)
      const cx = ax + l.dx, cy = ay + l.dy
      if (l.offset != 0 && model.leader_lines) {
        // To the nearest point of the box.
        const tx = Math.min(Math.max(ax, cx - l.width/2), cx + l.width/2)
        const ty = Math.min(Math.max(ay, cy - l.height/2), cy + l.height/2)
        ctx.strokeStyle = halo
        ctx.lineWidth = 3
        ctx.beginPath()
        ctx.moveTo(ax, ay)
        ctx.lineTo(tx, ty)
        ctx.stroke()
        ctx.strokeStyle = l.color
        ctx.lineWidth = 1
        ctx.stroke()
        ctx.fillStyle = l.color
        ctx.beginPath()
        ctx.arc(ax, ay, 2, 0, 2*Math.PI)
        ctx.fill()
      }
      ctx.font = this.font(l.size)
      if (model.halo_width > 0) {
        ctx.strokeStyle = halo
        ctx.lineWidth = 2*model.halo_width
        ctx.strokeText(l.text, cx, cy)
      }
      ctx.fillStyle = l.color
      ctx.fillText(l.text, cx, cy)
    }
    ctx.restore()
  }

  private halo_color(): string {
    const {halo_color} = this.model
    const fill = halo_color ?? this.model.points.background ?? this.plot_view.model.background_fill_color ?? "white"
    return color2css(fill)
  }

  // The labels in canvas CSS pixels as drawn now, for tests.
  placed_labels(): {text: string, level: number, category: number, x: number, y: number, width: number, height: number,
                    offset: number, size: number}[] {
    const {x_scale, y_scale} = this.plot_view.frame
    return this.labels.map((l) => ({
      text: l.text, level: l.level, category: l.category, offset: l.offset, width: l.width, height: l.height, size: l.size,
      x: x_scale.compute(l.ax) + l.dx, y: y_scale.compute(l.ay) + l.dy,
    }))
  }

  private async lay_out(): Promise<void> {
    let key = this.wanted
    let errored = false
    this.running = true
    const t0 = performance.now()
    try {
      const rv = this.points_view
      const resident = rv == null ? "pending" : rv.label_points()
      if (resident == "pending") {
        // Laid out once the renderer has uploaded the points.
        key = null
        this.retry = setTimeout(() => {
          this.retry = null
          this.request_paint()
        }, THROTTLE_MS)
        return
      }
      const by = this.model.by ?? this.model.points.category
      if (rv == null || by == null || (resident == "server" && !this.model.server_labels)) {
        this.set_labels([], [])
        return
      }
      const {frame} = this.plot_view
      const {bbox, x_range, y_range} = frame
      const cell = Math.max(1, this.model.cell_size)
      const gw = Math.max(1, Math.round(bbox.width/cell)), gh = Math.max(1, Math.round(bbox.height/cell))
      let anchors: LabelAnchor[]
      let parents: Int32Array | ArrayLike<number> | null
      let names: string[], fine_names: string[]
      let current: () => boolean
      let t1: number
      if (resident == "server") {
        const version = this.server_version
        const res = await this.server_anchors(gw, gh, [x_range.start, x_range.end], [y_range.start, y_range.end])
        t1 = performance.now()
        anchors = res.level.map((level, i) => ({
          level, category: res.category[i], x: res.x[i], y: res.y[i], count: res.count[i], cells: res.cells[i],
          previous: res.previous[i],
        }))
        parents = res.parents
        const ncat = (level: number) => Math.max(0, ...anchors.filter((a) => a.level == level).map((a) => a.category + 1))
        names = this.names(by, this.model.categories, ncat(0))
        fine_names = this.model.fine_by == null ? [] : this.names(this.model.fine_by, this.model.fine_categories, ncat(1))
        current = () => version == this.server_version
      } else {
        const local = await this.client_anchors(resident, by, gw, gh)
        if (local == null) {
          return
        }
        t1 = local.t1
        ;({anchors, parents} = local)
        names = local.coarse.names
        fine_names = local.fine?.names ?? []
        current = local.current
      }
      const t2 = performance.now()

      const {model} = this
      const colors = this.label_colors(rv, by, names.length)
      const pad = 2
      const texts = anchors.map((a) => (a.level == 0 ? names : fine_names)[a.category] ?? String(a.category))
      const sizes = this.sizes(anchors.map((a) => a.count))
      const boxes = anchors.map((a, i) => {
        this.measure.font = this.font(sizes[i])
        return {
          x: frame.x_scale.compute(a.x) - bbox.left,
          y: frame.y_scale.compute(a.y) - bbox.top,
          width: this.measure.measureText(texts[i]).width + 2*pad,
          height: sizes[i]*1.2 + pad,
          previousOffset: a.previous >= 0 ? this.previous_offsets.get(a.previous) ?? null : null,
        }
      })
      const placed = await ds.placeLabels(boxes, {width: bbox.width, height: bbox.height, gap: model.gap,
                                                  maxLabels: model.max_labels})
      const labels = placed.map(({index, offset, x, y}) => {
        const a = anchors[index], b = boxes[index]
        const color = a.level == 0 ? colors[a.category] : colors[parents?.[a.category] ?? -1] ?? null
        return {
          text: texts[index], color: color ?? color2css(model.text_color), level: a.level, category: a.category,
          ax: a.x, ay: a.y, dx: x - b.x, dy: y - b.y, width: b.width, height: b.height, offset, size: sizes[index],
        }
      })
      if (!current()) {
        // The data changed during the layout; the next one starts from the new data.
        return
      }
      this.previous_offsets = new Map(placed.map((p) => [p.index, p.offset]))
      this.set_labels(labels, anchors)
      const t3 = performance.now()
      this.label_stats.grid = [gw, gh]
      this.label_stats.source = resident == "server" ? "server" : "client"
      this.label_stats.last_ms = {grid: t1 - t0, anchors: t2 - t1, place: t3 - t2, total: t3 - t0}
    } catch (error) {
      // Points destroyed by a new upload mid-layout, a lost device or no answer from the
      // server: retry a few times for the same view, then wait for a view or data change.
      errored = true
      this.label_stats.errors++
      console.warn("DatashaderLabels: layout failed:", error)
      const count = this.failed != null && this.failed.key == key ? this.failed.count + 1 : 1
      if (key != null && count <= MAX_RETRIES) {
        this.failed = {key, count}
        key = null
        this.retry = setTimeout(() => {
          this.retry = null
          this.request_paint()
        }, THROTTLE_MS * (1 << (count - 1)))
      } else {
        this.failed = null
      }
    } finally {
      if (!errored) {
        this.failed = null
      }
      this.laid_out = key
      this.running = false
      this.last_run = performance.now()
      if (!errored && key != null) {
        this.label_stats.layouts++
      }
      this.request_paint()
    }
  }

  // The anchors of the view from the browser's own coarse count_cat of the resident points, or
  // null when the source changed during an upload.
  private async client_anchors(resident: {points: Points, backend: string}, by: string, gw: number, gh: number):
    Promise<{anchors: LabelAnchor[], parents: Int32Array | null, coarse: Column, fine: Column | null, t1: number,
             current: () => boolean} | null> {
    const {x_range, y_range} = this.plot_view.frame
    const version = this.data_version
    const coarse = this.column(by, this.model.categories)
    const points = by == this.model.points.category && resident.points.hasCats ? resident.points :
      await this.own_points(by, coarse, resident.backend)
    const fine_by = this.model.fine_by
    const fine = fine_by != null ? this.column(fine_by, this.model.fine_categories) : null
    const fine_points = fine_by != null ? await this.own_points(fine_by, fine!, resident.backend) : null
    if (points == null || (fine_by != null && fine_points == null)) {
      return null
    }
    const canvas = new ds.Canvas({width: gw, height: gh, xRange: [x_range.start, x_range.end],
                                  yRange: [y_range.start, y_range.end], backend: resident.backend})
    const agg = await canvas.points(points, null, {agg: "count_cat"})
    const fine_agg = fine_points != null ? await canvas.points(fine_points, null, {agg: "count_cat"}) : null
    const {model} = this
    try {
      let parents: Int32Array | null = null
      if (fine_agg != null) {
        if (version != this.data_version) {
          return null
        }
        const pkey = `${version}:${by}:${fine_by}`
        if (this.parents?.key == pkey) {
          parents = this.parents.value
        } else {
          parents = await ds.labelParents(coarse.codes, fine!.codes, coarse.ncat, fine!.ncat)
          if (version == this.data_version) {
            this.parents = {key: pkey, value: parents}
          }
        }
      }
      const t1 = performance.now()
      const anchors = await ds.labelAnchors(agg, {
        fine: fine_agg, parents, previous: this.previous,
        smooth: model.smooth, threshold: model.threshold, minShare: model.min_share, minCount: model.min_count,
        minPurity: model.min_purity, fineCoverage: model.fine_coverage,
      })
      return {anchors, parents, coarse, fine, t1, current: () => version == this.data_version}
    } finally {
      agg.destroy()
      fine_agg?.destroy()
    }
  }

  // Asks the server for the anchors of the view on a gw x gh grid; rejects after
  // SERVER_TIMEOUT_MS without an answer, or when the server failed.
  private server_anchors(gw: number, gh: number, xr: [number, number], yr: [number, number]): Promise<LabelResponse> {
    this.drop_pending("superseded")
    // Past the model's last request: a view made again over the same model would otherwise repeat
    // it, and an equal request is not sent (nor an equal answer sent back).
    const last = (this.model.label_request as {id?: number} | null)?.id ?? -1
    this.next_request_id = Math.max(this.next_request_id, last + 1)
    const id = this.next_request_id++
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.pending?.id == id) {
          this.pending = null
          reject(new Error("no answer from the server"))
        }
      }, SERVER_TIMEOUT_MS)
      this.pending = {id, resolve, reject, timer}
      this.model.label_request = {
        id, x_range: xr, y_range: yr, width: gw, height: gh,
        previous: this.previous.map((a) => [a.level, a.category, a.x, a.y]),
      }
    })
  }

  private on_label_response(): void {
    const res = this.model.label_response as LabelResponse | null
    if (res == null) {
      return
    }
    const p = this.pending
    if (p != null && res.id == p.id) {
      this.pending = null
      clearTimeout(p.timer)
      this.last_server_id = res.id
      if (res.error === true) {
        p.reject(new Error("the server failed to compute the anchors"))
      } else {
        p.resolve(res)
      }
    } else if (p == null && res.id == this.last_server_id) {
      // The server answered the last request again (refresh) with other anchors.
      this.server_version++
      this.request_paint()
    }
  }

  private drop_pending(reason: string): void {
    const p = this.pending
    if (p != null) {
      this.pending = null
      clearTimeout(p.timer)
      p.reject(new Error(reason))
    }
  }

  private set_labels(labels: Label[], anchors: LabelAnchor[]): void {
    this.labels = labels
    this.previous = anchors
    if (anchors.length == 0) {
      this.previous_offsets.clear()
    }
  }

  private label_colors(rv: DatashaderRendererView, by: string, ncat: number): (string | null)[] {
    const {model} = this
    if (!model.category_colors || by != model.points.category) {
      return new Array(ncat).fill(null)
    }
    return rv.category_colors(ncat)
  }

  // The names of ncat codes of a label column the browser does not hold.
  private names(name: string, given: string[] | null, ncat: number): string[] {
    const known = given ?? (name == this.model.points.category ? this.model.points.categories : null) ?? []
    return Array.from({length: Math.max(ncat, known.length)}, (_, k) => known[k] ?? String(k))
  }

  // The codes, number of categories and names of a label column of the shared source.
  private column(name: string, names: string[] | null): Column {
    const {points} = this.model
    const col = points.source.get_column(name)
    if (col == null) {
      throw new Error(`DatashaderLabels: the source has no column '${name}'`)
    }
    let given = names ?? (name == points.category ? points.categories : null)
    if (given == null && col.length > 0 && typeof col[0] == "string") {
      given = [...new Set(Array.from(col as ArrayLike<string>))].sort()
    }
    const codes = to_codes(col, given)
    const ncat = Math.max(given?.length ?? max_code(codes) + 1, 1)
    return {codes, ncat, names: given ?? Array.from({length: ncat}, (_, k) => String(k))}
  }

  // Null when the source changed during the upload: drop_own has run, so caching the points
  // of the old columns would keep them for every later layout.
  private async own_points(name: string, col: Column, backend: string): Promise<Points | null> {
    const cached = this.own.get(name)
    if (cached != null && cached.backend == backend) {
      return cached.points
    }
    cached?.points.destroy()
    const {points} = this.model
    const xy = (c: string) => {
      const v = points.source.get_column(c)
      if (v == null) {
        throw new Error(`DatashaderLabels: the source has no column '${c}'`)
      }
      return v instanceof Float32Array || v instanceof Float64Array ? v : Float64Array.from(v as ArrayLike<number>)
    }
    const version = this.data_version
    const uploaded = await ds.upload(xy(points.x), xy(points.y), null,
                                     {backend, categories: col.codes, ncat: col.ncat, origin: points.origin})
    if (version != this.data_version) {
      uploaded.destroy()
      return null
    }
    this.own.set(name, {backend, points: uploaded})
    return uploaded
  }

  private drop_own(): void {
    for (const {points} of this.own.values()) {
      points.destroy()
    }
    this.own.clear()
    this.parents = null
    this.previous = []
    this.previous_offsets.clear()
  }

  override remove(): void {
    for (const t of [this.timer, this.retry]) {
      if (t != null) {
        clearTimeout(t)
      }
    }
    this.drop_own()
    this.drop_pending("removed")
    super.remove()
  }
}

export namespace DatashaderLabels {
  export type Attrs = p.AttrsOf<Props>
  export type Props = Renderer.Props & {
    points: p.Property<DatashaderRenderer>
    by: p.Property<string | null>
    categories: p.Property<string[] | null>
    fine_by: p.Property<string | null>
    fine_categories: p.Property<string[] | null>
    text_color: p.Property<Color>
    halo_color: p.Property<Color | null>
    halo_width: p.Property<number>
    category_colors: p.Property<boolean>
    font_size: p.Property<number>
    min_font_size: p.Property<number | null>
    font_weight: p.Property<string>
    font_family: p.Property<string>
    max_labels: p.Property<number>
    cell_size: p.Property<number>
    smooth: p.Property<number>
    threshold: p.Property<number>
    min_share: p.Property<number>
    min_count: p.Property<number>
    min_purity: p.Property<number>
    fine_coverage: p.Property<number>
    gap: p.Property<number>
    leader_lines: p.Property<boolean>
    server_labels: p.Property<boolean>
    label_request: p.Property<unknown | null>
    label_response: p.Property<unknown | null>
  }
}

export interface DatashaderLabels extends DatashaderLabels.Attrs {}

export class DatashaderLabels extends Renderer {
  declare properties: DatashaderLabels.Props
  declare __view_type__: DatashaderLabelsView

  static override __module__ = "datashader_bokeh"

  constructor(attrs?: Partial<DatashaderLabels.Attrs>) {
    super(attrs)
  }

  static {
    this.prototype.default_view = DatashaderLabelsView

    this.define<DatashaderLabels.Props>(({Any, Bool, Str, Int, Float, List, Nullable, Color, Ref}) => ({
      points:          [ Ref(DatashaderRenderer) ],
      by:              [ Nullable(Str), null ],
      categories:      [ Nullable(List(Str)), null ],
      fine_by:         [ Nullable(Str), null ],
      fine_categories: [ Nullable(List(Str)), null ],
      text_color:      [ Color, "#1f1f1f" ],
      halo_color:      [ Nullable(Color), null ],
      halo_width:      [ Float, 2.5 ],
      category_colors: [ Bool, false ],
      font_size:       [ Float, 15 ],
      min_font_size:   [ Nullable(Float), 11 ],
      font_weight:     [ Str, "bold" ],
      font_family:     [ Str, "sans-serif" ],
      max_labels:      [ Int, 60 ],
      cell_size:       [ Int, 8 ],
      smooth:          [ Int, 1 ],
      threshold:       [ Float, 0.15 ],
      min_share:       [ Float, 0.1 ],
      min_count:       [ Int, 10 ],
      min_purity:      [ Float, 0.2 ],
      fine_coverage:   [ Float, 0.2 ],
      gap:             [ Float, 4 ],
      leader_lines:    [ Bool, true ],
      server_labels:   [ Bool, false ],
      label_request:   [ Nullable(Any), null ],
      label_response:  [ Nullable(Any), null ],
    }))

    this.override<DatashaderLabels.Props>({level: "annotation"})
  }
}
