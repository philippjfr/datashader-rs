import * as ds from "datashader-js"
import type {LabelAnchor, Points} from "datashader-js"

import {Renderer, RendererView} from "@bokehjs/models/renderers/renderer"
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
}

type Column = {codes: CategoryCodes, ncat: number, names: string[]}

export type LabelStats = {
  layouts: number
  errors: number
  grid: [number, number]
  last_ms: {grid?: number, anchors?: number, place?: number, total?: number}
}

// Shortest time between two layouts while the view keeps changing.
const THROTTLE_MS = 80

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
  private wanted: string | null = null
  private laid_out: string | null = null
  private running = false
  private timer: ReturnType<typeof setTimeout> | null = null
  private last_run = 0
  private readonly measure = document.createElement("canvas").getContext("2d")!

  override connect_signals(): void {
    super.connect_signals()
    const {properties: pr} = this.model
    const points = this.model.points
    const data_changed = () => {
      this.drop_own()
      this.data_version++
      this.request_paint()
    }
    this.connect(points.properties.source.change, data_changed)
    this.connect(points.source.change, data_changed)
    this.connect(points.source.streaming, data_changed)
    this.connect(points.source.patching, data_changed)
    for (const prop of [points.properties.x, points.properties.y, points.properties.category,
                        points.properties.categories, points.properties.aggregation, pr.by, pr.fine_by,
                        pr.categories, pr.fine_categories]) {
      this.connect(prop.change, data_changed)
    }
    for (const prop of [pr.font_size, pr.font_weight, pr.font_family, pr.max_labels, pr.cell_size, pr.smooth,
                        pr.threshold, pr.min_share, pr.min_count, pr.min_purity, pr.fine_coverage, pr.gap]) {
      this.connect(prop.change, () => this.request_paint())
    }
  }

  // The renderer view of `points`, which holds the resident points.
  private get points_view(): DatashaderRendererView | null {
    return this.plot_view.views.find_one(this.model.points) as DatashaderRendererView | null
  }

  private get font(): string {
    const {font_weight, font_size, font_family} = this.model
    return `${font_weight} ${font_size}px ${font_family}`
  }

  protected _paint(ctx: Context2d): void {
    this.draw(ctx)
    const {bbox, x_range, y_range} = this.plot_view.frame
    const m = this.model
    this.wanted = JSON.stringify([
      x_range.start, x_range.end, y_range.start, y_range.end, bbox.width, bbox.height, this.data_version,
      this.font, m.max_labels, m.cell_size, m.smooth, m.threshold, m.min_share, m.min_count, m.min_purity, m.fine_coverage, m.gap,
      m.points.agg, m.points.aggregation,
    ])
    if (this.wanted != this.laid_out && !this.running && this.timer == null) {
      const wait = Math.max(0, this.last_run + THROTTLE_MS - performance.now())
      this.timer = setTimeout(() => {
        this.timer = null
        void this.lay_out()
      }, wait)
    }
  }

  override has_finished(): boolean {
    return super.has_finished() && !this.running && this.timer == null && this.wanted == this.laid_out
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
    ctx.font = this.font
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
  placed_labels(): {text: string, level: number, category: number, x: number, y: number, width: number, height: number, offset: number}[] {
    const {x_scale, y_scale} = this.plot_view.frame
    return this.labels.map((l) => ({
      text: l.text, level: l.level, category: l.category, offset: l.offset, width: l.width, height: l.height,
      x: x_scale.compute(l.ax) + l.dx, y: y_scale.compute(l.ay) + l.dy,
    }))
  }

  private async lay_out(): Promise<void> {
    const key = this.wanted
    this.running = true
    const t0 = performance.now()
    try {
      const rv = this.points_view
      const resident = rv == null ? null : await rv.label_points()
      const by = this.model.by ?? this.model.points.category
      if (rv == null || resident == null || by == null) {
        // Server mode: the rows are not here.
        this.set_labels([], [])
        return
      }
      const {frame} = this.plot_view
      const {bbox, x_range, y_range} = frame
      const coarse = this.column(by, this.model.categories)
      const points = by == this.model.points.category && resident.points.hasCats ? resident.points :
        await this.own_points(by, coarse, resident.backend)
      const fine_by = this.model.fine_by
      const fine = fine_by != null ? this.column(fine_by, this.model.fine_categories) : null
      const fine_points = fine_by != null ? await this.own_points(fine_by, fine!, resident.backend) : null

      const cell = Math.max(1, this.model.cell_size)
      const gw = Math.max(1, Math.round(bbox.width/cell)), gh = Math.max(1, Math.round(bbox.height/cell))
      const canvas = new ds.Canvas({width: gw, height: gh, xRange: [x_range.start, x_range.end],
                                    yRange: [y_range.start, y_range.end], backend: resident.backend})
      const agg = await canvas.points(points, null, {agg: "count_cat"})
      const fine_agg = fine_points != null ? await canvas.points(fine_points, null, {agg: "count_cat"}) : null
      let parents: Int32Array | null = null
      if (fine_agg != null) {
        const pkey = `${this.data_version}:${by}:${fine_by}`
        if (this.parents?.key != pkey) {
          this.parents = {key: pkey, value: await ds.labelParents(coarse.codes, fine!.codes, coarse.ncat, fine!.ncat)}
        }
        parents = this.parents.value
      }
      const t1 = performance.now()
      const {model} = this
      const anchors = await ds.labelAnchors(agg, {
        fine: fine_agg, parents, previous: this.previous,
        smooth: model.smooth, threshold: model.threshold, minShare: model.min_share, minCount: model.min_count,
        minPurity: model.min_purity, fineCoverage: model.fine_coverage,
      })
      agg.destroy()
      fine_agg?.destroy()
      const t2 = performance.now()

      const colors = this.label_colors(rv, by, coarse.ncat)
      this.measure.font = this.font
      const pad = 2
      const height = model.font_size*1.2 + pad
      const texts = anchors.map((a) => (a.level == 0 ? coarse.names : fine!.names)[a.category] ?? String(a.category))
      const boxes = anchors.map((a, i) => ({
        x: frame.x_scale.compute(a.x) - bbox.left,
        y: frame.y_scale.compute(a.y) - bbox.top,
        width: this.measure.measureText(texts[i]).width + 2*pad,
        height,
        previousOffset: a.previous >= 0 ? this.previous_offsets.get(a.previous) ?? null : null,
      }))
      const placed = await ds.placeLabels(boxes, {width: bbox.width, height: bbox.height, gap: model.gap,
                                                  maxLabels: model.max_labels})
      const labels = placed.map(({index, offset, x, y}) => {
        const a = anchors[index], b = boxes[index]
        const color = a.level == 0 ? colors[a.category] : colors[parents![a.category]] ?? null
        return {
          text: texts[index], color: color ?? color2css(model.text_color), level: a.level, category: a.category,
          ax: a.x, ay: a.y, dx: x - b.x, dy: y - b.y, width: b.width, height: b.height, offset,
        }
      })
      this.previous_offsets = new Map(placed.map((p) => [p.index, p.offset]))
      this.set_labels(labels, anchors)
      const t3 = performance.now()
      this.label_stats.grid = [gw, gh]
      this.label_stats.last_ms = {grid: t1 - t0, anchors: t2 - t1, place: t3 - t2, total: t3 - t0}
    } catch (error) {
      // Points destroyed by a new upload mid-layout, or a lost device: the next paint retries.
      this.label_stats.errors++
      console.warn("DatashaderLabels: layout failed:", error)
    } finally {
      this.laid_out = key
      this.running = false
      this.last_run = performance.now()
      this.label_stats.layouts++
      this.request_paint()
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

  private async own_points(name: string, col: Column, backend: string): Promise<Points> {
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
    const uploaded = await ds.upload(xy(points.x), xy(points.y), null,
                                     {backend, categories: col.codes, ncat: col.ncat, origin: points.origin})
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
    if (this.timer != null) {
      clearTimeout(this.timer)
    }
    this.drop_own()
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

    this.define<DatashaderLabels.Props>(({Bool, Str, Int, Float, List, Nullable, Color, Ref}) => ({
      points:          [ Ref(DatashaderRenderer) ],
      by:              [ Nullable(Str), null ],
      categories:      [ Nullable(List(Str)), null ],
      fine_by:         [ Nullable(Str), null ],
      fine_categories: [ Nullable(List(Str)), null ],
      text_color:      [ Color, "#1f1f1f" ],
      halo_color:      [ Nullable(Color), null ],
      halo_width:      [ Float, 2.5 ],
      category_colors: [ Bool, false ],
      font_size:       [ Float, 13 ],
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
    }))

    this.override<DatashaderLabels.Props>({level: "annotation"})
  }
}
