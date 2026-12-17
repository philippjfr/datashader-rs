import {InspectTool, InspectToolView} from "@bokehjs/models/tools/inspectors/inspect_tool"
import {CustomJSHover} from "@bokehjs/models/tools/inspectors/customjs_hover"
import {Tooltip} from "@bokehjs/models/ui/tooltip"
import {ColumnDataSource} from "@bokehjs/models/sources/column_data_source"
import {build_views, remove_views} from "@bokehjs/core/build_views"
import type {ViewStorage} from "@bokehjs/core/build_views"
import {BuiltinFormatter, TooltipAttachment} from "@bokehjs/core/enums"
import type {MoveEvent} from "@bokehjs/core/ui_events"
import {display, div, empty, span, undisplay} from "@bokehjs/core/dom"
import {replace_placeholders_html} from "@bokehjs/core/util/templating"
import type {Formatters, Vars} from "@bokehjs/core/util/templating"
import type * as p from "@bokehjs/core/properties"
import type {Dict} from "@bokehjs/core/types"
import {tool_icon_hover} from "@bokehjs/styles/icons.css"
import * as styles from "@bokehjs/styles/tooltips.css"

import {DatashaderRenderer} from "./datashader_renderer"
import type {DatashaderRendererView, HoverCell} from "./datashader_renderer"
import type {Aggregate} from "datashader-js"
import type {HoverRows} from "./row_queries"

type Row = {label: string, value: string, color?: string | null}
type Snapped = {target: HoverCell, value: number | Uint32Array}
// One cell value per renderer; a GPU-resident aggregate is read back one cell at a time, so
// repaints over the same cell (a stretched redraw while a frame is in flight) reuse it.
// The aggregate is held weakly so that a replaced one (with its CPU data) can be collected.
type Cached = {aggregate: WeakRef<Aggregate>, col: number, row: number, value: number | Uint32Array}
// The window of cells read around the cursor when snapping (radius > 0). It is read with a
// margin of one radius on each side, so moves within that margin search it without a readback.
type Window = {
  aggregate: WeakRef<Aggregate>, col: number, row: number, width: number, height: number, data: Uint32Array | Float32Array
}
export type HoverStats = {
  reads: number, cached: number, shown: number, hidden: number, snapped: number, last_read_ms: number | null,
  last_cell: [number, number] | null, last_row: number | null
}

// Aggregates whose empty cells are 0 rather than NaN.
function counts(agg: string): boolean {
  return agg == "count" || agg == "count_cat" || agg == "color_sum" || summary(agg)
}

// The predominance and entropy summaries of count_cat: planes with the totals first.
function summary(agg: string): boolean {
  return agg == "predominance" || agg == "entropy_count"
}

// Whether a cell's values hold data: 0 is empty for count, count_cat, color_sum and the
// summaries (whose windows hold the totals), NaN for the value reductions.
function filled(agg: string, data: Uint32Array | Float32Array, offset: number, k: number): boolean {
  if (counts(agg)) {
    for (let i = 0; i < k; i++) {
      if (data[offset + i] > 0) {
        return true
      }
    }
    return false
  }
  return !Number.isNaN(data[offset])
}

export class DatashaderHoverToolView extends InspectToolView {
  declare model: DatashaderHoverTool

  readonly ttmodels: Map<DatashaderRenderer, Tooltip> = new Map()
  private readonly ttviews: ViewStorage<Tooltip> = new Map()
  private readonly cache: Map<DatashaderRenderer, Cached> = new Map()
  private readonly windows: Map<DatashaderRenderer, Window> = new Map()
  // Readbacks are coalesced: while one is in flight, moves only record the latest position.
  private reading = false
  private pending: [number, number] | null = null
  private current: [number, number] | null = null
  private readonly source = new ColumnDataSource()
  // Counters read by the tests.
  readonly stats: HoverStats = {
    reads: 0, cached: 0, shown: 0, hidden: 0, snapped: 0, last_read_ms: null, last_cell: null, last_row: null,
  }

  override children_views() {
    return [...super.children_views(), ...this.ttviews.values()]
  }

  override async lazy_initialize(): Promise<void> {
    await super.lazy_initialize()
    await this.update_ttmodels()
  }

  override connect_signals(): void {
    super.connect_signals()
    const {renderers} = this.model.properties
    this.on_change([renderers, this.plot_view.model.properties.renderers], async () => await this.update_ttmodels())
    // A new frame (after a zoom, a data change or a restyle) updates the tooltip in place.
    this.connect(this.plot_view.repainted, () => {
      if (this.model.active && this.current != null) {
        this.inspect(...this.current)
      }
    })
  }

  override remove(): void {
    remove_views(this.ttviews)
    super.remove()
  }

  get computed_renderers(): DatashaderRenderer[] {
    const {renderers} = this.model
    if (renderers != "auto") {
      return renderers
    }
    return this.plot_view.model.renderers.filter((r): r is DatashaderRenderer => r instanceof DatashaderRenderer)
  }

  private async update_ttmodels(): Promise<void> {
    this.ttmodels.clear()
    this.cache.clear()
    this.windows.clear()
    for (const r of this.computed_renderers) {
      this.ttmodels.set(r, new Tooltip({
        content: div(),
        attachment: this.model.attachment,
        show_arrow: this.model.show_arrow,
        interactive: false,
        visible: true,
        position: null,
      }))
    }
    await build_views(this.ttviews, [...this.ttmodels.values()], {parent: this.plot_view})
  }

  override _move(ev: MoveEvent): void {
    if (!this.model.active) {
      return
    }
    const {sx, sy} = ev
    if (this.plot_view.frame.bbox.contains(sx, sy)) {
      this.current = [sx, sy]
      this.inspect(sx, sy)
    } else {
      this.current = null
      this.clear()
    }
  }

  override _move_exit(): void {
    this.current = null
    this.clear()
  }

  private clear(): void {
    this.pending = null
    for (const tooltip of this.ttmodels.values()) {
      tooltip.clear()
    }
  }

  private inspect(sx: number, sy: number): void {
    if (this.reading) {
      this.pending = [sx, sy]
      return
    }
    void this.read(sx, sy)
  }

  private async read(sx: number, sy: number): Promise<void> {
    this.reading = true
    try {
      for (const [renderer, tooltip] of this.ttmodels) {
        const view = this.plot_view.views.find_one(renderer) as DatashaderRendererView | null
        if (view != null && view.showing_points) {
          const hit = renderer.visible ? view.nearest_marker(sx, sy, Math.max(this.model.radius, this.model.row_radius)) : null
          if (hit == null) {
            this.stats.hidden++
            tooltip.clear()
          } else {
            this.show_marker(view, tooltip, hit, sx, sy)
          }
          continue
        }
        if (renderer.histogram && view != null) {
          const hit = renderer.visible ? view.histogram_hover(sx) : null
          if (hit == null) {
            tooltip.clear()
            continue
          }
          const {x, i, counts, interval} = hit
          const rows = [{label: renderer.x, value: interval}, {label: "count", value: String(counts.reduce((a, b) => a+b, 0))}]
          renderer.categories?.forEach((label, j) => rows.push({label, value: String(counts[j])}))
          this.stats.last_cell = [i, 0]
          this.fill(tooltip, rows, {x, sx, sy, index: i}, sx, sy)
          continue
        }
        const cell = view?.hover_cell(sx, sy) ?? null
        if (view == null || cell == null || !renderer.visible) {
          tooltip.clear()
          continue
        }
        let value: number | Uint32Array
        let target: HoverCell = cell
        let tx = sx, ty = sy
        const cached = this.cache.get(renderer)
        if (this.model.radius > 0) {
          let snapped: Snapped
          try {
            snapped = await this.snap(view, renderer, cell)
          } catch {
            tooltip.clear()
            continue
          }
          ;({value, target} = snapped)
          if (target !== cell) {
            this.stats.snapped++
            const {x_scale, y_scale} = view.coordinates
            tx = x_scale.compute(target.x)
            ty = y_scale.compute(target.y)
          }
        } else if (cached != null && cached.aggregate.deref() === cell.aggregate && cached.col == cell.col && cached.row == cell.row) {
          value = cached.value
          this.stats.cached++
        } else {
          const t0 = performance.now()
          try {
            value = await cell.aggregate.readCell(cell.col, cell.row)
          } catch {
            // The aggregate was destroyed or its device lost; the next frame's repaint retries.
            tooltip.clear()
            continue
          }
          this.stats.reads++
          this.stats.last_read_ms = performance.now() - t0
          this.cache.set(renderer, {aggregate: new WeakRef(cell.aggregate), col: cell.col, row: cell.row, value})
        }
        let found: HoverRows | null = null
        if (this.model.rows) {
          found = await view.nearest_rows(cell.x, cell.y, this.max_dist(sx, sy))
        }
        // The cursor left while the value was read.
        if (this.current == null) {
          tooltip.clear()
          continue
        }
        this.show(view, tooltip, target, value, tx, ty, sx, sy, found)
      }
    } finally {
      this.reading = false
      const next = this.pending
      this.pending = null
      if (next != null && this.current != null) {
        void this.read(...next)
      }
    }
  }

  // The cell under the cursor if it holds data, else the nearest one that does within `radius`
  // screen pixels (Euclidean distance in cells, ties to the lowest row, then column), else the
  // cursor's empty cell.
  private async snap(view: DatashaderRendererView, renderer: DatashaderRenderer, cell: HoverCell): Promise<Snapped> {
    const {aggregate} = cell
    const {width, height} = aggregate
    const [x0, x1] = aggregate.xRange
    const [y0, y1] = aggregate.yRange
    const {x_scale, y_scale} = view.coordinates
    // Screen pixels per cell; the aggregate's range differs from the view's while a stretched
    // frame is shown.
    const ex = Math.abs(x_scale.compute(x1) - x_scale.compute(x0)) / width
    const ey = Math.abs(y_scale.compute(y1) - y_scale.compute(y0)) / height
    const {radius} = this.model
    const rx = Math.min(Math.floor(radius / ex), width)
    const ry = Math.min(Math.floor(radius / ey), height)
    const c0 = Math.max(cell.col - rx, 0), c1 = Math.min(cell.col + rx, width - 1)
    const r0 = Math.max(cell.row - ry, 0), r1 = Math.min(cell.row + ry, height - 1)
    let win = this.windows.get(renderer)
    if (win == null || win.aggregate.deref() !== aggregate || c0 < win.col || r0 < win.row ||
        c1 >= win.col + win.width || r1 >= win.row + win.height) {
      const t0 = performance.now()
      const rect = await aggregate.readRect(cell.col - 2*rx, cell.row - 2*ry, 4*rx + 1, 4*ry + 1)
      this.stats.reads++
      this.stats.last_read_ms = performance.now() - t0
      win = {aggregate: new WeakRef(aggregate), ...rect}
      this.windows.set(renderer, win)
    } else {
      this.stats.cached++
    }
    // Colour sums and summaries read their totals; the categories of the chosen cell are
    // counted on demand.
    const sums = aggregate.agg == "color_sum" || summary(aggregate.agg)
    const k = sums ? 1 : Math.max(aggregate.ncat, 1)
    const at = (c: number, r: number) => ((r - win.row)*win.width + (c - win.col))*k
    const value_at = async (c: number, r: number): Promise<number | Uint32Array> => {
      if (sums) {
        return aggregate.readCell(c, r)
      }
      const o = at(c, r)
      return aggregate.ncat > 0 ? Uint32Array.from(win.data.subarray(o, o + k)) : win.data[o]
    }
    if (filled(aggregate.agg, win.data, at(cell.col, cell.row), k)) {
      return {target: cell, value: await value_at(cell.col, cell.row)}
    }
    let best: [number, number] | null = null
    let best_d = Infinity
    for (let row = r0; row <= r1; row++) {
      for (let col = c0; col <= c1; col++) {
        const dc = col - cell.col, dr = row - cell.row
        const d = dc*dc + dr*dr
        if (d < best_d && (dc*ex)**2 + (dr*ey)**2 <= radius**2 && filled(aggregate.agg, win.data, at(col, row), k)) {
          best = [col, row]
          best_d = d
        }
      }
    }
    if (best == null) {
      return {target: cell, value: await value_at(cell.col, cell.row)}
    }
    const [col, row] = best
    const x = x0 + (col + 0.5)*(x1 - x0)/width
    const y = y0 + (row + 0.5)*(y1 - y0)/height
    return {target: {aggregate, col, row, x, y}, value: await value_at(col, row)}
  }

  // row_radius in data units: the larger of the two axes' extents of that many screen pixels,
  // since the index measures Euclidean distance in data coordinates.
  private max_dist(sx: number, sy: number): number {
    const {x_scale, y_scale} = this.plot_view.frame
    const r = this.model.row_radius
    const dx = Math.abs(x_scale.invert(sx + r) - x_scale.invert(sx))
    const dy = Math.abs(y_scale.invert(sy + r) - y_scale.invert(sy))
    return Math.max(dx, dy)
  }

  // (tx, ty) is where the tooltip points: the cursor, or the centre of the cell it snapped to.
  private show(view: DatashaderRendererView, tooltip: Tooltip, cell: HoverCell, value: number | Uint32Array, tx: number, ty: number,
               sx: number, sy: number, found: HoverRows | null = null): void {
    const renderer = view.model
    const {agg} = cell.aggregate
    const data: Dict<number[]> = {}
    let total: number
    let names: string[] = []
    if (value instanceof Uint32Array) {
      names = view.category_names(value.length)
      total = 0
      for (let k = 0; k < value.length; k++) {
        data[names[k]] = [value[k]]
        total += value[k]
      }
      data.count = [total]
    } else {
      total = value
      data[agg] = [value]
    }
    data.value = [total]
    const row = found != null && found.rows.length > 0 ? found.rows[0] : null
    const row_columns: string[] = []
    if (row != null) {
      for (const [name, vals] of Object.entries(found!.data)) {
        let v = vals[0]
        if (name == renderer.category && typeof v == "number") {
          v = renderer.categories?.[v] ?? v
        }
        data[name] = [v as number]
        row_columns.push(name)
      }
    }
    this.stats.last_cell = [cell.col, cell.row]
    this.stats.last_row = row
    // Empty cells: 0 for the counts, NaN for the value reductions.
    if (row == null && !(total > 0 || (!counts(agg) && !Number.isNaN(total)))) {
      this.stats.hidden++
      tooltip.clear()
      return
    }
    this.source.data = data
    const vars = {x: cell.x, y: cell.y, sx, sy, col: cell.col, row: cell.row, index: row ?? 0, name: renderer.name}
    const {tooltips} = this.model
    let rows: Row[] | string
    if (typeof tooltips == "string") {
      rows = tooltips
    } else {
      if (tooltips != null) {
        rows = tooltips.map(([label, value]) => ({label, value}))
      } else {
        rows = [{label: "x", value: "$x"}, {label: "y", value: "$y"}]
        if (value instanceof Uint32Array) {
          rows.push({label: "count", value: "@count"})
          const colors = view.category_colors(value.length)
          for (let k = 0; k < value.length; k++) {
            if (value[k] > 0) {
              rows.push({label: names[k], value: `@{${names[k]}}`, color: colors[k]})
            }
          }
        } else {
          const column = agg == "entropy" || agg == "purity" ? renderer.category : renderer.values
          const label = agg == "count" || column == null ? agg : `${agg}(${column})`
          rows.push({label, value: `@${agg}`})
        }
        if (row != null) {
          rows.push({label: "row", value: "$index"})
          for (const name of row_columns) {
            rows.push({label: name, value: `@{${name}}`})
          }
        }
      }
    }
    this.fill(tooltip, rows, vars, tx, ty)
  }

  // A marker drawn in the renderer's points mode: the tooltip shows its row's values, from
  // point_tooltips or by default the coordinates and hover_columns (every column without them).
  private show_marker(view: DatashaderRendererView, tooltip: Tooltip, hit: {row: number, sx: number, sy: number},
                      sx: number, sy: number): void {
    const renderer = view.model
    const {source} = renderer
    const data: Dict<unknown[]> = {}
    for (const name of source.columns()) {
      let v = source.get_column(name)?.[hit.row]
      if (name == renderer.category && typeof v == "number") {
        v = renderer.categories?.[v] ?? v
      }
      data[name] = [v]
    }
    this.source.data = data as Dict<number[]>
    // The row in the whole dataset when the source holds a box of it.
    const index = view.dataset_rows()?.[hit.row] ?? hit.row
    this.stats.last_cell = null
    this.stats.last_row = index
    const x = data[renderer.x]?.[0] as number, y = data[renderer.y]?.[0] as number
    const vars = {x, y, sx, sy, index, name: renderer.name}
    const {point_tooltips} = this.model
    let rows: Row[] | string
    if (typeof point_tooltips == "string") {
      rows = point_tooltips
    } else if (point_tooltips != null) {
      rows = point_tooltips.map(([label, value]) => ({label, value}))
    } else {
      const names = renderer.hover_columns ?? source.columns().filter((c) => c != renderer.x && c != renderer.y)
      rows = [{label: renderer.x, value: `@{${renderer.x}}`}, {label: renderer.y, value: `@{${renderer.y}}`},
              ...names.map((name) => ({label: name, value: `@{${name}}`}))]
    }
    this.fill(tooltip, rows, vars, hit.sx, hit.sy)
  }

  private fill(tooltip: Tooltip, rows: Row[] | string, vars: Vars, tx: number, ty: number): void {
    const formatters = this.model.formatters as Formatters
    const content = tooltip.content as HTMLElement
    empty(content)
    if (typeof rows == "string") {
      content.append(div(replace_placeholders_html(rows, this.source, 0, formatters, vars)))
    } else {
      const table = div({style: {display: "table", borderSpacing: "2px"}})
      for (const row of rows) {
        const value_el = span(...replace_placeholders_html(row.value, this.source, 0, formatters, vars))
        const swatch = span({class: styles.tooltip_color_block}, " ")
        if (row.color != null) {
          swatch.style.backgroundColor = row.color
          display(swatch)
        } else {
          undisplay(swatch)
        }
        table.append(div({style: {display: "table-row"}},
          div({style: {display: "table-cell"}, class: styles.tooltip_row_label}, row.label.length != 0 ? `${row.label}: ` : ""),
          div({style: {display: "table-cell"}, class: styles.tooltip_row_value}, value_el, swatch),
        ))
      }
      content.append(table)
    }
    this.stats.shown++
    tooltip.show({x: tx, y: ty})
  }
}

export namespace DatashaderHoverTool {
  export type Attrs = p.AttrsOf<Props>
  export type Props = InspectTool.Props & {
    tooltips: p.Property<string | [string, string][] | null>
    point_tooltips: p.Property<string | [string, string][] | null>
    formatters: p.Property<Dict<CustomJSHover | BuiltinFormatter>>
    renderers: p.Property<DatashaderRenderer[] | "auto">
    show_arrow: p.Property<boolean>
    attachment: p.Property<TooltipAttachment>
    rows: p.Property<boolean>
    row_radius: p.Property<number>
    radius: p.Property<number>
  }
}

export interface DatashaderHoverTool extends DatashaderHoverTool.Attrs {}

export class DatashaderHoverTool extends InspectTool {
  declare properties: DatashaderHoverTool.Props
  declare __view_type__: DatashaderHoverToolView

  static override __module__ = "datashader_bokeh"

  constructor(attrs?: Partial<DatashaderHoverTool.Attrs>) {
    super(attrs)
  }

  static {
    this.prototype.default_view = DatashaderHoverToolView

    this.define<DatashaderHoverTool.Props>(({Bool, Int, NonNegative, Str, List, Tuple, Dict, Or, Ref, Nullable, Auto}) => ({
      tooltips:   [ Nullable(Or(Str, List(Tuple(Str, Str)))), null ],
      point_tooltips: [ Nullable(Or(Str, List(Tuple(Str, Str)))), null ],
      formatters: [ Dict(Or(Ref(CustomJSHover), BuiltinFormatter)), {} ],
      renderers:  [ Or(List(Ref(DatashaderRenderer)), Auto), "auto" ],
      show_arrow: [ Bool, true ],
      attachment: [ TooltipAttachment, "horizontal" ],
      rows:       [ Bool, false ],
      row_radius: [ Int, 5 ],
      radius:     [ NonNegative(Int), 5 ],
    }))
  }

  override tool_name = "Hover"
  override tool_icon = tool_icon_hover
}
