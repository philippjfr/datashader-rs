import {BoxSelectTool, BoxSelectToolView} from "@bokehjs/models/tools/gestures/box_select_tool"
import {LassoSelectTool, LassoSelectToolView} from "@bokehjs/models/tools/gestures/lasso_select_tool"
import {TapTool, TapToolView} from "@bokehjs/models/tools/gestures/tap_tool"
import type {PlotView} from "@bokehjs/models/plots/plot"
import type {DataRenderer} from "@bokehjs/models/renderers/data_renderer"
import type {Geometry as ScreenGeometry, PointGeometry} from "@bokehjs/core/geometry"
import type {SelectionMode} from "@bokehjs/core/enums"
import type * as p from "@bokehjs/core/properties"

import {DatashaderRenderer} from "./datashader_renderer"
import type {DatashaderRendererView} from "./datashader_renderer"
import {tool_selecting} from "./row_queries"
import type {Geometry, SelectMode} from "./row_queries"

type Target = DatashaderRenderer[] | "auto"

function target_views(plot_view: PlotView, target: Target): DatashaderRendererView[] {
  const renderers = target == "auto"
    ? plot_view.model.renderers.filter((r): r is DatashaderRenderer => r instanceof DatashaderRenderer)
    : target
  const views: DatashaderRendererView[] = []
  for (const r of renderers) {
    const view = plot_view.views.find_one(r)
    if (view != null) {
      views.push(view)
    }
  }
  return views
}

function data_geometry(plot_view: PlotView, geometry: ScreenGeometry): Geometry | null {
  const {x_scale, y_scale} = plot_view.frame
  if (geometry.type == "rect") {
    const [x0, x1] = x_scale.r_invert(geometry.sx0, geometry.sx1)
    const [y0, y1] = y_scale.r_invert(geometry.sy0, geometry.sy1)
    return {type: "rect", x0, x1, y0, y1}
  }
  if (geometry.type == "poly") {
    return {type: "poly", x: Array.from(x_scale.v_invert(geometry.sx)), y: Array.from(y_scale.v_invert(geometry.sy))}
  }
  return null
}

// The glyph renderers the base tool selects on, without the DatashaderRenderers' points
// renderers: those draw some of a DatashaderRenderer's rows, which the tool selects through it.
function glyph_targets(plot_view: PlotView, renderers: DataRenderer[]): DataRenderer[] {
  const points = new Set<unknown>()
  for (const r of plot_view.model.renderers) {
    if (r instanceof DatashaderRenderer && r.points_renderer != null) {
      points.add(r.points_renderer)
    }
  }
  return points.size == 0 ? renderers : renderers.filter((r) => !points.has(r))
}

function select_mode(mode: SelectionMode): SelectMode {
  return mode == "toggle" ? "xor" : mode
}

// What both region tools add to Bokeh's: the final geometry goes to each target DatashaderRenderer
// with the tool's mode (Bokeh's SelectionGeometry event carries no mode), and the tool's clear
// and invert reach them too. Glyph renderers are selected as by the base tool.
function select(plot_view: PlotView, tool: DatashaderBoxSelectTool | DatashaderLassoSelectTool,
                geometry: ScreenGeometry, final: boolean, mode: SelectionMode, base: () => void): void {
  const views = target_views(plot_view, tool.datashader_renderers)
  // The base tool's SelectionGeometry event would select again in replace mode, and would
  // select on the DatashaderRenderers left out of datashader_renderers.
  tool_selecting.renderers = new Set(plot_view.model.renderers.filter((r) => r instanceof DatashaderRenderer))
  try {
    base()
  } finally {
    tool_selecting.renderers = null
  }
  const geom = final ? data_geometry(plot_view, geometry) : null
  if (geom != null) {
    const visuals = plot_view.views.find_one(tool.overlay)?.visuals
    for (const view of views) {
      void view.select_geometry(geom, select_mode(mode), visuals)
    }
  }
}

export class DatashaderBoxSelectToolView extends BoxSelectToolView {
  declare model: DatashaderBoxSelectTool

  override get computed_renderers(): DataRenderer[] {
    return glyph_targets(this.plot_view, super.computed_renderers)
  }

  override _select(geometry: ScreenGeometry, final: boolean, mode: SelectionMode): void {
    select(this.plot_view, this.model, geometry, final, mode, () => super._select(geometry, final, mode))
  }

  override _clear_selection(): void {
    super._clear_selection()
    for (const view of target_views(this.plot_view, this.model.datashader_renderers)) {
      view.clear_selection()
    }
  }

  protected override _invert_selection(): void {
    super._invert_selection()
    for (const view of target_views(this.plot_view, this.model.datashader_renderers)) {
      view.invert_selection()
    }
  }
}

export class DatashaderLassoSelectToolView extends LassoSelectToolView {
  declare model: DatashaderLassoSelectTool

  override get computed_renderers(): DataRenderer[] {
    return glyph_targets(this.plot_view, super.computed_renderers)
  }

  override _select(geometry: ScreenGeometry, final: boolean, mode: SelectionMode): void {
    select(this.plot_view, this.model, geometry, final, mode, () => super._select(geometry, final, mode))
  }

  override _clear_selection(): void {
    super._clear_selection()
    for (const view of target_views(this.plot_view, this.model.datashader_renderers)) {
      view.clear_selection()
    }
  }

  protected override _invert_selection(): void {
    super._invert_selection()
    for (const view of target_views(this.plot_view, this.model.datashader_renderers)) {
      view.invert_selection()
    }
  }
}

export class DatashaderTapToolView extends TapToolView {
  declare model: DatashaderTapTool

  override get computed_renderers(): DataRenderer[] {
    return glyph_targets(this.plot_view, super.computed_renderers)
  }

  protected override _select(geometry: PointGeometry, final: boolean, mode: SelectionMode): void {
    super._select(geometry, final, mode)
    for (const view of target_views(this.plot_view, this.model.datashader_renderers)) {
      if (view.model.visible && view.model.selection_policy == "geometry") {
        void view.select_tap(geometry, select_mode(mode))
      }
    }
  }

  override _clear_selection(): void {
    super._clear_selection()
    for (const view of target_views(this.plot_view, this.model.datashader_renderers)) {
      if (view.model.selection_policy == "geometry") {
        view.clear_selection()
      }
    }
  }
}

export namespace DatashaderTapTool {
  export type Attrs = p.AttrsOf<Props>
  export type Props = TapTool.Props & {
    datashader_renderers: p.Property<Target>
  }
}

export interface DatashaderTapTool extends DatashaderTapTool.Attrs {}

export class DatashaderTapTool extends TapTool {
  declare properties: DatashaderTapTool.Props
  declare __view_type__: DatashaderTapToolView

  static override __module__ = "datashader_bokeh"

  static {
    this.prototype.default_view = DatashaderTapToolView
    this.define<DatashaderTapTool.Props>(({List, Or, Ref, Auto}) => ({
      datashader_renderers: [ Or(List(Ref(DatashaderRenderer)), Auto), "auto" ],
    }))
  }
}

export namespace DatashaderBoxSelectTool {
  export type Attrs = p.AttrsOf<Props>
  export type Props = BoxSelectTool.Props & {
    datashader_renderers: p.Property<Target>
  }
}

export interface DatashaderBoxSelectTool extends DatashaderBoxSelectTool.Attrs {}

export class DatashaderBoxSelectTool extends BoxSelectTool {
  declare properties: DatashaderBoxSelectTool.Props
  declare __view_type__: DatashaderBoxSelectToolView

  static override __module__ = "datashader_bokeh"

  constructor(attrs?: Partial<DatashaderBoxSelectTool.Attrs>) {
    super(attrs)
  }

  static {
    this.prototype.default_view = DatashaderBoxSelectToolView

    this.define<DatashaderBoxSelectTool.Props>(({List, Or, Ref, Auto}) => ({
      datashader_renderers: [ Or(List(Ref(DatashaderRenderer)), Auto), "auto" ],
    }))
  }
}

export namespace DatashaderLassoSelectTool {
  export type Attrs = p.AttrsOf<Props>
  export type Props = LassoSelectTool.Props & {
    datashader_renderers: p.Property<Target>
  }
}

export interface DatashaderLassoSelectTool extends DatashaderLassoSelectTool.Attrs {}

export class DatashaderLassoSelectTool extends LassoSelectTool {
  declare properties: DatashaderLassoSelectTool.Props
  declare __view_type__: DatashaderLassoSelectToolView

  static override __module__ = "datashader_bokeh"

  constructor(attrs?: Partial<DatashaderLassoSelectTool.Attrs>) {
    super(attrs)
  }

  static {
    this.prototype.default_view = DatashaderLassoSelectToolView

    this.define<DatashaderLassoSelectTool.Props>(({List, Or, Ref, Auto}) => ({
      datashader_renderers: [ Or(List(Ref(DatashaderRenderer)), Auto), "auto" ],
    }))
  }
}
