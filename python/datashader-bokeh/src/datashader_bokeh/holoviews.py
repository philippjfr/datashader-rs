"""HoloViews plots for points, curves, histograms and server-aggregated geometry.

``DatashaderPointPlot`` is HoloViews' bokeh ``PointPlot`` with the scatter glyph replaced by a
``DatashaderRenderer`` above ``datashade_threshold`` rows; at or below it the plot is a plain
``PointPlot``. Above ``server_threshold`` rows, while a Bokeh or Panel server session or a
Jupyter kernel answers the browser, the rows stay in Python behind a
:class:`~datashader_bokeh.ViewportHybrid`. Zoomed in to at most
``points_threshold`` rows in view, the DatashaderRenderer hands over to a scatter glyph that draws
those rows as markers. ``register()`` makes it the plot class of ``hv.Points`` for the bokeh
backend. Needs HoloViews; importing ``datashader_bokeh`` alone does not import it.
"""

import importlib.util
import os
import weakref

import numpy as np
import pandas as pd
import param
from bokeh.io import curdoc
from bokeh.models import BoxSelectTool, ColumnDataSource, HoverTool, LassoSelectTool, LinearColorMapper, TapTool
from bokeh.util.serialization import convert_datetime_type
from holoviews.core.dimension import Dimension
from holoviews.core.options import Cycle, Store
from holoviews.core.overlay import NdOverlay
from holoviews.core.spaces import DynamicMap
from holoviews.core.util import dimension_sanitizer
from holoviews.element import Contours, Curve, Distribution, Graph, Path, Points, Polygons, Segments, Spikes
from holoviews.operation import histogram as _hv_histogram
from holoviews.plotting.bokeh.chart import CurvePlot, PointPlot, SpikesPlot
from holoviews.plotting.bokeh.element import ElementPlot, OverlayPlot
from holoviews.plotting.bokeh.geometry import SegmentPlot
from holoviews.plotting.bokeh.graphs import GraphPlot
from holoviews.plotting.bokeh.path import ContourPlot, PathPlot, PolygonPlot
from holoviews.plotting.bokeh.styles import mpl_to_bokeh, validate
from holoviews.plotting.util import dim_range_key, process_cmap
from holoviews.streams import Selection1D
from holoviews.util.transform import dim

from ._unlocked import _panel_unlocked
from .curve import ALGORITHMS as _CURVE_ALGORITHMS
from .curve import (
    MAX_CURVE_POINTS,
    MIN_CURVE_POINTS,
    CurveDataSource,
    DatashaderCurve,
    ParquetCurveSource,
    _has_downsample_rs,
    _is_temporal_value,
    _require_rs,
    _resolve_parquet_source,
    _runs,
    _split_source,
    _validate_n_out,
)
from .glyphs import GeoParquetGlyphs, GlyphAggregationService, glyph_size
from .histogram import _update_histogram, add_histogram
from .hover import DatashaderHoverTool
from .labels import DatashaderLabels
from .progressive import _finite_range
from .renderer import MAX_CATEGORIES, DatashaderRenderer, capped_frame_size, categorical_codes, frame_bytes_per_pixel
from .select_tools import DatashaderBoxSelectTool, DatashaderLassoSelectTool, DatashaderTapTool
from .viewport import ViewportHybrid, _parquet_points

__all__ = [
    "time_window_hook",
    "DatashaderContourPlot",
    "DatashaderCurvePlot",
    "DatashaderGraphPlot",
    "DatashaderPathPlot",
    "DatashaderPointPlot",
    "DatashaderPolygonPlot",
    "DatashaderSegmentPlot",
    "DatashaderSpikesPlot",
    "from_geoparquet",
    "register",
    "unregister",
]

#: Source columns holding the category codes and the values of a ``color`` dimension.
CATEGORY_COLUMN = "_ds_category"
VALUES_COLUMN = "_ds_values"
#: Source column holding the times of the ``time`` dimension, in milliseconds since the epoch.
TIME_COLUMN = "_ds_time"
#: Source columns holding the codes of the ``labels`` and ``fine_labels`` dimensions.
LABEL_COLUMN = "_ds_label"
FINE_LABEL_COLUMN = "_ds_fine_label"
#: Column of a hybrid plot's boxes with each row's position in the element.
ROW_COLUMN = "_ds_row"
_DEFAULT_CMAP = "kbc_r"

#: Whether Selection1D takes a boolean ``mask``, so a selection need not become a list of rows.
_SELECTION1D_MASK = "mask" in Selection1D.param
#: Tag of the glyphs that only draw the legend entries of a DatashaderRenderer.
LEGEND_TAG = "datashader_legend"

#: Style options the DatashaderRenderer uses; the others only apply to the scatter glyph.
_DATASHADER_STYLE = {
    "cmap",
    "palette",
    "color",
    "alpha",
    "visible",
    "selection_color",
    "nonselection_color",
    "nonselection_alpha",
}

#: Style options of the scatter glyph that no longer apply to the markers drawn when zoomed in:
#: the colour comes from the aggregate's colour mapping instead.
_NOT_FOR_MARKERS = {"cmap", "palette", "color", "radius", "radius_dimension"}
# Style options that give the markers an alpha or a colour of the user's, which they then keep
# instead of the density alpha or colour.
_MARKER_ALPHA = ("alpha", "fill_alpha", "line_alpha")
_MARKER_COLOR = ("color", "fill_color", "line_color")


class _LivePlot:
    def _unplaced(self):
        return self.document is None and getattr(self, "comm", None) is None

    def _live(self):
        """Whether Python answers the browser: a Bokeh or Panel server session, or a Jupyter
        kernel through Panel's comms (not Pyodide, where Python runs in the browser, nor
        embedded output).

        Before ``document`` is set (while the plot is first built) the current document of the
        server session building it stands in for it.
        """
        if getattr(self, "comm", None) is not None:
            # Embedded output (HoloViews embeds a notebook plot without streams) has no comm
            # back to the kernel.
            return not _in_pyodide() and not _embedded()
        if getattr(self.renderer, "mode", None) != "server":
            return False
        doc = self.document if self.document is not None else _current_document()
        return doc is not None and doc.session_context is not None

    def _warn_once(self, key, msg):
        if key not in self._warned:
            self._warned.add(key)
            self.param.warning(msg)

    def _placement(self):
        if self._live():
            return "server"
        return "pending" if self._unplaced() else "static"


class _DatashaderPlot(_LivePlot, param.Parameterized):
    agg = param.Selector(
        default=None,
        objects=[None, "count", "sum", "mean", "min", "max", "count_cat", "entropy", "purity"],
        doc="""
        DatashaderRenderer reduction. None picks it from the colour: count_cat for a
        categorical color dimension, mean for a numeric one, count without one.""",
    )

    how = param.Selector(
        default="eq_hist",
        objects=["linear", "log", "cbrt", "eq_hist"],
        doc="Normalization before colormapping, as in tf.shade.",
    )

    shading = param.Selector(
        default="mix",
        objects=["mix", "predominance", "entropy"],
        doc="How count_cat is coloured (see DatashaderRenderer.shading).",
    )

    spread = param.Integer(
        default=0, bounds=(0, None), doc="Spread each non-empty pixel by this many pixels; overrides dynspread."
    )

    dynspread = param.Boolean(default=True, doc="Spread adaptively as tf.dynspread when spread is 0.")

    max_px = param.Integer(default=3, bounds=(0, None), doc="Largest radius dynspread may choose.")

    threshold = param.Number(default=0.5, bounds=(0, 1), doc="dynspread threshold.")

    align_to_map = param.Selector(
        default="auto",
        objects=["auto", True, False],
        doc="""
        Snap the aggregated view to a Web Mercator basemap's pixel grid (DatashaderRenderer.align_to_map):
        'auto' when the plot is overlaid on hv.Tiles.""",
    )

    def __init__(self, *args, **params):
        self._warned = set()
        self._legend_items = []
        self._session_watched = None
        self._comm_pushing = None
        super().__init__(*args, **params)

    def _above_threshold(self, element, threshold):
        if threshold is None or self.batched or element is None:
            return False
        return threshold == 0 or self._element_rows(element) > threshold

    def _server_options(self):
        return {"background": True, "unlocked": _panel_unlocked(), **self.hybrid_options}

    def _user_style(self, element):
        """The style options set on the element, as opposed to the backend's defaults."""
        options = self.lookup_options(element, "style").kwargs
        try:
            defaults = getattr(Store.options(backend=self.renderer.backend), type(element).__name__)
            defaults = defaults.groups["style"].kwargs
        except (AttributeError, KeyError):
            defaults = {}
        user = {}
        for k, v in options.items():
            default = defaults.get(k, Ellipsis)
            if v is default or (isinstance(v, Cycle) and isinstance(default, Cycle)):
                continue
            try:
                if bool(v == default):
                    continue
            except (TypeError, ValueError):
                pass
            user[k] = v
        return user

    def _range_names(self, plot):
        names = {}
        for axis in ("x", "y"):
            rng = self.handles[f"{axis}_range"]
            if rng.name in getattr(plot, f"extra_{axis}_ranges") and not self.subcoordinate_y:
                names[f"{axis}_range_name"] = rng.name
        return names

    def _renderer_style(self, user, style):
        if self.colorbar:
            self._warn_once("colorbar", "DatashaderRenderer does not draw a colorbar; colorbar=True is ignored.")
        props = {
            "how": self.how,
            "shading": self.shading,
            "spread": self.spread,
            "dynspread": self.dynspread,
            "max_px": self.max_px,
            "threshold": self.threshold,
            "align_to_map": self.align_to_map,
        }
        if getattr(self, "tile_mode", False):
            props["tile_mode"] = True
            props["tile_size"] = self.tile_size
        if "alpha" in user and isinstance(style.get("alpha"), int | float):
            props["alpha"] = round(255 * float(style["alpha"]))
            # Below min_alpha the density ramp would run backwards: shade such a layer flat.
            props["min_alpha"] = min(props["alpha"], 40)
        if "visible" in style:
            props["visible"] = bool(style["visible"])
        return props

    @staticmethod
    def _selection_style(user, style, props):
        for k in ("selection_color", "nonselection_color"):
            if k in user and isinstance(style.get(k), str):
                props[k] = style[k]
        if isinstance(style.get("nonselection_alpha"), int | float):
            props["nonselection_alpha"] = float(style["nonselection_alpha"])
        return props

    def _set_reduction(self, props, *, markers=False):
        if self.agg is not None:
            props["agg"] = self.agg
        if "alpha" in props and props["agg"] != "count_cat":
            self._warn_once(
                "alpha",
                f"alpha only sets the opacity of the densest pixels of a count_cat aggregate; it has no "
                f"effect on the agg={props['agg']!r} aggregate"
                + (" and only applies to the markers drawn when zoomed in." if markers else " and is ignored."),
            )

    def _cmap(self, style):
        cmap = style.get("cmap", style.get("palette"))
        return _DEFAULT_CMAP if cmap is None else cmap

    def _category_style(self, cmap, names, color_key=None):
        color_key = cmap if color_key is None else color_key
        if isinstance(color_key, dict):
            color_key = {str(k): v for k, v in color_key.items()}
            color_key = [color_key.get(n, self._default_nan) for n in names]
        else:
            color_key = process_cmap(color_key, len(names), categorical=True)
        return {
            "agg": "count_cat",
            "category": CATEGORY_COLUMN,
            "categories": names,
            "color_key": list(color_key),
            "values": None,
            "cmap": self._palette(cmap if not isinstance(cmap, dict) else _DEFAULT_CMAP),
        }

    @staticmethod
    def _palette(cmap):
        if isinstance(cmap, dict):
            cmap = list(cmap.values())
        return list(process_cmap(cmap, 256))

    def _update_legend(self, plot, renderer):
        """Legend entries for the DatashaderRenderer: its categories, or its label in an overlay."""
        if renderer.agg == "count_cat" and self.show_legend and renderer.categories:
            labels = list(renderer.categories)
            colors = list(renderer.color_key or [])[: len(labels)]
            if len(colors) < len(labels):
                labels = labels[: len(colors)]
        elif getattr(self, "_legend_label", None):
            labels, colors = [self._legend_label], [list(renderer.cmap)[-len(renderer.cmap) // 4]]
        else:
            labels = colors = []
        proxies = self.handles.get("legend_proxies", [])
        if [(p.name, p.glyph.fill_color) for p in proxies] == list(zip(labels, colors, strict=True)):
            return
        for proxy in proxies:
            self._remove_renderer(plot, proxy)
        # One glyph without visible points per entry: HoloViews' overlay legend keeps one item
        # per renderer. legend_label makes Bokeh add the legend if the plot has none.
        proxies = []
        for label, color in zip(labels, colors, strict=True):
            proxy = plot.scatter([np.nan], [np.nan], color=color, size=8, legend_label=label, name=label)
            proxy.tags = [LEGEND_TAG]
            proxies.append(proxy)
        self.handles["legend_proxies"] = proxies

    def _track_legend_items(self, plot):
        """Remembers the legend items that hold this plot's renderers.

        An overlay caches its legend items and merges the renderers of later frames into them,
        including items it has since dropped from the legend, so a removed renderer has to be
        taken out of those too.
        """
        own = [self.handles.get("glyph_renderer"), *self.handles.get("legend_proxies", [])]
        for legend in plot.legend:
            for item in legend.items:
                if item not in self._legend_items and any(r in item.renderers for r in own if r is not None):
                    self._legend_items.append(item)

    def _remove_renderer(self, plot, renderer):
        plot.renderers = [r for r in plot.renderers if r is not renderer]
        self._track_legend_items(plot)
        for item in self._legend_items:
            if renderer in item.renderers:
                item.renderers = [r for r in item.renderers if r is not renderer]
        self._legend_items = [item for item in self._legend_items if item.renderers]
        for legend in plot.legend:
            items = [it for it in legend.items if it.renderers]
            if len(items) != len(legend.items):
                legend.items = items
        for tool in plot.toolbar.tools:
            renderers = getattr(tool, "renderers", None)
            if isinstance(renderers, list) and renderer in renderers:
                tool.renderers = [r for r in renderers if r is not renderer]

    def _watch_session(self):
        doc = self.document if self.document is not None else _current_document()
        if doc is None or doc.session_context is None or self._session_watched is doc:
            return
        self._session_watched = doc
        # The document keeps its callbacks until the session ends, so they must not keep the
        # plot, and with it the rows, alive after the plot is cleaned up or dropped.
        ref = weakref.ref(self)

        def destroyed(session_context):
            plot = ref()
            if plot is not None:
                plot._stop_server()

        doc.on_session_destroyed(destroyed)

    def _push_over_comm(self):
        """Sends server answers to the browser through the plot's Jupyter comm.

        Panel sends a comm's browser only the changes Panel itself makes; the renderer's answers
        are set by Bokeh callbacks once Panel has applied the browser's message and released its
        hold of the document, so they reach the document's subscribers instead.
        """
        comm, doc = getattr(self, "comm", None), self.document
        pushing = self._comm_pushing
        if comm is None or doc is None or (pushing is not None and pushing[:2] == (doc, comm)):
            return
        self._unpush_over_comm()
        from panel.io.model import diff
        from panel.io.notebook import push

        ref = weakref.ref(self)

        def changed(event):
            plot = ref()
            model = getattr(event, "model", None)
            # Not the browser's own changes back to it, nor models HoloViews pushes itself.
            if plot is None or getattr(event, "setter", None) == comm.id:
                return
            if model not in plot._comm_models():
                return
            msg = diff(doc, events=[event])
            if msg is not None:
                push(doc, comm, msg=msg)

        self._comm_pushing = (doc, comm, changed)
        doc.on_change(changed)

    def _unpush_over_comm(self):
        pushing, self._comm_pushing = self._comm_pushing, None
        if pushing is not None:
            pushing[0].remove_on_change(pushing[2])


class _TrackPlot(param.Parameterized):
    """Draws the rows as tracks (``datashader_rs.Tracks``) when ``track`` names a dimension."""

    track = param.String(
        default=None,
        doc="""
        Dimension holding the track id of each row (a ship's MMSI, say). The rows are then
        drawn as tracks, ordered by track_time and broken at max_gap and max_jump, and
        aggregated on the server (a static frame without a live server); box, lasso and tap
        select whole tracks and hover shows the nearest track's id, points, time span and
        length. Needs datashader-rs.""",
    )

    track_time = param.String(default=None, doc="Dimension ordering the rows of each track.")

    max_gap = param.Parameter(
        default=None,
        doc="Break a track where consecutive points are further apart in time: a timedelta for a datetime "
        "track_time, otherwise a number in its unit.",
    )

    max_jump = param.Number(
        default=None,
        bounds=(0, None),
        doc="Break a track where consecutive points are further apart than this in the coordinates' units.",
    )

    track_density = param.Selector(
        default="segments",
        objects=["segments", "tracks"],
        doc="What a count counts: the segments over each pixel, or the tracks crossing it.",
    )

    track_coordinates = param.Selector(
        default="cartesian",
        objects=["cartesian", "mercator"],
        doc="'mercator' for Web Mercator metres (over hv.Tiles): hover then gives lengths in km on the ground.",
    )

    _tracks_service = None

    def _tracks_columns(self, element):
        import datashader_rs as rs

        from .tracks import TrackAggregationService

        xd, yd = element.kdims[:2] if len(element.kdims) >= 2 else element.dimensions()[:2]
        if self.invert_axes:
            xd, yd = yd, xd
        x = np.asarray(element.dimension_values(xd), dtype=float)
        y = np.asarray(element.dimension_values(yd), dtype=float)
        ids = element.dimension_values(self.track)
        time = None if self.track_time is None else element.dimension_values(self.track_time)
        tracks = rs.Tracks(
            x,
            y,
            ids,
            time,
            max_gap=self.max_gap,
            max_jump=self.max_jump,
            coordinates=self.track_coordinates,
        )
        return tracks, TrackAggregationService, xd, yd

    def _tracks_renderer(self, plot, element):
        tracks, service_cls, xd, yd = self._tracks_columns(element)
        style, user = self.style[self.cyclic_index], self._user_style(element)
        props = self._selection_style(user, style, self._renderer_style(user, style))
        color = getattr(self, "by", None) or style.get("color")
        if isinstance(color, dim):
            if color.ops:
                raise ValueError("tracks require a dimension name, not a color transform")
            color = color.dimension
        column = element.get_dimension(color) if isinstance(color, str | Dimension) else None
        name = None if column is None else column.name
        values, categories = {}, {}
        if name is not None:
            data = element.dimension_values(name)
            if (
                getattr(self, "by", None)
                or self.agg in ("count_cat", "entropy", "purity")
                or data.dtype.kind not in "iuf"
            ):
                categories[name] = pd.Categorical(data)
            else:
                values[name] = data
        service = service_cls(tracks, values=values, categories=categories, density=self.track_density)
        cmap = self._cmap(style)
        if categories:
            names = [str(c) for c in service.category_names(name)]
            props.update(self._category_style(cmap, names, getattr(self, "color_key", None)))
            props["category"] = name
            props["max_server_pixels"] = min(4_000_000, 16_000_000 // max(1, len(names)))
        else:
            props.update(
                cmap=self._palette(cmap),
                agg="mean" if values else "count",
                values=name if values else None,
            )
        self._set_reduction(props)
        self._tracks_service = service
        return DatashaderRenderer(
            aggregation="server", x=xd.name, y=yd.name, selection_policy="mask", **self._range_names(plot), **props
        )

    def _tracks_place(self, mode):
        renderer, service = self.handles["aggregate_renderer"], self._tracks_service
        if mode == "server":
            renderer.static_aggregate = None
            service.attach(renderer, **self._server_options())
            self._watch_session()
            self._push_over_comm()
        elif mode == "static" and renderer.static_aggregate is None:
            renderer._stop_aggregate_requests(service.handle)
            self._unpush_over_comm()
            self._warn_once("server", "No live server: zooming will not re-aggregate the initial view.")
            xr, yr = self.handles["x_range"], self.handles["y_range"]
            width, height = capped_frame_size(
                self.frame_width or self.width or 600,
                self.frame_height or self.height or 400,
                renderer.max_server_pixels,
                renderer.max_server_bytes,
                frame_bytes_per_pixel(renderer.agg, len(renderer.categories or [])),
            )
            renderer.static_aggregate = service.handle(
                dict(
                    x_range=sorted((xr.start, xr.end)),
                    y_range=sorted((yr.start, yr.end)),
                    width=width,
                    height=height,
                    agg=renderer.agg,
                    column=renderer._reduction_column,
                )
            )

    def _tracks_init_glyphs(self, plot, element):
        renderer = self._tracks_renderer(plot, element)
        plot.renderers.append(renderer)
        # HoloViews' Selection1D callback attaches to `selected`; the stream events come from
        # the renderer's selection instead (_tracks_watch_selection).
        self.handles.update(
            aggregate_renderer=renderer,
            glyph_renderer=renderer,
            glyph=renderer,
            source=renderer.source,
            cds=renderer.source,
            selected=renderer.source.selected,
        )
        self._legend_label = element.label if self.overlaid else None
        self._update_legend(plot, renderer)
        self._tracks_watch_selection(renderer)
        self._tracks_place(self._placement())

    def _tracks_update_glyphs(self, element, ranges):
        plot = self.handles["plot"]
        self._tracks_stop()
        self._track_legend_items(plot)
        old = self.handles.pop("glyph_renderer")
        index = plot.renderers.index(old)
        self._remove_renderer(plot, old)
        self.handles.pop("aggregate_renderer", None)
        for proxy in self.handles.pop("legend_proxies", []):
            self._remove_renderer(plot, proxy)
        kept = list(plot.renderers)
        self._tracks_init_glyphs(plot, element)
        plot.renderers = [*kept[:index], *plot.renderers[len(kept) :], *kept[index:]]

    def _tracks_stop(self):
        if self._tracks_service is not None:
            self.handles["aggregate_renderer"]._stop_aggregate_requests(self._tracks_service.handle)
            self._tracks_service = None

    def _tracks_tools(self, tools):
        from .tracks import TRACK_TOOLTIPS

        for i, tool in enumerate(tools):
            if tool == "box_select" or type(tool) is BoxSelectTool:
                tools[i] = DatashaderPointPlot._select_tool(DatashaderBoxSelectTool, tool)
                self.handles["box_select"] = tools[i]
            elif tool == "lasso_select" or type(tool) is LassoSelectTool:
                tools[i] = DatashaderPointPlot._select_tool(DatashaderLassoSelectTool, tool)
                self.handles["lasso_select"] = tools[i]
            elif tool == "tap" or type(tool) is TapTool:
                tools[i] = DatashaderPointPlot._select_tool(DatashaderTapTool, tool)
            elif tool == "hover" or type(tool) is HoverTool:
                tools[i] = DatashaderHoverTool(rows=True, tooltips=TRACK_TOOLTIPS)
                self.handles.pop("hover", None)
        box, lasso = self.handles.get("box_select"), self.handles.get("lasso_select")
        if box is not None and lasso is not None:
            box.js_link("mode", lasso, "mode")
            lasso.js_link("mode", box, "mode")
        return tools

    def _tracks_watch_selection(self, renderer):
        streams = [s for cb in self.callbacks for s in cb.streams if isinstance(s, Selection1D)]
        if not streams:
            return
        n = len(self._tracks_service)

        def on_selection(attr, old, new):
            mask = renderer.selection_mask(n)
            if _SELECTION1D_MASK:
                selection = {"mask": mask}
            else:
                selection = {"index": [] if mask is None else np.flatnonzero(mask).tolist()}
            for stream in streams:
                stream.event(**selection)

        renderer.on_change("selection", on_selection)


class DatashaderPointPlot(_TrackPlot, _DatashaderPlot, PointPlot):
    """A ``PointPlot`` that draws through a ``DatashaderRenderer`` above ``datashade_threshold`` rows.

    A categorical ``color`` dimension is aggregated with ``count_cat`` and coloured from ``cmap``,
    a numeric one with ``mean``, and without one the points are counted and shaded with
    ``cmap``. ``hover`` becomes a ``DatashaderHoverTool`` and box and lasso select become
    ``DatashaderBoxSelectTool`` and ``DatashaderLassoSelectTool``. When an update crosses the
    threshold the renderer is swapped in place, keeping the source and its streams.
    """

    datashade_threshold = param.Integer(
        default=100_000,
        bounds=(0, None),
        allow_None=True,
        doc="""
        Rows above which the points are drawn by a DatashaderRenderer; at or below it they
        are drawn as a scatter glyph. 0 always uses the DatashaderRenderer, None never.""",
    )

    server_threshold = param.Integer(
        default=10_000_000,
        bounds=(0, None),
        allow_None=True,
        doc="""
        Rows above which the points stay in Python while a Bokeh or Panel server session or a
        Jupyter kernel (through Panel's comms) answers the browser, behind a
        datashader_bokeh.ViewportHybrid: wide views are aggregated there, and the rows of a
        box around a small view are sent to the browser, which draws the views inside the box
        itself. Without one (hv.save, static HTML, embedded output) every row goes to the
        browser as below it, with a warning. None never keeps the rows in Python.""",
    )

    hybrid_options = param.Dict(
        default={},
        doc="""
        Further ViewportHybrid arguments for plots above server_threshold, such as budget,
        min_margin, preview_frames or background (True by default). The plot sets
        extra_columns and row_column itself, and unlocked to Panel's unlocked (1.11 and
        later), so frames are written without Bokeh's document lock; unlocked=None turns
        that off.""",
    )

    source = param.Parameter(
        default=None,
        doc="""
        A Parquet file written by datashader_rs.write_parquet (its path or a
        datashader_rs.ParquetPoints), or a GeoParquet file of points (its path, a
        datashader_rs.GeoParquetFile or what datashader_rs.read_parquet gives for it),
        holding the element's points, for datasets larger than memory. The element then only names the dimensions
        (an empty DataFrame with the same columns will do): in a live session the plot serves
        the file through a ViewportHybrid, which reads only the row groups each view meets, and
        Selection1D streams get rows of the data the file was written from. The key dimensions
        are the file's coordinates and the color dimension one of its columns, with the file's
        categories. GeoParquet longitude and latitude are drawn in Web Mercator metres
        (datashader_bokeh.holoviews.from_geoparquet builds the element).""",
    )

    tile_mode = param.Boolean(
        default=False,
        doc="""
        Over hv.Tiles, draw whole XYZ tiles, cached per tile and shaded with one normalization per
        zoom, so that panning and zooming back redraw cached tiles (DatashaderRenderer.tile_mode).
        In a server session the tiles are aggregated by the ViewportHybrid's service.""",
    )

    tile_size = param.Selector(
        default=None,
        objects=[None, 256, 512],
        doc="Tile size in device pixels in tile mode; None picks by pixel ratio.",
    )

    points_threshold = param.Integer(
        default=50_000,
        bounds=(0, None),
        doc="""
        Most rows in view that are drawn as scatter markers instead of the aggregate, with the
        element's style (size, marker, alpha, ...) and the aggregate's colours. Without an
        explicit alpha the markers are faded by how much they overlap in the view, and without a
        colour dimension or an explicit colour they take the colour the aggregate has around
        each, so they show the density the aggregate did. Zooming out to more than 1.25 times as many rows brings
        the aggregate back. 0 always aggregates.""",
    )

    labels = param.ClassSelector(
        default=None,
        class_=(bool, str),
        doc="""
        Name the clusters of a categorical dimension with a DatashaderLabels renderer: True
        for the categorical color dimension, or the name of a dimension of the element.""",
    )

    fine_labels = param.String(
        default=None,
        doc="""
        A finer categorical dimension (subtypes of ``labels``) whose names replace a cluster's
        label once it fills enough of the view.""",
    )

    label_options = param.Dict(
        default={},
        doc="Further DatashaderLabels properties, such as font_size, max_labels or category_colors.",
    )

    time = param.String(
        default=None,
        doc="""
        A dimension of the element with the time of each point (datetimes or numbers of
        milliseconds since the epoch), sent to the browser for time_window. Applies while the
        rows are in the browser, not above server_threshold.""",
    )

    time_window = param.Tuple(
        default=None,
        length=2,
        doc="""
        Draw only the points whose time is in [start, end) (datetimes or milliseconds, None
        for an open side); needs ``time``. To move it without re-rendering the element, link a
        datashader_bokeh.time_slider with ``hooks=[slider.hook]`` or a stream with
        ``hooks=[time_window_hook(stream)]``.""",
    )

    def __init__(self, element, plot=None, **params):
        self._datashaded = None
        self._scatter_hover = None
        self._ds_hover = None
        self._categories = None
        self._label_names = {}
        self._label_by = False
        self._swap_data = None
        self._swapping = False
        self._hybrid = None
        self._hybrid_columns = None
        # The key and columns the current ViewportHybrid was made from, to tell new rows from old.
        self._hybrid_source = None
        # Whether the rows wait in _hybrid_columns for the document to decide where they go.
        self._undecided = False
        self._source_points = None
        # Renderer columns standing for columns of the source file with other names.
        self._source_aliases = {}
        super().__init__(element, plot=plot, **params)

    # Mode

    def _points(self):
        """The source file as a ``datashader_rs.ParquetPoints``, or None."""
        if self.source is None:
            return None
        if self._source_points is None:
            try:
                from datashader_rs.geoarrow import GeoParquetFile
                from datashader_rs.geoparquet import GeoParquetPoints, is_geoparquet
            except ImportError:
                GeoParquetFile = GeoParquetPoints = is_geoparquet = None
            source = self.source
            # The hybrid bins float32 offsets from an origin, so longitude and latitude are read
            # as Web Mercator metres.
            if is_geoparquet is not None and (
                isinstance(source, GeoParquetFile) or (isinstance(source, (str, os.PathLike)) and is_geoparquet(source))
            ):
                self._source_points = GeoParquetPoints(source, projected=True)
            elif is_geoparquet is not None and isinstance(source, GeoParquetPoints) and source.coordinates == "lnglat":
                self._source_points = GeoParquetPoints(source.file, projected=True)
            elif isinstance(source, (str, os.PathLike)):
                from datashader_rs import read_parquet

                self._source_points = read_parquet(source)
            else:
                self._source_points = source
        return self._source_points

    def _element_rows(self, element):
        points = self._points()
        return len(points) if points is not None else len(element)

    def _get_range_extents(self, element, ranges, range_type, xdim, ydim, zdim):
        points = self._points()
        extent = None if points is None or element is None else points.extent
        if extent is not None:
            # The element only names the dimensions: the data range of the coordinates is the
            # file's, so the plot opens on the data rather than on an empty frame's 0..1.
            ranges = _with_data_spans(ranges, element.kdims[:2], (extent[:2], extent[2:]))
        return super()._get_range_extents(element, ranges, range_type, xdim, ydim, zdim)

    def _mode(self, element):
        """'scatter', 'client' (the browser aggregates every row) or 'hybrid' (ViewportHybrid),
        or 'tracks' when the rows are drawn as tracks."""
        if self.track:
            return "tracks"
        if not self._above_threshold(element, self.datashade_threshold):
            return "scatter"
        if not self._above_server_threshold(element):
            return "client"
        placement = self._placement()
        if placement == "server":
            if _has_datashader_rs():
                return "hybrid"
            rows = self._element_rows(element)
            if self.source is not None:
                msg = (
                    f"source has {rows:,} rows and requires datashader-rs on the server; "
                    "without it, no rows from the source are sent to the browser."
                )
            else:
                msg = (
                    f"{rows:,} rows is above server_threshold ({self.server_threshold:,}), but aggregating on the "
                    "server needs datashader-rs; every row is sent to the browser instead."
                )
            self._warn_once("datashader_rs", msg)
        elif placement == "pending" and _has_datashader_rs():
            # HoloViews builds the plot before it hands it its comm and document, which say
            # whether Python will answer the browser. The rows wait for them rather than being
            # encoded for the browser first: 'pending' until the document is set.
            return "pending"
        return "client"

    def _datashade(self, element):
        return self._mode(element) != "scatter"

    def _above_server_threshold(self, element):
        if self.source is not None:
            # The rows of a file can only be served.
            return element is not None
        return (
            self.server_threshold is not None
            and element is not None
            and self._element_rows(element) > self.server_threshold
        )

    @property
    def document(self):
        return self._document

    @document.setter
    def document(self, doc):
        PointPlot.document.fset(self, doc)
        if self.track:
            if doc is not None and self._tracks_service is not None:
                self._tracks_place(self._placement())
            return
        # The plot is built before HoloViews hands it its document, which decides where rows
        # held back while building go. A mode chosen without it (by a session's current
        # document) may not hold for this one: nothing has been sent to a browser yet, so the
        # swap is free.
        frame = getattr(self, "current_frame", None)
        if doc is None or self._datashaded is None or "plot" not in self.handles:
            return
        mode = self._mode(frame)
        if self._undecided:
            self._decide(mode)
        elif mode != self._shown_mode():
            self._swap(frame, getattr(self, "current_ranges", None) or {})
            # Outside _update_glyphs nothing else hands the swapped frame's columns to the
            # source, which _swap cleared; a ViewportHybrid holds its own.
            swapped, self._swap_data = self._swap_data, None
            renderer = self.handles.get("glyph_renderer")
            if swapped is not None and self._hybrid is None and not self._undecided:
                self.handles["source"].data = swapped[1][0]
            if isinstance(renderer, DatashaderRenderer):
                self._apply_selected(renderer)
        self._warn_no_server(frame)

    def _decide(self, mode):
        """Hands the rows held back while the plot was built to a ViewportHybrid or the browser."""
        self._undecided = False
        renderer = self.handles["glyph_renderer"]
        if mode == "hybrid":
            self._start_hybrid(renderer)
            self._sync_labels(self.handles["plot"], renderer)
        else:
            columns, self._hybrid_columns = self._hybrid_columns, None
            if columns is not None:
                renderer.source.data = columns
        # The rows of a source file are only known once its ViewportHybrid has them.
        self._apply_selected(renderer)

    def _shown_mode(self):
        if not self._datashaded:
            return "scatter"
        if self._hybrid is not None:
            return "hybrid"
        return "pending" if self._undecided else "client"

    def _warn_no_server(self, element):
        if self._shown_mode() == "client" and self._above_server_threshold(element) and not self._live():
            rows = self._element_rows(element)
            if self.source is not None:
                msg = (
                    f"source has {rows:,} rows and requires a Bokeh or Panel server session; "
                    "without one, no rows from the source are sent to the browser."
                )
            else:
                msg = (
                    f"{rows:,} rows is above server_threshold ({self.server_threshold:,}): in a Bokeh or "
                    "Panel server session they would stay on the server; here every row is sent to the browser."
                )
            self._warn_once("server", msg)

    # Tools

    def _init_tools(self, element, callbacks=None):
        tools = super()._init_tools(element, callbacks)
        if self.track:
            return self._tracks_tools(tools)
        for i, tool in enumerate(tools):
            if tool == "box_select" or type(tool) is BoxSelectTool:
                tools[i] = self._select_tool(DatashaderBoxSelectTool, tool)
                self.handles["box_select"] = tools[i]
            elif tool == "lasso_select" or type(tool) is LassoSelectTool:
                tools[i] = self._select_tool(DatashaderLassoSelectTool, tool)
                self.handles["lasso_select"] = tools[i]
        box, lasso = self.handles.get("box_select"), self.handles.get("lasso_select")
        if box is not None and lasso is not None:
            box.js_link("mode", lasso, "mode")
            lasso.js_link("mode", box, "mode")
        self._scatter_hover = self.handles.get("hover")
        if self._datashade(element) and self._scatter_hover is not None:
            self._ds_hover = DatashaderHoverTool(renderers=[])
            tools[tools.index(self._scatter_hover)] = self._ds_hover
            del self.handles["hover"]
        return tools

    @staticmethod
    def _select_tool(cls, tool):
        if isinstance(tool, str):
            return cls()
        props = tool.properties_with_values(include_defaults=False)
        # HoloViews links box and lasso modes on the originals; the copies are linked again.
        props.pop("js_property_callbacks", None)
        return cls(**props)

    def _swap_hover(self, datashade):
        old, new = (self._scatter_hover, self._ds_hover) if datashade else (self._ds_hover, self._scatter_hover)
        if self._scatter_hover is None:
            return
        if datashade and new is None:
            new = self._ds_hover = DatashaderHoverTool(renderers=[])
        toolbar = self.handles["plot"].toolbar
        toolbar.tools = [new if t is old else t for t in toolbar.tools]
        if datashade:
            self.handles.pop("hover", None)
        else:
            self.handles["hover"] = new

    # Data and style

    def get_data(self, element, ranges, style):
        # A swap builds the new glyph from this frame and _update_glyphs then asks for the
        # same frame's data again; reusing it avoids encoding the categories twice.
        swapped, self._swap_data = self._swap_data, None
        if swapped is not None and swapped[0] is element:
            return tuple(dict(d) for d in swapped[1])
        data, mapping, props = self._frame_data(element, ranges, style)
        if self._swapping:
            self._swap_data = (element, (dict(data), dict(mapping), dict(props)))
        return data, mapping, props

    def _frame_data(self, element, ranges, style):
        if not self._datashade(element):
            return super().get_data(element, ranges, style)
        dims = element.dimensions(label=True)
        xidx, yidx = (1, 0) if self.invert_axes else (0, 1)
        data = {}
        if not self.static_source:
            data[dims[0]] = _column_values(element, 0)
            data[dims[1]] = _column_values(element, 1)
        mapping = {"x": dims[xidx], "y": dims[yidx]}
        props = self._shading_props(element, style)
        props.update(self._color_props(element, ranges, style, data))
        self._set_reduction(props, markers=self.points_threshold)
        self._label_columns(element, style, data, props)
        mode = self._mode(element)
        self._time_props(element, data, props, mode)
        # A server-mode renderer hands the plot its document next, which decides it.
        if mode == "client" and not (self.document is None and getattr(self.renderer, "mode", None) == "server"):
            self._warn_no_server(element)
        if mode in ("hybrid", "pending"):
            # The rows go to the ViewportHybrid, which sends the browser boxes of them, or wait
            # for the document to decide.
            if not self.static_source:
                self._hybrid_columns = data
            data = {}
        return data, mapping, props

    def _time_props(self, element, data, props, mode):
        """The ``time`` column (milliseconds) and ``time_window`` of the renderer."""
        props["time"] = None
        props["time_window"] = None
        if self.time is None or self.static_source:
            return
        if mode in ("hybrid", "pending"):
            self._warn_once(
                "time", "time windows apply to rows held in the browser; above server_threshold they are ignored."
            )
            return
        if self.time not in element:
            self._warn_once("time", f"time={self.time!r} is not a dimension of the element; no time window is drawn.")
            return
        data[TIME_COLUMN] = _epoch_ms(element.dimension_values(self.time))
        props["time"] = TIME_COLUMN
        if self.time_window is not None:
            props["time_window"] = tuple(_window_ms(v) for v in self.time_window)

    def _apply_transforms(self, element, data, ranges, style, group=None):
        if self._datashade(element):
            return style
        return super()._apply_transforms(element, data, ranges, style, group)

    def _shading_props(self, element, style):
        user = self._user_style(element)
        if self.points_threshold:
            ignored = sorted(
                k
                for k, v in user.items()
                if k not in _DATASHADER_STYLE and (k in _NOT_FOR_MARKERS or isinstance(v, dim | Dimension))
            )
        else:
            ignored = sorted(k for k in user if k not in _DATASHADER_STYLE)
        if ignored:
            self._warn_once(
                "style",
                f"{', '.join(ignored)} {'has' if len(ignored) == 1 else 'have'} no effect when the points are "
                f"drawn by a DatashaderRenderer and {'is' if len(ignored) == 1 else 'are'} ignored.",
            )
        return self._selection_style(user, style, self._renderer_style(user, style))

    def _color_dim(self, element, style):
        color = style.get("color")
        if isinstance(color, Dimension):
            color = dim(color)
        elif isinstance(color, str) and validate("color", color) is not True and color in element:
            color = dim(element.get_dimension(color))
        if isinstance(color, dim):
            if color.applies(element):
                return color
            self._warn_once("color", f"color dim transform {color!r} could not be applied to the element.")
        elif color is not None and "color" in self._user_style(element):
            self._warn_once(
                "scalar_color",
                "A single color has no effect on the aggregate drawn by a DatashaderRenderer; set cmap instead."
                + (" It still colours the markers drawn when few points are in view." if self.points_threshold else ""),
            )
        return None

    def _color_props(self, element, ranges, style, data):
        cmap = self._cmap(style)
        color = self._color_dim(element, style)
        count = {"agg": "count", "cmap": self._palette(cmap), "values": None, "category": None}
        if color is None:
            return count
        mean = {"agg": "mean", "values": VALUES_COLUMN, "category": None, "cmap": count["cmap"]}
        points = self._points()
        if points is not None:
            name = getattr(color.dimension, "name", None)
            if name not in points.names or color.ops:
                raise ValueError(f"the color of a plot with a source must be a column of the file, got {color!r}")
            if points.dtype(name) != "dictionary":
                self._source_aliases[VALUES_COLUMN] = name
                return mean
            self._source_aliases[CATEGORY_COLUMN] = name
            self._categories = points.categories(name)
            values = None
        elif self.static_source:
            # The source keeps the columns of the frame that filled it.
            values = None
            source = self.handles["source"].data
            if VALUES_COLUMN in source:
                return mean
            if CATEGORY_COLUMN not in source or self._categories is None:
                return count
        else:
            values = color.apply(element, ranges=ranges, flat=True)
        kind = getattr(getattr(values, "dtype", None), "kind", None)
        if values is not None and kind in "iuf":
            data[VALUES_COLUMN] = np.asarray(values, dtype=np.float32)
            return mean
        if values is not None:
            factors = ranges.get(dim_range_key(color), {}).get("factors")
            if kind == "b":
                values = np.asarray(values).astype(str)
                factors = None if factors is None else [str(f) for f in factors]
            try:
                codes, names = categorical_codes(values, factors)
            except ValueError:
                self._warn_once(
                    "categories",
                    f"{color!r} has more than {MAX_CATEGORIES} categories; the points are counted instead.",
                )
                return count
            data[CATEGORY_COLUMN] = np.asarray(codes, dtype=np.int16)
            self._categories = list(names)
        return self._category_style(cmap, self._categories)

    # Labels

    def _label_dimension(self, element, style, props):
        """The dimension ``labels`` names, None when it is the renderer's category column, or
        False without labels."""
        if self.labels is True:
            return None
        if self.labels in (None, False):
            return False
        color = self._color_dim(element, style)
        if props.get("category") == CATEGORY_COLUMN and color is not None and str(color) == str(dim(self.labels)):
            return None
        return self.labels

    def _label_columns(self, element, style, data, props):
        """Codes of the label dimensions in ``data``, and their names kept for the labels renderer."""
        self._label_by = self._label_dimension(element, style, props)
        for key, name, column in (
            ("by", self._label_by, LABEL_COLUMN),
            ("fine_by", self.fine_labels, FINE_LABEL_COLUMN),
        ):
            if name in (None, False) or self.static_source or name not in element:
                continue
            try:
                codes, names = categorical_codes(element.dimension_values(name))
            except ValueError:
                self._warn_once(
                    f"labels_{key}", f"{name!r} has more than {MAX_CATEGORIES} categories; it is not labelled."
                )
                self._label_names.pop(key, None)
                continue
            data[column] = np.asarray(codes, dtype=np.int16)
            self._label_names[key] = None if names is None else list(names)

    def _label_props(self, renderer):
        by = self._label_by
        if by is False:
            return None
        if by is None and renderer.category is None:
            self._warn_once("labels", "labels=True needs a categorical color dimension; no labels are drawn.")
            return None
        if by is not None and "by" not in self._label_names:
            return None
        props = {"by": None, "categories": None, "fine_by": None, "fine_categories": None}
        if by is not None:
            props.update(by=LABEL_COLUMN, categories=self._label_names["by"])
        if self.fine_labels is not None and "fine_by" in self._label_names:
            props.update(fine_by=FINE_LABEL_COLUMN, fine_categories=self._label_names["fine_by"])
        return props

    def _sync_labels(self, plot, renderer):
        """Adds, updates or removes the DatashaderLabels of ``renderer``."""
        labels = self.handles.get("labels")
        props = self._label_props(renderer)
        if props is None:
            if labels is not None:
                labels.stop_serving()
                self._remove_renderer(plot, self.handles.pop("labels"))
            return
        props.update(self.label_options)
        if labels is None or labels.points is not renderer:
            if labels is not None:
                labels.stop_serving()
                self._remove_renderer(plot, labels)
            labels = self.handles["labels"] = DatashaderLabels(points=renderer, **props)
            plot.renderers.append(labels)
        else:
            labels.update(**{k: v for k, v in props.items() if getattr(labels, k) != v})
        if self._hybrid is not None:
            # Views the browser holds no rows of get their anchors from the server.
            self._hybrid.serve_labels(labels)

    # Glyphs

    def _glyph_properties(self, plot, element, source, ranges, style, group=None):
        props = super()._glyph_properties(plot, element, source, ranges, style, group)
        if self._datashade(element):
            self._legend_label = props.pop("legend_label", None)
        return props

    def _init_glyph(self, plot, mapping, properties):
        if not self._datashade(self.current_frame):
            self._datashaded = False
            return super()._init_glyph(plot, mapping, properties)
        self._datashaded = True
        props = dict(properties, **mapping)
        props.pop("legend_field", None)
        props.update(self._range_names(plot))
        renderer = DatashaderRenderer(**props)
        plot.renderers.append(renderer)
        mode = self._mode(self.current_frame)
        self._undecided = mode == "pending"
        if mode == "hybrid":
            self._start_hybrid(renderer)
        self._init_points(plot, renderer, props)
        if self._ds_hover is not None:
            self._ds_hover.point_tooltips = self._point_tooltips(renderer)
            self._ds_hover.renderers = [*self._ds_hover.renderers, renderer]
        self._update_legend(plot, renderer)
        self._sync_labels(plot, renderer)
        self._watch_selection(renderer)
        return renderer, renderer

    def _update_glyph(self, renderer, properties, mapping, glyph, source, data):
        if not isinstance(renderer, DatashaderRenderer):
            return super()._update_glyph(renderer, properties, mapping, glyph, source, data)
        props = {k: v for k, v in dict(properties, **mapping).items() if k not in ("source", "legend_field")}
        if data is not None and not self.static_source and self._hybrid is None:
            self._update_datasource(source, data)
        changed = {}
        for k, v in props.items():
            try:
                same = getattr(renderer, k) == v
                same = bool(np.all(same)) if not isinstance(same, bool) else same
            except (TypeError, ValueError):
                same = False
            if not same:
                changed[k] = v
        # values and category before agg: the renderer checks that the reduction's column is set.
        for k in ("values", "category", "categories"):
            if k in changed:
                setattr(renderer, k, changed.pop(k))
        renderer.update(**changed)
        if self._hybrid is not None and self._hybrid_columns is not None:
            self._start_hybrid(renderer)
        self._update_points(renderer)
        self._update_legend(self.handles["plot"], renderer)
        self._sync_labels(self.handles["plot"], renderer)
        self._apply_selected(renderer)

    def _update_selected(self, cds):
        renderer = self.handles.get("glyph_renderer")
        if isinstance(renderer, DatashaderRenderer):
            return
        super()._update_selected(cds)

    def _apply_selected(self, renderer):
        """The ``selected`` option as the renderer's selection over the frame's rows.

        Indices outside the rows are ignored, as the scatter glyph ignores them. A renderer
        without rows is skipped: on a swap HoloViews builds the glyph over the cleared source
        and updates it again once the source has the new frame's data.
        """
        if self.selected is None:
            return
        rows = self._rows(renderer)
        if not rows:
            return
        index = np.asarray(self.selected, dtype=int).ravel()
        mask = np.zeros(rows, dtype=bool)
        mask[index[(index >= 0) & (index < rows)]] = True
        renderer.set_selection(mask)

    # Markers when zoomed in

    def _init_points(self, plot, renderer, props):
        """Adds the scatter glyph that draws the rows in view when there are few of them."""
        self.handles.pop("points_renderer", None)
        if not self.points_threshold:
            return
        style = {
            k: v
            for k, v in self.style[self.cyclic_index].items()
            if k not in _NOT_FOR_MARKERS and not isinstance(v, dim | Dimension | Cycle)
        }
        if isinstance(style.get("angle"), int | float):
            style["angle"] = np.deg2rad(style["angle"])
        glyph_props = mpl_to_bokeh(style)
        for k in ("x_range_name", "y_range_name"):
            if k in props:
                glyph_props[k] = props[k]
        glyph_props["color"] = self._points_color(renderer)
        glyph = plot.scatter(
            x=renderer.x,
            y=renderer.y,
            source=ColumnDataSource({name: [] for name in renderer._points_columns()}),
            **glyph_props,
        )
        renderer.update(
            points_renderer=glyph,
            points_threshold=self.points_threshold,
            points_density_alpha=self._points_density_alpha(),
            points_density_color=self._points_density_color(),
        )
        self.handles["points_renderer"] = glyph

    def _points_density_alpha(self):
        """Whether the markers are faded by their overlap: not when the element sets an alpha."""
        user = self._user_style(self.current_frame)
        return not any(k in user for k in _MARKER_ALPHA)

    def _points_density_color(self):
        """Whether the markers of a count are coloured by how many are around each: not when the
        element sets a colour."""
        user = self._user_style(self.current_frame)
        return not any(k in user for k in _MARKER_COLOR)

    def _points_color(self, renderer):
        """The markers' colour: the aggregate's colour per category, the colormap over the
        values of a numeric colour dimension, otherwise the element's colour."""
        if renderer.agg == "count_cat" or renderer.category is not None:
            return renderer.points_color()
        if renderer.values is not None:
            values = self._column(renderer, renderer.values)
            if self._points() is not None:
                # Not every row of the file: its statistics.
                span = self._points().column_range(self._source_aliases[VALUES_COLUMN])
                low, high = span or (0.0, 1.0)
            else:
                low, high = _finite_range(np.asarray(values if values is not None else [], dtype=float)) or (0.0, 1.0)
            mapper = LinearColorMapper(palette=list(renderer.cmap), low=low, high=high)
            return {"field": renderer.values, "transform": mapper}
        color = self.style[self.cyclic_index].get("color")
        if isinstance(color, str) and validate("color", color) is True:
            return color
        return renderer.points_color()

    def _point_tooltips(self, renderer):
        """Tooltip rows for a marker, as HoloViews' scatter hover lists them: the coordinates and
        the colour dimension, under the element's dimension labels."""
        element = self.current_frame
        dims = element.dimensions()
        xdim, ydim = (dims[1], dims[0]) if self.invert_axes else (dims[0], dims[1])
        rows = [(xdim.pprint_label, f"@{{{renderer.x}}}"), (ydim.pprint_label, f"@{{{renderer.y}}}")]
        color = self._color_dim(element, self.style[self.cyclic_index])
        column = renderer.category or renderer.values
        if color is not None and column is not None:
            label = getattr(color.dimension, "pprint_label", None) or str(color)
            rows.append((label, f"@{{{column}}}"))
        return rows

    def _update_points(self, renderer):
        glyph = self.handles.get("points_renderer")
        if glyph is None:
            return
        renderer.points_threshold = self.points_threshold
        renderer.points_density_alpha = self._points_density_alpha()
        renderer.points_density_color = self._points_density_color()
        color = self._points_color(renderer)
        old = _color_spec(glyph.glyph.fill_color)
        if old == _color_spec(color):
            return
        for kind in ("glyph", "selection_glyph", "nonselection_glyph", "hover_glyph", "muted_glyph"):
            g = getattr(glyph, kind, None)
            if g is None or g == "auto":
                continue
            for prop in ("fill_color", "line_color"):
                if _color_spec(getattr(g, prop)) == old:
                    setattr(g, prop, color)

    def _swap(self, element, ranges):
        plot = self.handles["plot"]
        datashade = self._datashade(element)
        self._stop_server()
        old = self.handles.get("glyph_renderer")
        before = plot.renderers[: plot.renderers.index(old)] if old in plot.renderers else None
        self._remove_renderer(plot, old)
        points = self.handles.pop("points_renderer", None)
        if points is not None:
            self._remove_renderer(plot, points)

        if "labels" in self.handles:
            labels = self.handles.pop("labels")
            labels.stop_serving()
            self._remove_renderer(plot, labels)
        for proxy in self.handles.pop("legend_proxies", []):
            self._remove_renderer(plot, proxy)
        if datashade != self._datashaded:
            self._swap_hover(datashade)
        source = self.handles["source"]
        # The new frame's data replaces the source's, without the other mode's columns.
        source.data = {}
        self.current_frame = element
        # static_source still describes the previous frame here, and get_data's result is
        # reused by _update_glyphs, so it must not leave out the columns of the cleared source.
        self.static_source = False
        self._swapping = True
        kept = list(plot.renderers)
        try:
            self._init_glyphs(plot, element, ranges, source)
        finally:
            self._swapping = False
        if before is not None:
            # The new glyphs are appended; they take the old one's place, so the elements
            # overlaid after this one stay on top (renderers of one level paint in list order).
            added = [r for r in plot.renderers if r not in kept]
            head = [r for r in kept if r in before]
            plot.renderers = [*head, *added, *(r for r in kept if r not in before)]
        self.handles["previous_id"] = None

    def _init_glyphs(self, plot, element, ranges, source):
        if self.track:
            return self._tracks_init_glyphs(plot, element)
        return super()._init_glyphs(plot, element, ranges, source)

    def _update_glyphs(self, element, ranges, style):
        if self.track:
            return self._tracks_update_glyphs(element, ranges)
        self._track_legend_items(self.handles["plot"])
        if self._datashaded is not None and self._mode(element) != self._shown_mode():
            self._swap(element, ranges)
        try:
            super()._update_glyphs(element, ranges, style)
        finally:
            self._swap_data = None

    # Rows on the server

    def _start_hybrid(self, renderer):
        """Hands the frame's columns to a new ViewportHybrid, replacing the previous one, unless
        they are the columns it already has."""
        columns, self._hybrid_columns = self._hybrid_columns, None
        if columns is None:
            return
        reserved = sorted({"extra_columns", "row_column"} & set(self.hybrid_options))
        if reserved:
            raise ValueError(
                f"hybrid_options cannot set {' or '.join(reserved)}: DatashaderPointPlot sends the columns "
                "it draws, the label codes and the dataset row of each point with every box itself."
            )
        if (
            self._hybrid is not None
            and self._hybrid_source is not None
            and self._hybrid_source[0] == _hybrid_key(renderer)
            and _same_columns(self._hybrid_source[1], columns)
        ):
            # Its index, its preview pyramid and the box the browser holds are still good.
            return
        restart = self._hybrid is not None
        self._stop_server()
        # A new dataset has its own bounds, and the browser stores its rows from its own origin.
        renderer.update(origin=None, data_bounds=None)
        extra = [c for c in (LABEL_COLUMN, FINE_LABEL_COLUMN) if c in columns]
        options = self._server_options()
        points = self._points()
        if points is not None:
            if extra:
                raise ValueError("labels are not supported on a plot with a source file")
            kdims = self.current_frame.kdims
            aliases = {kdims[0].name: points.x_name, kdims[1].name: points.y_name, **self._source_aliases}
            data, options["aliases"] = points, aliases
        else:
            data = columns
        self._hybrid = ViewportHybrid(renderer, data, extra_columns=extra, row_column=ROW_COLUMN, **options)
        # The renderer's categories as the hybrid set them. Kept columns that are views of the
        # element's data, or the hybrid's own, cost no memory.
        self._hybrid_source = (_hybrid_key(renderer), columns)
        self._watch_session()
        self._push_over_comm()
        if restart:
            # The browser's last frame is of the previous rows. A request for other categories or
            # another reduction is not answered: the browser asks again for those.
            renderer._refresh_if_current()

    def _stop_server(self):
        self._tracks_stop()
        hybrid, self._hybrid = self._hybrid, None
        self._hybrid_source = None
        if hybrid is None:
            return
        hybrid.close()
        r = hybrid.renderer
        r.update(
            aggregation="client",
            resident_region=None,
            incoming_rows=None,
            origin=None,
            data_bounds=None,
            row_column=None,
        )

    def _comm_models(self):
        if self.track:
            return (self.handles.get("aggregate_renderer"),)
        hybrid = self._hybrid
        return () if hybrid is None else (hybrid.renderer, hybrid.renderer.source, hybrid.labels)

    def cleanup(self):
        # HoloViews calls this on the root plot only; a subplot's hybrid goes with the plot.
        self._stop_server()
        self._unpush_over_comm()
        super().cleanup()

    def _rows(self, renderer):
        """Rows of the dataset the renderer draws: the server's in hybrid mode, the held ones
        until the document decides, else the source's."""
        if self._hybrid is not None:
            return self._hybrid.rows
        x = self._column(renderer, renderer.x)
        return 0 if x is None else len(x)

    def _column(self, renderer, name):
        if self._hybrid is not None:
            return self._hybrid.columns.get(name)
        if self._undecided and self._hybrid_columns is not None:
            return self._hybrid_columns.get(name)
        return renderer.source.data.get(name)

    # Selection

    def _watch_selection(self, renderer):
        streams = [s for cb in self.callbacks for s in cb.streams if isinstance(s, Selection1D)]
        if not streams:
            return

        def on_selection(attr, old, new):
            mask = renderer.selection_mask(self._rows(renderer))
            if _SELECTION1D_MASK:
                selection = {"mask": mask}
            else:
                selection = {"index": [] if mask is None else np.flatnonzero(mask).tolist()}
            for stream in streams:
                stream.event(**selection)

        renderer.on_change("selection", on_selection)


def _with_data_spans(ranges, dims, spans):
    ranges = dict(ranges or {})
    for d, span in zip(dims, spans, strict=False):
        entry = ranges.get(d.label) or {"soft": d.soft_range, "hard": d.range}
        ranges[d.label] = {**entry, "data": span}
    return ranges


def _color_spec(color):
    """A comparable form of a colour spec: a colour, or a field with its mapper's settings."""
    if isinstance(color, dict):
        mapper = color.get("transform")
        return (color.get("field"), tuple(mapper.palette), mapper.low, mapper.high) if mapper else color.get("field")
    field = getattr(color, "field", None)
    if field is not None:
        mapper = getattr(color, "transform", None)
        return (field, tuple(mapper.palette), mapper.low, mapper.high) if mapper is not None else field
    return getattr(color, "value", color)


def _column_values(element, d):
    """``element.dimension_values(d)``, but a read-only view of a pandas column rather than the
    copy HoloViews makes of it: the plot only reads the coordinates."""
    dimension = element.get_dimension(d, strict=True)
    interface = element.interface
    if (
        getattr(interface, "datatype", None) == "dataframe"
        and dimension.nodata is None
        and not interface.isindex(element, dimension)
    ):
        column = element.data[dimension.name]
        if column.dtype.kind in "iuf":
            return column.to_numpy()
    return element.dimension_values(d)


def _hybrid_key(renderer):
    """What a ViewportHybrid's columns depend on besides the data."""
    return (renderer.x, renderer.y, renderer.values, renderer.category, tuple(renderer.categories or ()), renderer.agg)


def _epoch_ms(values):
    """Times as float64 milliseconds since the epoch, NaN where missing."""
    values = np.asarray(values)
    if values.dtype.kind == "M":
        ms = values.astype("datetime64[ms]")
        out = ms.astype(np.int64).astype(np.float64)
        out[np.isnat(ms)] = np.nan
        return out
    if values.dtype.kind == "O":
        return np.array([np.nan if v is None else _window_ms(v) for v in values], dtype=np.float64)
    return values.astype(np.float64)


def _window_ms(value):
    if value is None:
        return None
    if isinstance(value, int | float | np.integer | np.floating):
        return float(value)
    return float(convert_datetime_type(value))


def time_window_hook(stream, parameter="time_window"):
    """A plot hook that sets the plot's DatashaderRenderer ``time_window`` from ``stream``.

    Whenever ``stream`` triggers, its ``parameter`` (a ``(start, end)`` pair of datetimes or
    milliseconds since the epoch, or None) becomes the renderer's window, which the browser
    draws by re-aggregating its resident points, without re-rendering the element. Needs a
    live session (Bokeh or Panel server, or a notebook kernel) for the stream's events::

        window = hv.streams.Stream.define("Window", time_window=(t0, t1))()
        points.opts(time="t", hooks=[time_window_hook(window)])
        window.event(time_window=(t1, t2))
    """
    linked = weakref.WeakSet()

    def update(**kwargs):
        if parameter not in kwargs:
            return
        value = kwargs[parameter]
        window = None if value is None else tuple(_window_ms(v) for v in value)
        for renderer in list(linked):
            renderer.time_window = window

    stream.add_subscriber(update)

    def hook(plot, element):
        renderer = plot.handles.get("glyph_renderer")
        if isinstance(renderer, DatashaderRenderer) and renderer not in linked:
            linked.add(renderer)
            value = stream.contents.get(parameter)
            renderer.time_window = None if value is None else tuple(_window_ms(v) for v in value)

    return hook


def _same_columns(old, new):
    """Whether two frames' columns hold the same values: the same arrays, views of the same
    memory (``old`` keeps its memory from being reused) or equal arrays."""
    if old.keys() != new.keys():
        return False
    for name, b in new.items():
        a = old[name]
        if a is b:
            continue
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.__array_interface__["data"][0] == b.__array_interface__["data"][0] and a.strides == b.strides:
            continue
        if not np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"):
            return False
    return True


def _embedded():
    try:
        from panel.config import config
    except ImportError:
        return False
    return bool(config.embed)


def _in_pyodide():
    try:
        from panel.io.state import state
    except ImportError:
        return False
    return bool(getattr(state, "_is_pyodide", False))


class _ServerGlyphPlot(_TrackPlot, _DatashaderPlot):
    by = param.String(default=None, doc="Dimension to count by category, including numeric labels.")

    color_key = param.ClassSelector(class_=(dict, list), default=None, doc="Colours for the categories of by.")

    hybrid_options = param.Dict(default={}, doc="Options for on_aggregate_request: background, preview and unlocked.")

    server_threshold = param.Integer(
        default=100_000,
        bounds=(0, None),
        allow_None=True,
        doc="""
        Above this many vertices (rows for segments, spikes and straight graph edges),
        aggregate on the server. Zero always aggregates and None keeps Bokeh glyphs.""",
    )

    source = param.Parameter(
        default=None,
        doc="""
        A GeoParquet file of lines or polygons (its path or a datashader_rs.GeoParquetFile),
        for datasets larger than memory. The element then only names the dimensions (an
        empty element with the value dimensions to colour by will do) and the plot always
        aggregates on the server, reading only the row groups each view meets. Longitude and
        latitude are drawn in Web Mercator metres, to overlay hv.Tiles.""",
    )

    _service = None
    _source_file = None
    _element_rows = staticmethod(glyph_size)

    def _geoparquet(self):
        if self.source is None:
            return None
        if self._source_file is None or self._source_file[0] is not self.source:
            from datashader_rs.geoparquet import open_geoparquet

            self._source_file = (self.source, open_geoparquet(self.source))
        return self._source_file[1]

    def _get_range_extents(self, element, ranges, range_type, xdim, ydim, zdim):
        file = self._geoparquet()
        extent = None if file is None or element is None else file.extent
        if extent is not None:
            ranges = _with_data_spans(ranges, element.kdims[:2], (extent[:2], extent[2:]))
        return super()._get_range_extents(element, ranges, range_type, xdim, ydim, zdim)

    def _mode(self, element):
        if self.source is not None and not self.track:
            if self.logx or self.logy:
                raise ValueError("a GeoParquet source needs linear axes")
            return self._placement()
        if not self._above_threshold(element, self.server_threshold):
            return "glyph"
        if self.logx or self.logy:
            self._warn_once("log", "Server glyph aggregation requires linear axes. Keeping Bokeh glyphs.")
            return "glyph"
        return self._placement()

    @property
    def document(self):
        return self._document

    @document.setter
    def document(self, doc):
        ElementPlot.document.fset(self, doc)
        if doc is not None and (self._service is not None or self._tracks_service is not None):
            self._place(self._placement())

    def _init_tools(self, element, callbacks=None):
        tools = super()._init_tools(element, callbacks)
        return self._tracks_tools(tools) if self.track else tools

    def _comm_models(self):
        return (self.handles.get("aggregate_renderer"),)

    def _place(self, mode):
        if self.track:
            return self._tracks_place(mode)
        renderer = self.handles["aggregate_renderer"]
        if mode == "server":
            renderer.static_aggregate = None
            renderer.on_aggregate_request(self._service.handle, **self._server_options())
            self._watch_session()
            self._push_over_comm()
        elif mode == "static" and renderer.static_aggregate is None:
            renderer._stop_aggregate_requests(self._service.handle)
            self._unpush_over_comm()
            self._warn_once("server", "No live server: zooming will not re-aggregate the initial view.")
            xr, yr = self.handles["x_range"], self.handles["y_range"]
            width, height = capped_frame_size(
                self.frame_width or self.width or 600,
                self.frame_height or self.height or 400,
                renderer.max_server_pixels,
                renderer.max_server_bytes,
                frame_bytes_per_pixel(renderer.agg, len(renderer.categories or [])),
            )
            renderer.static_aggregate = self._service.handle(
                dict(
                    x_range=sorted((xr.start, xr.end)),
                    y_range=sorted((yr.start, yr.end)),
                    width=width,
                    height=height,
                    agg=renderer.agg,
                    column=renderer._reduction_column,
                )
            )

    def _aggregate_renderer(self, plot, element):
        graph = isinstance(element, Graph)
        style, user = self.style[self.cyclic_index], self._user_style(element)
        if graph:
            style = {**style, **{k.removeprefix("edge_"): v for k, v in style.items() if k.startswith("edge_")}}
            user = {k.removeprefix("edge_"): v for k, v in user.items() if k.startswith("edge_")}
        width = user.get("line_width")
        if not isinstance(element, Polygons) and isinstance(width, int | float) and width > 0:
            self._warn_once("line_width", "Server lines are aliased. Ignoring line_width.")
        props = self._renderer_style(user, style)
        color = self.by or style.get("color")
        if isinstance(color, dim):
            if color.ops:
                raise ValueError("server glyphs require a dimension name, not a color transform")
            color = color.dimension
        column = element.get_dimension(color) if isinstance(color, str | Dimension) else None
        if self.by and column is None:
            raise ValueError(f"unknown category dimension {self.by!r}")
        categorical = self.by is not None or self.agg in ("count_cat", "entropy", "purity")
        options = {}
        if isinstance(element, Spikes):
            opts = self.lookup_options(element, "plot").options
            options = dict(position=self.position, spike_length=opts.get("spike_length"))
        name = None if column is None else column.name
        if self.source is not None:
            service = GeoParquetGlyphs(self._geoparquet(), name, categorical=categorical, invert=self.invert_axes)
        else:
            service = GlyphAggregationService(
                element, name, categorical=categorical, invert=self.invert_axes, **options
            )
        cmap = self._cmap(style)
        if service.names:
            props.update(self._category_style(cmap, service.names, self.color_key))
            props["category"] = name
            # Unlike points, the line kernel builds the full cube even for summary shading.
            props["max_server_pixels"] = min(4_000_000, 16_000_000 // len(service.names))
        else:
            props.update(
                cmap=self._palette(cmap),
                agg="mean" if service.values is not None else "count",
                values=name if service.values is not None else None,
            )
        self._set_reduction(props)
        self._service = service
        dims = (element.nodes if graph else element).dimensions(label=True)
        x, y = dims[0], dims[1] if len(dims) > 1 else "y"
        if self.invert_axes:
            x, y = y, x
        return DatashaderRenderer(aggregation="server", x=x, y=y, **self._range_names(plot), **props)

    def _postprocess_hover(self, renderer, source):
        # Bokeh hover only accepts data renderers, including the graph's node layer.
        if not isinstance(renderer, DatashaderRenderer):
            super()._postprocess_hover(renderer, source)

    def _init_glyphs(self, plot, element, ranges, source):
        if self.track:
            return self._tracks_init_glyphs(plot, element)
        mode = self._mode(element)
        if mode == "glyph":
            return super()._init_glyphs(plot, element, ranges, source)
        renderer = self._aggregate_renderer(plot, element)
        plot.renderers.append(renderer)
        self.handles["aggregate_renderer"] = renderer
        if isinstance(element, Graph):
            # GraphPlot retains the nodes, layout, styling and tools, but no edge rows.
            nodes = Graph(([], element.nodes), kdims=element.kdims, vdims=element.vdims)
            super()._init_glyphs(plot, nodes, ranges, source)
        else:
            self.handles.update(glyph_renderer=renderer, glyph=renderer, source=renderer.source, cds=renderer.source)
        self._legend_label = element.label if self.overlaid else None
        self._update_legend(plot, renderer)
        self._place(mode)

    def _update_glyphs(self, element, ranges, style):
        if self.track:
            return self._tracks_update_glyphs(element, ranges)
        if self._service is None and self._mode(element) == "glyph":
            return super()._update_glyphs(element, ranges, style)
        plot = self.handles["plot"]
        self._stop_server()
        self._track_legend_items(plot)
        old = self.handles.pop("glyph_renderer")
        index = plot.renderers.index(old)
        self._remove_renderer(plot, old)
        aggregate = self.handles.pop("aggregate_renderer", None)
        if aggregate is not None and aggregate is not old:
            index = plot.renderers.index(aggregate)
            self._remove_renderer(plot, aggregate)
        for proxy in self.handles.pop("legend_proxies", []):
            self._remove_renderer(plot, proxy)
        self.static_source = False
        kept = list(plot.renderers)
        self._init_glyphs(plot, element, ranges, None)
        plot.renderers = [*kept[:index], *plot.renderers[len(kept) :], *kept[index:]]

    def _stop_server(self):
        self._tracks_stop()
        if self._service is not None:
            self.handles["aggregate_renderer"]._stop_aggregate_requests(self._service.handle)
            self._service = None

    def cleanup(self):
        self._stop_server()
        self._unpush_over_comm()
        super().cleanup()


class DatashaderPathPlot(_ServerGlyphPlot, PathPlot):
    pass


class DatashaderContourPlot(_ServerGlyphPlot, ContourPlot):
    pass


class DatashaderPolygonPlot(_ServerGlyphPlot, PolygonPlot):
    pass


class DatashaderSegmentPlot(_ServerGlyphPlot, SegmentPlot):
    pass


class DatashaderSpikesPlot(_ServerGlyphPlot, SpikesPlot):
    pass


class DatashaderGraphPlot(_ServerGlyphPlot, GraphPlot):
    pass


class AdaptiveHistogram(Distribution):
    """An unbinned distribution drawn as bars instead of a kernel density estimate."""

    group = param.String(default="AdaptiveHistogram", constant=True)

    def dimensions(self, selection="all", label=False):
        # Only x has data for HoloViews to range. The renderer computes y after binning.
        return super().dimensions("key" if selection == "ranges" else selection, label)


class DatashaderHistogramPlot(ElementPlot):
    bins = param.Integer(default=None, bounds=(1, 16384), allow_None=True)
    bin_px = param.Number(default=4, bounds=(0, None), inclusive_bounds=(False, True))
    server_threshold = param.Integer(default=10_000_000, allow_None=True, bounds=(0, None))
    density = param.Boolean(default=False, doc="Scale the visible bars to unit area.")
    category = param.String(default=None, allow_None=True)
    weights = param.String(default=None, allow_None=True)
    agg = param.Selector(default=None, objects=["count", "count_cat", "sum", "mean"], allow_None=True)
    color_key = param.Parameter(default=None)
    ds_backend = param.String(default="auto")
    source = param.Parameter(default=None)
    style_opts = ["cmap"]

    def _apply_plot_opts(self, plot_opts):
        # HoloViews only updates options present on the new frame. A missing
        # weights or category option must not keep reading the old column.
        names = (
            "agg",
            "bins",
            "bin_px",
            "category",
            "color_key",
            "density",
            "ds_backend",
            "server_threshold",
            "source",
            "weights",
        )
        defaults = {k: self.param[k].default for k in names}
        super()._apply_plot_opts({**defaults, **plot_opts})

    def _histogram_options(self, element, style):
        cmap = style.get("cmap", "viridis")
        color_key = self.color_key
        # A dict cmap maps categories to colours, as on DatashaderPointPlot.
        if isinstance(cmap, dict):
            color_key = color_key or {str(k): v for k, v in cmap.items()}
            cmap = "viridis"
        return dict(
            source=element.data if self.source is None else self.source,
            x=element.kdims[0].name,
            bins=self.bins,
            bin_px=self.bin_px,
            server_threshold=self.server_threshold,
            category=self.category,
            weights=self.weights,
            agg=self.agg,
            color_key=color_key,
            normalize=self.density,
            ylim=self.ylim,
            backend=self.ds_backend,
            cmap=cmap,
        )

    def _init_glyphs(self, plot, element, ranges, source):
        renderer = add_histogram(plot, **self._histogram_options(element, self.style[self.cyclic_index]))
        self.handles.update(glyph_renderer=renderer, source=renderer.source, cds=renderer.source, y_range=plot.y_range)

    def _update_glyphs(self, element, ranges, style):
        _update_histogram(self.handles["glyph_renderer"], **self._histogram_options(element, style))


def histogram(element=None, dimension=None, *, source=None, datashade_threshold=100_000, **options):
    """Like hv.operation.histogram, retaining the column when zooming should re-bin it.

    Use a Dataset or another tabular element, or pass source=ParquetPoints.
    Category stacks and file sources always use the adaptive plot.
    ``normalize=True`` requests a density. On the adaptive plot this is
    ``.opts(density=True)`` because HoloViews uses ``normalize`` for axis ranges.
    """
    if "normalize" in options:
        options["density"] = options.pop("normalize")
    points = _parquet_points(source)
    if points is None:
        dim = element.get_dimension(dimension if dimension is not None else 0, strict=True)
        if not options.get("category") and (datashade_threshold is None or len(element) <= datashade_threshold):
            return _hv_histogram(
                element,
                dimension=dim.name,
                num_bins=options.get("bins") or 20,
                normed=options.get("density", False),
                weight_dimension=options.get("weights"),
                mean_weighted=options.get("agg") == "mean",
            )
        columns = [dim.name, *[options[k] for k in ("category", "weights") if options.get(k)]]
        data = {k: element.dimension_values(k) for k in columns}
    else:
        dim = Dimension(dimension or points.x_name)
        data = {dim.name: []}
        options.update(source=points, xlim=points.column_range(dim.name))
    if AdaptiveHistogram not in Store.registry.get("bokeh", {}):
        Store.register({AdaptiveHistogram: DatashaderHistogramPlot}, "bokeh")
    label = (
        "Density" if options.get("density") else options.get("agg") or ("Sum" if options.get("weights") else "Count")
    )
    return AdaptiveHistogram(data, kdims=[dim], vdims=[label]).opts(**options)


class _CurveViewport:
    """One density decision and one count grid for all lines sharing a viewport."""

    def __init__(self, element, backends, threshold, invert):
        self.backends = backends
        self.threshold = threshold
        self.invert = invert
        self.service = GlyphAggregationService(element, invert=invert)

    def dense(self, x_range, pixels, was_dense=False):
        # Only the last mode accepted by the browser counts. A skipped worker
        # result must not move the next request to the other side of the band.
        limit = self.threshold * pixels * (0.5 if was_dense else 1)
        return sum(b.visible_count(x_range) for b in self.backends) >= limit

    def frame(self, request):
        xr, yr = request["x_range"], request["y_range"]
        if self.invert:
            xr, yr = yr, xr
        width, height = capped_frame_size(request["width"], request["height"], 4_000_000, None, 4)
        return self.service.handle(dict(id=request["id"], x_range=xr, y_range=yr, width=width, height=height))


class _CurveOverlayPlot(OverlayPlot):
    def _create_subplots(self, ranges):
        subplots = super()._create_subplots(ranges)
        plots = list(subplots.values())
        # Changing membership, independent axes and heterogeneous sampling
        # options need HoloViews' separate per-layer controllers.
        if (
            len(plots) < 2
            or self.tabs
            or self.multi_y
            or self.subcoordinate_y
            or isinstance(self.hmap, DynamicMap)
            or len(self.hmap) != 1
            or not all(isinstance(p, DatashaderCurvePlot) for p in plots)
        ):
            return subplots
        first = plots[0]
        if not all(
            p._can_rasterize(grouped=True) and p._sampling_options() == first._sampling_options() for p in plots
        ):
            return subplots
        overlay = self.hmap.last
        if sum(map(len, overlay.values())) <= first.downsample_threshold:
            return subplots
        try:
            backends = [p._build_backend(p.hmap.last) for p in plots]
        except (ValueError, TypeError):
            # Leave unsupported coordinates to the usual per-curve fallback.
            return subplots
        viewport = _CurveViewport(overlay, backends, first.rasterize_threshold, first.invert_axes)
        for p, backend in zip(plots, backends, strict=True):
            p._curve_group = plots
            p._curve_backend = backend
            p._viewport = viewport
            p.shared_datasource = False
        return subplots


class DatashaderCurvePlot(_LivePlot, CurvePlot):
    """A ``CurvePlot`` that downsamples large 1D series on the server on every x-range change.

    At or below ``downsample_threshold`` rows (and without a Parquet ``source``), the plot is
    a plain Bokeh ``CurvePlot``. Above it, the server keeps the full series in Python (or
    memory-mapped from ``source``) and sends a downsampled line of about the plot's pixel width
    on every debounced x-range change, dropping stale responses.
    """

    downsample_threshold = param.Integer(
        default=100_000,
        bounds=(0, None),
        allow_None=True,
        doc="""
        Rows above which the curve is downsampled on the server; at or below it all rows are
        sent to the browser as a normal CurvePlot. 0 always downsamples, None never.""",
    )

    rasterize_threshold = param.Number(
        default=128,
        bounds=(0, None),
        inclusive_bounds=(False, False),
        allow_None=True,
        doc="""
        Visible samples per independent-axis pixel at which to show a line count grid.
        Return to downsampling below half this density. None keeps downsampled lines.""",
    )

    cmap = param.Parameter(default=_DEFAULT_CMAP, doc="Palette for the dense curve count grid.")

    how = param.Selector(
        default="eq_hist",
        objects=["linear", "log", "cbrt", "eq_hist"],
        doc="Normalization before colormapping for the dense curve count grid, as in tf.shade.",
    )

    algorithm = param.Selector(
        default="lttb",
        objects=list(_CURVE_ALGORITHMS),
        doc="1D downsampling algorithm: lttb, minmax, m4 or minmax-lttb.",
    )

    n_out = param.Integer(
        default=None,
        bounds=(MIN_CURVE_POINTS, MAX_CURVE_POINTS),
        allow_None=True,
        doc="Target output point count (2..16384); None uses the plot's inner pixel extent.",
    )

    minmax_ratio = param.Integer(
        default=4,
        bounds=(1, None),
        doc="Candidate multiplier for minmax-lttb.",
    )

    source = param.Parameter(
        default=None,
        doc="""
        A Parquet column pair for series that do not need to live in memory or the browser:
        a Parquet file path, a datashader_rs.ParquetPoints, or a ``(path_or_points, x, y)``
        tuple. Only row groups overlapping each x range are read.""",
    )

    # HoloViews picks batched MultiLine rendering for an NdOverlay from the plot class before it
    # looks at any element, and one MultiLine cannot be downsampled per curve, so each curve
    # gets its own line (and its own controller when it is large).
    _plot_methods = dict(single="line")

    def __init__(self, element, plot=None, **params):
        self._warned = set()
        self._curve_backend = None
        self._curve_group = None
        self._viewport = None
        self._last_dense = False
        self._curve_controller = None
        self._curve_parquet = None
        self._curve_parquet_source = None
        self._curve_generation = 0
        self._undecided = False
        self._session_watched = None
        self._comm_pushing = None
        # Distinguish a genuine plot-wide source default (passed directly via params or assigned
        # on the plot) from a per-frame option HoloViews copied from hmap.last into params.
        if "source" in params:
            last_el = getattr(element, "last", element)
            last_opts = self.lookup_options(last_el, "plot").kwargs if last_el is not None else {}
            same_as_last = False
            if "source" in last_opts:
                try:
                    same_as_last = last_opts["source"] is params["source"] or bool(
                        last_opts["source"] == params["source"]
                    )
                except (TypeError, ValueError):
                    same_as_last = False
            self._plot_default_source = None if same_as_last else params["source"]
        else:
            self._plot_default_source = None
        self._applying_frame_opts = False
        super().__init__(element, plot=plot, **params)
        self.param.watch(self._on_source_param, "source")
        # A sampled curve owns its ColumnDataSource: HoloViews' sync_sources would merge it with
        # other plots of the same data, pairing one curve's y with another's sampled x. Sources
        # are merged once, before later frames are known, so every DynamicMap curve opts out up
        # front (any later frame may cross the threshold or name a Parquet source).
        if self.shared_datasource:
            may_sample = isinstance(self.hmap, DynamicMap) or any(
                self._above_threshold(el, check_batched=False) for el in self.hmap.values()
            )
            if may_sample:
                self.shared_datasource = False

    def _on_source_param(self, event):
        if not self._applying_frame_opts:
            self._plot_default_source = event.new

    def _apply_plot_opts(self, plot_opts):
        self._applying_frame_opts = True
        try:
            super()._apply_plot_opts(plot_opts)
            if "source" not in plot_opts and self.source is not self._plot_default_source:
                self.source = self._plot_default_source
        finally:
            self._applying_frame_opts = False

    def _source_for_element(self, element=None):
        if element is not None:
            opts = self.lookup_options(element, "plot").kwargs
            if "source" in opts:
                return opts["source"]
        return self._plot_default_source

    @staticmethod
    def _parquet_cache_key(source, x_hint, y_hint):
        target, xh, yh = _split_source(source, x_hint, y_hint)
        if isinstance(target, (str, os.PathLike)):
            return ("path", os.fspath(target), xh, yh), None
        return ("obj", id(target), xh, yh), target

    def _parquet(self, element=None):
        src = self._source_for_element(element)
        if src is None:
            self._curve_parquet = None
            self._curve_parquet_source = None
            return None
        x_hint = element.kdims[0].name if element is not None and element.kdims else None
        y_hint = element.vdims[0].name if element is not None and element.vdims else None
        key, ref = self._parquet_cache_key(src, x_hint, y_hint)
        cached = self._curve_parquet
        if cached is not None and cached[0] == key and (ref is None or cached[1] is ref):
            return cached[2]
        _require_rs()
        resolved = _resolve_parquet_source(src, x_hint, y_hint)
        if resolved is None:
            raise ValueError(
                "source must be a Parquet file path, ParquetPoints, or (path_or_points, x_col, y_col) tuple"
            )
        self._curve_parquet = (key, ref, resolved)
        self._curve_parquet_source = None
        return resolved

    def _element_rows(self, element):
        pq = self._parquet(element)
        if pq is not None:
            return len(pq[0])
        return 0 if element is None else len(element)

    def _get_range_extents(self, element, ranges, range_type, xdim, ydim, zdim):
        pq = self._parquet(element)
        if pq is not None and element is not None:
            pts, x_col, y_col = pq
            pq_key = (id(pts), x_col, y_col)
            cached_src = self._curve_parquet_source
            if cached_src is not None and cached_src[0] == pq_key:
                src = cached_src[1]
            else:
                src = ParquetCurveSource(pts, x_col, y_col)
                self._curve_parquet_source = (pq_key, src)
            x0, x1, y0, y1 = src.extent
            ranges = _with_data_spans(ranges, (element.kdims[0], element.vdims[0]), ((x0, x1), (y0, y1)))
        return super()._get_range_extents(element, ranges, range_type, xdim, ydim, zdim)

    def _above_threshold(self, element, *, check_batched=True):
        if element is None or (check_batched and self.batched):
            return False
        src = self._source_for_element(element)
        if src is not None:
            return True
        threshold = self.downsample_threshold
        if threshold is None:
            return False
        rows = self._element_rows(element)
        return threshold == 0 or rows > threshold

    def _can_rasterize(self, element=None, *, grouped=False):
        target = self.hmap.last if element is None else element
        return (
            (grouped or not self.overlaid or self._curve_group is not None)
            and self.rasterize_threshold is not None
            and self.downsample_threshold is not None
            and self.interpolation == "linear"
            and not (self.logx or self.logy or self.subcoordinate_y)
            and self._source_for_element(target) is None
        )

    def _sampling_options(self):
        return (
            self.downsample_threshold,
            self.rasterize_threshold,
            self.algorithm,
            self.n_out,
            self.minmax_ratio,
            self.invert_axes,
            self.cmap,
            self.how,
        )

    def _mode(self, element):
        """'curve' (normal Bokeh line), 'server' (live server downsampling), 'pending', or 'static'."""
        if self._curve_group is None and not self._above_threshold(element):
            return "curve"
        if not _has_downsample_rs():
            if self._source_for_element(element) is not None:
                _require_rs()
            self._warn_once(
                "datashader_rs",
                "Server-side curve downsampling needs a newer datashader-rs; sending all rows to the browser instead.",
            )
            return "curve"
        return self._placement()

    @property
    def document(self):
        return self._document

    @document.setter
    def document(self, doc):
        CurvePlot.document.fset(self, doc)
        frame = getattr(self, "current_frame", None)
        if doc is None or "plot" not in self.handles:
            return
        if self._undecided:
            self._undecided = False
            self._place_curve(frame)

    def _warn_no_server(self, element):
        if self._above_threshold(element) and not self._live():
            self._warn_once(
                "server",
                f"{self._element_rows(element):,} rows is above downsample_threshold: the initial view is "
                "downsampled, and live pan/zoom refinement requires a Bokeh or Panel server session.",
            )

    def _build_backend(self, element):
        dims = element.dimensions()
        x_name = dims[0].name
        y_name = dims[1].name
        pq = self._parquet(element)
        if pq is not None:
            pts, x_col, y_col = pq
            aliases = {x_name: x_col, y_name: y_col}
            extra = {}
            for d in dims[2:]:
                if d.name in aliases:
                    continue
                sanitized = dimension_sanitizer(d.name)
                if d.name in pts.names:
                    extra[d.name] = d.name
                elif sanitized in pts.names:
                    extra[d.name] = sanitized
            return ParquetCurveSource(pts, x_col, y_col, aliases=aliases, extra_columns=extra)
        cols = {d.name: _column_values(element, i) for i, d in enumerate(dims)}
        return CurveDataSource(cols, x_name, y_name)

    def _initial_n_out(self):
        fallback = ((self.frame_height or self.height) if self.invert_axes else (self.frame_width or self.width)) or 800
        return _validate_n_out(self.n_out, fallback=fallback)

    def _active_x_range(self):
        r = self.handles.get("y_range" if self.invert_axes else "x_range")
        if r is None:
            return None
        start, end = r.start, r.end
        if start is None or end is None:
            return None
        if _is_temporal_value(start) or _is_temporal_value(end):
            if (isinstance(start, (np.datetime64, np.timedelta64)) and bool(np.isnat(start))) or (
                isinstance(end, (np.datetime64, np.timedelta64)) and bool(np.isnat(end))
            ):
                return None
            try:
                if start == end:
                    return None
                return (start, end) if start <= end else (end, start)
            except TypeError:
                a = np.datetime64(start) if not isinstance(start, np.timedelta64) else start
                b = np.datetime64(end) if not isinstance(end, np.timedelta64) else end
                if bool(np.isnat(a)) or bool(np.isnat(b)) or a == b:
                    return None
                return (a, b) if a <= b else (b, a)
        try:
            lo, hi = float(start), float(end)
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(lo) and np.isfinite(hi) and lo != hi):
            return None
        return (lo, hi) if lo <= hi else (hi, lo)

    @staticmethod
    def _apply_step_interpolation(data, x_key, y_key, interpolation):
        """Expand steps within each finite run and keep the gap rows between runs as breaks.

        A sampled gap is a single NaN row, so expanding across it would draw a step from the
        gap's first missing sample to the next observation.
        """
        if "steps" not in interpolation or len(data.get(x_key, ())) < 2:
            return data
        ys = np.asarray(data[y_key])
        if ys.dtype.kind == "f":
            missing = np.isnan(ys)
        elif ys.dtype.kind in "Mm":
            missing = np.isnat(ys)
        else:
            missing = None
        if missing is None or not bool(missing.any()):
            return DatashaderCurvePlot._expand_steps(data, x_key, interpolation)
        cols = {k: np.asarray(v) for k, v in data.items()}
        starts, ends = _runs(~missing)
        pieces = []
        pos = 0
        for rs, re in zip(starts, ends, strict=True):
            if rs > pos:
                pieces.append({k: v[pos:rs] for k, v in cols.items()})
            run = {k: v[rs:re] for k, v in cols.items()}
            pieces.append(DatashaderCurvePlot._expand_steps(run, x_key, interpolation))
            pos = re
        if pos < len(ys):
            pieces.append({k: v[pos:] for k, v in cols.items()})
        return {k: np.concatenate([np.asarray(p[k]) for p in pieces]) for k in cols}

    @staticmethod
    def _expand_steps(data, x_key, interpolation):
        if len(data.get(x_key, ())) < 2:
            return data
        xs = np.asarray(data[x_key])
        n = len(xs)
        if interpolation in ("steps-pre", "steps-post"):
            ix = np.empty(2 * n - 1, dtype=np.int64)
            iy = np.empty(2 * n - 1, dtype=np.int64)
            ix[0::2] = iy[0::2] = np.arange(n)
            lo, hi = np.arange(n - 1), np.arange(1, n)
            ix[1::2], iy[1::2] = (lo, hi) if interpolation == "steps-pre" else (hi, lo)
            out = {k: np.asarray(v)[iy] for k, v in data.items()}
            out[x_key] = xs[ix]
            return out
        # steps-mid: preserve sub-unit midpoints for integers (float64) and datetimes (ns).
        if xs.dtype.kind == "M":
            xs = xs.astype("datetime64[ns]")
            mids = xs[:-1] + (xs[1:] - xs[:-1]) // 2
        else:
            if xs.dtype.kind in "iu":
                xs = xs.astype(np.float64)
            mids = xs[:-1] + (xs[1:] - xs[:-1]) / 2
        new_x = np.empty(2 * n, dtype=mids.dtype)
        new_x[0] = xs[0]
        new_x[1:-1:2] = mids
        new_x[2:-1:2] = mids
        new_x[-1] = xs[-1]
        iy = np.repeat(np.arange(n, dtype=np.int64), 2)
        out = {k: np.asarray(v)[iy] for k, v in data.items()}
        out[x_key] = new_x
        return out

    def _finalize_curve_data(
        self, data, x_name, y_name, dim_names, interpolation, *, has_hover=None, overlay_dims=None
    ):
        """Apply step interpolation and add HoloViews hover aliases and overlay_dims."""
        data = self._apply_step_interpolation(data, x_name, y_name, interpolation)
        out = {x_name: data[x_name], y_name: data[y_name]}
        if has_hover is None:
            has_hover = "hover" in self.handles
        if overlay_dims is None:
            overlay_dims = self.overlay_dims
        if has_hover:
            for d_name in dim_names:
                if d_name not in data:
                    continue
                sanitized = dimension_sanitizer(d_name)
                if sanitized not in out:
                    out[sanitized] = data[d_name]
        else:
            for d_name in dim_names[2:]:
                if d_name in data and d_name not in out:
                    out[d_name] = data[d_name]
        if overlay_dims and x_name in out:
            n_rows = len(out[x_name])
            for k, v in overlay_dims.items():
                sanitized = dimension_sanitizer(k.name)
                if sanitized not in out:
                    out[sanitized] = [v] * n_rows
        # HoloViews' decode_bytes re-wraps object ndarrays with np.asarray(), which turns
        # missing categories (NaN) into the string 'nan'; lists preserve missing values as in
        # plain CurvePlot.
        for k, v in out.items():
            if isinstance(v, np.ndarray) and v.dtype == object:
                out[k] = v.tolist()
        return self._postprocess_data(out)

    def get_data(self, element, ranges, style):
        mode = self._mode(element)
        if self._curve_group is None:
            self._viewport = None
        if mode == "curve":
            self._curve_backend = None
            self._curve_parquet = None
            self._curve_parquet_source = None
            self._last_dense = False
            self._undecided = False
            self._curve_generation += 1
            return super().get_data(element, ranges, style)
        dims = element.dimensions()
        dim_names = [d.name for d in dims]
        xidx, yidx = (1, 0) if self.invert_axes else (0, 1)
        mapping = {"x": dim_names[xidx], "y": dim_names[yidx]}
        is_parquet = self._source_for_element(element) is not None
        # DynamicMap frames are only known now; this still runs before the layout syncs sources.
        self.shared_datasource = False
        try:
            backend = self._curve_backend if self._curve_group else self._build_backend(element)
        except (ValueError, TypeError) as err:
            if is_parquet:
                raise
            # Keep automatically intercepted in-memory curves (e.g. descending/unsorted x or
            # categorical axes) working by falling back to standard CurvePlot.
            self._warn_once(
                "curve_fallback",
                f"Falling back to standard CurvePlot for this curve ({err}).",
            )
            self._curve_backend = None
            self._last_dense = False
            self._undecided = False
            self._curve_generation += 1
            return super().get_data(element, ranges, style)
        self._curve_backend = backend
        self._curve_generation += 1
        if self._curve_group is None and not is_parquet and self._can_rasterize(element):
            self._viewport = _CurveViewport(element, [backend], self.rasterize_threshold, self.invert_axes)
        owner = (self._curve_group or [self])[-1]
        if self._viewport is None:
            owner._last_dense = False
        # A data update while the browser shows the aggregate leaves the lines empty: the
        # controller re-requests the view for the new generation and the aggregate stays up.
        if (
            mode == "server"
            and self._viewport is not None
            and owner._curve_controller is not None
            and owner.handles.get("aggregate_renderer") is not None
            and owner._last_dense
        ):
            data = {name: col[:0] for name, col in backend.columns.items()}
        else:
            active_range = self._active_x_range()
            data = backend.downsample(
                x_range=active_range,
                n_out=self._initial_n_out(),
                algorithm=self.algorithm,
                minmax_ratio=self.minmax_ratio,
            )
        data = self._finalize_curve_data(data, dim_names[0], dim_names[1], dim_names, self.interpolation)
        return data, mapping, style

    def _place_curve(self, frame):
        # The last layer initializes after all line sources and owns the shared controller.
        if self._curve_group and self is not self._curve_group[-1]:
            return
        mode = "curve" if self._curve_backend is None else self._mode(frame)
        self._undecided = mode == "pending"
        if self._undecided:
            return
        plot = self.handles["plot"]
        if mode != "server":
            self._detach_controller()
        renderer = self.handles.get("aggregate_renderer")
        if renderer is not None and renderer not in plot.renderers:
            renderer = None
            self.handles.pop("aggregate_renderer", None)

        keep_renderer = False
        if self._viewport is not None:
            width = self.frame_width or plot.frame_width or plot.width or 600
            height = self.frame_height or plot.frame_height or plot.height or 400
            xr = self._active_x_range()
            dense = self._viewport.dense(xr, height if self.invert_axes else width)
            if mode == "server" or dense:
                keep_renderer = True
                dims = frame.dimensions(label=True)
                x_label, y_label = (dims[1], dims[0]) if self.invert_axes else (dims[0], dims[1])
                props = {
                    "x": x_label,
                    "y": y_label,
                    "cmap": _DatashaderPlot._palette(self.cmap),
                    "how": self.how,
                    "x_range_name": "default",
                    "y_range_name": "default",
                    **_DatashaderPlot._range_names(self, plot),
                }
                if renderer is None:
                    renderer = DatashaderRenderer(
                        aggregation="server",
                        dynspread=False,
                        visible=False,
                        **props,
                    )
                    self.handles["aggregate_renderer"] = renderer
                    plot.renderers.append(renderer)
                else:
                    if mode == "server" and renderer.static_aggregate is not None:
                        props.update(static_aggregate=None, visible=False)
                    renderer.update(**props)
                if mode == "static":
                    self._warn_once("server", "No live server: zooming will not re-aggregate the initial view.")

                    def bounds(axis):
                        rng = self.handles[axis]
                        return sorted(
                            convert_datetime_type(v) if _is_temporal_value(v) else v for v in (rng.start, rng.end)
                        )

                    x, y = bounds("x_range"), bounds("y_range")
                    if self.invert_axes:
                        x, y = y, x
                    renderer.static_aggregate = self._viewport.frame(
                        dict(id=0, x_range=x, y_range=y, width=width, height=height)
                    )
                    renderer.visible = True
                    for p in self._curve_group or [self]:
                        src = p.handles["source"]
                        src.data = {name: col[:0] for name, col in src.data.items()}
                    return

        if not keep_renderer and renderer is not None:
            self.handles.pop("aggregate_renderer", None)
            if renderer in plot.renderers:
                plot.renderers.remove(renderer)
            self._last_dense = False

        if mode == "server":
            self._attach_controller()
        elif mode == "static":
            self._warn_no_server(frame)

    def _attach_controller(self):
        if self._curve_backend is None or "plot" not in self.handles or "source" not in self.handles:
            return
        plot = self.handles["plot"]
        layers = self._curve_group or [self]
        xr = self.handles["x_range"]
        yr = self.handles["y_range"]
        xr_name = xr.name if xr.name in getattr(plot, "extra_x_ranges", {}) else "default"
        yr_name = yr.name if yr.name in getattr(plot, "extra_y_ranges", {}) else "default"
        props = dict(
            source=layers[0].handles["source"],
            extra_sources=[p.handles["source"] for p in layers[1:]],
            aggregate_renderer=self.handles.get("aggregate_renderer"),
            server=True,
            algorithm=self.algorithm,
            n_out=self.n_out,
            minmax_ratio=self.minmax_ratio,
            invert_axes=bool(self.invert_axes),
            generation=self._curve_generation,
            x_range_name=xr_name,
            y_range_name=yr_name,
        )
        controller = self._curve_controller
        if controller is None:
            controller = DatashaderCurve(**props)
            plot.renderers.append(controller)
            self._curve_controller = controller
            self.handles["curve_controller"] = controller
        else:
            controller.update(**props)

        viewport = self._viewport
        samplers = [p._sampler() for p in layers]
        plot_ref = weakref.ref(self)

        def answer(req):
            if viewport is not None and "y_range" in req:
                pixels = req.get("extent_px") or req["height" if viewport.invert else "width"]
                if viewport.dense(req["x_range"], pixels, req["dense"]):
                    p_obj = plot_ref()
                    if p_obj is not None:
                        p_obj._last_dense = True
                    return viewport.frame(req)
            p_obj = plot_ref()
            if p_obj is not None:
                p_obj._last_dense = False
            if len(samplers) == 1:
                return samplers[0](req)
            return [sample(req) for sample in samplers]

        controller.on_downsample_request(answer, background=True, unlocked=_panel_unlocked())
        self._watch_session()
        self._push_over_comm(controller)

    def _sampler(self):
        backend = self._curve_backend
        interpolation = self.interpolation
        dim_names = [d.name for d in self.current_frame.dimensions()]
        x_key, y_key = dim_names[:2]
        has_hover = "hover" in self.handles
        overlay_dims = dict(self.overlay_dims)
        plot_ref = weakref.ref(self)

        def answer(req):
            data = backend.downsample(
                x_range=req["x_range"],
                n_out=req["n_out"],
                algorithm=req["algorithm"],
                minmax_ratio=req["minmax_ratio"],
            )
            p_obj = plot_ref()
            if p_obj is not None:
                return p_obj._finalize_curve_data(
                    data,
                    x_key,
                    y_key,
                    dim_names,
                    interpolation,
                    has_hover=has_hover,
                    overlay_dims=overlay_dims,
                )
            return DatashaderCurvePlot._apply_step_interpolation(data, x_key, y_key, interpolation)

        return answer

    def _detach_controller(self):
        controller, self._curve_controller = self._curve_controller, None
        self.handles.pop("curve_controller", None)
        if controller is not None:
            controller.close()
            controller.server = False
            plot = self.handles.get("plot")
            if plot is not None and controller in plot.renderers:
                plot.renderers = [r for r in plot.renderers if r is not controller]

    def _update_glyph(self, renderer, properties, mapping, glyph, source, data):
        super()._update_glyph(renderer, properties, mapping, glyph, source, data)
        self._place_curve(self.current_frame)

    def _watch_session(self):
        doc = self.document if self.document is not None else _current_document()
        if doc is None or doc.session_context is None or self._session_watched is doc:
            return
        self._session_watched = doc
        ref = weakref.ref(self)

        def destroyed(session_context):
            plot = ref()
            if plot is not None:
                plot._detach_controller()

        doc.on_session_destroyed(destroyed)

    def _push_over_comm(self, controller):
        comm, doc = getattr(self, "comm", None), self.document
        pushing = self._comm_pushing
        if comm is None or doc is None or (pushing is not None and pushing[:2] == (doc, comm)):
            return
        self._unpush_over_comm()
        from panel.io.model import diff
        from panel.io.notebook import push

        ref = weakref.ref(self)

        def changed(event):
            plot = ref()
            ctrl = None if plot is None else plot._curve_controller
            model = getattr(event, "model", None)
            if ctrl is None or getattr(event, "setter", None) == comm.id:
                return
            if model is not ctrl:
                return
            msg = diff(doc, events=[event])
            if msg is not None:
                push(doc, comm, msg=msg)

        self._comm_pushing = (doc, comm, changed)
        doc.on_change(changed)

    def _unpush_over_comm(self):
        pushing, self._comm_pushing = self._comm_pushing, None
        if pushing is not None:
            pushing[0].remove_on_change(pushing[2])

    def cleanup(self):
        self._detach_controller()
        self._unpush_over_comm()
        super().cleanup()


def _has_datashader_rs():
    return importlib.util.find_spec("datashader_rs") is not None


def _current_document():
    try:
        from panel.io.state import state
    except ImportError:
        state = None
    doc = getattr(state, "curdoc", None)
    return doc if doc is not None else curdoc()


def from_geoparquet(source, *, column: str | None = None, **opts):
    """An empty HoloViews element drawing the geometry of a GeoParquet file from the server,
    picked by its geometry type: ``hv.Points`` for points, ``hv.Path`` for lines and
    ``hv.Polygons`` for polygons, with ``source`` set and the file's attribute columns as value
    dimensions. ``column`` picks a geometry column other than the primary one; ``opts`` are
    passed to ``.opts``. Longitude and latitude are in Web Mercator metres, to overlay
    ``hv.Tiles``. Needs `register()` and a live session."""
    from datashader_rs.geoparquet import GeoParquetPoints, open_geoparquet

    file = open_geoparquet(source, column)
    names = [n for n in file.names if file.dtype(n) != "other"]
    if file.type == "point":
        points = GeoParquetPoints(file, projected=True)
        empty = pd.DataFrame({n: pd.Series(dtype=float) for n in ("x", "y", *names)})
        return Points(empty, ["x", "y"], names).opts(source=points, **opts)
    if file.kind == "points":
        raise ValueError(f"{file.path} holds multipoints; aggregate them with datashader_rs.GeoParquetGlyphService")
    element = Polygons if file.kind == "polygons" else Path
    return element([], ["x", "y"], names).opts(source=file, **opts)


_previous = {}


def register(backend="bokeh"):
    """Register the point plot and the curve and geometry plots supported by datashader-rs.

    Missing kernels leave the corresponding HoloViews plots in place.
    """
    reg = Store.registry.get(backend, {})
    prev = _previous.setdefault(backend, {})
    to_register = {Points: DatashaderPointPlot}
    if _has_downsample_rs():
        to_register[Curve] = DatashaderCurvePlot
        import datashader_rs as rs

        if hasattr(rs, "polygons_aggregate"):
            to_register.update(
                {
                    NdOverlay: _CurveOverlayPlot,
                    Path: DatashaderPathPlot,
                    Contours: DatashaderContourPlot,
                    Polygons: DatashaderPolygonPlot,
                    Segments: DatashaderSegmentPlot,
                    Spikes: DatashaderSpikesPlot,
                    Graph: DatashaderGraphPlot,
                }
            )
    for element, cls in to_register.items():
        current = reg.get(element)
        if current is not cls and element not in prev:
            prev[element] = current
    Store.register(to_register, backend)


def unregister(backend="bokeh"):
    """Restore the plot classes in use before ``register()``."""
    previous = _previous.pop(backend, None)
    if previous:
        Store.register(previous, backend)
