"""Choropleths from points: one value per polygon, aggregated by ``datashader_rs`` and drawn as
Bokeh ``MultiPolygons``.

`ZonalChoropleth` registers polygons with a ``datashader_rs.AggregationService`` (or builds one
from a table of points), asks it for the count, sum, mean, min, max or per-category counts of
the points in each polygon, and fills the polygons by that value through a colour mapper, with a
hover showing it. ``update`` recomputes the values for a time window, predicates or a row mask
and replaces only the value columns of the source, so in a Bokeh or Panel server session a time
slider or a selection on a `DatashaderRenderer` can drive it (``follow_time``,
``follow_selection``). Without a server the page shows the values computed last.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from bokeh.models import (
    CategoricalColorMapper,
    ColorBar,
    ColumnDataSource,
    EqHistColorMapper,
    GlyphRenderer,
    HoverTool,
    LinearColorMapper,
    LogColorMapper,
    MultiPolygons,
)

from .renderer import DatashaderRenderer
from .time_slider import TimeSlider, _ms

__all__ = ["ZonalChoropleth"]

#: The latitude at which Web Mercator ends; polygon vertices beyond it are clipped to it.
MERCATOR_LAT = 85.0511287798066
REDUCTIONS = ("count", "sum", "mean", "min", "max", "count_cat")
MAPPERS = {"linear": LinearColorMapper, "log": LogColorMapper, "eq_hist": EqHistColorMapper}

_UNSET = object()
_names = itertools.count()


def _palette(cmap) -> list:
    """A list of colours from a list, a Bokeh palette name (``"Viridis256"``), a matplotlib-style
    name Bokeh has at 256 colours (``"viridis"``, ``"magma"``, ...) or a colorcet name."""
    if not isinstance(cmap, str):
        return list(cmap)
    import bokeh.palettes as bp

    for name in (cmap, f"{cmap.capitalize()}256"):
        found = getattr(bp, name, None)
        if isinstance(found, list | tuple) and found and isinstance(found[0], str):
            return list(found)
    try:
        import colorcet

        return list(colorcet.palette[cmap])
    except (ImportError, KeyError):
        pass
    raise ValueError(f"unknown colormap {cmap!r}; pass a Bokeh palette name, a colorcet name or a list of colours")


def _category_palette(color_key, labels) -> list:
    if isinstance(color_key, Mapping):
        return [color_key[label] for label in labels]
    if color_key is not None:
        colors = _palette(color_key)
    else:
        import bokeh.palettes as bp

        colors = list(bp.Category10[10] if len(labels) <= 10 else bp.Category20[20])
    return [colors[i % len(colors)] for i in range(len(labels))]


def _is_service(obj) -> bool:
    return hasattr(obj, "zonal") and hasattr(obj, "add_zones")


def _table_service(points, *, x, y, column, time, time_unit, coordinates, point_columns):
    """An AggregationService over a table (a DataFrame, a dict of arrays or a PyArrow Table)."""
    from datashader_rs.server import AggregationService

    names = [c for c in dict.fromkeys([column, *(point_columns or ())]) if c is not None]
    return AggregationService(
        points[x],
        points[y],
        {c: points[c] for c in names},
        coordinates=coordinates,
        time=None if time is None else points[time],
        time_unit=time_unit,
    )


def _vertices(polygons):
    """Vertex x and y and the ring, part and row offsets of polygons or multipolygons, with the
    rows to leave empty (spatialpandas nulls) or None."""
    from datashader_rs.geometry import _buffers
    from datashader_rs.zonal import _geometry

    x, y, offsets, mask = _buffers(_geometry(polygons), "polygon")
    x = np.asarray(x, dtype=np.float64)
    if y is None:
        xy = x.reshape(-1, 2)
        x, y = xy[:, 0], xy[:, 1]
    y = np.asarray(y, dtype=np.float64)
    offsets = [np.asarray(o, dtype=np.int64) for o in offsets]
    if len(offsets) == 2:
        rings, parts = offsets
        rows = np.arange(len(parts), dtype=np.int64)
    else:
        rings, parts, rows = offsets
    return np.ascontiguousarray(x), np.ascontiguousarray(y), rings, parts, rows, mask


def _project(x, y):
    from datashader_rs import lnglat_to_meters

    return lnglat_to_meters(np.ascontiguousarray(x), np.clip(y, -MERCATOR_LAT, MERCATOR_LAT))


def _multipolygons(x, y, rings, parts, rows, mask):
    """Bokeh ``MultiPolygons`` columns: per row a list of parts, each a list of rings (the
    exterior first, then its holes)."""
    xs, ys = [], []
    for i in range(len(rows) - 1):
        px, py = [], []
        if mask is None or not mask[i]:
            for p in range(rows[i], rows[i + 1]):
                rx, ry = [], []
                for r in range(parts[p], parts[p + 1]):
                    a, b = rings[r], rings[r + 1]
                    if b > a:
                        rx.append(x[a:b])
                        ry.append(y[a:b])
                if rx:
                    px.append(rx)
                    py.append(ry)
        xs.append(px)
        ys.append(py)
    return xs, ys


def _properties(polygons, properties, n) -> dict[str, np.ndarray]:
    if properties is False:
        return {}
    frame = polygons if type(polygons).__name__ == "GeoDataFrame" else None
    if properties is None:
        if frame is None:
            return {}
        geometry = frame.geometry.name
        properties = [c for c in frame.columns if c != geometry and str(frame[c].dtype) != "geometry"]
    if isinstance(properties, str):
        properties = [properties]
    if isinstance(properties, Sequence):
        if frame is None:
            raise ValueError("properties by name need polygons in a GeoDataFrame; pass a dict of arrays instead")
        properties = {c: frame[c] for c in properties}
    elif hasattr(properties, "columns"):
        properties = {c: properties[c] for c in properties.columns}
    out = {}
    for name, col in properties.items():
        arr = np.asarray(col.to_numpy() if hasattr(col, "to_numpy") else col)
        if arr.shape != (n,):
            raise ValueError(f"property {name!r} has shape {arr.shape}, expected ({n},)")
        out[str(name)] = arr
    return out


def _window(window):
    """A time window as ``(start, end)`` milliseconds (either may be None), or None."""
    if window is None:
        return None
    if not isinstance(window, Sequence) or len(window) != 2:
        raise ValueError(f"time_window must be (start, end), got {window!r}")
    return tuple(_ms(v) for v in window)


def _value_column(values: np.ndarray) -> np.ndarray:
    """Counts as uint32 where they fit (Bokeh has no 64-bit integer arrays), else float64."""
    if values.dtype.kind in "iu":
        if values.size == 0 or int(values.max()) <= np.iinfo(np.uint32).max:
            return values.astype(np.uint32)
    return values.astype(np.float64)


def _geometry_request(geometry):
    if geometry["type"] == "rect":
        return {"type": "box", "x_range": [geometry["x0"], geometry["x1"]], "y_range": [geometry["y0"], geometry["y1"]]}
    if geometry["type"] == "poly":
        return {"type": "polygon", "polygon": [list(p) for p in zip(geometry["x"], geometry["y"], strict=True)]}
    return None


class ZonalChoropleth:
    """Polygons filled by an aggregate of the points inside each, as Bokeh ``MultiPolygons``.

    ``points`` is a ``datashader_rs.AggregationService`` or a table of points (a pandas
    DataFrame, a dict of arrays or a PyArrow Table) with columns ``x`` and ``y`` in
    ``coordinates`` ("cartesian", "lnglat" or "mercator"), the ``column`` to reduce, an
    optional ``time`` column (datetimes, or numbers in ``time_unit``) and any
    ``point_columns`` that ``predicates`` refer to. ``polygons`` is anything
    ``datashader_rs.Zones`` reads: GeoArrow, spatialpandas, shapely, a GeoPandas
    ``GeoSeries`` or ``GeoDataFrame``, or ``(coords, offsets)``. Their ``polygon_coordinates``
    default to the CRS of a GeoPandas object (EPSG:4326 or EPSG:3857), else to the points'.

    ``reduction`` is ``count``, ``sum``, ``mean``, ``min``, ``max`` or ``count_cat``, of
    ``column``. A point on an edge shared by two polygons counts in one of them; a polygon
    without points has a count of 0 and a NaN for the other reductions, drawn in
    ``nan_color``. ``count_cat`` fills each polygon with the colour (``color_key``) of its most
    frequent category and shows the count of every category on hover.

    The polygons are drawn in Web Mercator metres when they are in degrees, for a figure on a
    basemap; ``mercator=False`` keeps degrees. ``how`` picks a ``LinearColorMapper``,
    ``LogColorMapper`` or ``EqHistColorMapper`` over ``cmap``, spanning the finite values of
    the current result (positive ones for ``log``) unless ``span=(low, high)`` fixes it.
    ``properties`` are extra columns for the hover, one value per polygon: names of columns of
    a ``GeoDataFrame`` (by default all of them but the geometry), a dict of arrays or a
    DataFrame, or False for none. ``tooltips`` replaces the default hover rows.

    ``renderer`` is the ``GlyphRenderer``, ``source`` its ``ColumnDataSource``, ``mapper``
    the colour mapper and ``hover`` a ``HoverTool`` over the renderer; ``add_to(figure)``
    adds them. ``values`` holds the current result, as ``Zones.aggregate`` returns it.
    """

    def __init__(
        self,
        points,
        polygons,
        reduction: str = "count",
        column: str | None = None,
        *,
        x: str = "x",
        y: str = "y",
        coordinates: str = "cartesian",
        time: str | None = None,
        time_unit: str | None = None,
        point_columns: Sequence[str] | None = None,
        polygon_coordinates: str | None = None,
        name: str | None = None,
        time_window=None,
        predicates=None,
        mask=None,
        mercator: bool | None = None,
        properties=None,
        value_name: str | None = None,
        cmap="Viridis256",
        how: str = "linear",
        span: tuple[float, float] | None = None,
        color_key=None,
        nan_color="#00000000",
        fill_alpha: float = 0.8,
        line_color="white",
        line_width: float = 0.5,
        hover_line_color="black",
        tooltips=None,
        max_cells: int | None = None,
    ):
        from datashader_rs.zonal import _crs_units

        if reduction not in REDUCTIONS:
            raise ValueError(f"reduction must be one of {REDUCTIONS}, got {reduction!r}")
        if reduction != "count" and column is None:
            raise ValueError(f"{reduction} needs a column")
        if how not in MAPPERS:
            raise ValueError(f"how must be one of {tuple(MAPPERS)}, got {how!r}")
        if _is_service(points):
            self.service = points
        else:
            self.service = _table_service(
                points,
                x=x,
                y=y,
                column=column,
                time=time,
                time_unit=time_unit,
                coordinates=coordinates,
                point_columns=point_columns,
            )
        self.reduction, self.column, self.how = reduction, column, how
        self.name = name or f"zonal{next(_names)}"
        service_units = getattr(self.service, "coordinates", "cartesian")
        if polygon_coordinates is None:
            polygon_coordinates = _crs_units(polygons) or service_units
        self.zones = self.service.add_zones(self.name, polygons, coordinates=polygon_coordinates, max_cells=max_cells)
        self.mercator = self.zones.coordinates == "lnglat" if mercator is None else bool(mercator)
        if self.mercator and self.zones.coordinates == "cartesian":
            raise ValueError("mercator=True needs polygons in 'lnglat' or 'mercator' coordinates")

        vx, vy, rings, parts, rows, null = _vertices(polygons)
        if self.mercator and self.zones.coordinates == "lnglat":
            vx, vy = _project(vx, vy)
        self._vertices = (vx, vy, rings, parts, rows, null)
        n = len(rows) - 1
        if n != len(self.zones):
            raise ValueError(f"{n} polygons drawn but {len(self.zones)} zones registered")
        self.properties = _properties(polygons, properties, n)

        self.time_window = _window(time_window)
        self.predicates = list(predicates) if predicates else None
        self.mask = mask
        self.span = None if span is None else (float(span[0]), float(span[1]))
        self.values = self.compute()

        if reduction == "count_cat":
            ncat = self.values.shape[1]
            labels = getattr(self.service, "_category_labels", {}).get(column)
            self.categories = [str(v) for v in (labels if labels is not None else range(ncat))]
            self.value_name = value_name or "count"
            reserved = {"xs", "ys", "zone", self.value_name, column}
            clash = reserved & set(self.categories) or ({column, *self.categories} & set(self.properties))
            if clash:
                raise ValueError(f"column names {sorted(clash)} are used twice; rename the categories or properties")
            self.mapper = CategoricalColorMapper(
                factors=self.categories, palette=_category_palette(color_key, self.categories), nan_color=nan_color
            )
            field = column
        else:
            self.categories = None
            self.value_name = value_name or (reduction if column is None else f"{reduction}_{column}")
            if self.value_name in self.properties or self.value_name in ("xs", "ys", "zone"):
                raise ValueError(f"value_name {self.value_name!r} is also a property; pass another value_name")
            self.mapper = MAPPERS[how](palette=_palette(cmap), nan_color=nan_color)
            if how == "log" and reduction == "count":
                # Zero counts fall below the log mapper's low end; draw them empty.
                self.mapper.low_color = nan_color
            field = self.value_name

        xs, ys = _multipolygons(*self._vertices)
        data = {"xs": xs, "ys": ys, "zone": np.arange(n), **self.properties, **self._value_columns(self.values)}
        self.source = ColumnDataSource(data)
        self._set_span(self.values)
        fill = {"field": field, "transform": self.mapper}
        style = dict(xs="xs", ys="ys", fill_color=fill, fill_alpha=fill_alpha, line_width=line_width)
        self.renderer = GlyphRenderer(
            data_source=self.source,
            glyph=MultiPolygons(line_color=line_color, **style),
            hover_glyph=MultiPolygons(line_color=hover_line_color, **{**style, "line_width": max(2 * line_width, 2)}),
        )
        self.hover = HoverTool(renderers=[self.renderer], tooltips=tooltips or self.default_tooltips())
        self._following: set[tuple[int, str]] = set()

    def __len__(self) -> int:
        return len(self.zones)

    def __repr__(self) -> str:
        of = "" if self.column is None else f" {self.column}"
        return f"ZonalChoropleth({len(self)} polygons, {self.reduction}{of})"

    # ------------------------------------------------------------------ values

    def request(self, *, time_window=_UNSET, predicates=_UNSET) -> dict[str, Any]:
        """The ``AggregationService.zonal`` request for the current (or the given) state."""
        window = self.time_window if time_window is _UNSET else _window(time_window)
        preds = self.predicates if predicates is _UNSET else predicates
        req: dict[str, Any] = {"zones": self.name, "reduction": self.reduction, "column": self.column}
        if window is not None:
            req.update(time_window=list(window), time_unit="ms")
        if preds:
            req["predicates"] = list(preds)
        return req

    def compute(self, *, time_window=_UNSET, predicates=_UNSET, mask=_UNSET) -> np.ndarray:
        """The values for the current state, or for the time window, predicates or mask given,
        without changing the state or the source."""
        mask = self.mask if mask is _UNSET else mask
        return self.service.zonal(self.request(time_window=time_window, predicates=predicates), mask)

    def update(self, *, time_window=_UNSET, predicates=_UNSET, mask=_UNSET) -> np.ndarray:
        """Recompute the values with a new ``time_window`` (``(start, end)`` as datetimes or
        milliseconds since the epoch, either None for an open side, or None for all times),
        ``predicates`` (as ``AggregationService.select_predicates`` takes them) or row ``mask``
        (a bool array or ``datashader_rs.Selection``, None for all rows), keeping the others,
        and replace the value columns of the source (and the mapper's span). Returns the values.
        """
        if time_window is not _UNSET:
            self.time_window = _window(time_window)
        if predicates is not _UNSET:
            self.predicates = list(predicates) if predicates else None
        if mask is not _UNSET:
            self.mask = mask
        self.values = self.compute()
        for name, col in self._value_columns(self.values).items():
            self.source.data[name] = col
        self._set_span(self.values)
        return self.values

    def _value_columns(self, values) -> dict[str, np.ndarray]:
        if self.reduction != "count_cat":
            return {self.value_name: _value_column(values)}
        total = values.sum(axis=1)
        top = np.asarray(self.categories, dtype=object)[values.argmax(axis=1)] if values.shape[1] else None
        top = np.where(total > 0, top, None) if top is not None else np.full(len(values), None, dtype=object)
        cols = {self.value_name: _value_column(total), self.column: top}
        for j, label in enumerate(self.categories):
            cols[label] = _value_column(values[:, j])
        return cols

    def _set_span(self, values):
        if self.reduction == "count_cat":
            return
        low, high = self.span if self.span is not None else self._data_span(values)
        self.mapper.update(low=low, high=high)

    def _data_span(self, values):
        v = np.asarray(values, dtype=np.float64)
        v = v[np.isfinite(v)]
        if self.how == "log":
            v = v[v > 0]
        if not v.size:
            return (1.0, 10.0) if self.how == "log" else (0.0, 1.0)
        return float(v.min()), float(v.max())

    # ------------------------------------------------------------------ Bokeh

    def default_tooltips(self) -> list[tuple[str, str]]:
        """The hover rows: the properties (or the polygon's number without any), then the value
        (for count_cat, the most frequent category, the total and the count of each)."""
        rows = [(k, f"@{{{k}}}") for k in self.properties] or [("zone", "@zone")]
        if self.reduction == "count_cat":
            rows += [(self.column, f"@{{{self.column}}}"), (self.value_name, f"@{{{self.value_name}}}{{0,0}}")]
            rows += [(label, f"@{{{label}}}{{0,0}}") for label in self.categories]
        else:
            fmt = "{0,0}" if self.reduction == "count" else "{0,0.[000]}"
            rows.append((self.value_name, f"@{{{self.value_name}}}{fmt}"))
        return rows

    def color_bar(self, **options) -> ColorBar:
        """A ``ColorBar`` of the mapper, titled with the value's name by default."""
        return ColorBar(color_mapper=self.mapper, **{"title": self.value_name, **options})

    def add_to(self, figure, *, hover: bool = True, color_bar: bool = False, color_bar_location: str = "right"):
        """Add the renderer (and the hover tool, and a colour bar) to a figure; returns self."""
        figure.renderers.append(self.renderer)
        if hover and self.hover not in figure.toolbar.tools:
            figure.add_tools(self.hover)
        if color_bar and self.reduction != "count_cat":
            figure.add_layout(self.color_bar(), color_bar_location)
        return self

    def follow_time(self, source):
        """Recompute for every new time window of ``source``: a `TimeSlider`, a
        ``DatetimeRangeSlider`` (or any model with a ``value`` range) or a `DatashaderRenderer`
        (its ``time_window``, which a `time_slider` links in the browser). Python callbacks, so
        this needs a Bokeh or Panel server session. Takes the source's window now; returns self.
        """
        if isinstance(source, TimeSlider):
            source = source.slider
        attr = "time_window" if isinstance(source, DatashaderRenderer) else "value"
        key = (id(source), attr)
        if key not in self._following:
            self._following.add(key)
            source.on_change(attr, lambda _attr, _old, new: self.update(time_window=new))
        self.update(time_window=getattr(source, attr))
        return self

    def follow_selection(self, renderer: DatashaderRenderer, *, geometry: bool | None = None):
        """Aggregate only the rows selected on a `DatashaderRenderer` over the same service (its
        ``selection``), or inside its last box or lasso with ``selection_policy="geometry"``
        (``selection_geometry``, selected through ``AggregationService.select``). No selection
        aggregates all rows. Needs a Bokeh or Panel server session; returns self."""
        if not isinstance(renderer, DatashaderRenderer):
            raise TypeError(f"follow_selection takes a DatashaderRenderer, got {type(renderer).__name__}")
        use_geometry = renderer.selection_policy == "geometry" if geometry is None else geometry
        attr = "selection_geometry" if use_geometry else "selection"
        key = (id(renderer), attr)
        if key not in self._following:
            self._following.add(key)
            renderer.on_change(attr, lambda _attr, _old, new: self.update(mask=self._selected(renderer, attr, new)))
        return self

    def _selected(self, renderer, attr, new):
        if new is None:
            return None
        if attr == "selection":
            return renderer.selection_mask(len(self.service))
        request = _geometry_request(new.get("geometry") or {}) if new.get("geometry") else None
        return None if request is None else self.service.select(request)

    # ------------------------------------------------------------------ HoloViews

    def polygon_data(self, values=None) -> list[dict[str, Any]]:
        """One dict per polygon as ``hv.Polygons`` takes them: ``x`` and ``y`` (parts separated
        by NaN), ``holes``, the properties and the value columns of ``values`` (by default the
        current ones)."""
        cols = self._value_columns(self.values if values is None else values)
        vx, vy, rings, parts, rows, null = self._vertices
        out = []
        for i in range(len(rows) - 1):
            xs, ys, holes = [], [], []
            if null is None or not null[i]:
                for p in range(rows[i], rows[i + 1]):
                    r0, r1 = parts[p], parts[p + 1]
                    if r1 == r0:
                        continue
                    if xs:
                        xs.append([np.nan])
                        ys.append([np.nan])
                    xs.append(vx[rings[r0] : rings[r0 + 1]])
                    ys.append(vy[rings[r0] : rings[r0 + 1]])
                    ring = [slice(rings[r], rings[r + 1]) for r in range(r0 + 1, r1)]
                    holes.append([np.column_stack((vx[s], vy[s])) for s in ring])
            geom = {
                "x": np.concatenate(xs) if xs else np.zeros(0),
                "y": np.concatenate(ys) if ys else np.zeros(0),
                "holes": holes or [[]],
            }
            for name, col in {**self.properties, **cols}.items():
                geom[name] = col[i]
            out.append(geom)
        return out

    def element(self, *, time_window=_UNSET, predicates=_UNSET, mask=_UNSET, **params):
        """An ``hv.Polygons`` of the polygons with the properties and the value columns as value
        dimensions, for the current state or the time window, predicates or mask given (which
        are not kept). Colour it with ``.opts(color=choropleth.value_name)``. ``params`` go to
        ``hv.Polygons``. In a ``DynamicMap`` callback this recomputes for each stream event."""
        import holoviews as hv

        values = self.compute(time_window=time_window, predicates=predicates, mask=mask)
        vdims = [*self.properties, *self._value_columns(values)]
        return hv.Polygons(self.polygon_data(values), vdims=vdims, **params)
