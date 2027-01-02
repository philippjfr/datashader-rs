"""Prepare HoloViews geometry once, then answer viewport requests on the CPU."""

from functools import partial

import numpy as np
import pandas as pd
from bokeh.util.serialization import convert_datetime_array
from holoviews.core.overlay import NdOverlay
from holoviews.element import Curve, Graph, Path, Polygons, Segments, Spikes

from .renderer import categorical_codes


def _geometry(element):
    if element.interface.datatype in ("spatialpandas", "geodataframe"):
        return element.data[element.interface.geo_column(element.data)].array
    return None


def glyph_size(element):
    """Count vertices, including holes, rather than HoloViews' number of paths."""
    if isinstance(element, Graph) and element._edgepaths is not None:
        element = element.edgepaths
    if not isinstance(element, Path) or not element.interface.multi:
        return len(element)
    geometry = _geometry(element)
    if geometry is None:
        xs = element.dimension_values(0, expanded=False)
        n = len(xs) if xs.ndim == 1 and xs.dtype.kind != "O" else sum(map(len, xs))
        if isinstance(element, Polygons) and element.has_holes:
            n += sum(len(h) for row in element.holes() for part in row for h in part)
        return n
    if element.interface.datatype == "spatialpandas":
        start, stop = 0, len(geometry)
        for offsets in geometry.buffer_offsets:
            start, stop = offsets[start], offsets[stop]
        return int(stop - start) // 2
    import shapely

    return int(shapely.get_num_coordinates(geometry).sum())


def _offsets(lengths):
    return np.cumsum([0, *lengths], dtype=np.int64)


def _polygons(element):
    geometry = _geometry(element)
    if geometry is not None:
        from datashader_rs.geometry import _buffers

        xy, _, offsets, missing = _buffers(geometry, "polygon")
        return xy, offsets, missing

    rings, parts, rows = [], [], []
    holes = element.holes() if element.has_holes else None
    for i, path in enumerate(element.split(datatype="array", dimensions=element.kdims)):
        path = np.asarray(path, dtype=float)
        breaks = np.flatnonzero(np.isnan(path).any(axis=1))
        start = 0
        for j, stop in enumerate([*breaks, len(path)]):
            if stop > start:
                rings.append(path[start:stop])
                if holes is not None:
                    rings.extend(holes[i][j])
                parts.append(len(rings))
            start = stop + 1
        rows.append(len(parts))
    xy = np.concatenate(rings).astype(float, copy=False) if rings else np.empty((0, 2))
    return xy, [_offsets(map(len, rings)), np.array([0, *parts]), np.array([0, *rows])], None


def _path_buffers(geometry, geo):
    from datashader_rs.datashader import _geometry as line_buffers

    buffers = line_buffers(geometry, geo)
    if buffers is not None:
        if geo:
            # HoloViews flattens GeoPandas paths with NaN breaks, so every part starts a line.
            _, _, layout, _ = buffers
            layout.pop("_starts", None)
        return buffers
    if geo:
        # Mixed types and Z coordinates cannot use the 2D ragged reader.
        import shapely

        parts, rows = shapely.get_parts(geometry, return_index=True)
        offsets = _offsets(shapely.get_num_coordinates(parts))
        return shapely.get_coordinates(parts), None, {"offsets": offsets}, rows

    # Null spatialpandas lists may have nonempty coordinate spans.
    missing = geometry.isna()
    if not missing.any():
        return None
    valid = np.flatnonzero(~missing)
    buffers = line_buffers(geometry[valid], geo)
    if buffers is None:
        return None
    xy, _, layout, rows = buffers
    return xy, None, layout, valid if rows is None else valid[rows]


def _paths(element):
    geometry = _geometry(element)
    if geometry is not None:
        buffers = _path_buffers(geometry, element.interface.datatype == "geodataframe")
        if buffers is not None:
            return buffers
    if not element.interface.multi:
        return element.dimension_values(0), element.dimension_values(1), {}, None
    xs, ys = (element.dimension_values(i, expanded=False) for i in (0, 1))
    if xs.ndim == 1 and xs.dtype.kind != "O":
        return xs, ys, {}, None
    lengths = list(map(len, xs))
    if lengths and min(lengths) == max(lengths) and lengths[0] >= 2:
        return np.stack(xs), np.stack(ys), {"axis": 1}, None
    x, y = (np.concatenate(a) if len(a) else np.empty(0) for a in (xs, ys))
    return x, y, {"offsets": _offsets(lengths)}, None


def _lines(element, position, spike_length, per_vertex):
    if isinstance(element, (Curve, NdOverlay)):
        curves = element.values() if isinstance(element, NdOverlay) else [element]
        xs, ys = ([convert_datetime_array(c.dimension_values(i)) for c in curves] for i in (0, 1))
        if len(curves) == 1:
            return xs[0], ys[0], {}, None
        lengths = list(map(len, xs))
        return np.concatenate(xs), np.concatenate(ys), {"offsets": _offsets(lengths)}, None
    if isinstance(element, Graph):
        if element._edgepaths is not None:
            return _paths(element._split_edgepaths)
        nodes = element.nodes
        index = pd.Index(nodes.dimension_values(2))
        edges = np.column_stack([index.get_indexer(element.dimension_values(i)) for i in (0, 1)])
        # Missing endpoints must not index the last node.
        x, y = (np.append(nodes.dimension_values(i), np.nan)[edges] for i in (0, 1))
    elif isinstance(element, Segments):
        x, y = (np.column_stack([element.dimension_values(i + j) for j in (0, 2)]) for i in (0, 1))
    elif isinstance(element, Spikes):
        x = np.repeat(element.dimension_values(0)[:, None], 2, axis=1)
        if spike_length is None and element.vdims:
            y = np.column_stack([np.full(len(element), position), element.dimension_values(1) + position])
        else:
            y = np.array([position, position + (0.5 if spike_length is None else spike_length)])
    elif isinstance(element, Path) and not per_vertex:
        return _paths(element)
    else:
        # In a path with vertex attributes, segment i reads vertex i. NaNs separate paths.
        return element.dimension_values(0), element.dimension_values(1), {}, None
    return x, y, {"axis": 1}, None


class GlyphAggregationService:
    """A viewport over prepared lines or polygons with one optional reduction column.

    Pass a HoloViews element and the numeric or categorical dimension to expose to
    requests. No HoloViews objects are read by the worker answering a request.
    """

    def __init__(self, element, column=None, *, categorical=False, invert=False, position=0, spike_length=None):
        import datashader_rs as rs

        self.column = column
        self.names = self.values = self.codes = None
        data = None
        per_vertex = False
        if column is not None:
            if isinstance(element, Polygons) and not element.interface.multi:
                xy = np.column_stack([np.asarray(element.dimension_values(i), dtype=float) for i in (0, 1)])
                vals = element.dimension_values(column)
                data = np.asarray(pd.unique(vals[~np.isnan(xy).any(axis=1)]))
            elif isinstance(element, Polygons) or (isinstance(element, Path) and element.interface.multi):
                data = element.dimension_values(column, expanded=False)
                per_vertex = any(np.ndim(v) for v in data) if data.dtype.kind == "O" else False
                if per_vertex:
                    if isinstance(element, Polygons):
                        raise ValueError("a polygon reduction needs one value per geometry")
                    data = element.dimension_values(column, expanded=True)
            else:
                data = element.dimension_values(column)
        if isinstance(element, Polygons):
            xy, offsets, missing = _polygons(element)
            if data is not None and len(data) != len(offsets[-1]) - 1:
                raise ValueError("a polygon reduction needs one value per geometry")
            selection = None if missing is None else rs.Selection.from_bools(~missing)
            geometry = (np.ascontiguousarray(xy[:, ::-1]) if invert else xy, offsets)
            self._aggregate = partial(rs.polygons_aggregate, geometry, selection=selection)
            self._count_cat = partial(rs.polygons_count_cat, geometry, selection=selection)
        else:
            x, y, layout, rows = _lines(element, position, spike_length, per_vertex)
            if rows is not None and data is not None:
                data = data[rows]
            if y is None:
                x = np.ascontiguousarray(x[:, ::-1] if invert else x)
            else:
                x, y = (np.ascontiguousarray(a, dtype=float) for a in ((y, x) if invert else (x, y)))
            if per_vertex and data.dtype.kind in "US":
                # NumPy casts the path separators to the literal string "nan".
                data = data.astype(object)
                data[np.isnan(x) | np.isnan(y)] = None
            self._aggregate = partial(rs.lines_aggregate, x, y, **layout)
            self._count_cat = partial(rs.lines_count_cat, x, y, **layout)
        if data is not None:
            if categorical or data.dtype.kind not in "iuf":
                codes, self.names = categorical_codes(pd.Categorical(data))
                self.codes = np.ascontiguousarray(codes, dtype=np.int32)
            else:
                self.values = np.ascontiguousarray(data, dtype=float)

    def aggregate(self, request):
        from datashader_rs import mixing
        from datashader_rs.server import AggregateRequest

        req = request if isinstance(request, AggregateRequest) else AggregateRequest.from_dict(request)
        view = dict(x_range=req.x_range, y_range=req.y_range, width=req.width, height=req.height, parallel=True)
        if req.column is not None and req.column != self.column:
            raise ValueError(f"unknown glyph column {req.column!r}")
        if req.width * req.height * max(1, len(self.names or [])) > 64_000_000:
            raise ValueError("glyph aggregate exceeds 64 million cells")
        if req.reduction in ("count_cat", "entropy", "purity"):
            if not self.names or req.column is None:
                raise ValueError(f"{req.reduction} needs a categorical column")
            counts = self._count_cat(self.codes, len(self.names), **view)
            return counts if req.reduction == "count_cat" else mixing(counts, req.reduction)
        values = None if req.column is None else self.values
        if req.reduction != "count" and values is None:
            raise ValueError(f"{req.reduction} needs a numeric column")
        return self._aggregate(reduction=req.reduction, values=values, **view)

    def handle(self, request):
        from datashader_rs import encode_aggregate
        from datashader_rs.server import AggregateRequest, CategorySummary, _summarize

        req = request if isinstance(request, AggregateRequest) else AggregateRequest.from_dict(request)
        codec = "zstd" if req.codec == "zstd" and "zstd" in (req.codecs or ()) else "deflate"
        agg = self.aggregate(req)
        if req.summary and req.reduction == "count_cat":
            agg = _summarize(agg, req, agg.shape[-1])
            if isinstance(agg, CategorySummary):
                return encode_aggregate(
                    agg.data, agg.reduction, req.x_range, req.y_range, id=req.id, codec=codec, ncat=agg.ncat
                )
        return encode_aggregate(agg, req.reduction, req.x_range, req.y_range, id=req.id, codec=codec)


class GeoParquetGlyphs:
    """A viewport over the lines or polygons of a GeoParquet file (a path or a
    ``datashader_rs.GeoParquetFile``) with one optional reduction column, with the interface of
    `GlyphAggregationService`. Requests read only the row groups they meet
    (``datashader_rs.geoparquet.GeoParquetGlyphService``)."""

    def __init__(self, source, column=None, *, categorical=False, invert=False):
        from datashader_rs.geoparquet import GeoParquetGlyphService, open_geoparquet

        if invert:
            raise ValueError("invert_axes is not supported with a GeoParquet source")
        file = open_geoparquet(source)
        if file.kind == "points":
            raise ValueError(f"{file.path} holds {file.type} geometry; plot it with hv.Points(...).opts(source=...)")
        self.service = GeoParquetGlyphService(file)
        self.file = file
        self.column = column
        self.names = self.values = None
        if column is not None:
            if column in self.service._category_names:
                self.names = [str(c) for c in self.service._category_names[column]]
            elif categorical:
                raise ValueError(f"{column!r} is not a categorical column of {file.path}")
            elif column in self.service._value_names:
                self.values = column
            else:
                raise ValueError(f"no column {column!r} in {file.path}")

    def aggregate(self, request):
        return self.service.aggregate(request)

    def handle(self, request):
        return self.service.handle(request)
