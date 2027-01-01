"""Run datashader's own ``Canvas.points``, ``Canvas.line`` and ``Canvas.polygons`` on the Rust kernels.

``register()`` wraps the pandas and xarray pipelines of ``datashader.core.bypixel``, so every
point, line or polygon call, including the ones HoloViews and hvPlot make,
checks whether the Rust kernels support the glyph and reduction. If they do, the
aggregate is computed in Rust (multi-threaded, with the GIL released) and finalized by
datashader into the same ``xarray.DataArray``; otherwise the call goes to datashader's own
pipeline unchanged. ``unregister()`` puts the original pipeline back.

Accelerated: points, paths, polygons and point geometry on linear axes without
antialiasing, with float or integer coordinates or spatialpandas and GeoPandas geometry, and
the reductions ``count()``,
``count(col)``, ``any()``, ``any(col)``, ``sum``, ``min``, ``max``, ``mean`` and
``by(cat, count())`` (``count_cat``) on a categorical column. Everything else falls through.
"""

from __future__ import annotations

import contextlib
import threading
from functools import partial

import numpy as np
import pandas as pd

from ._native import Selection, lnglat_to_meters, points_aggregate, points_count_cat
from .geometry import (
    _has_zm,
    _shapely,
    _spatialpandas,
    multipoints_aggregate,
    multipoints_count_cat,
    polygons_aggregate,
    polygons_count_cat,
)
from .lines import lines_aggregate, lines_count_cat

__all__ = ["accelerated", "is_registered", "register", "unregister"]

_lock = threading.Lock()

# Calls that datashader's single-threaded loop answers as fast stay with datashader. Measured
# on an 18-core Apple M5 Pro from 1e5 to 1e7 points at 300x300 to 2000x1500:
# - by(count) below 4e6 rows: the per-category grid is a memory-bound scatter either way,
#   and only the parallel tiled pass pulls ahead.
# - sum and any below 3 points a pixel: sum is the same f64 scatter as datashader's, and any
#   is a count plus a pass over the grid where datashader only writes booleans.
BY_MIN_ROWS = 4_000_000
MIN_POINTS_PER_PIXEL = {"sum": 3, "any": 3}


def _lookup():
    import datashader.data_libraries.pandas  # noqa: F401  (registers the pandas pipeline)
    import datashader.data_libraries.xarray  # noqa: F401  (registers the xarray pipeline)
    from datashader.core import bypixel

    return bypixel.pipeline._lookup


class _Pipeline:
    """Wrapper installed in datashader's pandas dispatch table, bound to what it replaced."""

    def __init__(self, original, lnglat):
        self.original = original
        self.lnglat = lnglat

    def __call__(self, df, schema, canvas, glyph, summary, *, antialias=False, **kwargs):
        if self.lnglat is not None:
            from datashader.glyphs import Point

            if type(glyph) is Point and (glyph.x, glyph.y) == self.lnglat:
                # Project before choosing a reduction: even the fallback and
                # datashader's auto-ranging must see metres, not degrees.
                x, y = lnglat_to_meters(
                    *(np.ascontiguousarray(df[k].to_numpy(dtype=np.float64, na_value=np.nan)) for k in self.lnglat)
                )
                df = df.copy(deep=False)
                df[glyph.x] = x
                df[glyph.y] = y
        plan = None if antialias or kwargs else _plan(df, canvas, glyph, summary)
        if plan is None:
            return self.original(df, schema, canvas, glyph, summary, antialias=antialias, **kwargs)
        return _run(plan, df, schema, canvas, glyph, summary, self.original)


def register(*, lnglat=None):
    """Route eligible ``Canvas.points``, ``Canvas.line`` and ``Canvas.polygons`` calls to the Rust kernels.

    ``lnglat=("lon", "lat")`` names a longitude and latitude column pair of pandas frames:
    ``Canvas.points`` on exactly that pair projects it to Web Mercator metres first (datashader's
    ``lnglat_to_meters``, in float64), so canvas ranges and the aggregate's coordinates are
    metres, as for map tiles. Calling ``register()`` again replaces the pair. The pipeline
    datashader had is kept and restored by ``unregister()``.
    """
    import xarray as xr

    if lnglat is not None:
        if (
            not isinstance(lnglat, (tuple, list))
            or len(lnglat) != 2
            or not all(isinstance(k, str) for k in lnglat)
            or lnglat[0] == lnglat[1]
        ):
            raise ValueError(f"lnglat must be a pair of distinct column names, got {lnglat!r}")
        lnglat = tuple(lnglat)
    lookup = _lookup()
    with _lock:
        for source in (pd.DataFrame, xr.Dataset):
            current = lookup.get(source)
            if current is None:
                continue
            pair = lnglat if source is pd.DataFrame else None
            if isinstance(current, _Pipeline):
                if pair == current.lnglat:
                    continue
                current = current.original
            lookup[source] = _Pipeline(current, pair)


def unregister():
    """Restore datashader's own pipelines."""
    import xarray as xr

    lookup = _lookup()
    with _lock:
        # Leave other wrappers on top untouched, including calls in flight.
        for source in (pd.DataFrame, xr.Dataset):
            current = lookup.get(source)
            if isinstance(current, _Pipeline):
                lookup[source] = current.original


def is_registered():
    """Whether ``register()`` is in effect."""
    return isinstance(_lookup().get(pd.DataFrame), _Pipeline)


@contextlib.contextmanager
def accelerated():
    """``register()`` for the duration of a ``with`` block.

    Leaves the registration as it was before the block, so nesting it, or using it while
    ``register()`` is already in effect, does not unregister early.
    """
    was = is_registered()
    if not was:
        register()
    try:
        yield
    finally:
        if not was:
            unregister()


def _numeric(series):
    """A contiguous float32 or float64 numpy array for a column, or None if ineligible."""
    if not isinstance(series, pd.Series) or not isinstance(series.dtype, np.dtype):
        return None
    dtype = series.dtype
    if dtype in (np.float32, np.float64):
        return np.ascontiguousarray(series.to_numpy())
    if dtype.kind in "iu":
        return series.to_numpy().astype(np.float64)
    return None


def _geometry(array, geopandas):
    if geopandas:
        import shapely

        try:
            kind, xy, offsets = shapely.to_ragged_array(array)
        except ValueError:
            return None
        if kind not in (shapely.GeometryType.LINESTRING, shapely.GeometryType.MULTILINESTRING) or xy.shape[1] != 2:
            return None
        inner = offsets[0]
        outer = offsets[1] if len(offsets) == 2 else None
        # Datashader 0.19 compares a scalar index to a pair offset. After
        # the first part it therefore treats the first vertex as a join.
        starts = inner[:-1] == 0
        nonzero = inner[:-1] > 0
        starts[nonzero] = ~np.isfinite(xy[inner[:-1][nonzero] - 1]).all(axis=1)
    else:
        from spatialpandas.geometry import LineArray, MultiLineArray, RingArray

        # Null lists can have nonempty spans in the coordinate buffer.
        if not isinstance(array, (LineArray, MultiLineArray, RingArray)) or array.isna().any():
            return None
        xy = array.buffer_values.reshape(-1, 2)
        if xy.dtype not in (np.float32, np.float64):
            xy = xy.astype(np.float64)
        offsets = array.buffer_offsets
        inner = np.floor_divide(offsets[-1], 2, dtype=np.int64)
        outer = offsets[0] if len(offsets) == 2 else None
        starts = np.zeros(len(inner) - 1, dtype=bool) if isinstance(array, RingArray) else None
    parts = None
    if outer is not None:
        parts = np.repeat(np.arange(len(array)), np.diff(outer))
        start, stop = outer[0], outer[-1]
        inner = inner[start : stop + 1]
        if starts is not None:
            starts = starts[start:stop]
    return xy, None, dict(offsets=inner, _starts=starts), parts


def _geometry_glyphs():
    """The geometry glyph classes this datashader has, mapped to (kind, geopandas).

    Older releases lack the GeoPandas classes, so only the ones present are mapped.
    """
    from datashader.glyphs import points, polygon

    names = [
        (polygon, "PolygonGeom", "polygon", False),
        (polygon, "GeopandasPolygonGeom", "polygon", True),
        (points, "MultiPointGeometry", "multipoint", False),
        (points, "MultiPointGeoPandas", "multipoint", True),
    ]
    return {getattr(module, name): spec for module, name, *spec in names if hasattr(module, name)}


def _geometry_data(df, glyph, kind, geopandas):
    """Buffers of a polygon or point geometry column, or None where datashader must run.

    datashader raises for an empty spatialpandas polygon, draws garbage for a polygon with a
    non-finite vertex and misreads z and m coordinates, so those stay with it.
    """
    array = df[glyph.geometry].array
    if geopandas:
        import shapely

        # datashader cannot convert a column without a geometry.
        if (shapely.get_type_id(np.asarray(array)) == -1).all() or _has_zm(array):
            return None
        try:
            xy, _, offsets, mask = _shapely(array, kind)
        except ValueError:
            return None
        if kind == "polygon" and not np.isfinite(xy).all():
            return None
    else:
        from spatialpandas.geometry import MultiPointArray, MultiPolygonArray, PointArray, PolygonArray

        expected = (PolygonArray, MultiPolygonArray) if kind == "polygon" else (PointArray, MultiPointArray)
        if not isinstance(array, expected):
            return None
        xy, _, offsets, mask = _spatialpandas(array)
        if kind == "polygon" and not _drawable(xy, offsets, mask):
            return None
    if kind == "polygon":
        functions = polygons_aggregate, polygons_count_cat
    else:
        functions = multipoints_aggregate, multipoints_count_cat
    return functions, (xy, offsets), mask


def _drawable(xy, offsets, mask):
    """Whether every polygon of the visible (non-null) rows of a spatialpandas array has
    vertices and only finite ones. The buffers can extend beyond the rows of a slice, and
    null rows can hold any data, so only the spans of visible rows count."""
    rings, polygons, *multi = offsets
    if multi:
        polygons = polygons[multi[0][0] : multi[0][-1] + 1]
    vertices = np.diff(rings[polygons])
    if mask is not None:
        vertices = vertices[np.repeat(~mask, np.diff(multi[0])) if multi else ~mask]
    if (vertices == 0).any():
        return False
    bounds = rings[polygons[multi[0] - multi[0][0]] if multi else polygons]
    lo, hi = int(bounds[0]), int(bounds[-1])
    if np.isfinite(xy[lo:hi]).all():
        return True
    bad = np.zeros(hi - lo + 1, np.int64)
    np.cumsum(~np.isfinite(xy[lo:hi]).all(axis=1), out=bad[1:])
    per_row = bad[bounds[1:] - lo] - bad[bounds[:-1] - lo]
    return not (per_row if mask is None else per_row[~mask]).any()


def _line_data(df, glyph):
    from datashader.glyphs import line

    kind = type(glyph)
    if kind in (line.LineAxis1Geometry, line.LineAxis1GeoPandas):
        return _geometry(df[glyph.geometry].array, kind is line.LineAxis1GeoPandas)
    if kind is line.LinesAxis1Ragged:
        x, y = df[glyph.x].array, df[glyph.y].array
        if not np.array_equal(x.start_indices, y.start_indices) or len(x.flat_array) != len(y.flat_array):
            return None
        offsets = np.append(x.start_indices.astype(np.int64), len(x.flat_array))
        xs, ys = x.flat_array, y.flat_array
        kw = dict(offsets=offsets)
    elif kind is line.LinesXarrayCommonX:
        if df.chunks:
            return None
        xs, ys = df[glyph.x].data, df[glyph.y].data
        if not isinstance(xs, np.ndarray) or not isinstance(ys, np.ndarray):
            return None
        if glyph.x_dim_index == 0:
            ys = ys.T
        kw = dict(axis=1)
    else:

        def coordinates(spec):
            if isinstance(spec, np.ndarray):
                return spec
            if isinstance(spec, tuple):
                return df.loc[:, list(spec)].to_numpy()
            return df[spec].to_numpy()

        xs, ys = coordinates(glyph.x), coordinates(glyph.y)
        kw = dict(axis=int(kind not in (line.LineAxis0, line.LineAxis0Multi)))
    if xs.dtype.kind not in "fiu" or ys.dtype.kind not in "fiu":
        return None
    return tuple(a if a.dtype in (np.float32, np.float64) else a.astype(np.float64) for a in (xs, ys)) + (kw, None)


def _plan(df, canvas, glyph, agg):
    """What to run in Rust for this call, or None when datashader must run it."""
    from datashader import reductions as rd
    from datashader.core import LinearAxis
    from datashader.glyphs import Point, line

    point = type(glyph) is Point
    geometry = None if point else _geometry_glyphs().get(type(glyph))
    if (
        not point
        and geometry is None
        and type(glyph)
        not in (
            line.LineAxis0,
            line.LineAxis0Multi,
            line.LinesAxis1,
            line.LinesAxis1XConstant,
            line.LinesAxis1YConstant,
            line.LinesAxis1Ragged,
            line.LineAxis1Geometry,
            line.LineAxis1GeoPandas,
            line.LinesXarrayCommonX,
        )
    ):
        return None
    if type(canvas.x_axis) is not LinearAxis or type(canvas.y_axis) is not LinearAxis:
        return None

    kind = type(agg)
    if point and kind.__name__ in MIN_POINTS_PER_PIXEL:
        pixels = canvas.plot_width * canvas.plot_height
        if len(df) < MIN_POINTS_PER_PIXEL[kind.__name__] * pixels:
            return None
    if kind in (rd.count, rd.any):
        if agg.column is not None and agg.column not in df:
            return None
        return ("count", agg.column, kind is rd.any, geometry)
    if kind in (rd.sum, rd.min, rd.max, rd.mean):
        if agg.column not in df:
            return None
        return (kind.__name__, agg.column, False, geometry)
    if kind in (rd.by, rd.count_cat):
        inner = agg.reduction
        if type(agg.categorizer) is not rd.category_codes:
            return None
        if type(inner) is not rd.count or inner.column is not None:
            return None
        if not isinstance(df, pd.DataFrame) or (point and len(df) < BY_MIN_ROWS):
            return None
        return ("count_cat", agg.cat_column, False, geometry)
    return None


def _run(plan, df, schema, canvas, glyph, agg, original):
    from datashader.glyphs import Point

    reduction, column, any_, geometry = plan
    parts = None
    if type(glyph) is Point:
        xs = _numeric(df[glyph.x])
        ys = _numeric(df[glyph.y])
        if xs is None or ys is None:
            return original(df, schema, canvas, glyph, agg)
        aggregate = partial(points_aggregate, xs, ys)
        count_cat = partial(points_count_cat, xs, ys)
    elif geometry is not None:
        data = _geometry_data(df, glyph, *geometry)
        if data is None:
            return original(df, schema, canvas, glyph, agg)
        (aggregate, count_cat), buffers, mask = data
        kw = {} if mask is None else dict(selection=Selection.from_bools(~mask))
        aggregate = partial(aggregate, buffers, **kw)
        count_cat = partial(count_cat, buffers, **kw)
    else:
        data = _line_data(df, glyph)
        if data is None:
            return original(df, schema, canvas, glyph, agg)
        xs, ys, kw, parts = data
        aggregate = partial(lines_aggregate, xs, ys, **kw)
        count_cat = partial(lines_count_cat, xs, ys, **kw)

    values = codes = None
    ncat = 0
    if reduction == "count_cat":
        cats = list(agg.categorizer.categories(schema))
        ncat = len(cats)
        col = df[column]
        if ncat == 0 or not isinstance(col.dtype, pd.CategoricalDtype):
            return original(df, schema, canvas, glyph, agg)
        raw = col.cat.codes.to_numpy()
        codes = raw.astype(np.int32)
        # datashader's numba kernel indexes the category axis with the raw code, so a missing
        # value (code -1) wraps around and is counted in the last category. Match it.
        if (raw < 0).any():
            codes[codes < 0] += ncat
    elif column is not None:
        if isinstance(df, pd.DataFrame):
            values = _numeric(df[column])
        else:
            values = df[column].data
            if not isinstance(values, np.ndarray) or values.ndim != 1 or values.dtype.kind not in "fiu":
                return original(df, schema, canvas, glyph, agg)
        if values is None:
            return original(df, schema, canvas, glyph, agg)

    x_range = canvas.x_range or glyph.compute_x_bounds(df)
    y_range = canvas.y_range or glyph.compute_y_bounds(df)
    canvas.validate_ranges(x_range, y_range)
    width, height = canvas.plot_width, canvas.plot_height

    try:
        if reduction == "count_cat":
            if parts is not None:
                codes = codes[parts]
            data = count_cat(codes, ncat, x_range, y_range, width, height, parallel=True)
        else:
            if parts is not None and values is not None:
                values = values[parts]
            data = aggregate(x_range, y_range, width, height, reduction, values=values, parallel=True)
    except ValueError:
        # Ranges the Rust axis rejects (e.g. empty or infinite): datashader decides.
        return original(df, schema, canvas, glyph, agg)
    if any_:
        data = data > 0

    x_st = canvas.x_axis.compute_scale_and_translate(x_range, width)
    y_st = canvas.y_axis.compute_scale_and_translate(y_range, height)
    kwargs = dict(
        coords={
            glyph.x_label: canvas.x_axis.compute_index(x_st, width),
            glyph.y_label: canvas.y_axis.compute_index(y_st, height),
        },
        dims=[glyph.y_label, glyph.x_label],
        attrs=dict(x_range=x_range, y_range=y_range),
    )
    if reduction == "mean":
        # mean's finalize divides datashader's (sum, count) bases; the kernel returns the
        # quotient, so finalize it as the single-base reductions are.
        from datashader.reductions import FloatingReduction

        return FloatingReduction._finalize([data], **kwargs)
    return agg._build_finalize(schema)([data], cuda=False, **kwargs)
