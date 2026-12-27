"""CPU polygon and multipoint aggregation for GeoArrow, spatialpandas and shapely geometry."""

import numpy as np

from ._native import _geometry, mixing


def _non_null(a):
    if a.null_count:
        raise ValueError("null vertices are not supported; use NaN")
    return a


def _arrow_list(a):
    """Offsets and child of a non-null Arrow List or LargeList.

    Use the child as is, not flatten(): a sliced list's offsets still refer to the unsliced
    child. Nulls are rejected rather than drawing their backing data.
    """
    import pyarrow as pa

    if not (pa.types.is_list(a.type) or pa.types.is_large_list(a.type)) or a.null_count:
        raise ValueError("expected a non-null Arrow List or LargeList")
    return a.offsets.to_numpy(), a.values


def _arrow_vertices(a):
    """x and y, or (n, 2) xy pairs and None, of a GeoArrow coordinate array without copying."""
    import pyarrow as pa

    _non_null(a)
    if pa.types.is_struct(a.type) and sorted(a.type.names) == ["x", "y"]:
        return _non_null(a.field("x")).to_numpy(), _non_null(a.field("y")).to_numpy()
    if pa.types.is_fixed_size_list(a.type) and a.type.list_size == 2:
        coords = a.values.slice(2 * a.offset, 2 * len(a))
        return _non_null(coords).to_numpy().reshape(-1, 2), None
    raise ValueError("expected GeoArrow coordinates with xy pairs")


def _arrow(a):
    """Coordinates and offsets (innermost first) of a GeoArrow array of any nesting."""
    import pyarrow as pa

    if isinstance(a, pa.ChunkedArray):
        a = a.combine_chunks()
    if isinstance(a, pa.ExtensionArray):
        a = a.storage
    offsets = []
    while pa.types.is_list(a.type) or pa.types.is_large_list(a.type):
        o, a = _arrow_list(a)
        offsets.insert(0, o)
    x, y = _arrow_vertices(a)
    return x, y, offsets, None


def _spatialpandas(a):
    """Coordinates, offsets and null mask of a spatialpandas geometry array.

    The outer offsets are reused in place; the innermost count values, two per vertex.
    """
    from spatialpandas.geometry import PointArray

    if isinstance(a, PointArray):
        xy = a.flat_values
        offsets = []
    else:
        xy = a.buffer_values
        *outer, inner = a.buffer_offsets
        offsets = [np.floor_divide(inner, 2, dtype=np.int64)]
        for o in outer[::-1]:
            offsets.append(o.view(np.int32) if o.dtype == np.uint32 and o[-1] < 2**31 else o.astype(np.int64))
    if xy.dtype not in (np.float32, np.float64):
        xy = xy.astype(np.float64)
    mask = np.asarray(a.isna())
    return xy.reshape(-1, 2), None, offsets, mask if mask.any() else None


_SHAPELY_KINDS = {"polygon": ("POLYGON", "MULTIPOLYGON"), "multipoint": ("POINT", "MULTIPOINT")}


def _shapely(geoms, kind, include_z=False):
    """Coordinates and offsets of shapely geometries (a GeoSeries or array), copied once."""
    import shapely

    geom_type, xy, offsets = shapely.to_ragged_array(np.asarray(geoms), include_z=include_z)
    if geom_type.name not in _SHAPELY_KINDS[kind]:
        raise ValueError(f"expected {' or '.join(_SHAPELY_KINDS[kind])} geometry, got {geom_type.name}")
    return xy, None, list(offsets), None


def _buffers(geometry, kind):
    if isinstance(geometry, tuple):
        coords, offsets = geometry
        x, y = coords if isinstance(coords, tuple) else (coords, None)
        return x, y, list(offsets), None
    array = getattr(geometry, "array", geometry)
    module = type(array).__module__
    if module.startswith("pyarrow"):
        return _arrow(array)
    if module.startswith("spatialpandas"):
        return _spatialpandas(array)
    return _shapely(geometry, kind)


def _prepare(geometry, kind, values, selection):
    from ._native import Selection

    x, y, offsets, mask = _buffers(geometry, kind)
    x = np.asarray(x)
    if y is None:
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError("interleaved coordinates must be an (n, 2) array")
        x = np.ascontiguousarray(x).ravel()
    else:
        x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
        if x.ndim != 1 or y.ndim != 1:
            raise ValueError("separate coordinates must be one-dimensional")
    levels = (2, 3) if kind == "polygon" else (0, 1)
    if len(offsets) not in levels:
        raise ValueError(f"expected {' or '.join(map(str, levels))} offset arrays for {kind} geometry")
    offsets = [np.ascontiguousarray(o) for o in offsets]
    for o in offsets:
        if o.ndim != 1 or o.dtype not in (np.int32, np.int64):
            raise ValueError("offsets must be 1D int32 or int64 arrays")
    if values is not None:
        values = np.ascontiguousarray(values, dtype=np.float64)
    if mask is not None:
        valid = Selection.from_bools(np.ascontiguousarray(~mask))
        selection = valid if selection is None else selection & valid
    return x, y, offsets, values, selection


def _aggregate(kind, geometry, x_range, y_range, width, height, reduction, values, parallel, strategy, selection):
    x, y, offsets, values, selection = _prepare(geometry, kind, values, selection)
    return _geometry(
        kind, x, y, offsets, x_range, y_range, width, height, reduction, values, None, 0, parallel, strategy, selection
    )


def _count_cat(kind, geometry, codes, ncat, x_range, y_range, width, height, parallel, selection):
    x, y, offsets, _, selection = _prepare(geometry, kind, None, selection)
    return _geometry(
        kind, x, y, offsets, x_range, y_range, width, height, "count", None, codes, ncat, parallel, "auto", selection
    )


def polygons_aggregate(
    geometry,
    x_range,
    y_range,
    width,
    height,
    reduction="count",
    values=None,
    parallel=False,
    strategy="auto",
    selection=None,
):
    """Fill polygons or multipolygons onto a (height, width) grid with linear axes.

    Like ``ds.Canvas.polygons``: a pixel is inside when its centre has a nonzero winding
    number over the rings of one polygon, so holes must wind opposite to their shell, and
    each part of a multipolygon is filled on its own. A polygon whose bounding box is one
    pixel wide or high draws that row or column of its box. Values and selection are per row.
    Parts with a non-finite vertex are skipped. The CPU kernel uses per-thread grids
    regardless of the point strategy.

    ``geometry`` is one of:

    - a GeoArrow polygon or multipolygon array from PyArrow: List levels over interleaved
      ``FixedSizeList[2]`` or ``Struct<x, y>`` coordinates, read in place. Nulls are rejected.
    - a spatialpandas ``PolygonArray`` or ``MultiPolygonArray``. Null rows are skipped.
    - a GeoPandas ``GeoSeries`` or an array of shapely geometries, converted once with
      ``shapely.to_ragged_array``.
    - a tuple ``(coords, offsets)``: ``coords`` an ``(n, 2)`` array or an ``(x, y)`` pair,
      ``offsets`` int32 or int64 arrays innermost first, as ``shapely.to_ragged_array``
      returns them.
    """
    return _aggregate(
        "polygon", geometry, x_range, y_range, width, height, reduction, values, parallel, strategy, selection
    )


def polygons_count_cat(geometry, codes, ncat, x_range, y_range, width, height, parallel=False, selection=None):
    """Count polygons by category with int32 codes per row, as polygons_aggregate fills them."""
    return _count_cat("polygon", geometry, codes, ncat, x_range, y_range, width, height, parallel, selection)


def polygons_mixing(geometry, codes, ncat, x_range, y_range, width, height, measure, **kwargs):
    """Reduce polygons_count_cat to per-pixel entropy or purity."""
    return mixing(polygons_count_cat(geometry, codes, ncat, x_range, y_range, width, height, **kwargs), measure)


def multipoints_aggregate(
    geometry,
    x_range,
    y_range,
    width,
    height,
    reduction="count",
    values=None,
    parallel=False,
    strategy="auto",
    selection=None,
):
    """Aggregate point or multipoint geometry onto a (height, width) grid with linear axes.

    Like ``ds.Canvas.points(geometry=...)``: every vertex adds its row's value. Vertices with
    a NaN coordinate, such as empty points, are dropped. Only a vertex on the upper bound of
    a range moves into the last pixel.

    ``geometry`` is one of:

    - a GeoArrow point or multipoint array from PyArrow: List levels over interleaved
      ``FixedSizeList[2]`` or ``Struct<x, y>`` coordinates, read in place. Nulls are rejected.
    - a spatialpandas ``PointArray`` or ``MultiPointArray``. Null rows are skipped.
    - a GeoPandas ``GeoSeries`` or an array of shapely geometries, converted once with
      ``shapely.to_ragged_array``.
    - a tuple ``(coords, offsets)``: ``coords`` an ``(n, 2)`` array or an ``(x, y)`` pair,
      ``offsets`` int32 or int64 arrays innermost first, as ``shapely.to_ragged_array``
      returns them.
    """
    return _aggregate(
        "multipoint", geometry, x_range, y_range, width, height, reduction, values, parallel, strategy, selection
    )


def multipoints_count_cat(geometry, codes, ncat, x_range, y_range, width, height, parallel=False, selection=None):
    """Count point or multipoint geometry by category with int32 codes per row."""
    return _count_cat("multipoint", geometry, codes, ncat, x_range, y_range, width, height, parallel, selection)


def multipoints_mixing(geometry, codes, ncat, x_range, y_range, width, height, measure, **kwargs):
    """Reduce multipoints_count_cat to per-pixel entropy or purity."""
    return mixing(multipoints_count_cat(geometry, codes, ncat, x_range, y_range, width, height, **kwargs), measure)
