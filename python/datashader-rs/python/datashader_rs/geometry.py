"""CPU polygon and multipoint aggregation for GeoArrow, spatialpandas and shapely geometry."""

import sys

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


def _floats(a):
    """A float32 or float64 Arrow array's values without copying, whatever its validity
    bitmap: callers check the nulls of the range they read."""
    import pyarrow as pa

    if a.type in (pa.float32(), pa.float64()):
        dtype = np.float32 if a.type == pa.float32() else np.float64
        data = a.buffers()[1]
        if data is None:
            # A zero-length array may have no values buffer.
            return a.to_numpy(zero_copy_only=False)
        return np.frombuffer(data, dtype, len(a), a.offset * np.dtype(dtype).itemsize)
    return _non_null(a).to_numpy(zero_copy_only=False)


def _arrow_vertices(a, start=0, stop=None):
    """x and y, or (n, 2) xy pairs and None, of a GeoArrow coordinate array without copying.

    Only vertices ``start:stop`` must be non-null; the arrays cover all of ``a``.
    """
    import pyarrow as pa

    stop = len(a) if stop is None else stop
    _non_null(a.slice(start, stop - start))
    if pa.types.is_struct(a.type) and sorted(a.type.names) == ["x", "y"]:
        x, y = a.field("x"), a.field("y")
        for c in (x, y):
            _non_null(c.slice(start, stop - start))
        return _floats(x), _floats(y)
    if pa.types.is_fixed_size_list(a.type) and a.type.list_size == 2:
        coords = a.values.slice(2 * a.offset, 2 * len(a))
        _non_null(coords.slice(2 * start, 2 * (stop - start)))
        return _floats(coords).reshape(-1, 2), None
    raise ValueError("expected GeoArrow coordinates with xy pairs")


_GEOARROW = {
    "polygon": ("geoarrow.polygon", "geoarrow.multipolygon"),
    "multipoint": ("geoarrow.point", "geoarrow.multipoint"),
}


def _is_arrow(a):
    pa = sys.modules.get("pyarrow")
    return pa is not None and isinstance(a, (pa.Array, pa.ChunkedArray))


def _arrow(a, kind):
    """Coordinates and offsets (innermost first) of a GeoArrow array of any nesting.

    Offsets index the unsliced children, so only the reachable range of each level is
    checked for nulls.
    """
    import pyarrow as pa

    if isinstance(a, pa.ChunkedArray):
        # One chunk is read in place; several are concatenated into a copy.
        a = a.chunk(0) if a.num_chunks == 1 else a.combine_chunks()
    if isinstance(a, pa.ExtensionArray):
        name = a.type.extension_name
        if name.startswith("geoarrow.") and name not in _GEOARROW[kind]:
            raise ValueError(f"expected {' or '.join(_GEOARROW[kind])} for {kind} geometry, got {name}")
        a = a.storage
    offsets = []
    start, stop = 0, len(a)
    while pa.types.is_list(a.type) or pa.types.is_large_list(a.type):
        if a.slice(start, stop - start).null_count:
            raise ValueError("expected a non-null Arrow List or LargeList")
        o = a.offsets.to_numpy()
        offsets.insert(0, o)
        start, stop = int(o[start]), int(o[stop])
        a = a.values
    x, y = _arrow_vertices(a, start, stop)
    return x, y, offsets, None


def _spatialpandas(a, kind=None):
    """Coordinates, offsets and null mask of a spatialpandas geometry array.

    The outer offsets are reused in place; the innermost count values, two per vertex.
    """
    from spatialpandas.geometry import MultiPointArray, MultiPolygonArray, PointArray, PolygonArray

    expected = {"polygon": (PolygonArray, MultiPolygonArray), "multipoint": (PointArray, MultiPointArray)}
    if kind is not None and not isinstance(a, expected[kind]):
        names = " or ".join(c.__name__ for c in expected[kind])
        raise ValueError(f"expected a spatialpandas {names} for {kind} geometry, got {type(a).__name__}")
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


def _shapely(geoms, kind):
    """x and y and offsets of shapely geometries (a GeoSeries or array), copied once.

    Missing geometries are empty rows; z and m coordinates are dropped.
    """
    import shapely

    geoms = np.asarray(geoms, dtype=object)
    types = shapely.get_type_id(geoms)
    names = _SHAPELY_KINDS[kind]
    allowed = [getattr(shapely.GeometryType, n) for n in names]
    wrong = ~np.isin(types, [-1, *allowed])
    if wrong.any():
        raise ValueError(f"expected {' or '.join(names)} geometry, got {shapely.GeometryType(types[wrong][0]).name}")
    if kind == "multipoint":
        # to_ragged_array gives an empty point of a mixed batch an offset span but no
        # coordinate, so build the offsets from the coordinates' rows instead.
        xy, rows = shapely.get_coordinates(geoms, return_index=True)
        offsets = np.zeros(len(geoms) + 1, np.int64)
        np.cumsum(np.bincount(rows, minlength=len(geoms)), out=offsets[1:])
        return xy, None, [offsets], None
    if (types == -1).all():
        # to_ragged_array cannot infer a type without a geometry.
        empty = np.zeros(1, np.int64)
        return np.empty((0, 2)), None, [empty, empty, np.zeros(len(geoms) + 1, np.int64)], None
    # Shapely before 2.1 has no m coordinates and no include_m.
    m = dict(include_m=False) if hasattr(shapely, "has_m") else {}
    _, xy, offsets = shapely.to_ragged_array(geoms, include_z=False, **m)
    return xy, None, list(offsets), None


def _has_zm(geoms):
    """Whether any shapely geometry has a z or m coordinate."""
    import shapely

    geoms = np.asarray(geoms, dtype=object)
    has_m = getattr(shapely, "has_m", None)
    return bool(shapely.has_z(geoms).any() or (has_m is not None and has_m(geoms).any()))


def _buffers(geometry, kind):
    if isinstance(geometry, tuple):
        coords, offsets = geometry
        x, y = coords if isinstance(coords, tuple) else (coords, None)
        return x, y, list(offsets), None
    array = getattr(geometry, "array", geometry)
    if _is_arrow(array):
        return _arrow(array, kind)
    if type(array).__module__.startswith("spatialpandas"):
        return _spatialpandas(array, kind)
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
    if codes is None:
        raise ValueError("count_cat needs one int32 category code per row")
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
    number over the rings of one polygon, and each part of a multipolygon is filled on its
    own. Unlike datashader, every ring is filled as if the shell wound counterclockwise and
    its holes clockwise, so holes stay empty (holoviz/datashader#1580) and pixel centres on an
    edge are decided the same way however the rings are wound (a ring with zero area keeps
    its direction). A polygon whose bounding box is one pixel wide or high draws that row or
    column of its box. Values and selection are per row. Parts with a non-finite vertex are
    skipped. The CPU kernel uses per-thread grids
    regardless of the point strategy.

    Reductions follow the point kernels: a pixel holding both infinities has a NaN sum and
    mean, and min and max rank -0.0 below 0.0. With ``parallel=True`` each worker sums its
    own rows first, so sums and means can round, or cancel, differently from datashader's
    row-order loop; ``parallel=False`` adds in row order.

    ``geometry`` is one of:

    - a GeoArrow polygon or multipolygon array from PyArrow: List levels over interleaved
      ``FixedSizeList[2]`` or ``Struct<x, y>`` coordinates, as a storage or extension array,
      read in place (a ChunkedArray of several chunks is concatenated). Nulls are rejected.
    - a spatialpandas ``PolygonArray`` or ``MultiPolygonArray``. Null rows are skipped.
    - a GeoPandas ``GeoSeries`` or an array of shapely geometries, copied once into ragged
      buffers. Missing geometries are empty rows; z and m coordinates are dropped.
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
    a range moves into the previous pixel. Reductions and ``parallel`` behave as in
    ``polygons_aggregate``.

    ``geometry`` is one of:

    - a GeoArrow point or multipoint array from PyArrow: List levels over interleaved
      ``FixedSizeList[2]`` or ``Struct<x, y>`` coordinates, as a storage or extension array,
      read in place (a ChunkedArray of several chunks is concatenated). Nulls are rejected.
    - a spatialpandas ``PointArray`` or ``MultiPointArray``. Null rows are skipped.
    - a GeoPandas ``GeoSeries`` or an array of shapely geometries, copied once into ragged
      buffers. Missing geometries are empty rows; z and m coordinates are dropped.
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
