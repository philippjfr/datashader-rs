"""CPU line aggregation for NumPy arrays and Arrow list buffers."""

import numpy as np

from ._native import _lines, mixing


def _arrow(x, y):
    # Use the child buffers, not flatten(): a sliced list's offsets still refer
    # to the unsliced child. Reject nulls rather than drawing their backing data.
    import pyarrow as pa

    def non_null(a):
        if a.null_count:
            raise ValueError("null vertices are not supported; use NaN")
        return a

    def buffers(a):
        if isinstance(a, pa.ExtensionArray):
            a = a.storage
        if not (pa.types.is_list(a.type) or pa.types.is_large_list(a.type)) or a.null_count:
            raise ValueError("expected a non-null Arrow List or LargeList")
        return a.offsets.to_numpy(), non_null(a.values)

    offsets, a = buffers(x)
    if y is not None:
        other, b = buffers(y)
        if not np.array_equal(offsets, other):
            raise ValueError("x and y offsets differ")
        return a.to_numpy(), b.to_numpy(), offsets
    if pa.types.is_struct(a.type) and sorted(a.type.names) == ["x", "y"]:
        return non_null(a.field("x")).to_numpy(), non_null(a.field("y")).to_numpy(), offsets
    if pa.types.is_fixed_size_list(a.type) and a.type.list_size == 2:
        coords = a.values.slice(2 * a.offset, 2 * len(a))
        return non_null(coords).to_numpy().reshape(-1, 2), None, offsets
    raise ValueError("expected a GeoArrow linestring with xy pairs")


def _prepare(x, y, axis, offsets):
    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")
    if offsets is None and (hasattr(x, "offsets") or hasattr(x, "storage")):
        x, y, offsets = _arrow(x, y)
    x = np.asarray(x)
    if offsets is not None:
        offsets = np.ascontiguousarray(offsets)
        if offsets.ndim != 1 or offsets.dtype not in (np.int32, np.int64):
            raise ValueError("offsets must be a 1D int32 or int64 array")
        if y is None:
            if x.ndim != 2 or x.shape[1] != 2:
                raise ValueError("interleaved lines require an (n, 2) array")
            return x.ravel(), np.empty(0, x.dtype), (0, 0), 2, offsets
        if x.ndim != 1 or np.ndim(y) != 1:
            raise ValueError("ragged coordinates must be one-dimensional")
        return x.ravel(), np.ascontiguousarray(y), (0, 0), 1, offsets
    y = np.asarray(y)
    if not (1 <= x.ndim <= 2 and 1 <= y.ndim <= 2):
        raise ValueError("expected vectors or matrices")
    if x.ndim == y.ndim == 1:
        if axis:
            raise ValueError("axis=1 requires a matrix or offsets")
        shape = (x.size, 1)
    else:
        shape = x.shape if x.ndim == 2 else y.shape
    for a in (x, y):
        if a.shape not in (shape, (shape[axis],)):
            raise ValueError("incompatible line shapes")
    order = "F" if axis == 0 else "C"
    return x.ravel(order), y.ravel(order), shape, axis, None


def lines_aggregate(
    x,
    y,
    x_range,
    y_range,
    width,
    height,
    reduction="count",
    values=None,
    parallel=False,
    strategy="auto",
    selection=None,
    *,
    axis=0,
    offsets=None,
    _starts=None,
):
    """Aggregate paths onto a (height, width) grid with linear axes.

    With axis=0 each column is a path, and segment i to i+1 uses value i.
    With axis=1 each matrix row is a path, and a vector on one axis is shared
    by all rows. For ragged rows supply flat coordinates and int32 or int64
    offsets including the final stop, or two Arrow List arrays. For interleaved
    xy pairs pass y=None and offsets, or a GeoArrow linestring and y=None.

    A NaN breaks a path. Reductions and selection use input rows as for points.
    The CPU kernel uses per-thread grids regardless of the point strategy.
    """
    x, y, shape, axis, offsets = _prepare(x, y, axis, offsets)
    if values is not None:
        values = np.ascontiguousarray(values, dtype=np.float64)
    return _lines(
        x,
        y,
        x_range,
        y_range,
        width,
        height,
        shape,
        axis,
        offsets,
        _starts,
        reduction,
        values,
        None,
        0,
        parallel,
        strategy,
        selection,
    )


def lines_count_cat(
    x,
    y,
    codes,
    ncat,
    x_range,
    y_range,
    width,
    height,
    parallel=False,
    selection=None,
    *,
    axis=0,
    offsets=None,
    _starts=None,
):
    """Count paths by category, using the layouts of lines_aggregate and int32 codes per row."""
    x, y, shape, axis, offsets = _prepare(x, y, axis, offsets)
    return _lines(
        x,
        y,
        x_range,
        y_range,
        width,
        height,
        shape,
        axis,
        offsets,
        _starts,
        "count",
        None,
        codes,
        ncat,
        parallel,
        "auto",
        selection,
    )


def lines_mixing(x, y, codes, ncat, x_range, y_range, width, height, measure, **kwargs):
    """Reduce lines_count_cat to per-pixel entropy or purity."""
    return mixing(lines_count_cat(x, y, codes, ncat, x_range, y_range, width, height, **kwargs), measure)
