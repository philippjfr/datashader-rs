"""1D time-series downsampling: LTTB, MinMax, M4 and MinMaxLTTB.

All functions return a 1D ``int64`` numpy array of sorted row indices into the input arrays,
so every column of a DataFrame or Curve (hover tooltips, colour dimensions) follows the
selection. ``x`` may be ``None`` for implicit ``0..n`` coordinates; otherwise it must be
sorted in ascending order without NaN. ``NaN`` in ``y`` is treated as a gap: each non-NaN run
is downsampled proportionally and one NaN index per interior gap is retained.
"""

from __future__ import annotations

import numpy as np

from ._native import _downsample

__all__ = ["downsample", "lttb", "m4", "minmax", "minmax_lttb"]


def _prepare_x(x, x_range):
    """Convert x to a contiguous float32/float64 array and shift x_range if x is 64-bit int/datetime."""
    if x is None:
        return None, x_range
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError("x must be a 1D array")
    if arr.dtype in (np.float32, np.float64):
        return np.ascontiguousarray(arr), x_range
    if arr.dtype.kind in "Mm":
        # View datetime64/timedelta64 as int64 and shift by the first value so nanosecond
        # timestamps keep full precision in float64.
        raw = arr.view(np.int64)
        if len(raw) == 0:
            return np.empty(0, dtype=np.float64), x_range
        origin = int(raw[0])
        shifted = (raw - origin).astype(np.float64)
        if x_range is not None:
            lo, hi = x_range
            lo_i = (
                int(np.asarray(lo, dtype=arr.dtype).view(np.int64))
                if isinstance(lo, np.datetime64 | np.timedelta64)
                else lo
            )
            hi_i = (
                int(np.asarray(hi, dtype=arr.dtype).view(np.int64))
                if isinstance(hi, np.datetime64 | np.timedelta64)
                else hi
            )
            x_range = (float(lo_i - origin), float(hi_i - origin))
        return np.ascontiguousarray(shifted), x_range
    if arr.dtype.kind in "iu":
        if len(arr) > 0 and arr.dtype.itemsize >= 8:
            origin = int(arr[0])
            shifted = (arr - origin).astype(np.float64)
            if x_range is not None:
                x_range = (float(x_range[0]) - origin, float(x_range[1]) - origin)
            return np.ascontiguousarray(shifted), x_range
        return np.ascontiguousarray(arr, dtype=np.float64), x_range
    raise TypeError(f"unsupported x dtype {arr.dtype}")


def _prepare_y(y):
    """Convert y to a contiguous float32 or float64 array."""
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError("y must be a 1D array")
    if arr.dtype in (np.float32, np.float64):
        return np.ascontiguousarray(arr)
    if arr.dtype.kind in "Mm":
        raw = arr.view(np.int64)
        if len(raw) == 0:
            return np.empty(0, dtype=np.float64)
        return np.ascontiguousarray((raw - int(raw[0])).astype(np.float64))
    if arr.dtype.kind in "iubf":
        return np.ascontiguousarray(arr, dtype=np.float64)
    raise TypeError(f"unsupported y dtype {arr.dtype}")


def downsample(
    x,
    y,
    n_out: int,
    *,
    algorithm: str = "lttb",
    x_range: tuple[float, float] | None = None,
    neighbors: bool = True,
    minmax_ratio: int = 4,
    parallel: bool = False,
) -> np.ndarray:
    """Downsample ``(x, y)`` to at most ``n_out`` row indices (``int64``).

    ``algorithm`` is one of ``"lttb"``, ``"minmax"``, ``"m4"`` and ``"minmax-lttb"``.
    ``x`` may be ``None`` for implicit ``0..len(y)`` coordinates. When ``x_range`` is given,
    binary search selects the visible window (plus one neighbour on each side when
    ``neighbors=True``) before downsampling and indices refer to the original arrays.
    """
    if n_out <= 0:
        raise ValueError("n_out must be positive")
    if x_range is not None:
        lo, hi = x_range
        if not isinstance(lo, np.datetime64 | np.timedelta64):
            x_range = (float(lo), float(hi))
    xs, xr = _prepare_x(x, x_range)
    ys = _prepare_y(y)
    return _downsample(
        algorithm,
        xs,
        ys,
        int(n_out),
        xr,
        bool(neighbors),
        int(minmax_ratio),
        bool(parallel),
    )


def lttb(
    x,
    y,
    n_out: int,
    *,
    x_range: tuple[float, float] | None = None,
    neighbors: bool = True,
) -> np.ndarray:
    """Largest Triangle Three Buckets downsampling, returning ``int64`` row indices."""
    return downsample(x, y, n_out, algorithm="lttb", x_range=x_range, neighbors=neighbors)


def minmax(
    x,
    y,
    n_out: int,
    *,
    x_range: tuple[float, float] | None = None,
    neighbors: bool = True,
    parallel: bool = False,
) -> np.ndarray:
    """MinMax downsampling (min and max per bin), returning ``int64`` row indices."""
    return downsample(
        x,
        y,
        n_out,
        algorithm="minmax",
        x_range=x_range,
        neighbors=neighbors,
        parallel=parallel,
    )


def m4(
    x,
    y,
    n_out: int,
    *,
    x_range: tuple[float, float] | None = None,
    neighbors: bool = True,
    parallel: bool = False,
) -> np.ndarray:
    """M4 downsampling (first, min, max and last per bin), returning ``int64`` row indices."""
    return downsample(
        x,
        y,
        n_out,
        algorithm="m4",
        x_range=x_range,
        neighbors=neighbors,
        parallel=parallel,
    )


def minmax_lttb(
    x,
    y,
    n_out: int,
    *,
    x_range: tuple[float, float] | None = None,
    neighbors: bool = True,
    minmax_ratio: int = 4,
    parallel: bool = False,
) -> np.ndarray:
    """MinMaxLTTB downsampling (MinMax pre-selection followed by LTTB), returning ``int64`` row indices."""
    return downsample(
        x,
        y,
        n_out,
        algorithm="minmax-lttb",
        x_range=x_range,
        neighbors=neighbors,
        minmax_ratio=minmax_ratio,
        parallel=parallel,
    )
