"""1D time-series downsampling: LTTB, MinMax, M4 and MinMaxLTTB.

All functions return a 1D ``int64`` numpy array of sorted row indices into the input arrays,
so every column of a DataFrame or Curve (hover tooltips, colour dimensions) follows the
selection. ``x`` may be ``None`` for implicit ``0..n`` coordinates; otherwise it must be
sorted in ascending order without NaN. ``NaN`` in ``y`` is treated as a gap: each non-NaN run
is downsampled proportionally and one NaN index per interior gap is retained.
"""

from __future__ import annotations

import datetime as _dt
import math

import numpy as np

from ._native import _downsample, _validate_sorted, _visible_range

__all__ = ["PreparedX", "downsample", "lttb", "m4", "minmax", "minmax_lttb"]

_INT64_MIN = np.iinfo(np.int64).min
_INT64_MAX = np.iinfo(np.int64).max
_UNSORTED_MSG = "x must be sorted in ascending order without NaN"


def _to_temporal_int64(val, dtype: np.dtype) -> int | None:
    """Convert a datetime/timedelta-like bound to int64 in ``dtype`` units, or None if numeric."""
    if isinstance(val, np.datetime64 | np.timedelta64):
        raw = int(np.asarray(val, dtype=dtype).view(np.int64))
    elif dtype.kind == "M" and isinstance(val, _dt.datetime | _dt.date):
        raw = int(np.asarray(val, dtype=dtype).view(np.int64))
    elif dtype.kind == "m" and isinstance(val, _dt.timedelta):
        raw = int(np.asarray(val, dtype=dtype).view(np.int64))
    elif hasattr(val, "to_datetime64") and dtype.kind == "M":
        raw = int(np.asarray(val.to_datetime64(), dtype=dtype).view(np.int64))
    elif hasattr(val, "to_timedelta64") and dtype.kind == "m":
        raw = int(np.asarray(val.to_timedelta64(), dtype=dtype).view(np.int64))
    else:
        return None
    if raw == _INT64_MIN:
        raise ValueError("invalid range: NaT bound")
    return raw


def _shift_bound(val, origin: int, dtype: np.dtype) -> float:
    """Shift a single x_range bound relative to an integer/temporal origin before casting to float."""
    if dtype.kind in "Mm":
        raw = _to_temporal_int64(val, dtype)
        if raw is not None:
            return float(raw - origin)
        if isinstance(val, int | np.integer) and not isinstance(val, bool):
            return float(int(val) - origin)
        vf = float(val)
        return vf - float(origin)
    if dtype.kind in "iu":
        if isinstance(val, int | np.integer) and not isinstance(val, bool):
            return float(int(val) - origin)
        vf = float(val)
        if math.isfinite(vf) and vf.is_integer():
            return float(int(vf) - origin)
        return vf - float(origin)
    return float(val)


def _convert_range(x_range, origin: int | None, dtype: np.dtype | None) -> tuple[float, float] | None:
    if x_range is None:
        return None
    lo, hi = x_range
    if origin is not None and dtype is not None:
        return (_shift_bound(lo, origin, dtype), _shift_bound(hi, origin, dtype))
    return (float(lo), float(hi))


def _prepare_x_meta(x) -> tuple[np.ndarray | None, int | None, np.dtype | None]:
    """Convert x to contiguous float32/float64 and return ``(xs, origin, original_dtype)``.

    64-bit integer and datetime64/timedelta64 arrays are checked for NaT/sortedness in integer
    space and shifted by ``x[0]`` so nanosecond timestamps and large int64 coordinates keep
    full precision in float64.
    """
    if x is None:
        return None, None, None
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError("x must be a 1D array")
    if arr.dtype in (np.float32, np.float64):
        return np.ascontiguousarray(arr), None, arr.dtype
    if arr.dtype.kind in "Mm":
        raw = arr.view(np.int64)
        if len(raw) == 0:
            return np.empty(0, dtype=np.float64), None, arr.dtype
        if bool(np.any(raw == _INT64_MIN)):
            raise ValueError(_UNSORTED_MSG)
        if len(raw) > 1 and not bool(np.all(raw[:-1] <= raw[1:])):
            raise ValueError(_UNSORTED_MSG)
        origin = int(raw[0])
        if int(raw[-1]) - origin <= _INT64_MAX:
            shifted = (raw - np.int64(origin)).astype(np.float64)
        else:
            shifted = raw.astype(np.float64) - float(origin)
        return np.ascontiguousarray(shifted), origin, arr.dtype
    if arr.dtype.kind in "iu":
        if len(arr) > 0 and arr.dtype.itemsize >= 8:
            if len(arr) > 1 and not bool(np.all(arr[:-1] <= arr[1:])):
                raise ValueError(_UNSORTED_MSG)
            origin = int(arr[0])
            if arr.dtype.kind == "u":
                shifted = (arr - arr[0]).astype(np.float64)
            elif int(arr[-1]) - origin <= _INT64_MAX:
                shifted = (arr - np.int64(origin)).astype(np.float64)
            else:
                shifted = arr.astype(np.float64) - float(origin)
            return np.ascontiguousarray(shifted), origin, arr.dtype
        return np.ascontiguousarray(arr, dtype=np.float64), None, arr.dtype
    raise TypeError(f"unsupported x dtype {arr.dtype}")


def _prepare_x(x, x_range):
    """Convert x to a contiguous float32/float64 array and shift x_range in integer space if needed."""
    xs, origin, orig_dtype = _prepare_x_meta(x)
    return xs, _convert_range(x_range, origin, orig_dtype)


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
        nat = raw == _INT64_MIN
        if bool(np.all(nat)):
            return np.full(len(raw), np.nan, dtype=np.float64)
        first_valid = int(np.argmax(~nat))
        origin = int(raw[first_valid])
        valid_raw = raw[~nat]
        if int(valid_raw.max()) - origin <= _INT64_MAX and int(valid_raw.min()) - origin >= _INT64_MIN:
            out = (raw - np.int64(origin)).astype(np.float64)
        else:
            out = raw.astype(np.float64) - float(origin)
        if bool(np.any(nat)):
            out[nat] = np.nan
        return np.ascontiguousarray(out)
    if arr.dtype.kind in "iubf":
        return np.ascontiguousarray(arr, dtype=np.float64)
    raise TypeError(f"unsupported y dtype {arr.dtype}")


class PreparedX:
    """An ``x`` coordinate array converted, shifted and validated for sortedness once.

    Reusing a ``PreparedX`` across repeated pan/zoom requests avoids copying temporal or
    64-bit integer coordinate arrays and skips full-array sortedness scans so each viewport
    query stays ``O(log n + visible)``.
    """

    def __init__(self, x, *, parallel: bool = True):
        xs, origin, orig_dtype = _prepare_x_meta(x)
        if xs is not None:
            _validate_sorted(xs, parallel=bool(parallel))
            view = xs.view()
            view.flags.writeable = False
            xs = view
        self._x = xs
        self.origin = origin
        self.dtype = orig_dtype
        self.length = 0 if xs is None else len(xs)

    def convert_range(self, x_range) -> tuple[float, float] | None:
        return _convert_range(x_range, self.origin, self.dtype)

    def visible_range(self, x_range, *, neighbors: bool = True) -> tuple[int, int]:
        xr = self.convert_range(x_range)
        if xr is None:
            return (0, self.length)
        return _visible_range(self._x, self.length, xr, bool(neighbors), True)

    def downsample(
        self,
        y,
        n_out: int,
        *,
        algorithm: str = "lttb",
        x_range=None,
        neighbors: bool = True,
        minmax_ratio: int = 4,
        parallel: bool = False,
        _y_prepared: bool = False,
    ) -> np.ndarray:
        if n_out <= 0:
            raise ValueError("n_out must be positive")
        xr = self.convert_range(x_range)
        ys = y if _y_prepared else _prepare_y(y)
        return _downsample(
            algorithm,
            self._x,
            ys,
            int(n_out),
            xr,
            bool(neighbors),
            int(minmax_ratio),
            bool(parallel),
            True,
        )


def downsample(
    x,
    y,
    n_out: int,
    *,
    algorithm: str = "lttb",
    x_range: tuple | None = None,
    neighbors: bool = True,
    minmax_ratio: int = 4,
    parallel: bool = False,
) -> np.ndarray:
    """Downsample ``(x, y)`` to at most ``n_out`` row indices (``int64``).

    ``algorithm`` is one of ``"lttb"``, ``"minmax"``, ``"m4"`` and ``"minmax-lttb"``.
    ``x`` may be ``None`` for implicit ``0..len(y)`` coordinates. When ``x_range`` is given,
    ``x`` is validated in full and binary search selects the visible window (plus one neighbour
    on each side when ``neighbors=True``) before downsampling; indices refer to the original
    arrays. Use :class:`PreparedX` to validate and shift once across repeated zooms.
    """
    if n_out <= 0:
        raise ValueError("n_out must be positive")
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
        False,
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
