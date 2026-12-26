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
from fractions import Fraction

import numpy as np

from ._native import _downsample, _validate_sorted, _visible_range

__all__ = ["PreparedX", "downsample", "lttb", "m4", "minmax", "minmax_lttb"]

_INT64_MIN = np.iinfo(np.int64).min
_UINT64_MASK = (1 << 64) - 1
_F64_EXACT_MAX = 1 << 53
_UNSORTED_MSG = "x must be sorted in ascending order without NaN"

_UNIT_SECONDS: dict[str, Fraction] = {
    "W": Fraction(7 * 86400),
    "D": Fraction(86400),
    "h": Fraction(3600),
    "m": Fraction(60),
    "s": Fraction(1),
    "ms": Fraction(1, 1_000),
    "us": Fraction(1, 1_000_000),
    "ns": Fraction(1, 1_000_000_000),
    "ps": Fraction(1, 1_000_000_000_000),
    "fs": Fraction(1, 1_000_000_000_000_000),
    "as": Fraction(1, 1_000_000_000_000_000_000),
}


def _asarray_native(a) -> np.ndarray:
    """``np.asarray`` in native byte order, so integer and temporal views read the right ticks."""
    arr = np.asarray(a)
    if not arr.dtype.isnative:
        arr = arr.astype(arr.dtype.newbyteorder("="))
    return arr


def _validate_positive_int(name: str, val) -> int:
    if isinstance(val, bool) or not isinstance(val, int | np.integer):
        raise TypeError(f"{name} must be a positive integer, got {val!r}")
    iv = int(val)
    if iv <= 0:
        raise ValueError(f"{name} must be positive, got {val!r}")
    return iv


def _temporal_bound_to_ticks(val, target_dtype: np.dtype) -> Fraction:
    """Convert a temporal or numeric bound to exact rational ticks in ``target_dtype`` units."""
    t_unit, t_count = np.datetime_data(target_dtype)
    if isinstance(val, np.datetime64 | np.timedelta64):
        if bool(np.isnat(val)):
            raise ValueError("invalid range: NaT bound")
        v_unit, v_count = np.datetime_data(val.dtype)
        raw = int(np.asarray(val).view(np.int64))
        if v_unit in _UNIT_SECONDS and t_unit in _UNIT_SECONDS:
            return Fraction(raw) * (_UNIT_SECONDS[v_unit] * v_count) / (_UNIT_SECONDS[t_unit] * t_count)
        conv = int(np.asarray(val, dtype=target_dtype).view(np.int64))
        if conv == _INT64_MIN:
            raise ValueError("invalid range: NaT bound")
        return Fraction(conv)
    # pandas Timestamp/Timedelta subclass datetime/timedelta but carry nanoseconds, so their
    # exact NumPy conversions must win over the microsecond standard-library path.
    if target_dtype.kind == "M" and hasattr(val, "to_datetime64"):
        return _temporal_bound_to_ticks(val.to_datetime64(), target_dtype)
    if target_dtype.kind == "m" and hasattr(val, "to_timedelta64"):
        return _temporal_bound_to_ticks(val.to_timedelta64(), target_dtype)
    if target_dtype.kind == "M" and isinstance(val, _dt.datetime):
        return _temporal_bound_to_ticks(np.datetime64(val, "us"), target_dtype)
    if target_dtype.kind == "M" and isinstance(val, _dt.date):
        return _temporal_bound_to_ticks(np.datetime64(val, "D"), target_dtype)
    if target_dtype.kind == "m" and isinstance(val, _dt.timedelta):
        return _temporal_bound_to_ticks(np.timedelta64(val, "us"), target_dtype)
    return _int_bound_to_fraction(val)


def _int_bound_to_fraction(val) -> Fraction:
    if isinstance(val, bool):
        raise TypeError(f"invalid range bound {val!r}")
    if isinstance(val, int | np.integer):
        return Fraction(int(val))
    vf = float(val)
    if not math.isfinite(vf):
        raise ValueError(f"invalid range bound {val!r}: must be finite")
    return Fraction(vf)


def _int_visible_range(
    raw_int: np.ndarray,
    orig_dtype: np.dtype,
    x_range,
    neighbors: bool,
) -> tuple[int, int]:
    """Exact binary search on sorted 64-bit integer or temporal tick arrays."""
    lo, hi = x_range
    if orig_dtype.kind in "Mm":
        lo_f = _temporal_bound_to_ticks(lo, orig_dtype)
        hi_f = _temporal_bound_to_ticks(hi, orig_dtype)
    else:
        lo_f = _int_bound_to_fraction(lo)
        hi_f = _int_bound_to_fraction(hi)
    if lo_f > hi_f:
        raise ValueError(f"invalid range ({lo!r}, {hi!r}): must be finite with lo <= hi")
    n = len(raw_int)
    if n == 0:
        return (0, 0)
    first = int(raw_int[0])
    last = int(raw_int[-1])
    if last < lo_f or first > hi_f:
        return (0, 0)

    lo_ceil = math.ceil(lo_f)
    hi_floor = math.floor(hi_f)

    if lo_ceil <= first:
        left = 0
    elif lo_ceil > last:
        left = n
    else:
        left = int(np.searchsorted(raw_int, raw_int.dtype.type(lo_ceil), side="left"))

    if hi_floor < first:
        right = 0
    elif hi_floor >= last:
        right = n
    else:
        right = int(np.searchsorted(raw_int, raw_int.dtype.type(hi_floor), side="right"))

    if neighbors:
        return (max(0, left - 1), min(n, right + 1))
    return (left, right)


def _shift_int_to_f64(raw: np.ndarray, *, strict_precision: bool) -> np.ndarray:
    """Convert a 64-bit integer slice to float64, subtracting the minimum in integer space."""
    if len(raw) == 0:
        return np.empty(0, dtype=np.float64)
    lo = int(raw.min())
    hi = int(raw.max())
    span = hi - lo
    if span <= _F64_EXACT_MAX:
        u_raw = raw.view(np.uint64)
        u_lo = np.uint64(lo & _UINT64_MASK)
        return np.ascontiguousarray((u_raw - u_lo).astype(np.float64))
    if strict_precision:
        raise ValueError(
            "64-bit integer y span exceeds float64 exact precision (2**53); "
            "cast y to float64 explicitly if approximate comparison is acceptable"
        )
    return np.ascontiguousarray(raw.astype(np.float64) - float(int(raw[0])))


def _validate_int_x(arr: np.ndarray) -> tuple[np.ndarray, int | None, bool]:
    """Validate sortedness (and no NaT for temporal arrays) in integer space.

    Returns ``(raw_int_view, origin, lossless_f64)``.
    """
    raw = arr.view(np.int64) if arr.dtype.kind in "Mm" else arr
    if len(raw) == 0:
        return raw, None, True
    if arr.dtype.kind in "Mm" and bool(np.any(raw == _INT64_MIN)):
        raise ValueError(_UNSORTED_MSG)
    if len(raw) > 1 and not bool(np.all(raw[:-1] <= raw[1:])):
        raise ValueError(_UNSORTED_MSG)
    origin = int(raw[0])
    span = int(raw[-1]) - origin
    return raw, origin, span <= _F64_EXACT_MAX


def _check_y_dtype(arr: np.ndarray) -> None:
    if arr.dtype.kind not in "fiubMm":
        raise TypeError(f"unsupported y dtype {arr.dtype}")


def _prepare_y(y) -> np.ndarray:
    """Convert y to a contiguous float32 or float64 array, preserving 64-bit integer differences."""
    arr = _asarray_native(y)
    if arr.ndim != 1:
        raise ValueError("y must be a 1D array")
    _check_y_dtype(arr)
    if arr.dtype in (np.float32, np.float64):
        return np.ascontiguousarray(arr)
    if arr.dtype.kind in "Mm":
        raw = arr.view(np.int64)
        if len(raw) == 0:
            return np.empty(0, dtype=np.float64)
        nat = raw == _INT64_MIN
        if bool(np.all(nat)):
            return np.full(len(raw), np.nan, dtype=np.float64)
        valid_raw = raw[~nat]
        lo = int(valid_raw.min())
        hi = int(valid_raw.max())
        if hi - lo <= _F64_EXACT_MAX:
            u_raw = raw.view(np.uint64)
            u_lo = np.uint64(lo & _UINT64_MASK)
            out = (u_raw - u_lo).astype(np.float64)
        else:
            out = raw.astype(np.float64) - float(lo)
        if bool(np.any(nat)):
            out[nat] = np.nan
        return np.ascontiguousarray(out)
    if arr.dtype.kind in "iu" and arr.dtype.itemsize >= 8:
        return _shift_int_to_f64(arr, strict_precision=True)
    if arr.dtype.kind in "iubf":
        return np.ascontiguousarray(arr, dtype=np.float64)
    raise TypeError(f"unsupported y dtype {arr.dtype}")


class PreparedX:
    """An ``x`` coordinate array validated for sortedness once for repeated viewport zooms.

    Reusing a ``PreparedX`` skips full-array sortedness scans and slices ``y`` to the visible
    window before converting non-float or non-contiguous ``y`` arrays, keeping repeated zoomed
    queries ``O(log n + visible)``. For 64-bit integer and temporal axes, ``visible_range``
    searches the original integer ticks without float64 rounding.
    """

    def __init__(self, x, *, parallel: bool = True):
        self._x: np.ndarray | None = None
        self._raw_int: np.ndarray | None = None
        self.origin: int | None = None
        self.dtype: np.dtype | None = None
        self.length: int = 0
        if x is None:
            return
        arr = _asarray_native(x)
        if arr.ndim != 1:
            raise ValueError("x must be a 1D array")
        self.dtype = arr.dtype
        self.length = len(arr)
        if arr.dtype in (np.float32, np.float64):
            xs = np.ascontiguousarray(arr)
            _validate_sorted(xs, parallel=bool(parallel))
            view = xs.view()
            view.flags.writeable = False
            self._x = view
            return
        if arr.dtype.kind in "Mm" or (arr.dtype.kind in "iu" and arr.dtype.itemsize >= 8):
            raw, origin, _ = _validate_int_x(arr)
            raw_view = raw.view()
            raw_view.flags.writeable = False
            self._raw_int = raw_view
            self.origin = origin
            return
        if arr.dtype.kind in "iu":
            xs = np.ascontiguousarray(arr, dtype=np.float64)
            _validate_sorted(xs, parallel=bool(parallel))
            view = xs.view()
            view.flags.writeable = False
            self._x = view
            return
        raise TypeError(f"unsupported x dtype {arr.dtype}")

    def visible_range(self, x_range, *, neighbors: bool = True, length: int | None = None) -> tuple[int, int]:
        n = self.length if self.dtype is not None else (0 if length is None else int(length))
        if x_range is None:
            return (0, n)
        if self._raw_int is not None and self.dtype is not None:
            return _int_visible_range(self._raw_int, self.dtype, x_range, bool(neighbors))
        lo, hi = x_range
        xr = (float(lo), float(hi))
        return _visible_range(self._x, n, xr, bool(neighbors), True)

    def slice_float(self, start: int, end: int) -> np.ndarray | None:
        """Return contiguous float32/float64 x coordinates for ``[start, end)``, or None.

        64-bit integer and temporal ticks are converted relative to the slice's first tick,
        exactly as :func:`downsample` does, so prepared and raw calls select the same rows.
        """
        if self._x is not None:
            return self._x[start:end]
        if self._raw_int is not None:
            return _shift_int_to_f64(self._raw_int[start:end], strict_precision=False)
        return None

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
        n_out = _validate_positive_int("n_out", n_out)
        minmax_ratio = _validate_positive_int("minmax_ratio", minmax_ratio)
        y_arr = _asarray_native(y)
        if y_arr.ndim != 1:
            raise ValueError("y must be a 1D array")
        _check_y_dtype(y_arr)
        if self.dtype is not None and len(y_arr) != self.length:
            raise ValueError(f"y has length {len(y_arr)}, expected {self.length}")

        win_start, win_end = self.visible_range(x_range, neighbors=neighbors, length=len(y_arr))
        win_len = win_end - win_start
        if win_len <= 0 or n_out >= win_len:
            # Validate algorithm even on early returns so invalid names still fail.
            if algorithm not in ("lttb", "minmax", "m4", "minmax-lttb", "minmax_lttb"):
                raise ValueError(
                    f"unknown downsampling algorithm {algorithm!r}, expected one of lttb, minmax, m4, minmax-lttb"
                )
            if win_len <= 0:
                return np.empty(0, dtype=np.int64)
            return np.arange(win_start, win_end, dtype=np.int64)

        sub_x = self.slice_float(win_start, win_end)
        sub_y_raw = y_arr[win_start:win_end]
        sub_y = np.ascontiguousarray(sub_y_raw) if _y_prepared else _prepare_y(sub_y_raw)
        rel = _downsample(
            algorithm,
            sub_x,
            sub_y,
            n_out,
            None,
            True,
            minmax_ratio,
            bool(parallel),
            True,
        )
        return rel + win_start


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
    arrays. Use :class:`PreparedX` to validate once across repeated zooms.
    """
    n_out = _validate_positive_int("n_out", n_out)
    minmax_ratio = _validate_positive_int("minmax_ratio", minmax_ratio)
    y_arr = _asarray_native(y)
    if y_arr.ndim != 1:
        raise ValueError("y must be a 1D array")
    _check_y_dtype(y_arr)

    if x is None:
        if x_range is not None:
            lo, hi = x_range
            win_start, win_end = _visible_range(None, len(y_arr), (float(lo), float(hi)), bool(neighbors), True)
        else:
            win_start, win_end = 0, len(y_arr)
        win_len = win_end - win_start
        if win_len <= 0:
            if algorithm not in ("lttb", "minmax", "m4", "minmax-lttb", "minmax_lttb"):
                raise ValueError(
                    f"unknown downsampling algorithm {algorithm!r}, expected one of lttb, minmax, m4, minmax-lttb"
                )
            return np.empty(0, dtype=np.int64)
        if n_out >= win_len:
            if algorithm not in ("lttb", "minmax", "m4", "minmax-lttb", "minmax_lttb"):
                raise ValueError(
                    f"unknown downsampling algorithm {algorithm!r}, expected one of lttb, minmax, m4, minmax-lttb"
                )
            return np.arange(win_start, win_end, dtype=np.int64)
        sub_y = _prepare_y(y_arr[win_start:win_end])
        rel = _downsample(algorithm, None, sub_y, n_out, None, True, minmax_ratio, bool(parallel), True)
        return rel + win_start

    x_arr = _asarray_native(x)
    if x_arr.ndim != 1:
        raise ValueError("x must be a 1D array")
    if len(x_arr) != len(y_arr):
        raise ValueError(f"y has length {len(y_arr)}, expected {len(x_arr)}")

    # 64-bit integer and temporal x: validate and binary-search on original integer ticks before
    # converting only the local visible window to float64.
    if x_arr.dtype.kind in "Mm" or (x_arr.dtype.kind in "iu" and x_arr.dtype.itemsize >= 8):
        raw_int, _, _ = _validate_int_x(x_arr)
        if x_range is not None:
            win_start, win_end = _int_visible_range(raw_int, x_arr.dtype, x_range, bool(neighbors))
        else:
            win_start, win_end = 0, len(raw_int)
        win_len = win_end - win_start
        if win_len <= 0:
            if algorithm not in ("lttb", "minmax", "m4", "minmax-lttb", "minmax_lttb"):
                raise ValueError(
                    f"unknown downsampling algorithm {algorithm!r}, expected one of lttb, minmax, m4, minmax-lttb"
                )
            return np.empty(0, dtype=np.int64)
        if n_out >= win_len:
            if algorithm not in ("lttb", "minmax", "m4", "minmax-lttb", "minmax_lttb"):
                raise ValueError(
                    f"unknown downsampling algorithm {algorithm!r}, expected one of lttb, minmax, m4, minmax-lttb"
                )
            return np.arange(win_start, win_end, dtype=np.int64)
        sub_x = _shift_int_to_f64(raw_int[win_start:win_end], strict_precision=False)
        sub_y = _prepare_y(y_arr[win_start:win_end])
        rel = _downsample(algorithm, sub_x, sub_y, n_out, None, True, minmax_ratio, bool(parallel), True)
        return rel + win_start

    if x_arr.dtype in (np.float32, np.float64):
        xs = np.ascontiguousarray(x_arr)
    elif x_arr.dtype.kind in "iu":
        xs = np.ascontiguousarray(x_arr, dtype=np.float64)
    else:
        raise TypeError(f"unsupported x dtype {x_arr.dtype}")

    _validate_sorted(xs, parallel=bool(parallel))
    if x_range is not None:
        lo, hi = x_range
        win_start, win_end = _visible_range(xs, len(xs), (float(lo), float(hi)), bool(neighbors), True)
    else:
        win_start, win_end = 0, len(xs)
    win_len = win_end - win_start
    if win_len <= 0:
        if algorithm not in ("lttb", "minmax", "m4", "minmax-lttb", "minmax_lttb"):
            raise ValueError(
                f"unknown downsampling algorithm {algorithm!r}, expected one of lttb, minmax, m4, minmax-lttb"
            )
        return np.empty(0, dtype=np.int64)
    if n_out >= win_len:
        if algorithm not in ("lttb", "minmax", "m4", "minmax-lttb", "minmax_lttb"):
            raise ValueError(
                f"unknown downsampling algorithm {algorithm!r}, expected one of lttb, minmax, m4, minmax-lttb"
            )
        return np.arange(win_start, win_end, dtype=np.int64)

    sub_y = _prepare_y(y_arr[win_start:win_end])
    rel = _downsample(algorithm, xs[win_start:win_end], sub_y, n_out, None, True, minmax_ratio, bool(parallel), True)
    return rel + win_start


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
