"""Timestamp columns and time windows.

A timestamp column is int64: a count of seconds, milliseconds, microseconds or nanoseconds
since the Unix epoch (the unit is kept with it), with ``NaT`` (the smallest int64) for a
missing time. `to_epoch` converts numpy ``datetime64`` arrays, pandas datetime columns
(timezone-aware ones as UTC) and Arrow timestamp and date columns without copying where the
layout allows.

A window is half-open, ``[start, end)``, with either side open (``None``). Bounds may be
``datetime64`` values, pandas ``Timestamp``, ``datetime`` and ``date`` objects (naive ones are
UTC, as numpy reads them), ISO strings, or numbers of ``unit`` (the column's unit by default).
Bounds become bounds in the column's unit by rounding up, so a window selects exactly the rows
whose instant is inside it, in any pair of units, and the browser and GPU backends select the
same rows.

>>> tc = TimeColumn(df["time"])                      # datetime64[ns]
>>> rows = tc.between("2024-05-01", "2024-05-02")     # a Selection
>>> agg = points_aggregate(x, y, ..., selection=rows)  # aggregate inside the window
"""

from __future__ import annotations

import datetime as _dt
from typing import Any

import numpy as np

from ._native import Selection, _time_bounds, _time_range, _time_select, _time_sorted

__all__ = ["NAT", "UNITS", "TimeColumn", "time_window", "to_epoch", "to_instant"]

#: The units a timestamp column or window can have, coarsest first.
UNITS = ("s", "ms", "us", "ns")
#: The missing time, outside every window.
NAT = np.iinfo(np.int64).min

_NS = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}
_COARSE = {"W", "D", "h", "m"}
_I64 = (-(2**63), 2**63 - 1)


def _check_unit(unit: str) -> str:
    if unit == "μs":
        unit = "us"
    if unit not in _NS:
        raise ValueError(f"unknown time unit {unit!r}, expected one of {UNITS}")
    return unit


def _datetime64(arr: np.ndarray, unit: str | None) -> tuple[np.ndarray, str]:
    base, count = np.datetime_data(arr.dtype)
    if base in ("Y", "M", "generic"):
        raise ValueError(f"datetime64[{base}] has no fixed length; convert it to datetime64[s] first")
    if base in ("ps", "fs", "as"):
        raise ValueError(f"datetime64[{base}] is finer than nanoseconds")
    native = "s" if base in _COARSE else base
    target = _check_unit(unit) if unit is not None else native
    if base != target or count != 1:
        arr = arr.astype(f"datetime64[{target}]")
    return np.ascontiguousarray(arr).view(np.int64), target


def _arrow(col: Any, unit: str | None) -> tuple[np.ndarray, str] | None:
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
    except ImportError:
        return None
    if not isinstance(col, (pa.Array, pa.ChunkedArray)):
        return None
    t = col.type
    if pa.types.is_timestamp(t):
        native = t.unit
    elif pa.types.is_date64(t):
        native = "ms"
    elif pa.types.is_date32(t):
        col, native = pc.cast(col, pa.timestamp("s")), "s"
    else:
        return None
    ints = pc.cast(col, pa.int64())
    if ints.null_count:
        ints = pc.fill_null(ints, NAT)
    values = np.ascontiguousarray(ints.to_numpy(), dtype=np.int64)
    if unit is not None and _check_unit(unit) != native:
        return _datetime64(values.view(f"datetime64[{native}]"), unit)
    return values, native


def _pandas(col: Any, unit: str | None) -> tuple[np.ndarray, str] | None:
    try:
        import pandas as pd
    except ImportError:
        return None
    if isinstance(col, pd.DataFrame):
        raise TypeError("pass one column, not a DataFrame")
    if not isinstance(col, (pd.Series, pd.Index, pd.api.extensions.ExtensionArray)):
        return None
    dtype = col.dtype
    if isinstance(dtype, pd.ArrowDtype):
        arr = col.array if isinstance(col, (pd.Series, pd.Index)) else col
        return _arrow(arr.__arrow_array__(), unit)
    if isinstance(dtype, pd.DatetimeTZDtype):
        s = pd.Series(col)
        col = s.dt.tz_convert("UTC").dt.tz_localize(None)
    arr = col.to_numpy() if hasattr(col, "to_numpy") else np.asarray(col)
    if arr.dtype.kind != "M":
        return None
    return _datetime64(arr, unit)


def to_epoch(col: Any, unit: str | None = None) -> tuple[np.ndarray, str]:
    """An int64 array of counts of ``unit`` since the epoch and its unit.

    ``col`` is a numpy ``datetime64`` array, a pandas datetime Series, Index or array
    (timezone-aware values are taken as UTC), an Arrow timestamp, date32 or date64 array or
    chunked array (nulls become ``NaT``), or an integer array of counts of ``unit``, which
    is then required. Datetime input keeps its own unit (``datetime64[D]``, ``[h]`` and ``[m]``
    become seconds) unless ``unit`` asks for another; numpy ``datetime64[s|ms|us|ns]`` and
    pandas columns in those units are not copied.
    """
    for convert in (_arrow, _pandas):
        out = convert(col, unit)
        if out is not None:
            return out
    arr = np.asarray(col)
    if arr.dtype == object:
        arr = arr.astype("datetime64[us]")
    if arr.dtype.kind == "M":
        return _datetime64(arr, unit)
    if arr.dtype.kind in "iu":
        if unit is None:
            raise ValueError("an integer time column needs its unit: 's', 'ms', 'us' or 'ns'")
        if arr.dtype.kind == "u" and arr.size and int(arr.max()) > _I64[1]:
            raise ValueError("times past the int64 range")
        return np.ascontiguousarray(arr, dtype=np.int64), _check_unit(unit)
    raise TypeError(f"cannot read times from {type(col).__name__} of dtype {arr.dtype}")


def to_instant(value: Any, unit: str = "ms") -> tuple[int, str] | None:
    """A window bound as ``(count, unit)``, ``None`` for an open side.

    Datetime-like values keep their own resolution: ``datetime64`` and pandas ``Timestamp``
    their unit, ``datetime`` microseconds and ``date`` seconds. ISO strings are
    read by ``np.datetime64``. Numbers are counts of ``unit``; a number with a fractional part
    is rounded to the nanosecond.
    """
    if value is None:
        return None
    try:
        import pandas as pd
    except ImportError:
        pd = None
    if pd is not None and value is pd.NaT:
        raise ValueError("NaT is not a window bound")
    if pd is not None and isinstance(value, pd.Timestamp):
        value = value.asm8
    if isinstance(value, _dt.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(_dt.UTC).replace(tzinfo=None)
        return (value - _dt.datetime(1970, 1, 1)) // _dt.timedelta(microseconds=1), "us"
    if isinstance(value, _dt.date):
        return (value - _dt.date(1970, 1, 1)).days * 86400, "s"
    if isinstance(value, str):
        value = np.datetime64(value)
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ValueError("NaT is not a window bound")
        arr, u = _datetime64(np.asarray([value]), None)
        return int(arr[0]), u
    unit = _check_unit(unit)
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("a window bound cannot be a bool")
    if isinstance(value, (int, np.integer)):
        return int(value), unit
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if not np.isfinite(v):
            raise ValueError(f"a window bound must be finite, got {v}")
        if v.is_integer():
            return int(v), unit
        whole = int(np.floor(v))
        return whole * _NS[unit] + round((v - whole) * _NS[unit]), "ns"
    raise TypeError(f"cannot read a time from {type(value).__name__}")


def _window(start: Any, end: Any, unit: str) -> tuple[int | None, int | None, str]:
    """Both bounds as counts of one unit, the finer of theirs, exactly."""
    a, b = to_instant(start, unit), to_instant(end, unit)
    units = [u for _, u in (p for p in (a, b) if p is not None)]
    common = min(units, key=lambda u: _NS[u]) if units else _check_unit(unit)

    def scale(p):
        if p is None:
            return None
        v = p[0] * (_NS[p[1]] // _NS[common])
        if not _I64[0] <= v <= _I64[1]:
            raise ValueError(f"window bound {p[0]} {p[1]} is out of the int64 range in {common}")
        return v

    return scale(a), scale(b), common


class TimeColumn:
    """A timestamp column (see `to_epoch`) with its unit and whether it is sorted.

    A sorted (non-decreasing) column, as event logs often are, is windowed by binary search
    in microseconds whatever its length; others are tested row by row on all cores. Pass
    ``sorted`` to skip the check.
    """

    def __init__(self, col: Any, unit: str | None = None, *, sorted: bool | None = None):
        self.values, self.unit = to_epoch(col, unit)
        self.sorted = bool(_time_sorted(self.values)) if sorted is None else bool(sorted)

    def __len__(self) -> int:
        return len(self.values)

    def __repr__(self) -> str:
        return f"TimeColumn({len(self)} rows, unit={self.unit!r}, sorted={self.sorted})"

    def range(self) -> tuple[np.datetime64, np.datetime64] | None:
        """The first and last time that is not ``NaT``, or None."""
        r = _time_range(self.values, self.sorted)
        if r is None:
            return None
        return tuple(np.datetime64(int(v), self.unit) for v in r)

    def bounds(self, start: Any = None, end: Any = None, *, unit: str | None = None) -> tuple[int, int] | None:
        """The inclusive bounds ``(lo, hi)`` in the column's unit of the values inside
        ``[start, end)``, or None when the window is empty. Numbers are counts of ``unit``
        (the column's by default)."""
        s, e, u = _window(start, end, unit or self.unit)
        return _time_bounds(self.unit, s, e, u)

    def select(
        self,
        start: Any = None,
        end: Any = None,
        *,
        unit: str | None = None,
        within: Selection | None = None,
        parallel: bool = True,
    ) -> Selection:
        """The rows with ``start <= t < end`` (either side may be None), limited to
        ``within`` when given (only its 64-row words are tested)."""
        s, e, u = _window(start, end, unit or self.unit)
        return _time_select(self.values, self.unit, s, e, u, self.sorted, within, parallel)

    def between(self, start: Any, end: Any, **kwargs) -> Selection:
        """``start <= t < end``."""
        return self.select(start, end, **kwargs)

    def before(self, end: Any, **kwargs) -> Selection:
        """``t < end``."""
        return self.select(None, end, **kwargs)

    def after(self, start: Any, **kwargs) -> Selection:
        """``t >= start``, so ``after(a) & before(b)`` is ``between(a, b)``."""
        return self.select(start, None, **kwargs)


def time_window(
    times: Any,
    start: Any = None,
    end: Any = None,
    *,
    unit: str | None = None,
    within: Selection | None = None,
) -> Selection:
    """The rows of a timestamp column (anything `to_epoch` reads, or a `TimeColumn`) with
    ``start <= t < end``. ``unit`` is the unit of an integer column and of numeric bounds
    (by default the column's)."""
    if isinstance(times, TimeColumn):
        tc = times
    else:
        integer = getattr(getattr(times, "dtype", None), "kind", None) in ("i", "u")
        tc = TimeColumn(times, unit if integer else None, sorted=False)
    return tc.select(start, end, unit=unit, within=within)
