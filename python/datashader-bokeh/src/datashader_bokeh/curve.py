"""Server-downsampled 1D curves on the same debounce and latest-wins path as histograms."""

from __future__ import annotations

import datetime as _dt
import logging
import math
import os
import threading
import weakref
from collections.abc import Mapping
from contextlib import nullcontext

import numpy as np
from bokeh.core.properties import (
    Any,
    Bool,
    Dict,
    Enum,
    Instance,
    InstanceDefault,
    Int,
    Nullable,
    Readonly,
    String,
)
from bokeh.models import ColumnDataSource, DataRange1d, Range1d, Renderer

from ._unlocked import _panel_unlocked
from .renderer import MAX_REQUEST_PX

log = logging.getLogger(__name__)

ALGORITHMS = ("lttb", "minmax", "m4", "minmax-lttb")
MIN_CURVE_POINTS = 2
MAX_CURVE_POINTS = MAX_REQUEST_PX
_NEEDS_RS = (
    "server-mode curves need a newer datashader-rs "
    "(missing callable datashader_rs.downsample; upgrade datashader-rs beyond 0.2.0)"
)
#: Maximum rows read at once from a Parquet source before streaming in row-group batches.
DEFAULT_PARQUET_BATCH_ROWS = 4_000_000
# Server-side cap on MinMaxLTTB pre-selection candidates (``n_out * minmax_ratio``), so the
# per-bin state and candidate gathers stay bounded whatever ratio a client requests.
MAX_MINMAX_CANDIDATES = 1 << 18


def _has_downsample_rs() -> bool:
    try:
        import datashader_rs
    except ImportError:
        return False
    return callable(getattr(datashader_rs, "downsample", None))


def _require_rs():
    try:
        import datashader_rs
    except ImportError as error:
        raise ImportError(_NEEDS_RS) from error
    fn = getattr(datashader_rs, "downsample", None)
    if not callable(fn):
        raise ImportError(_NEEDS_RS)
    return fn


def _validate_n_out(n_out: int | None, fallback: int = 800) -> int:
    if n_out is None:
        return max(MIN_CURVE_POINTS, min(MAX_CURVE_POINTS, int(fallback)))
    if not isinstance(n_out, int) or isinstance(n_out, bool) or not MIN_CURVE_POINTS <= n_out <= MAX_CURVE_POINTS:
        raise ValueError(f"n_out must be an integer between {MIN_CURVE_POINTS} and {MAX_CURVE_POINTS}, got {n_out!r}")
    return n_out


def _effective_minmax_ratio(n_out: int, minmax_ratio: int) -> int:
    """Clamp ``minmax_ratio`` so ``n_out * minmax_ratio <= MAX_MINMAX_CANDIDATES``."""
    return max(1, min(int(minmax_ratio), MAX_MINMAX_CANDIDATES // max(1, int(n_out))))


def _finite_number(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(float(v))


def _check_request(request) -> dict | None:
    if not isinstance(request, Mapping):
        return None
    req_id = request.get("id")
    if not isinstance(req_id, int) or isinstance(req_id, bool) or req_id < 0:
        return None
    xr = request.get("x_range")
    if not isinstance(xr, (list, tuple)) or len(xr) != 2 or not all(_finite_number(v) for v in xr):
        return None
    lo, hi = float(xr[0]), float(xr[1])
    if lo > hi:
        lo, hi = hi, lo
    n_out = request.get("n_out")
    if not isinstance(n_out, int) or isinstance(n_out, bool) or not MIN_CURVE_POINTS <= n_out <= MAX_CURVE_POINTS:
        return None
    algorithm = request.get("algorithm", "lttb")
    if algorithm not in ALGORITHMS:
        return None
    minmax_ratio = request.get("minmax_ratio", 4)
    if not isinstance(minmax_ratio, int) or isinstance(minmax_ratio, bool) or minmax_ratio < 1:
        return None
    generation = request.get("generation")
    if generation is not None and (not isinstance(generation, int) or isinstance(generation, bool) or generation < 0):
        return None
    return {
        "id": req_id,
        "x_range": (lo, hi),
        "n_out": n_out,
        "algorithm": algorithm,
        "minmax_ratio": minmax_ratio,
        "generation": generation,
    }


def _is_temporal_value(v) -> bool:
    return (
        isinstance(v, (np.datetime64, np.timedelta64, _dt.datetime, _dt.date, _dt.timedelta))
        or hasattr(v, "to_datetime64")
        or hasattr(v, "to_timedelta64")
    )


def _ms_float_to_temporal(val: float, kind: str):
    """Convert a Bokeh millisecond-epoch float to numpy datetime64/timedelta64 without rounding."""
    ms = float(val)
    whole_ms = math.floor(ms)
    frac_ms = ms - whole_ms
    ctor = np.datetime64 if kind == "M" else np.timedelta64
    if abs(whole_ms) <= 9_000_000_000_000:
        return ctor(whole_ms * 1_000_000 + round(frac_ms * 1_000_000), "ns")
    if abs(whole_ms) <= 9_000_000_000_000_000:
        return ctor(whole_ms * 1_000 + round(frac_ms * 1_000), "us")
    return ctor(whole_ms, "ms")


def _convert_x_range(x_dtype: np.dtype, x_range):
    """Convert Bokeh millisecond-epoch floats to numpy datetime64/timedelta64 when x is temporal.

    Splits whole and fractional milliseconds in integer space and preserves sub-unit fractions
    (without truncating to coarse dtypes such as ``datetime64[s]``).
    """
    if x_range is None:
        return None
    lo, hi = x_range
    if x_dtype.kind in "Mm":
        lo_v = lo if _is_temporal_value(lo) else _ms_float_to_temporal(lo, x_dtype.kind)
        hi_v = hi if _is_temporal_value(hi) else _ms_float_to_temporal(hi, x_dtype.kind)
        return (lo_v, hi_v)
    if x_dtype.kind in "iu" and x_dtype.itemsize >= 8:
        lo_v = int(lo) if isinstance(lo, (int, np.integer)) and not isinstance(lo, bool) else float(lo)
        hi_v = int(hi) if isinstance(hi, (int, np.integer)) and not isinstance(hi, bool) else float(hi)
        return (lo_v, hi_v)
    return (float(lo), float(hi))


def _finite_span(arr: np.ndarray) -> tuple[float, float]:
    if len(arr) == 0:
        return (0.0, 1.0)
    if arr.dtype.kind in "Mm":
        dtype = arr.dtype.newbyteorder("=")
        raw = arr.astype(dtype, copy=False).view(np.int64)
        valid = raw[raw != np.iinfo(np.int64).min]
        if len(valid) == 0:
            return (0.0, 1.0)
        return (valid.min().view(dtype), valid.max().view(dtype))
    lo = float(np.fmin.reduce(arr, initial=np.inf, dtype=np.float64))
    hi = float(np.fmax.reduce(arr, initial=-np.inf, dtype=np.float64))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        finite = arr[np.isfinite(arr)]
        if len(finite) == 0:
            return (0.0, 1.0)
        lo, hi = float(finite.min()), float(finite.max())
    return (lo, hi)


def _padded_bounds(lo, hi) -> tuple[float, float]:
    """Pad ``(lo, hi)`` by 5% for a Bokeh range, in milliseconds for temporal bounds."""
    if isinstance(lo, np.datetime64 | np.timedelta64):
        unit = "M8[ms]" if isinstance(lo, np.datetime64) else "m8[ms]"
        tick_unit = np.datetime_data(lo.dtype)[0]
        # Years and months have no fixed length; a month is close enough for padding.
        tick_ms = 2.6e9 if tick_unit in ("Y", "M") else float(np.timedelta64(1, tick_unit) / np.timedelta64(1, "ms"))
        lo, hi = float(lo.astype(unit).astype(np.int64)), float(hi.astype(unit).astype(np.int64))
        # A constant series still gets a visible span: half a tick, at least half a second.
        empty_pad = 0.5 * max(tick_ms, 1000.0)
    else:
        lo, hi = float(lo), float(hi)
        empty_pad = 0.5
    pad = 0.05 * (hi - lo) if hi > lo else empty_pad
    return (lo - pad, hi + pad)


def _resolve_parquet_source(source, x_name: str | None = None, y_name: str | None = None):
    """Parse ``source`` as a ParquetPoints + ``(x_col, y_col)`` pair, or return None.

    Accepts a ``ParquetPoints``, a file path (``str | os.PathLike``), or a
    ``(path_or_ParquetPoints, x_col, y_col)`` tuple.
    """
    if source is None:
        return None
    if isinstance(source, tuple) and len(source) == 3:
        target, x_col, y_col = source
        x_name, y_name = str(x_col), str(y_col)
    else:
        target = source
    if isinstance(target, (str, os.PathLike)):
        try:
            from datashader_rs import read_parquet
        except ImportError as error:
            raise ImportError(_NEEDS_RS) from error
        pts = read_parquet(target, x=x_name, y=y_name)
        return pts, pts.x_name, pts.y_name
    if hasattr(target, "row_groups") and hasattr(target, "read") and hasattr(target, "bounds"):
        return target, x_name or target.x_name, y_name or target.y_name
    return None


def _run_native_slice(
    xs: np.ndarray,
    ys: np.ndarray,
    n_out: int,
    *,
    algorithm: str,
    minmax_ratio: int,
    parallel: bool,
    x_validated: bool,
) -> np.ndarray:
    if x_validated:
        try:
            from datashader_rs._native import _downsample

            return _downsample(
                algorithm,
                xs,
                ys,
                int(n_out),
                None,
                True,
                int(minmax_ratio),
                bool(parallel),
                True,
            )
        except ImportError:
            pass
    ds = _require_rs()
    return ds(
        xs,
        ys,
        int(n_out),
        algorithm=algorithm,
        x_range=None,
        neighbors=True,
        minmax_ratio=int(minmax_ratio),
        parallel=bool(parallel),
    )


def _evenly_spaced(k: int, m: int) -> list[int]:
    """``m`` evenly spaced indices into ``range(k)`` including both ends (``evenly_spaced`` in core)."""
    if m >= k:
        return list(range(k))
    if m == 1:
        return [0]
    return [(j * (k - 1)) // (m - 1) for j in range(m)]


def _select_runs(k: int, n_multi: int, sum_min2: int, n_out: int) -> tuple[str, list[int] | None]:
    """Mirror ``select_runs`` in ``datashader-core`` from run counts alone.

    Returns ``("all", None)`` to keep every run, ``("multi", None)`` to keep every run of two or
    more samples, or ``("multi", idx)`` / ``("single", idx)`` with evenly spaced indices into the
    multi-sample runs or (when there are none) into all runs.
    """
    if sum_min2 + k - 1 <= n_out:
        return "all", None
    if n_multi == 0:
        return "single", _evenly_spaced(k, (n_out + 1) // 2)
    if 3 * n_multi - 1 <= n_out:
        return "multi", None
    return "multi", _evenly_spaced(n_multi, max(1, (n_out + 1) // 3))


def _kept_run_indices(run_lens: list[int], n_out: int) -> list[int]:
    lens = np.asarray(run_lens, dtype=np.int64)
    multi = np.flatnonzero(lens >= 2)
    mode, idx = _select_runs(len(lens), len(multi), int(np.minimum(lens, 2).sum()), n_out)
    if mode == "all":
        return list(range(len(lens)))
    if mode == "single":
        return idx
    return [int(i) for i in (multi if idx is None else multi[idx])]


def _allocate_run_budgets(run_lens: list[int], n_out: int) -> list[int]:
    """Largest-remainder budget allocation across runs kept by :func:`_select_runs`, matching core."""
    k = len(run_lens)
    gaps = k - 1
    finite_budget = n_out - gaps
    total_finite = sum(run_lens)
    if finite_budget >= total_finite:
        return list(run_lens)
    alloc = [min(r, 2) for r in run_lens]
    rem_budget = finite_budget - sum(alloc)
    caps = [r - a for r, a in zip(run_lens, alloc, strict=True)]
    total_cap = sum(caps)
    if rem_budget > 0 and total_cap > 0:
        fracs: list[tuple[int, int]] = []
        added = 0
        for idx, cap in enumerate(caps):
            if cap == 0:
                continue
            num = rem_budget * cap
            whole = num // total_cap
            give = min(whole, cap)
            alloc[idx] += give
            added += give
            if give < cap:
                fracs.append((idx, num % total_cap))
        leftover = rem_budget - added
        fracs.sort(key=lambda t: (-t[1], t[0]))
        for idx, _ in fracs:
            if leftover == 0:
                break
            if alloc[idx] < run_lens[idx]:
                alloc[idx] += 1
                leftover -= 1
    return alloc


def _minmax_clean_preserving_edges(
    xs: np.ndarray,
    ys: np.ndarray,
    budget: int,
    base: int,
    *,
    minmax_ratio: int,
    parallel: bool,
    x_validated: bool,
    pin_end_on_single: bool = False,
) -> np.ndarray:
    """Pin outer endpoints of a single NaN-free run and run native MinMax on its interior."""
    m = len(ys)
    if budget <= 0 or m == 0:
        return np.empty(0, dtype=np.int64)
    if budget >= m:
        return np.arange(base, base + m, dtype=np.int64)
    if budget == 1:
        return np.array([base + m - 1 if pin_end_on_single else base], dtype=np.int64)
    if budget == 2:
        return np.array([base, base + m - 1], dtype=np.int64)
    inner = _run_native_slice(
        xs[1:-1],
        ys[1:-1],
        budget - 2,
        algorithm="minmax",
        minmax_ratio=minmax_ratio,
        parallel=parallel,
        x_validated=x_validated,
    )
    parts = [np.array([base], dtype=np.int64)]
    if len(inner) > 0:
        parts.append(inner + (base + 1))
    parts.append(np.array([base + m - 1], dtype=np.int64))
    return np.concatenate(parts)


def _downsample_slice_preserving_edges(
    xs: np.ndarray,
    ys: np.ndarray,
    n_out: int,
    *,
    algorithm: str,
    minmax_ratio: int,
    parallel: bool,
    x_validated: bool = True,
) -> np.ndarray:
    """Downsample a pre-windowed slice, pinning run edges for MinMax without bridging NaN gaps.

    Standalone ``datashader_rs.minmax`` semantics are unchanged. For plot curves using MinMax,
    runs and interior NaN breaks are allocated over the whole window first (matching
    ``datashader-core``) and edges are pinned only within retained non-NaN runs so a false
    segment is never drawn across missing data.
    """
    win_len = len(ys)
    if win_len == 0:
        return np.empty(0, dtype=np.int64)
    if n_out >= win_len:
        return np.arange(win_len, dtype=np.int64)
    if algorithm != "minmax":
        return _run_native_slice(
            xs,
            ys,
            n_out,
            algorithm=algorithm,
            minmax_ratio=minmax_ratio,
            parallel=parallel,
            x_validated=x_validated,
        )

    is_nan = np.isnan(ys)
    if not bool(is_nan.any()):
        return _minmax_clean_preserving_edges(
            xs,
            ys,
            n_out,
            0,
            minmax_ratio=minmax_ratio,
            parallel=parallel,
            x_validated=x_validated,
        )

    finite = ~is_nan
    if not bool(finite.any()):
        return np.empty(0, dtype=np.int64)

    padded = np.empty(win_len + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = finite
    padded[-1] = False
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    starts = edges[0::2]
    ends = edges[1::2]
    k = len(starts)

    if k == 1:
        rs, re = int(starts[0]), int(ends[0])
        return _minmax_clean_preserving_edges(
            xs[rs:re],
            ys[rs:re],
            n_out,
            rs,
            minmax_ratio=minmax_ratio,
            parallel=parallel,
            x_validated=x_validated,
        )

    kept = _kept_run_indices([int(ends[i] - starts[i]) for i in range(k)], n_out)
    starts, ends = starts[kept], ends[kept]
    k = len(kept)
    if k == 1:
        rs, re = int(starts[0]), int(ends[0])
        return _minmax_clean_preserving_edges(
            xs[rs:re],
            ys[rs:re],
            min(n_out, re - rs),
            rs,
            minmax_ratio=minmax_ratio,
            parallel=parallel,
            x_validated=x_validated,
        )

    run_lens = [int(ends[i] - starts[i]) for i in range(k)]
    alloc = _allocate_run_budgets(run_lens, n_out)
    parts: list[np.ndarray] = []
    for i in range(k):
        if i > 0:
            parts.append(np.array([int(ends[i - 1])], dtype=np.int64))
        rs, re = int(starts[i]), int(ends[i])
        parts.append(
            _minmax_clean_preserving_edges(
                xs[rs:re],
                ys[rs:re],
                alloc[i],
                rs,
                minmax_ratio=minmax_ratio,
                parallel=parallel,
                x_validated=x_validated,
                pin_end_on_single=(i == k - 1),
            )
        )
    return np.concatenate(parts)


class CurveDataSource:
    """In-memory columnar series served to a :class:`DatashaderCurve`.

    Coordinates are validated for sortedness once on construction so repeated pan/zoom
    requests stay ``O(log n + visible)`` without copying the full series.
    """

    def __init__(self, columns: Mapping[str, np.ndarray], x: str, y: str):
        _require_rs()
        self.columns = {k: np.asarray(v) for k, v in columns.items()}
        self.x = x
        self.y = y
        n = len(self.columns[x])
        if any(len(v) != n for v in self.columns.values()):
            raise ValueError("curve column lengths differ")
        self.rows = n
        self._x_dtype = self.columns[x].dtype
        from datashader_rs.downsample import PreparedX, _check_y_dtype

        self._prepared_x = PreparedX(self.columns[x], parallel=True)
        y_col = self.columns[y]
        _check_y_dtype(y_col)
        if y_col.dtype in (np.float32, np.float64):
            self._prepared_y: np.ndarray | None = np.ascontiguousarray(y_col)
        else:
            self._prepared_y = None
        if y_col.dtype.kind in "iu" and y_col.dtype.itemsize >= 8 and len(y_col):
            # Checked once here so a curve that cannot be served exactly fails on construction
            # (where DatashaderCurvePlot falls back to a plain CurvePlot) rather than on a zoom.
            span = int(y_col.max()) - int(y_col.min())
            if span > 1 << 53:
                raise ValueError(
                    "64-bit integer y span exceeds float64 exact precision (2**53); cast y to float64 to downsample it"
                )

    @property
    def extent(self) -> tuple[float, float, float, float]:
        x0, x1 = _finite_span(self.columns[self.x])
        y0, y1 = _finite_span(self.columns[self.y])
        return (x0, x1, y0, y1)

    def downsample(
        self,
        *,
        x_range: tuple | None,
        n_out: int,
        algorithm: str = "lttb",
        minmax_ratio: int = 4,
    ) -> dict[str, np.ndarray]:
        n_out = _validate_n_out(n_out)
        minmax_ratio = _effective_minmax_ratio(n_out, minmax_ratio)
        xr = _convert_x_range(self._x_dtype, x_range)
        win_start, win_end = self._prepared_x.visible_range(xr, neighbors=True)
        if win_start >= win_end:
            return {name: col[:0] for name, col in self.columns.items()}
        if n_out >= win_end - win_start:
            return {name: col[win_start:win_end] for name, col in self.columns.items()}
        sub_x = self._prepared_x.slice_float(win_start, win_end)
        if self._prepared_y is not None:
            sub_y = self._prepared_y[win_start:win_end]
        else:
            from datashader_rs.downsample import _prepare_y

            sub_y = _prepare_y(self.columns[self.y][win_start:win_end])
        rel = _downsample_slice_preserving_edges(
            sub_x,
            sub_y,
            n_out,
            algorithm=algorithm,
            minmax_ratio=minmax_ratio,
            parallel=True,
            x_validated=True,
        )
        idx = rel + win_start
        return {name: col[idx] for name, col in self.columns.items()}


class _Sum4:
    """Streaming 4-lane sequential float64 accumulator matching ``datashader-core``'s ``sum_f64``."""

    __slots__ = ("s0", "s1", "s2", "s3", "rem", "count")

    def __init__(self) -> None:
        self.s0 = 0.0
        self.s1 = 0.0
        self.s2 = 0.0
        self.s3 = 0.0
        self.rem: list[float] = []
        self.count = 0

    def add(self, arr: np.ndarray, native_sum4) -> None:
        n = len(arr)
        if n == 0:
            return
        self.count += n
        pos = 0
        if self.rem:
            take = min(4 - len(self.rem), n)
            for k in range(take):
                self.rem.append(float(arr[k]))
            pos = take
            if len(self.rem) == 4:
                self.s0 += self.rem[0]
                self.s1 += self.rem[1]
                self.s2 += self.rem[2]
                self.s3 += self.rem[3]
                self.rem.clear()
        rem_n = n - pos
        full = (rem_n // 4) * 4
        if full > 0:
            chunk = arr[pos : pos + full]
            if native_sum4 is not None and chunk.dtype in (np.float32, np.float64):
                self.s0, self.s1, self.s2, self.s3 = native_sum4(
                    np.ascontiguousarray(chunk), self.s0, self.s1, self.s2, self.s3
                )
            else:
                vals = np.asarray(chunk, dtype=np.float64).reshape(-1, 4)
                s = vals.sum(axis=0)
                self.s0 += float(s[0])
                self.s1 += float(s[1])
                self.s2 += float(s[2])
                self.s3 += float(s[3])
            pos += full
        for k in range(pos, n):
            self.rem.append(float(arr[k]))

    def total(self) -> float:
        tail = 0.0
        for v in self.rem:
            tail += v
        return (self.s0 + self.s1) + (self.s2 + self.s3) + tail


class _BinScanTask:
    """Streaming bin-extrema accumulator for MinMax, M4, or MinMaxLTTB pre-selection."""

    __slots__ = (
        "run_idx",
        "mode",
        "start",
        "end",
        "nb_bins",
        "is_x_bins",
        "edges",
        "x0",
        "x_step",
        "f32_x",
        "cur_bin",
        "cur_started",
        "counts",
        "first4",
        "last_idx",
        "min_val",
        "min_idx",
        "max_val",
        "max_idx",
        "pin_rs",
        "pin_re",
        "lttb_budget",
    )

    def __init__(
        self,
        run_idx: int,
        mode: str,
        start: int,
        end: int,
        nb_bins: int,
        x0: float,
        x1: float,
        x_dtype: np.dtype,
        *,
        pin_rs: int | None = None,
        pin_re: int | None = None,
        lttb_budget: int = 0,
    ) -> None:
        self.run_idx = run_idx
        self.mode = mode  # "minmax", "m4", or "minmax-lttb"
        self.start = start
        self.end = end
        self.nb_bins = max(1, nb_bins)
        self.pin_rs = pin_rs
        self.pin_re = pin_re
        self.lttb_budget = lttb_budget
        m = end - start
        span = x1 - x0
        self.cur_bin = 0
        self.cur_started = False
        if self.nb_bins > 1 and m > 0 and span > 0.0 and math.isfinite(span):
            # Mirrors `x_bins` in datashader-core (tsdownsample's sequential binning), carrying
            # the current bin across batches since its rules depend on row order, not just value.
            self.is_x_bins = True
            self.x0 = float(x0)
            self.x_step = float(x1) / self.nb_bins - float(x0) / self.nb_bins
            self.f32_x = x_dtype == np.float32
            self.edges = None
        else:
            self.is_x_bins = False
            if self.nb_bins <= 1:
                self.edges = np.empty(0, dtype=np.int64)
            else:
                step = (m - 1) / self.nb_bins
                self.edges = np.array(
                    [start + min(m, int(math.floor((b + 1) * step)) + 1) for b in range(self.nb_bins - 1)],
                    dtype=np.int64,
                )
        self.counts = np.zeros(self.nb_bins, dtype=np.int64)
        width = 4 if mode == "m4" else 2
        self.first4 = np.full((self.nb_bins, width), -1, dtype=np.int64)
        self.last_idx = np.full(self.nb_bins, -1, dtype=np.int64)
        self.min_val = np.empty(self.nb_bins, dtype=np.float64)
        self.min_idx = np.full(self.nb_bins, -1, dtype=np.int64)
        self.max_val = np.empty(self.nb_bins, dtype=np.float64)
        self.max_idx = np.full(self.nb_bins, -1, dtype=np.int64)

    def feed(self, b_start: int, bx: np.ndarray, by: np.ndarray) -> None:
        b_end = b_start + len(by)
        ov_s = max(self.start, b_start)
        ov_e = min(self.end, b_end)
        if ov_s >= ov_e:
            return
        ls = ov_s - b_start
        le = ov_e - b_start
        sub_n = le - ls
        if self.nb_bins > 1 and self.is_x_bins:
            self._feed_x_bins(ov_s, bx[ls:le], by[ls:le])
            return
        if self.nb_bins == 1:
            b_lo = b_hi = 0
            cuts = ()
        else:
            b_lo = int(np.searchsorted(self.edges, ov_s, side="right"))
            b_hi = int(np.searchsorted(self.edges, ov_e - 1, side="right"))
            cuts = [int(e) - ov_s for e in self.edges[b_lo:b_hi]] if b_hi > b_lo else ()

        pos = 0
        for offset_b in range(b_hi - b_lo + 1):
            b = b_lo + offset_b
            nxt = int(cuts[offset_b]) if offset_b < len(cuts) else sub_n
            if nxt <= pos:
                continue
            self._accumulate(b, ov_s + pos, by[ls + pos : ls + nxt])
            pos = nxt

    def _search_value(self, b: int) -> float:
        half = (b + 1) / 2.0
        sv = self.x0 + self.x_step * half + self.x_step * half + 1e-12
        return float(np.float32(sv)) if self.f32_x else sv

    def _feed_x_bins(self, abs_start: int, xs: np.ndarray, ys: np.ndarray) -> None:
        n = len(xs)
        pos = 0
        last = self.nb_bins - 1
        while pos < n:
            b = self.cur_bin
            if b == last:
                self._accumulate(b, abs_start + pos, ys[pos:])
                return
            sv = self._search_value(b)
            if not self.cur_started:
                if xs[pos] >= sv:
                    self.cur_bin += 1
                    continue
                self.cur_started = True
            lb = pos + int(np.searchsorted(xs[pos:], sv, side="left"))
            if lb == n:
                self._accumulate(b, abs_start + pos, ys[pos:])
                return
            end = lb + 1 if xs[lb] <= sv else lb
            self._accumulate(b, abs_start + pos, ys[pos:end])
            pos = end
            self.cur_bin += 1
            self.cur_started = False

    def _accumulate(self, b: int, abs_pos: int, ys_b: np.ndarray) -> None:
        seg_len = len(ys_b)
        if seg_len == 0:
            return
        width = self.first4.shape[1]
        prev_c = int(self.counts[b])
        if prev_c < width:
            take = min(width - prev_c, seg_len)
            for k in range(take):
                self.first4[b, prev_c + k] = abs_pos + k
        self.counts[b] = prev_c + seg_len
        self.last_idx[b] = abs_pos + seg_len - 1

        mn_rel = int(np.argmin(ys_b))
        mn_v = float(ys_b[mn_rel])
        mx_rel = int(np.argmax(ys_b))
        mx_v = float(ys_b[mx_rel])
        if prev_c == 0:
            self.min_val[b] = mn_v
            self.min_idx[b] = abs_pos + mn_rel
            self.max_val[b] = mx_v
            self.max_idx[b] = abs_pos + mx_rel
        else:
            if mn_v < self.min_val[b]:
                self.min_val[b] = mn_v
                self.min_idx[b] = abs_pos + mn_rel
            if mx_v > self.max_val[b]:
                self.max_val[b] = mx_v
                self.max_idx[b] = abs_pos + mx_rel

    def finalize_indices(self) -> list[int]:
        out: list[int] = []
        if self.mode == "m4":
            for b in range(self.nb_bins):
                c = int(self.counts[b])
                if c == 0:
                    continue
                if c <= 4:
                    for k in range(c):
                        out.append(int(self.first4[b, k]))
                else:
                    lo, hi = int(self.min_idx[b]), int(self.max_idx[b])
                    a, d = (lo, hi) if lo <= hi else (hi, lo)
                    out.extend((int(self.first4[b, 0]), a, d, int(self.last_idx[b])))
            return out
        # minmax or minmax-lttb preselection
        for b in range(self.nb_bins):
            c = int(self.counts[b])
            if c == 0:
                continue
            if c == 1:
                out.append(int(self.first4[b, 0]))
            elif c == 2:
                out.append(int(self.first4[b, 0]))
                out.append(int(self.first4[b, 1]))
            else:
                lo, hi = int(self.min_idx[b]), int(self.max_idx[b])
                if lo <= hi:
                    out.extend((lo, hi))
                else:
                    out.extend((hi, lo))
        return out


class _PairwiseSum:
    """NumPy's pairwise sum over rows ``[start, start + n)`` fed in order across batches.

    ``ndarray.mean`` sums with a fixed recursion (halves rounded to multiples of 8, leaves of at
    most 128 values), so a node that lies inside one batch is summed by NumPy itself; only nodes
    straddling a batch boundary are split, and straddling leaves buffer at most 128 values. The
    result is bit-identical to summing the rows in one array, in the column's own dtype.
    """

    __slots__ = ("start", "n", "value", "children", "buf")

    def __init__(self, start: int, n: int) -> None:
        self.start = start
        self.n = n
        self.value = None
        self.children: tuple[_PairwiseSum, _PairwiseSum] | None = None
        self.buf: np.ndarray | None = None

    def feed(self, b_start: int, arr: np.ndarray) -> None:
        if self.value is not None:
            return
        s, e = self.start, self.start + self.n
        b_end = b_start + len(arr)
        if e <= b_start or s >= b_end:
            return
        # Base ndarray, so reductions of memory-mapped batches return NumPy scalars.
        arr = np.asarray(arr)
        if self.children is None:
            if s >= b_start and e <= b_end:
                self.value = arr[s - b_start : e - b_start].sum()
                return
            if self.n <= 128:
                part = arr[max(s, b_start) - b_start : min(e, b_end) - b_start]
                self.buf = part.copy() if self.buf is None else np.concatenate([self.buf, part])
                if e <= b_end:
                    self.value = self.buf.sum()
                    self.buf = None
                return
            n2 = self.n // 2
            n2 -= n2 % 8
            self.children = (_PairwiseSum(s, n2), _PairwiseSum(s + n2, self.n - n2))
        left, right = self.children
        left.feed(b_start, arr)
        right.feed(b_start, arr)
        if left.value is not None and right.value is not None:
            self.value = left.value + right.value
            self.children = None

    def mean(self):
        """``ndarray.mean``: divide in float64 and round back to the column dtype."""
        return type(self.value)(np.float64(self.value) / self.n)


class _LttbTask:
    """Streaming two-pass (bucket averages, then argmax area) LTTB state for one non-NaN run.

    With ``mid_avg_x=False`` this reproduces HoloViews' NumPy ``_lttb`` like ``lttb_numpy`` in
    ``datashader-core``: ``np.arange`` offsets, pairwise-summed means and areas computed with
    NumPy scalars of the column dtypes. ``mid_avg_x=True`` is tsdownsample's LTTB stage.
    """

    __slots__ = (
        "run_idx",
        "rs",
        "re",
        "budget",
        "mid_avg_x",
        "x_type",
        "y_type",
        "x_last",
        "y_last",
        "offsets",
        "sum_y",
        "sum_x",
        "first_x",
        "last_x",
        "tail_y",
        "tail_first_x",
        "avg_next_x",
        "avg_next_y",
        "cur_bucket",
        "prev_x",
        "prev_y",
        "best_area",
        "best_idx",
        "best_x",
        "best_y",
        "best_nan",
        "picked",
    )

    def __init__(
        self,
        run_idx: int,
        rs: int,
        re: int,
        budget: int,
        x_first: float,
        y_first: float,
        x_last: float,
        y_last: float,
        *,
        mid_avg_x: bool,
        x_dtype: np.dtype | type = np.float64,
        y_dtype: np.dtype | type = np.float64,
    ) -> None:
        self.run_idx = run_idx
        self.rs = rs
        self.re = re
        self.budget = budget
        self.mid_avg_x = mid_avg_x
        # The tsdownsample stage works in float64; the NumPy reference in each column's dtype.
        self.x_type = np.float64 if mid_avg_x else np.dtype(x_dtype).type
        self.y_type = np.float64 if mid_avg_x else np.dtype(y_dtype).type
        self.x_last = self.x_type(x_last)
        self.y_last = self.y_type(y_last)
        m = re - rs
        block_size = (m - 2) / (budget - 2)
        step = block_size if mid_avg_x else (1.0 + block_size) - 1.0
        self.offsets = np.array(
            [rs + min(m - 1, int(1.0 + i * step)) for i in range(budget - 1)],
            dtype=np.int64,
        )
        n_avg = max(0, budget - 3)
        if mid_avg_x:
            self.sum_y = [_Sum4() for _ in range(n_avg)]
            self.sum_x = None
        else:
            edges = self.offsets[1:]
            self.sum_y = [_PairwiseSum(int(edges[k]), int(edges[k + 1] - edges[k])) for k in range(n_avg)]
            self.sum_x = [_PairwiseSum(int(edges[k]), int(edges[k + 1] - edges[k])) for k in range(n_avg)]
        self.first_x = [None] * n_avg if mid_avg_x else None
        self.last_x = [0.0] * n_avg if mid_avg_x else None
        self.tail_y = _Sum4() if (mid_avg_x and int(self.offsets[-1]) + 1 < re) else None
        self.tail_first_x: float | None = None
        self.avg_next_x: list | None = None
        self.avg_next_y: list | None = None
        self.cur_bucket = 0
        self.prev_x = self.x_type(x_first)
        self.prev_y = self.y_type(y_first)
        self.best_area = -1.0
        self.best_idx = int(self.offsets[0])
        self.best_x = self.prev_x
        self.best_y = self.prev_y
        self.best_nan = False
        self.picked: list[int] = [rs]

    def feed_averages(self, b_start: int, bx: np.ndarray, by: np.ndarray, native_sum4) -> None:
        b_end = b_start + len(by)
        if b_end <= int(self.offsets[1]) or b_start >= self.re:
            return
        n_avg = len(self.sum_y)
        if n_avg > 0:
            avg_edges = self.offsets[1:]  # length n_avg + 1: bucket k is [avg_edges[k], avg_edges[k+1])
            s0 = max(b_start, int(avg_edges[0]))
            e0 = min(b_end, int(avg_edges[-1]))
            if s0 < e0:
                k_lo = max(0, int(np.searchsorted(avg_edges, s0, side="right")) - 1)
                k_hi = min(n_avg - 1, int(np.searchsorted(avg_edges, e0 - 1, side="right")) - 1)
                for k in range(k_lo, k_hi + 1):
                    if not self.mid_avg_x:
                        self.sum_y[k].feed(b_start, by)
                        self.sum_x[k].feed(b_start, bx)
                        continue
                    os_ = max(b_start, int(avg_edges[k]))
                    oe_ = min(b_end, int(avg_edges[k + 1]))
                    if os_ >= oe_:
                        continue
                    ls, le = os_ - b_start, oe_ - b_start
                    self.sum_y[k].add(by[ls:le], native_sum4)
                    if self.first_x[k] is None:
                        self.first_x[k] = float(bx[ls])
                    self.last_x[k] = float(bx[le - 1])
        if self.tail_y is not None:
            ts = max(b_start, int(self.offsets[-1]))
            te = min(b_end, self.re)
            if ts < te:
                ls, le = ts - b_start, te - b_start
                self.tail_y.add(by[ls:le], native_sum4)
                if self.tail_first_x is None:
                    self.tail_first_x = float(bx[ls])

    def finalize_averages(self) -> None:
        n_buckets = self.budget - 2
        ax: list = [None] * n_buckets
        ay: list = [None] * n_buckets
        for k in range(n_buckets - 1):
            if self.mid_avg_x:
                cnt = int(self.offsets[k + 2] - self.offsets[k + 1])
                ay[k] = self.sum_y[k].total() / cnt
                ax[k] = 0.5 * (self.first_x[k] + self.last_x[k])
            else:
                ay[k] = self.sum_y[k].mean()
                ax[k] = self.sum_x[k].mean()
        if self.tail_y is not None:
            cnt = self.re - int(self.offsets[-1])
            ay[-1] = self.tail_y.total() / cnt
            ax[-1] = 0.5 * (self.tail_first_x + float(self.x_last))
        else:
            ax[-1] = self.x_last
            ay[-1] = self.y_last
        self.avg_next_x = ax
        self.avg_next_y = ay
        self.sum_y = []
        self.sum_x = None
        self.tail_y = None

    def feed_argmax(self, b_start: int, bx: np.ndarray, by: np.ndarray) -> None:
        b_end = b_start + len(by)
        n_buckets = self.budget - 2
        while self.cur_bucket < n_buckets:
            o0 = int(self.offsets[self.cur_bucket])
            o1 = int(self.offsets[self.cur_bucket + 1])
            if o0 >= b_end:
                break
            ov_s = max(o0, b_start)
            ov_e = min(o1, b_end)
            if ov_s < ov_e:
                ls, le = ov_s - b_start, ov_e - b_start
                if ov_s == o0:
                    # Default to the bucket's first row (and its coordinates) as core does.
                    self.best_area = -1.0
                    self.best_idx = o0
                    self.best_x = self.x_type(bx[ls])
                    self.best_y = self.y_type(by[ls])
                    self.best_nan = False
                if not self.best_nan:
                    self._scan(ov_s, bx[ls:le], by[ls:le])
            if b_end >= o1:
                self.picked.append(self.best_idx)
                self.prev_x = self.best_x
                self.prev_y = self.best_y
                self.cur_bucket += 1
            else:
                break

    def _scan(self, abs_start: int, xb: np.ndarray, yb: np.ndarray) -> None:
        nx = self.avg_next_x[self.cur_bucket]
        ny = self.avg_next_y[self.cur_bucket]
        px, py = self.prev_x, self.prev_y
        if self.mid_avg_x:
            xb = np.asarray(xb, dtype=np.float64)
            yb = np.asarray(yb, dtype=np.float64)
        with np.errstate(invalid="ignore", over="ignore"):
            if self.mid_avg_x:
                # tsdownsample's form; HoloViews' expanded one cancels badly for epoch-scale x.
                areas = np.abs((px - nx) * (yb - py) - (px - xb) * (ny - py))
            else:
                areas = np.abs(xb * (py - ny) + yb * (nx - px) + (px * ny - nx * py))
        pos = int(np.argmax(areas))
        cand = float(areas[pos])
        if math.isnan(cand):
            if not self.mid_avg_x:
                # NumPy's argmax returns the first NaN area (from inf - inf).
                self.best_nan = True
                self.best_idx = abs_start + pos
                self.best_x = self.x_type(xb[pos])
                self.best_y = self.y_type(yb[pos])
                return
            valid = ~np.isnan(areas)
            if not bool(valid.any()):
                return
            pos = int(np.nanargmax(areas))
            cand = float(areas[pos])
        if cand > self.best_area:
            self.best_area = cand
            self.best_idx = abs_start + pos
            self.best_x = self.x_type(xb[pos])
            self.best_y = self.y_type(yb[pos])

    def finalize_indices(self) -> list[int]:
        self.picked.append(self.re - 1)
        return self.picked


def _take_labels(points, col_name: str, file_rows: np.ndarray, batch_rows: int) -> np.ndarray:
    """Gather ``file_rows`` of a Parquet column, decoding dictionary codes to their labels.

    Missing categories (code -1) become NaN, as they do for an in-memory ``pd.Categorical``.
    """
    values = points.take(col_name, file_rows, batch_rows=batch_rows)
    if points.dtype(col_name) != "dictionary":
        return values
    cats = np.asarray(points.categories(col_name), dtype=object)
    codes = np.asarray(values, dtype=np.int64)
    out = np.full(len(codes), np.nan, dtype=object)
    valid = codes >= 0
    out[valid] = cats[codes[valid]]
    return out


class ParquetCurveSource:
    """Memory-mapped Parquet column pair served to a :class:`DatashaderCurve`.

    ``points`` is a :class:`datashader_rs.ParquetPoints` over a file whose x column ascends
    through the whole file, such as one written with ``write_parquet(..., order="none")`` from
    sorted x (the default Hilbert order scrambles a time series). x and y are float32 or
    float64 columns of that file; other columns can be gathered for hover. Cross-group x order
    is validated once on construction and each batch as it is read.

    Only row groups overlapping the requested x range (plus one neighbour group on each side for
    boundary lines) are read. Views wider than ``batch_rows`` are streamed a batch of row groups
    at a time with the same result as downsampling the window in one array; a single row group
    larger than ``batch_rows`` is read whole. MinMaxLTTB candidates are capped at
    ``MAX_MINMAX_CANDIDATES`` by lowering ``minmax_ratio``.
    """

    def __init__(
        self,
        points,
        x: str,
        y: str,
        *,
        aliases: Mapping[str, str] | None = None,
        extra_columns: Mapping[str, str] | None = None,
        batch_rows: int = DEFAULT_PARQUET_BATCH_ROWS,
    ):
        _require_rs()
        for name in (x, y):
            dtype = points.dtype(name)
            if dtype not in ("float32", "float64"):
                raise ValueError(f"coordinate column {name!r} is {dtype}, not float")
        self.points = points
        self.x_col = x
        self.y_col = y
        self.aliases = dict(aliases or {x: x, y: y})
        # Output column name -> parquet column name.
        self.out_columns = dict(self.aliases)
        if extra_columns:
            self.out_columns.update(extra_columns)
        self.batch_rows = max(1024, int(batch_rows))
        self.rows = len(points)
        self._x_bounds = self._column_bounds(x)
        self._validate_group_order()

    def _column_bounds(self, name: str) -> np.ndarray:
        f = self.points._field(name)
        lo = np.asarray(f["min"], dtype=np.float64)
        hi = np.asarray(f["max"], dtype=np.float64)
        bounds = np.column_stack([lo, hi])
        missing = ~np.isfinite(bounds).all(axis=1)
        for g in np.flatnonzero(missing & (self.points.group_rows > 0)):
            vals = self.points.read(name, [g])
            if bool(np.any(np.isnan(vals))):
                raise ValueError("x must be sorted in ascending order without NaN")
            finite = vals[np.isfinite(vals)]
            if len(finite):
                bounds[g] = (float(finite.min()), float(finite.max()))
        return bounds

    def _validate_group_order(self) -> None:
        xb = self._x_bounds
        prev_hi = -math.inf
        for g in range(self.points.row_groups):
            if self.points.group_rows[g] == 0:
                continue
            lo, hi = float(xb[g, 0]), float(xb[g, 1])
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi and prev_hi <= lo):
                raise ValueError("x must be sorted in ascending order without NaN")
            prev_hi = hi

    @staticmethod
    def _validate_x_chunk(xs: np.ndarray) -> None:
        from datashader_rs._native import _validate_sorted

        _validate_sorted(np.ascontiguousarray(xs), parallel=True)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        xb = self._x_bounds
        if np.isfinite(xb).any():
            x0, x1 = float(np.nanmin(xb[:, 0])), float(np.nanmax(xb[:, 1]))
        else:
            x0, x1 = (0.0, 1.0)
        yr = self.points.column_range(self.y_col)
        y0, y1 = yr if yr is not None else (0.0, 1.0)
        return (x0, x1, y0, y1)

    def _groups_for_x(self, x_range: tuple[float, float] | None) -> np.ndarray:
        ng = self.points.row_groups
        if ng == 0:
            return np.empty(0, dtype=np.int64)
        if x_range is None:
            return np.arange(ng, dtype=np.int64)
        lo, hi = sorted(map(float, x_range))
        xb = self._x_bounds
        with np.errstate(invalid="ignore"):
            hit = (xb[:, 0] <= hi) & (xb[:, 1] >= lo)
        groups = np.flatnonzero(hit)
        if len(groups) == 0:
            # Range falls strictly between two row groups: keep the bracketing groups so the
            # line segment crossing the viewport still draws.
            with np.errstate(invalid="ignore"):
                right_idx = int(np.searchsorted(xb[:, 0], lo, side="right"))
            if right_idx == 0 or right_idx >= ng:
                return np.empty(0, dtype=np.int64)
            return np.array([right_idx - 1, right_idx], dtype=np.int64)
        first = max(0, int(groups[0]) - 1)
        last = min(ng - 1, int(groups[-1]) + 1)
        return np.arange(first, last + 1, dtype=np.int64)

    def _global_window(self, groups: np.ndarray, x_range: tuple[float, float] | None) -> tuple[int, int, np.ndarray]:
        """Resolve global ``[win_start, win_end)`` offset within ``groups`` reading at most 2 edge groups."""
        p = self.points
        group_rows = p.group_rows[groups]
        group_offsets = np.concatenate([[0], np.cumsum(group_rows)[:-1]])
        total_rows = int(group_rows.sum())
        if total_rows == 0:
            return 0, 0, group_offsets
        if x_range is None:
            return 0, total_rows, group_offsets

        lo, hi = sorted(map(float, x_range))
        xb = self._x_bounds[groups]
        if xb[-1, 1] < lo or xb[0, 0] > hi:
            return 0, 0, group_offsets

        cached_g: int | None = None
        cached_x: np.ndarray | None = None

        def read_edge_x(idx: int) -> np.ndarray:
            nonlocal cached_g, cached_x
            g = int(groups[idx])
            if cached_g == g and cached_x is not None:
                return cached_x
            gx = p.read(self.x_col, [g])
            self._validate_x_chunk(gx)
            cached_g, cached_x = g, gx
            return gx

        # First row with x >= lo.
        left_hits = np.flatnonzero(xb[:, 1] >= lo)
        if len(left_hits) == 0:
            left = total_rows
        else:
            li = int(left_hits[0])
            if xb[li, 0] >= lo:
                left = int(group_offsets[li])
            else:
                gx = read_edge_x(li)
                left = int(group_offsets[li]) + int(np.searchsorted(gx, lo, side="left"))

        # First row with x > hi.
        right_hits = np.flatnonzero(xb[:, 0] <= hi)
        if len(right_hits) == 0:
            right = 0
        else:
            ri = int(right_hits[-1])
            if xb[ri, 1] <= hi:
                right = int(group_offsets[ri] + group_rows[ri])
            else:
                gx = read_edge_x(ri)
                right = int(group_offsets[ri]) + int(np.searchsorted(gx, hi, side="right"))

        win_start = max(0, left - 1)
        win_end = min(total_rows, right + 1)
        return win_start, win_end, group_offsets

    def _read_window_slice(
        self,
        groups: np.ndarray,
        group_offsets: np.ndarray,
        win_start: int,
        win_end: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read ``[win_start, win_end)`` across ``groups``, keeping each ``read()`` within ``batch_rows``."""
        p = self.points
        group_rows = p.group_rows[groups]
        group_ends = group_offsets + group_rows
        keep = (group_ends > win_start) & (group_offsets < win_end)
        active_idx = np.flatnonzero(keep)
        active_groups = groups[active_idx]
        xs_parts, ys_parts, row_parts = [], [], []
        prev_last_x = -math.inf

        for batch in p.batches(active_groups, self.batch_rows):
            bx = np.ascontiguousarray(p.read(self.x_col, batch))
            by = np.ascontiguousarray(p.read(self.y_col, batch))
            self._validate_x_chunk(bx)
            if len(bx) > 0:
                if float(bx[0]) < prev_last_x:
                    raise ValueError("x must be sorted in ascending order without NaN")
                prev_last_x = float(bx[-1])

            # Locate batch's span in groups-relative coordinates and slice to [win_start, win_end).
            first_pos = int(np.searchsorted(groups, batch[0]))
            batch_start = int(group_offsets[first_pos])
            batch_len = len(bx)
            s = max(0, win_start - batch_start)
            e = min(batch_len, win_end - batch_start)
            if s >= e:
                continue
            xs_parts.append(bx[s:e])
            ys_parts.append(by[s:e])
            b_local = np.arange(s, e, dtype=np.int64)
            row_parts.append(self._to_file_rows(batch, b_local))

        if not xs_parts:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
        xs = xs_parts[0] if len(xs_parts) == 1 else np.ascontiguousarray(np.concatenate(xs_parts))
        ys = ys_parts[0] if len(ys_parts) == 1 else np.ascontiguousarray(np.concatenate(ys_parts))
        rows = row_parts[0] if len(row_parts) == 1 else np.concatenate(row_parts)
        return xs, ys, rows

    def _iter_window_batches(
        self,
        groups: np.ndarray,
        group_offsets: np.ndarray,
        active_groups: np.ndarray,
        win_start: int,
        win_end: int,
        *,
        validate_x: bool,
    ):
        """Yield ``(win_offset, bx, by)`` slices covering ``[win_start, win_end)`` without retaining batches."""
        p = self.points
        prev_last_x = -math.inf
        for batch in p.batches(active_groups, self.batch_rows):
            bx_full = p.read(self.x_col, batch)
            by_full = p.read(self.y_col, batch)
            if validate_x:
                self._validate_x_chunk(bx_full)
                if len(bx_full) > 0:
                    if float(bx_full[0]) < prev_last_x:
                        raise ValueError("x must be sorted in ascending order without NaN")
                    prev_last_x = float(bx_full[-1])
            first_pos = int(np.searchsorted(groups, batch[0]))
            batch_start = int(group_offsets[first_pos])
            s = max(0, win_start - batch_start)
            e = min(len(bx_full), win_end - batch_start)
            if s < e:
                win_off = batch_start + s - win_start
                yield win_off, bx_full[s:e], by_full[s:e]
            # Explicitly drop batch references before reading the next batch.
            del bx_full, by_full

    def _window_offsets_to_file_rows(
        self,
        groups: np.ndarray,
        group_offsets: np.ndarray,
        win_start: int,
        rel_offsets: np.ndarray,
    ) -> np.ndarray:
        if len(rel_offsets) == 0:
            return np.empty(0, dtype=np.int64)
        abs_in_groups = win_start + rel_offsets
        g_pos = np.searchsorted(group_offsets, abs_in_groups, side="right") - 1
        return self.points.group_start[groups[g_pos]] + (abs_in_groups - group_offsets[g_pos])

    def _gather_file_rows(self, file_rows: np.ndarray) -> dict[str, np.ndarray]:
        return {
            out_name: _take_labels(self.points, col_name, file_rows, self.batch_rows)
            for out_name, col_name in self.out_columns.items()
        }

    def downsample(
        self,
        *,
        x_range: tuple[float, float] | None,
        n_out: int,
        algorithm: str = "lttb",
        minmax_ratio: int = 4,
    ) -> dict[str, np.ndarray]:
        _require_rs()
        n_out = _validate_n_out(n_out)
        if algorithm not in ALGORITHMS:
            raise ValueError(f"unknown downsampling algorithm {algorithm!r}")
        if not isinstance(minmax_ratio, int) or isinstance(minmax_ratio, bool) or minmax_ratio < 1:
            raise ValueError(f"minmax_ratio must be a positive integer, got {minmax_ratio!r}")
        minmax_ratio = _effective_minmax_ratio(n_out, minmax_ratio)
        p = self.points
        groups = self._groups_for_x(x_range)
        if len(groups) == 0:
            return {out_name: np.empty(0, dtype=np.float64) for out_name in self.out_columns}

        win_start, win_end, group_offsets = self._global_window(groups, x_range)
        win_len = win_end - win_start
        if win_len <= 0:
            return {out_name: np.empty(0, dtype=np.float64) for out_name in self.out_columns}

        if win_len <= self.batch_rows:
            xs, ys, file_rows = self._read_window_slice(groups, group_offsets, win_start, win_end)
            local = _downsample_slice_preserving_edges(
                xs,
                ys,
                n_out,
                algorithm=algorithm,
                minmax_ratio=minmax_ratio,
                parallel=True,
                x_validated=True,
            )
            return self._gather(xs, ys, local, file_rows[local])

        group_rows = p.group_rows[groups]
        group_ends = group_offsets + group_rows
        active_groups = groups[(group_ends > win_start) & (group_offsets < win_end)]

        if n_out >= win_len:
            # Validate sortedness across all batches without retaining them, then gather all rows.
            for _, bx, by in self._iter_window_batches(
                groups, group_offsets, active_groups, win_start, win_end, validate_x=True
            ):
                del bx, by
            rel = np.arange(win_len, dtype=np.int64)
            return self._gather_file_rows(self._window_offsets_to_file_rows(groups, group_offsets, win_start, rel))

        # Pass 1: validate x order across all batches and count the global non-NaN runs, keeping
        # scalar descriptors only for as many runs as could be kept (bounded by n_out).
        cap_all = (n_out + 1) // 2
        cap_multi = (n_out + 1) // 3
        all_runs: list[list] = []
        multi_runs: list[list] = []
        k_total = n_multi = sum_min2 = 0
        dtypes = [np.dtype(np.float64), np.dtype(np.float64)]
        iter_args = (groups, group_offsets, active_groups, win_start, win_end)
        for r in self._iter_runs(*iter_args, validate_x=True, dtypes=dtypes):
            ln = r[1] - r[0]
            k_total += 1
            sum_min2 += min(ln, 2)
            if k_total <= cap_all:
                all_runs.append(r)
            if ln >= 2:
                n_multi += 1
                if n_multi <= cap_multi:
                    multi_runs.append(r)
        x_dtype, y_dtype = dtypes

        if k_total == 0:
            return {out_name: np.empty(0, dtype=np.float64) for out_name in self.out_columns}

        mode, targets = _select_runs(k_total, n_multi, sum_min2, n_out)
        if mode == "all":
            runs = all_runs
        elif targets is None:
            runs = multi_runs
        else:
            # Evenly spaced runs: a second scan collects the chosen runs' descriptors.
            wanted = set(targets)
            runs = []
            pos = 0
            for r in self._iter_runs(*iter_args, validate_x=False):
                if mode == "multi" and r[1] - r[0] < 2:
                    continue
                if pos in wanted:
                    runs.append(r)
                    if len(runs) == len(wanted):
                        break
                pos += 1

        # Budget allocation across the kept runs, matching core.
        k = len(runs)
        run_lens = [r[1] - r[0] for r in runs]
        alloc = [n_out] if k == 1 else _allocate_run_budgets(run_lens, n_out)

        per_run_indices: list[list[int] | None] = [None] * k
        bin_tasks: list[_BinScanTask] = []
        lttb_tasks: list[_LttbTask] = []

        for i, r in enumerate(runs):
            rs, re, x_first, x_second, x_penult, x_last, y_first, y_last = r
            m = re - rs
            b = alloc[i]
            if b >= m:
                per_run_indices[i] = list(range(rs, re))
            elif b == 1:
                per_run_indices[i] = [re - 1] if (algorithm == "minmax" and i == k - 1) else [rs]
            elif b == 2:
                per_run_indices[i] = [rs, re - 1]
            elif algorithm == "minmax":
                inner_b = b - 2
                if inner_b == 1:
                    per_run_indices[i] = [rs, rs + 1, re - 1]
                else:
                    bin_tasks.append(
                        _BinScanTask(
                            i,
                            "minmax",
                            rs + 1,
                            re - 1,
                            inner_b // 2,
                            x_second,
                            x_penult,
                            x_dtype,
                            pin_rs=rs,
                            pin_re=re - 1,
                        )
                    )
            elif algorithm == "m4":
                if b == 3:
                    lttb_tasks.append(
                        _LttbTask(
                            i,
                            rs,
                            re,
                            3,
                            x_first,
                            y_first,
                            x_last,
                            y_last,
                            mid_avg_x=False,
                            x_dtype=x_dtype,
                            y_dtype=y_dtype,
                        )
                    )
                else:
                    bin_tasks.append(_BinScanTask(i, "m4", rs, re, b // 4, x_first, x_last, x_dtype))
            elif algorithm == "minmax-lttb":
                if minmax_ratio <= 1 or m < b * (minmax_ratio + 1):
                    lttb_tasks.append(_LttbTask(i, rs, re, b, x_first, y_first, x_last, y_last, mid_avg_x=True))
                else:
                    mm_n_out = (b * minmax_ratio) & ~1
                    bin_tasks.append(
                        _BinScanTask(
                            i,
                            "minmax-lttb",
                            rs + 1,
                            re - 1,
                            mm_n_out // 2,
                            x_second,
                            x_penult,
                            x_dtype,
                            pin_rs=rs,
                            pin_re=re - 1,
                            lttb_budget=b,
                        )
                    )
            else:
                lttb_tasks.append(
                    _LttbTask(
                        i,
                        rs,
                        re,
                        b,
                        x_first,
                        y_first,
                        x_last,
                        y_last,
                        mid_avg_x=False,
                        x_dtype=x_dtype,
                        y_dtype=y_dtype,
                    )
                )

        # Pass 2: run all bin scans (MinMax, M4, MinMaxLTTB pre-selection) and LTTB bucket averages.
        if bin_tasks or lttb_tasks:
            try:
                from datashader_rs._native import _sum4_lanes
            except ImportError:
                _sum4_lanes = None
            for win_off, bx, by in self._iter_window_batches(
                groups, group_offsets, active_groups, win_start, win_end, validate_x=False
            ):
                for bt in bin_tasks:
                    bt.feed(win_off, bx, by)
                for lt in lttb_tasks:
                    lt.feed_averages(win_off, bx, by, _sum4_lanes)
                del bx, by

            for bt in bin_tasks:
                picked = bt.finalize_indices()
                if bt.mode == "minmax":
                    per_run_indices[bt.run_idx] = [bt.pin_rs, *picked, bt.pin_re]
                elif bt.mode == "m4":
                    per_run_indices[bt.run_idx] = picked
                else:
                    # MinMaxLTTB stage 2: run native LTTB (mid_avg_x=True via minmax_ratio=1) on
                    # the bounded pre-selected candidates.
                    cand_rel = np.array([bt.pin_rs, *picked, bt.pin_re], dtype=np.int64)
                    cand_rows = self._window_offsets_to_file_rows(groups, group_offsets, win_start, cand_rel)
                    cx = np.ascontiguousarray(
                        self.points.take(self.x_col, cand_rows, batch_rows=self.batch_rows), dtype=np.float64
                    )
                    cy = np.ascontiguousarray(
                        self.points.take(self.y_col, cand_rows, batch_rows=self.batch_rows), dtype=np.float64
                    )
                    sub = _run_native_slice(
                        cx,
                        cy,
                        bt.lttb_budget,
                        algorithm="minmax-lttb",
                        minmax_ratio=1,
                        parallel=False,
                        x_validated=True,
                    )
                    per_run_indices[bt.run_idx] = [int(cand_rel[s]) for s in sub]

        # Pass 3 (LTTB runs only): streaming argmax_area carrying per-bucket state across batches.
        if lttb_tasks:
            for lt in lttb_tasks:
                lt.finalize_averages()
            for win_off, bx, by in self._iter_window_batches(
                groups, group_offsets, active_groups, win_start, win_end, validate_x=False
            ):
                for lt in lttb_tasks:
                    lt.feed_argmax(win_off, bx, by)
                del bx, by
            for lt in lttb_tasks:
                per_run_indices[lt.run_idx] = lt.finalize_indices()

        final_rel: list[int] = []
        for i in range(k):
            if i > 0:
                final_rel.append(runs[i - 1][1])
            final_rel.extend(per_run_indices[i])
        rel = np.array(final_rel, dtype=np.int64)
        return self._gather_file_rows(self._window_offsets_to_file_rows(groups, group_offsets, win_start, rel))

    def _iter_runs(
        self,
        groups: np.ndarray,
        group_offsets: np.ndarray,
        active_groups: np.ndarray,
        win_start: int,
        win_end: int,
        *,
        validate_x: bool,
        dtypes: list | None = None,
    ):
        """Yield maximal non-NaN runs of the window in order, merged across batch boundaries.

        Each run is ``[rs, re, x_first, x_second, x_penult, x_last, y_first, y_last]`` in window
        offsets, holding scalar copies only so no batch outlives its iteration.
        """
        cur: list | None = None
        for win_off, bx, by in self._iter_window_batches(
            groups, group_offsets, active_groups, win_start, win_end, validate_x=validate_x
        ):
            if dtypes is not None:
                dtypes[0], dtypes[1] = bx.dtype, by.dtype
            sub_n = len(by)
            finite = ~np.isnan(by)
            if not bool(finite.any()):
                if cur is not None:
                    yield cur
                    cur = None
                continue
            padded = np.empty(sub_n + 2, dtype=np.bool_)
            padded[0] = False
            padded[1:-1] = finite
            padded[-1] = False
            edges = np.flatnonzero(padded[1:] != padded[:-1])
            starts = edges[0::2]
            ends = edges[1::2]
            for j in range(len(starts)):
                a = int(starts[j])
                b = int(ends[j])
                if j == 0 and a == 0 and cur is not None:
                    prev_x_last = cur[5]
                    cur[1] = win_off + b
                    if cur[3] is None:
                        cur[3] = float(bx[0])
                    if b >= 2:
                        cur[4] = float(bx[b - 2])
                        cur[5] = float(bx[b - 1])
                    else:
                        cur[4] = prev_x_last
                        cur[5] = float(bx[0])
                    cur[7] = float(by[b - 1])
                else:
                    if cur is not None:
                        yield cur
                    cur = [
                        win_off + a,
                        win_off + b,
                        float(bx[a]),
                        float(bx[a + 1]) if b - a >= 2 else None,
                        float(bx[b - 2]) if b - a >= 2 else None,
                        float(bx[b - 1]),
                        float(by[a]),
                        float(by[b - 1]),
                    ]
                if b < sub_n:
                    yield cur
                    cur = None
            del bx, by
        if cur is not None:
            yield cur

    def _to_file_rows(self, groups: np.ndarray, local: np.ndarray) -> np.ndarray:
        p = self.points
        if len(local) == 0:
            return np.empty(0, dtype=np.int64)
        first = np.concatenate([[0], np.cumsum(p.group_rows[groups])[:-1]])
        g = np.searchsorted(first, local, side="right") - 1
        return p.group_start[groups][g] + local - first[g]

    def _gather(
        self, xs: np.ndarray, ys: np.ndarray, local: np.ndarray, file_rows: np.ndarray
    ) -> dict[str, np.ndarray]:
        out = {}
        for out_name, col_name in self.out_columns.items():
            if col_name == self.x_col:
                out[out_name] = xs[local]
            elif col_name == self.y_col:
                out[out_name] = ys[local]
            else:
                out[out_name] = _take_labels(self.points, col_name, file_rows, self.batch_rows)
        return out


class _CurveWorker:
    """Dedicated latest-wins background worker for one callback attachment on ``DatashaderCurve``.

    Each replacement creates a fresh ``_CurveWorker`` with its own private ``_stop`` flag so an
    in-flight call from a replaced worker can never be resurrected or leak references to the
    controller, document or series after going idle.
    """

    def __init__(self, controller: DatashaderCurve):
        self._ctrl_ref = weakref.ref(controller)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: tuple[dict, Any, Any] | None = None
        self._stop = False
        self._thread: threading.Thread | None = None

    def enqueue(self, req: dict, callback, doc) -> None:
        with self._lock:
            if self._stop:
                return
            self._pending = (req, callback, doc)
            if self._thread is None or not self._thread.is_alive():
                t = threading.Thread(target=self._run, name="datashader-curve", daemon=True)
                self._thread = t
                t.start()
            self._cond.notify()

    def stop(self) -> None:
        with self._lock:
            self._stop = True
            self._pending = None
            self._cond.notify_all()

    @property
    def alive(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    def _run(self) -> None:
        while True:
            with self._lock:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                req, callback, doc = self._pending
                self._pending = None

            try:
                data = callback(req)
            except Exception:
                log.exception("DatashaderCurve downsample callback failed")
                data = None

            ctrl = self._ctrl_ref()
            with self._lock:
                stopped = self._stop
            if (
                not stopped
                and data is not None
                and ctrl is not None
                and req["id"] == ctrl._downsample_latest_id
                and req["generation"] == ctrl.generation
            ):
                req_id = req["id"]
                req_gen = req["generation"]
                ctrl_ref = self._ctrl_ref
                worker_ref = weakref.ref(self)

                def apply(rid=req_id, rgen=req_gen, payload=data, d=doc, cref=ctrl_ref, wref=worker_ref):
                    c = cref()
                    w = wref()
                    if c is None or w is None or w._stop:
                        return
                    if rid != c._downsample_latest_id or rgen != c.generation or c.document is not d:
                        return
                    unlocked = getattr(c, "_downsample_unlocked", None)
                    ctx = unlocked() if unlocked is not None else nullcontext()
                    with ctx:
                        c.downsample_response = {"id": rid, "generation": rgen, "data": payload}

                try:
                    doc.add_next_tick_callback(apply)
                except Exception:
                    log.debug("DatashaderCurve document closed before response applied")
                    return

            # Release strong references before waiting so removed plots can be garbage collected.
            req = callback = doc = data = ctrl = None


class DatashaderCurve(Renderer):
    """Server-side 1D downsampling controller attached alongside a Bokeh ``Line`` glyph.

    On every independent-axis range or plot-size change (debounced 50 ms), the browser writes
    ``downsample_request``; the server runs the downsampler on a latest-wins background thread
    and replies through ``downsample_response``, dropping stale responses by request id and
    data generation.
    """

    __view_module__ = "datashader_bokeh"

    source = Instance(
        ColumnDataSource,
        default=InstanceDefault(ColumnDataSource),
        help="ColumnDataSource of the Line glyph updated with downsampled rows.",
    )
    server = Bool(default=True, help="Whether range changes request downsampled rows from the server.")
    algorithm = Enum(*ALGORITHMS, default="lttb", help="1D downsampling algorithm.")
    n_out = Nullable(
        Int,
        default=None,
        help="Target output points (2..16384); None uses the plot inner pixel extent.",
    )
    minmax_ratio = Int(default=4, help="Candidate multiplier for minmax-lttb.")
    invert_axes = Bool(
        default=False,
        help="When True, track y_range and plot inner height instead of x_range and width.",
    )
    generation = Int(
        default=0,
        help="Data generation bumped when the backing series changes to drop stale responses.",
    )
    downsample_request = Readonly(
        Nullable(Dict(String, Any)),
        default=None,
        help="Set by the browser after a debounced range or size change.",
    )
    downsample_response = Nullable(
        Dict(String, Any),
        default=None,
        help="Set by the server with {id, generation, data}; older ids/generations are dropped.",
    )

    def on_downsample_request(self, callback, *, background: bool = True, unlocked=None):
        """Answer browser ``downsample_request`` updates with ``callback(request) -> dict``.

        With ``background=True`` inside a Bokeh/Panel server session, ``callback`` runs on a
        single latest-wins worker thread so rapid wheel zooms skip overtaken requests and keep
        the event loop responsive.
        """
        self._stop_worker()
        self._downsample_callback = callback
        self._downsample_background = background
        self._downsample_unlocked = unlocked
        self._downsample_latest_id = -1
        if not getattr(self, "_downsample_watching", False):
            self._downsample_watching = True
            self.on_change("downsample_request", lambda attr, old, new: self._answer(new))
        self._watch_session(self.document)

    def close(self):
        """Stop any background worker thread and clear the callback."""
        self._stop_worker()
        self._downsample_callback = None

    def _attach_document(self, doc):
        super()._attach_document(doc)
        self._watch_session(doc)

    def _detach_document(self):
        self._stop_worker()
        super()._detach_document()

    def _stop_worker(self):
        finalizer = getattr(self, "_worker_finalizer", None)
        if finalizer is not None:
            finalizer.detach()
            self._worker_finalizer = None
        worker = getattr(self, "_worker", None)
        if worker is not None:
            worker.stop()
            self._worker = None

    def _watch_session(self, doc):
        if doc is None or doc.session_context is None:
            return
        watched = getattr(self, "_watched_sessions", None)
        if watched is None:
            watched = weakref.WeakSet()
            self._watched_sessions = watched
        if doc in watched:
            return
        watched.add(doc)
        ctrl_ref = weakref.ref(self)

        def destroyed(session_context):
            ctrl = ctrl_ref()
            if ctrl is not None:
                ctrl.close()

        doc.on_session_destroyed(destroyed)

    def _answer(self, request):
        callback = getattr(self, "_downsample_callback", None)
        if callback is None:
            return
        req = _check_request(request)
        if req is None:
            return
        if req["generation"] is not None and req["generation"] != self.generation:
            return
        req["generation"] = self.generation
        self._downsample_latest_id = req["id"]
        doc = self.document
        has_session = doc is not None and doc.session_context is not None
        if getattr(self, "_downsample_background", True) and has_session:
            self._watch_session(doc)
            self._enqueue_background(req, callback, doc)
        else:
            data = callback(req)
            if data is not None and req["generation"] == self.generation:
                self.downsample_response = {
                    "id": req["id"],
                    "generation": req["generation"],
                    "data": data,
                }

    def _enqueue_background(self, req: dict, callback, doc):
        worker = getattr(self, "_worker", None)
        if worker is None or worker._stop:
            worker = _CurveWorker(self)
            self._worker = worker
            self._worker_finalizer = weakref.finalize(self, worker.stop)
        worker.enqueue(req, callback, doc)


def add_curve(
    plot,
    source,
    x: str,
    y: str,
    *,
    algorithm: str = "lttb",
    n_out: int | None = None,
    minmax_ratio: int = 4,
    server_threshold: int | None = 100_000,
    invert_axes: bool = False,
    **line_kwargs,
):
    """Add a line glyph to ``plot`` backed by server-side 1D downsampling above ``server_threshold``.

    ``source`` may be a mapping/DataFrame/ColumnDataSource, a ``ParquetPoints``, a Parquet
    file path, or a ``(path_or_ParquetPoints, x_col, y_col)`` tuple. Returns
    ``(line_renderer, curve_controller)`` (``curve_controller`` is ``None`` below threshold).
    """
    if n_out is not None:
        _validate_n_out(n_out)
    parquet = _resolve_parquet_source(source, x, y)
    if parquet is not None:
        pts, x_col, y_col = parquet
        backend_source = ParquetCurveSource(pts, x_col, y_col, aliases={x: x_col, y: y_col})
        use_server = True
    else:
        raw = source.data if isinstance(source, ColumnDataSource) else source
        cols = {k: np.asarray(raw[k]) for k in (raw.keys() if isinstance(raw, Mapping) else raw.columns)}
        rows = len(cols[x])
        use_server = server_threshold is not None and rows > server_threshold
        if use_server:
            backend_source = CurveDataSource(cols, x, y)
        else:
            cds = source if isinstance(source, ColumnDataSource) else ColumnDataSource(cols)
            line = plot.line(x=y if invert_axes else x, y=x if invert_axes else y, source=cds, **line_kwargs)
            return line, None

    x0, x1, y0, y1 = backend_source.extent
    x_range_name = line_kwargs.get("x_range_name", "default")
    y_range_name = line_kwargs.get("y_range_name", "default")

    def get_range(dim, name):
        extra = plot.extra_x_ranges if dim == "x" else plot.extra_y_ranges
        if name != "default":
            if name not in extra:
                raise ValueError(f"plot has no {dim} range named {name!r}")
            return extra[name]
        return plot.x_range if dim == "x" else plot.y_range

    def set_range(dim, name, rng):
        if name != "default":
            extra = dict(plot.extra_x_ranges if dim == "x" else plot.extra_y_ranges)
            extra[name] = rng
            if dim == "x":
                plot.extra_x_ranges = extra
            else:
                plot.extra_y_ranges = extra
        elif dim == "x":
            plot.x_range = rng
        else:
            plot.y_range = rng

    # The line, and so the controller, follows the named ranges given in ``line_kwargs``.
    indep_dim, dep_dim = ("y", "x") if invert_axes else ("x", "y")
    indep_name = y_range_name if invert_axes else x_range_name
    dep_name = x_range_name if invert_axes else y_range_name
    indep_range = get_range(indep_dim, indep_name)
    initial_window = None
    if isinstance(indep_range, DataRange1d):
        set_range(indep_dim, indep_name, Range1d(x0, x1))
    elif isinstance(indep_range, Range1d) and indep_range.start is not None and indep_range.end is not None:
        initial_window = tuple(sorted((indep_range.start, indep_range.end)))
    if isinstance(get_range(dep_dim, dep_name), DataRange1d):
        y0, y1 = _padded_bounds(y0, y1)
        set_range(dep_dim, dep_name, Range1d(y0, y1))

    fallback_px = (getattr(plot, "height", None) if invert_axes else getattr(plot, "width", None)) or 800
    init_n = _validate_n_out(n_out, fallback=fallback_px)
    init_data = backend_source.downsample(
        x_range=initial_window,
        n_out=init_n,
        algorithm=algorithm,
        minmax_ratio=minmax_ratio,
    )
    cds = ColumnDataSource(init_data)
    line = plot.line(x=y if invert_axes else x, y=x if invert_axes else y, source=cds, **line_kwargs)
    controller = DatashaderCurve(
        source=cds,
        server=True,
        algorithm=algorithm,
        n_out=n_out,
        minmax_ratio=minmax_ratio,
        invert_axes=invert_axes,
        x_range_name=x_range_name,
        y_range_name=y_range_name,
    )
    plot.renderers.append(controller)

    def answer(req):
        return backend_source.downsample(
            x_range=req["x_range"],
            n_out=req["n_out"],
            algorithm=req["algorithm"],
            minmax_ratio=req["minmax_ratio"],
        )

    controller.on_downsample_request(answer, background=True, unlocked=_panel_unlocked())
    controller._watch_session(getattr(plot, "document", None))
    return line, controller
