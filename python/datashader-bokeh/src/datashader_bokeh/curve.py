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


def _convert_x_range(x_dtype: np.dtype, x_range):
    """Convert Bokeh millisecond-epoch floats to numpy datetime64/timedelta64 when x is temporal."""
    if x_range is None:
        return None
    lo, hi = x_range
    if x_dtype.kind == "M":
        lo_v = lo if _is_temporal_value(lo) else np.datetime64(round(float(lo) * 1_000_000), "ns").astype(x_dtype)
        hi_v = hi if _is_temporal_value(hi) else np.datetime64(round(float(hi) * 1_000_000), "ns").astype(x_dtype)
        return (lo_v, hi_v)
    if x_dtype.kind == "m":
        lo_v = lo if _is_temporal_value(lo) else np.timedelta64(round(float(lo) * 1_000_000), "ns").astype(x_dtype)
        hi_v = hi if _is_temporal_value(hi) else np.timedelta64(round(float(hi) * 1_000_000), "ns").astype(x_dtype)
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
        raw = arr.view(np.int64)
        valid = raw[raw != np.iinfo(np.int64).min]
        if len(valid) == 0:
            return (0.0, 1.0)
        return (arr[0], arr[-1])
    lo = float(np.fmin.reduce(arr, initial=np.inf, dtype=np.float64))
    hi = float(np.fmax.reduce(arr, initial=-np.inf, dtype=np.float64))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        finite = arr[np.isfinite(arr)]
        if len(finite) == 0:
            return (0.0, 1.0)
        lo, hi = float(finite.min()), float(finite.max())
    return (lo, hi)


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
    """Downsample a pre-windowed slice, pinning boundary rows for MinMax so plot edges stay covered.

    Standalone ``datashader_rs.minmax`` semantics are unchanged; this adapter reserves budget for
    the window's first and last finite rows (and any immediately adjacent NaN breaks) so flat or
    non-monotone edge bins cannot leave either viewport edge blank.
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

    finite = ~np.isnan(ys)
    if not bool(finite.any()):
        return np.empty(0, dtype=np.int64)
    first_rel = int(np.argmax(finite))
    last_rel = win_len - 1 - int(np.argmax(finite[::-1]))
    if first_rel == last_rel:
        return np.array([first_rel], dtype=np.int64)
    if n_out <= 2 or last_rel - first_rel <= 1:
        return np.array([first_rel, last_rel], dtype=np.int64)

    inner_y = ys[first_rel + 1 : last_rel]
    inner_x = xs[first_rel + 1 : last_rel]
    inner_fin = ~np.isnan(inner_y)
    if not bool(inner_fin.any()):
        return np.array([first_rel, first_rel + 1, last_rel], dtype=np.int64)[:n_out]

    in_start = int(np.argmax(inner_fin))
    in_end = len(inner_y) - int(np.argmax(inner_fin[::-1]))
    left_gap = in_start > 0
    right_gap = in_end < len(inner_y)
    reserved = 2 + int(left_gap) + int(right_gap)
    inner_budget = n_out - reserved
    if inner_budget <= 0:
        if left_gap:
            return np.array([first_rel, first_rel + 1, last_rel], dtype=np.int64)[:n_out]
        if right_gap:
            return np.array([first_rel, first_rel + 1 + in_end, last_rel], dtype=np.int64)[:n_out]
        return np.array([first_rel, last_rel], dtype=np.int64)

    inner_idx = _run_native_slice(
        inner_x[in_start:in_end],
        inner_y[in_start:in_end],
        inner_budget,
        algorithm="minmax",
        minmax_ratio=minmax_ratio,
        parallel=parallel,
        x_validated=x_validated,
    )
    parts = [np.array([first_rel], dtype=np.int64)]
    if left_gap:
        parts.append(np.array([first_rel + 1], dtype=np.int64))
    if len(inner_idx) > 0:
        parts.append(inner_idx + (first_rel + 1 + in_start))
    if right_gap:
        parts.append(np.array([first_rel + 1 + in_end], dtype=np.int64))
    parts.append(np.array([last_rel], dtype=np.int64))
    return np.concatenate(parts)


class CurveDataSource:
    """In-memory columnar series served to a :class:`DatashaderCurve`.

    Coordinates are converted, shifted (for 64-bit integer and temporal axes) and validated for
    sortedness once on construction so repeated pan/zoom requests stay ``O(log n + visible)``
    without copying the full series.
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
        from datashader_rs.downsample import PreparedX, _prepare_y

        self._prepared_x = PreparedX(self.columns[x], parallel=True)
        self._prepared_y = _prepare_y(self.columns[y])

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
        xr = _convert_x_range(self._x_dtype, x_range)
        win_start, win_end = self._prepared_x.visible_range(xr, neighbors=True)
        if win_start >= win_end:
            return {name: col[:0] for name, col in self.columns.items()}
        sub_x = self._prepared_x._x[win_start:win_end]
        sub_y = self._prepared_y[win_start:win_end]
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


class ParquetCurveSource:
    """Memory-mapped Parquet column pair served to a :class:`DatashaderCurve`.

    Cross-group x order is validated once on construction. Only row groups overlapping the
    requested x range (plus one neighbour group on each side for boundary lines) are read. Wide
    views exceeding ``batch_rows`` find the global row window first, carry boundary rows and
    pending NaN breaks across row-group batches, and run one global final reduction so memory
    stays bounded without breaking lines or gaps across batch boundaries.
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

        # Wide view larger than batch_rows: stream through batches covering [win_start, win_end),
        # carrying finite boundary rows and pending NaN breaks across batch boundaries, then run
        # one global reduction over the gathered candidates.
        group_rows = p.group_rows[groups]
        group_ends = group_offsets + group_rows
        active_groups = groups[(group_ends > win_start) & (group_offsets < win_end)]

        cand_budget = max(n_out * max(minmax_ratio, 4), 4096)
        cand_budget += cand_budget % 2
        cand_x: list[np.ndarray] = []
        cand_y: list[np.ndarray] = []
        cand_rows: list[np.ndarray] = []

        seen_finite = False
        pending_nan: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        prev_last_x = -math.inf

        for batch in p.batches(active_groups, self.batch_rows):
            bx_full = np.ascontiguousarray(p.read(self.x_col, batch))
            by_full = np.ascontiguousarray(p.read(self.y_col, batch))
            self._validate_x_chunk(bx_full)
            if len(bx_full) > 0:
                if float(bx_full[0]) < prev_last_x:
                    raise ValueError("x must be sorted in ascending order without NaN")
                prev_last_x = float(bx_full[-1])

            first_pos = int(np.searchsorted(groups, batch[0]))
            batch_start = int(group_offsets[first_pos])
            s = max(0, win_start - batch_start)
            e = min(len(bx_full), win_end - batch_start)
            if s >= e:
                continue

            bx = np.ascontiguousarray(bx_full[s:e])
            by = np.ascontiguousarray(by_full[s:e])
            b_rows = self._to_file_rows(batch, np.arange(s, e, dtype=np.int64))
            sub_n = len(by)

            nan_mask = np.isnan(by)
            if bool(np.all(nan_mask)):
                if seen_finite and pending_nan is None:
                    pending_nan = (bx[:1], by[:1], b_rows[:1])
                continue

            first_fin = int(np.argmax(~nan_mask))
            last_fin = sub_n - 1 - int(np.argmax(~nan_mask[::-1]))
            if first_fin > 0 and seen_finite and pending_nan is None:
                pending_nan = (bx[:1], by[:1], b_rows[:1])
            if seen_finite and pending_nan is not None:
                cand_x.append(pending_nan[0])
                cand_y.append(pending_nan[1])
                cand_rows.append(pending_nan[2])
                pending_nan = None

            share = max(4, round(cand_budget * (sub_n / win_len)))
            share += share % 2
            sub_x = np.ascontiguousarray(bx[first_fin : last_fin + 1])
            sub_y = np.ascontiguousarray(by[first_fin : last_fin + 1])
            pre_alg = "minmax" if algorithm in ("minmax", "minmax-lttb") else algorithm
            loc = _downsample_slice_preserving_edges(
                sub_x,
                sub_y,
                share,
                algorithm=pre_alg,
                minmax_ratio=minmax_ratio,
                parallel=True,
                x_validated=True,
            )
            if len(loc) > 0:
                abs_loc = loc + first_fin
                cand_x.append(bx[abs_loc])
                cand_y.append(by[abs_loc])
                cand_rows.append(b_rows[abs_loc])
            seen_finite = True

            if last_fin < sub_n - 1:
                pending_nan = (
                    bx[last_fin + 1 : last_fin + 2],
                    by[last_fin + 1 : last_fin + 2],
                    b_rows[last_fin + 1 : last_fin + 2],
                )

        if not cand_x:
            return {out_name: np.empty(0, dtype=np.float64) for out_name in self.out_columns}
        xs = np.ascontiguousarray(np.concatenate(cand_x))
        ys = np.ascontiguousarray(np.concatenate(cand_y))
        rows = np.concatenate(cand_rows)
        final_idx = _downsample_slice_preserving_edges(
            xs,
            ys,
            n_out,
            algorithm=algorithm,
            minmax_ratio=minmax_ratio,
            parallel=True,
            x_validated=True,
        )
        return self._gather(xs, ys, final_idx, rows[final_idx])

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
                out[out_name] = self.points.take(col_name, file_rows, batch_rows=self.batch_rows)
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
    indep_range = plot.y_range if invert_axes else plot.x_range
    dep_range = plot.x_range if invert_axes else plot.y_range
    if isinstance(indep_range, DataRange1d):
        if invert_axes:
            plot.y_range = Range1d(x0, x1)
        else:
            plot.x_range = Range1d(x0, x1)
    if isinstance(dep_range, DataRange1d):
        pad = 0.05 * (y1 - y0) if y1 > y0 else 0.5
        if invert_axes:
            plot.x_range = Range1d(y0 - pad, y1 + pad)
        else:
            plot.y_range = Range1d(y0 - pad, y1 + pad)

    fallback_px = (getattr(plot, "height", None) if invert_axes else getattr(plot, "width", None)) or 800
    init_n = _validate_n_out(n_out, fallback=fallback_px)
    init_data = backend_source.downsample(
        x_range=None,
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
