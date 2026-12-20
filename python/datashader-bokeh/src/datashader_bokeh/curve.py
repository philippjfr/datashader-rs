"""Server-downsampled 1D curves on the same debounce and latest-wins path as histograms."""

from __future__ import annotations

import logging
import math
import os
import threading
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
_NEEDS_RS = "server-mode curves need datashader-rs with 1D downsampling (datashader_rs.downsample)"
#: Maximum rows read at once from a Parquet source before streaming in row-group batches.
DEFAULT_PARQUET_BATCH_ROWS = 4_000_000


def _require_rs():
    try:
        from datashader_rs import downsample
    except ImportError as error:
        raise ImportError(_NEEDS_RS) from error
    return downsample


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
    if not isinstance(n_out, int) or isinstance(n_out, bool) or not 1 <= n_out <= MAX_REQUEST_PX:
        return None
    algorithm = request.get("algorithm", "lttb")
    if algorithm not in ALGORITHMS:
        return None
    minmax_ratio = request.get("minmax_ratio", 4)
    if not isinstance(minmax_ratio, int) or isinstance(minmax_ratio, bool) or minmax_ratio < 1:
        return None
    return {
        "id": req_id,
        "x_range": (lo, hi),
        "n_out": n_out,
        "algorithm": algorithm,
        "minmax_ratio": minmax_ratio,
    }


def _convert_x_range(x_arr: np.ndarray, x_range: tuple[float, float] | None):
    """Convert Bokeh millisecond-epoch floats to numpy datetime64/timedelta64 when x is temporal."""
    if x_range is None:
        return None
    lo, hi = x_range
    if x_arr.dtype.kind == "M":
        # Bokeh DatetimeAxis reports range bounds as milliseconds since the Unix epoch.
        lo_dt = np.datetime64(round(lo * 1_000_000), "ns").astype(x_arr.dtype)
        hi_dt = np.datetime64(round(hi * 1_000_000), "ns").astype(x_arr.dtype)
        return (lo_dt, hi_dt)
    if x_arr.dtype.kind == "m":
        lo_td = np.timedelta64(round(lo * 1_000_000), "ns").astype(x_arr.dtype)
        hi_td = np.timedelta64(round(hi * 1_000_000), "ns").astype(x_arr.dtype)
        return (lo_td, hi_td)
    return (float(lo), float(hi))


def _finite_span(arr: np.ndarray) -> tuple[float, float]:
    if len(arr) == 0:
        return (0.0, 1.0)
    if arr.dtype.kind in "Mm":
        raw = arr.view(np.int64)
        valid = raw[raw != np.iinfo(np.int64).min]
        if len(valid) == 0:
            return (0.0, 1.0)
        # Convert to float milliseconds for Bokeh ranges if needed, or return native endpoints.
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
        from datashader_rs import read_parquet

        pts = read_parquet(target, x=x_name, y=y_name)
        return pts, pts.x_name, pts.y_name
    if hasattr(target, "row_groups") and hasattr(target, "read") and hasattr(target, "bounds"):
        return target, x_name or target.x_name, y_name or target.y_name
    return None


class CurveDataSource:
    """In-memory columnar series served to a :class:`DatashaderCurve`."""

    def __init__(self, columns: Mapping[str, np.ndarray], x: str, y: str):
        self.columns = {k: np.asarray(v) for k, v in columns.items()}
        self.x = x
        self.y = y
        n = len(self.columns[x])
        if any(len(v) != n for v in self.columns.values()):
            raise ValueError("curve column lengths differ")
        self.rows = n

    @property
    def extent(self) -> tuple[float, float, float, float]:
        x0, x1 = _finite_span(self.columns[self.x])
        y0, y1 = _finite_span(self.columns[self.y])
        return (x0, x1, y0, y1)

    def downsample(
        self,
        *,
        x_range: tuple[float, float] | None,
        n_out: int,
        algorithm: str = "lttb",
        minmax_ratio: int = 4,
    ) -> dict[str, np.ndarray]:
        ds = _require_rs()
        xs = self.columns[self.x]
        ys = self.columns[self.y]
        xr = _convert_x_range(xs, x_range)
        idx = ds(
            xs,
            ys,
            n_out,
            algorithm=algorithm,
            x_range=xr,
            neighbors=True,
            minmax_ratio=minmax_ratio,
            parallel=True,
        )
        return {name: col[idx] for name, col in self.columns.items()}


class ParquetCurveSource:
    """Memory-mapped Parquet column pair served to a :class:`DatashaderCurve`.

    Only row groups overlapping the requested x range (plus one neighbour group on each side
    for boundary lines) are read. Wide views exceeding ``batch_rows`` stream through row-group
    batches so the full series never needs to live in memory.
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

    def _column_bounds(self, name: str) -> np.ndarray:
        f = self.points._field(name)
        lo = np.asarray(f["min"], dtype=np.float64)
        hi = np.asarray(f["max"], dtype=np.float64)
        bounds = np.column_stack([lo, hi])
        missing = ~np.isfinite(bounds).all(axis=1)
        for g in np.flatnonzero(missing & (self.points.group_rows > 0)):
            vals = self.points.read(name, [g])
            finite = vals[np.isfinite(vals)]
            if len(finite):
                bounds[g] = (float(finite.min()), float(finite.max()))
        return bounds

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

    def downsample(
        self,
        *,
        x_range: tuple[float, float] | None,
        n_out: int,
        algorithm: str = "lttb",
        minmax_ratio: int = 4,
    ) -> dict[str, np.ndarray]:
        ds = _require_rs()
        p = self.points
        groups = self._groups_for_x(x_range)
        if len(groups) == 0:
            return {out_name: np.empty(0, dtype=np.float64) for out_name in self.out_columns}

        total_rows = int(p.group_rows[groups].sum())
        if total_rows <= self.batch_rows:
            xs = p.read(self.x_col, groups)
            ys = p.read(self.y_col, groups)
            local = ds(
                xs,
                ys,
                n_out,
                algorithm=algorithm,
                x_range=x_range,
                neighbors=True,
                minmax_ratio=minmax_ratio,
                parallel=True,
            )
            file_rows = self._to_file_rows(groups, local)
            return self._gather(xs, ys, local, file_rows)

        # Wide view larger than batch_rows: pre-downsample each row-group batch to keep memory
        # bounded, then run the final pass over the gathered candidates.
        cand_budget = max(n_out * max(minmax_ratio, 4), 4096)
        # Ensure even candidate budget for minmax pre-selection.
        cand_budget += cand_budget % 2
        cand_x, cand_y, cand_rows = [], [], []
        batches = list(p.batches(groups, self.batch_rows))
        for batch in batches:
            batch_rows = int(p.group_rows[batch].sum())
            share = max(4, round(cand_budget * (batch_rows / total_rows)))
            share += share % 2
            bx = p.read(self.x_col, batch)
            by = p.read(self.y_col, batch)
            # Pre-select with minmax (preserving endpoints & NaN gaps) before final reduction.
            pre_alg = "minmax" if algorithm in ("minmax", "minmax-lttb") else algorithm
            loc = ds(
                bx,
                by,
                share,
                algorithm=pre_alg,
                x_range=x_range,
                neighbors=True,
                minmax_ratio=minmax_ratio,
                parallel=True,
            )
            if len(loc) == 0:
                continue
            # Keep the batch's first and last points so LTTB / MinMaxLTTB / M4 preserve exact
            # global endpoints across streamed row-group batches.
            if x_range is None and len(bx) > 0:
                if loc[0] != 0:
                    loc = np.concatenate(([0], loc))
                if loc[-1] != len(bx) - 1:
                    loc = np.concatenate((loc, [len(bx) - 1]))
            cand_x.append(bx[loc])
            cand_y.append(by[loc])
            cand_rows.append(self._to_file_rows(batch, loc))

        if not cand_x:
            return {out_name: np.empty(0, dtype=np.float64) for out_name in self.out_columns}
        xs = np.concatenate(cand_x)
        ys = np.concatenate(cand_y)
        rows = np.concatenate(cand_rows)
        final_idx = ds(
            xs,
            ys,
            n_out,
            algorithm=algorithm,
            x_range=x_range,
            neighbors=True,
            minmax_ratio=minmax_ratio,
            parallel=True,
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
                out[out_name] = self.points.take(col_name, file_rows)
        return out


class DatashaderCurve(Renderer):
    """Server-side 1D downsampling controller attached alongside a Bokeh ``Line`` glyph.

    On every x-range or plot-width change (debounced 50 ms), the browser writes
    ``downsample_request``; the server runs the downsampler on a latest-wins background thread
    and replies through ``downsample_response``, dropping stale responses by request id.
    """

    __view_module__ = "datashader_bokeh"

    source = Instance(
        ColumnDataSource,
        default=InstanceDefault(ColumnDataSource),
        help="ColumnDataSource of the Line glyph updated with downsampled rows.",
    )
    server = Bool(default=True, help="Whether x-range changes request downsampled rows from the server.")
    algorithm = Enum(*ALGORITHMS, default="lttb", help="1D downsampling algorithm.")
    n_out = Nullable(Int, default=None, help="Target output points; None uses the plot inner width in pixels.")
    minmax_ratio = Int(default=4, help="Candidate multiplier for minmax-lttb.")
    downsample_request = Readonly(
        Nullable(Dict(String, Any)),
        default=None,
        help="Set by the browser after a debounced x-range or width change.",
    )
    downsample_response = Nullable(
        Dict(String, Any),
        default=None,
        help="Set by the server with {id, data}; older ids are dropped by the browser.",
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

    def close(self):
        """Stop any background worker thread and clear the callback."""
        self._stop_worker()
        self._downsample_callback = None

    def _stop_worker(self):
        lock = getattr(self, "_worker_lock", None)
        if lock is not None:
            with lock:
                self._worker_stop = True
                self._worker_pending = None
                self._worker_cond.notify_all()
        self._worker_thread = None

    def _answer(self, request):
        callback = getattr(self, "_downsample_callback", None)
        if callback is None:
            return
        req = _check_request(request)
        if req is None:
            return
        self._downsample_latest_id = req["id"]
        doc = self.document
        has_session = doc is not None and doc.session_context is not None
        if getattr(self, "_downsample_background", True) and has_session:
            self._enqueue_background(req, callback, doc)
        else:
            data = callback(req)
            if data is not None:
                self.downsample_response = {"id": req["id"], "data": data}

    def _enqueue_background(self, req: dict, callback, doc):
        if getattr(self, "_worker_lock", None) is None:
            self._worker_lock = threading.Lock()
            self._worker_cond = threading.Condition(self._worker_lock)
            self._worker_pending = None
            self._worker_stop = False
            self._worker_thread = None
        with self._worker_lock:
            self._worker_stop = False
            self._worker_pending = (req, callback, doc)
            if self._worker_thread is None or not self._worker_thread.is_alive():
                t = threading.Thread(target=self._worker_loop, name="datashader-curve", daemon=True)
                self._worker_thread = t
                t.start()
            self._worker_cond.notify()

    def _worker_loop(self):
        while True:
            with self._worker_lock:
                while self._worker_pending is None and not self._worker_stop:
                    self._worker_cond.wait()
                if self._worker_stop:
                    return
                req, callback, doc = self._worker_pending
                self._worker_pending = None

            try:
                data = callback(req)
            except Exception:
                log.exception("DatashaderCurve downsample callback failed")
                continue
            if data is None:
                continue
            # Drop overtaken answers before touching the document loop.
            if req["id"] != self._downsample_latest_id:
                continue

            req_id = req["id"]

            def apply(rid=req_id, payload=data, d=doc):
                if rid != self._downsample_latest_id or self.document is not d:
                    return
                unlocked = getattr(self, "_downsample_unlocked", None)
                ctx = unlocked() if unlocked is not None else nullcontext()
                with ctx:
                    self.downsample_response = {"id": rid, "data": payload}

            try:
                doc.add_next_tick_callback(apply)
            except Exception:
                log.debug("DatashaderCurve document closed before response applied")
                return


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
    **line_kwargs,
):
    """Add a line glyph to ``plot`` backed by server-side 1D downsampling above ``server_threshold``.

    ``source`` may be a mapping/DataFrame/ColumnDataSource, a ``ParquetPoints``, a Parquet
    file path, or a ``(path_or_ParquetPoints, x_col, y_col)`` tuple. Returns
    ``(line_renderer, curve_controller)`` (``curve_controller`` is ``None`` below threshold).
    """
    parquet = _resolve_parquet_source(source, x, y)
    if parquet is not None:
        pts, x_col, y_col = parquet
        backend_source = ParquetCurveSource(pts, x_col, y_col, aliases={x: x_col, y: y_col})
        use_server = True
    else:
        raw = source.data if isinstance(source, ColumnDataSource) else source
        cols = {k: np.asarray(raw[k]) for k in (raw.keys() if isinstance(raw, Mapping) else raw.columns)}
        backend_source = CurveDataSource(cols, x, y)
        use_server = server_threshold is not None and backend_source.rows > server_threshold

    if not use_server:
        cds = source if isinstance(source, ColumnDataSource) else ColumnDataSource(backend_source.columns)
        line = plot.line(x=x, y=y, source=cds, **line_kwargs)
        return line, None

    x0, x1, y0, y1 = backend_source.extent
    if isinstance(plot.x_range, DataRange1d):
        plot.x_range = Range1d(x0, x1)
    if isinstance(plot.y_range, DataRange1d):
        pad = 0.05 * (y1 - y0) if y1 > y0 else 0.5
        plot.y_range = Range1d(y0 - pad, y1 + pad)

    init_n = n_out or getattr(plot, "width", None) or 800
    init_data = backend_source.downsample(
        x_range=None,
        n_out=init_n,
        algorithm=algorithm,
        minmax_ratio=minmax_ratio,
    )
    cds = ColumnDataSource(init_data)
    line = plot.line(x=x, y=y, source=cds, **line_kwargs)
    controller = DatashaderCurve(
        source=cds,
        server=True,
        algorithm=algorithm,
        n_out=n_out,
        minmax_ratio=minmax_ratio,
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
    return line, controller
