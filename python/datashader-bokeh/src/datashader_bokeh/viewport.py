"""Viewport hybrid: server aggregates for wide views, the browser for views it holds the points of.

:class:`ViewportHybrid` keeps a :class:`~datashader_bokeh.DatashaderRenderer` in server mode
over a dataset too large to send. On every aggregate request it counts the points in the
requested view widened by a margin with the dataset's spatial index, growing the margin while the
box stays within a share of the browser's row budget; while even the smallest margin holds more
than the budget it answers with the server's aggregate, as plain server mode does. Once a view
holds few enough points, it still answers that request with an aggregate, so the frame arrives at
once, and then sends the points of the largest box that fits and the box itself as the renderer's
``resident_region``. A box is always wider than the view, so the next pan stays inside it. Pans
and zooms that stay inside the box are aggregated in the browser without a round trip; leaving it
sends the next aggregate request, which ships a new box or goes back to server aggregates.

In a Bokeh server session a box goes out in chunks, one in flight at a time (the browser
acknowledges them through ``received_rows``), so aggregates for the views the user moves on to
are not queued behind one large message. The browser uploads each chunk as it arrives and keeps
drawing server frames until ``resident_region`` is set, after the last chunk. While the user zooms
in towards a view that would get a box, the box for the view one zoom step ahead is shipped
before it is asked for; a newer request that ships another box, or moves away, stops it.

The browser's rows are a subset of the dataset, so their positions are not the dataset's rows:
selections and row hovers keep going to the server (``on_selection_request``,
``on_hover_request``) while the renderer is in server mode, and give the same bitmask over the
whole dataset. When a box holds every row, the renderer switches to client mode instead.

Works in a Bokeh server session.
"""

from __future__ import annotations

import logging
import os

import numpy as np

from .progressive import _finite_range, _init_origin, _service, extra_bytes_per_row, quantize
from .resolver import DEFAULT_LIMITS, client_budget

log = logging.getLogger(__name__)

#: Smallest share of the view's width and height added on each side of a shipped box: a box
#: barely wider than the view is left by the next pan, so a view without it stays on the server.
DEFAULT_MIN_MARGIN = 0.25
#: Largest margin tried; each try doubles the last.
DEFAULT_MAX_MARGIN = 16.0
#: Share of the row budget a box grows to, so that one box stays quick to send and the next one
#: can follow while the user pans.
DEFAULT_BOX_FRACTION = 0.25
#: Longest a box may take to send at the browser's bandwidth: a pan that leaves a box waits
#: for the next one before it is drawn locally.
DEFAULT_BOX_SECONDS = 1.0
#: Seconds of transfer per chunk of a streamed box: an aggregate answered while a box streams
#: waits for at most about this long behind it.
CHUNK_SECONDS = 0.1
#: Longest chunks wait for a request's answer before they go anyway.
HOLD_TIMEOUT_MS = 2000
#: Rows per chunk when the bandwidth is not known, and the bounds of the chunk size.
DEFAULT_CHUNK_ROWS = 262_144
MIN_CHUNK_ROWS = 16_384
#: Chunks sent before the browser acknowledges the first of them, so the link is not idle
#: while an acknowledgement travels back.
CHUNKS_IN_FLIGHT = 2
#: How far ahead a box is prefetched while zooming in: for the view this many times narrower.
DEFAULT_PREFETCH_ZOOM = 2.0
#: A request this much narrower than the last one counts as zooming in.
ZOOM_IN = 0.95


def _rows(words, n):
    """Sorted row numbers of the bits set in a uint64 bitmask over ``n`` rows."""
    try:
        from datashader_rs import Selection
    except ImportError:
        bits = np.unpackbits(np.asarray(words, dtype=np.uint64).view(np.uint8), bitorder="little")[:n]
        return np.flatnonzero(bits)
    return np.asarray(Selection.from_words(n, np.ascontiguousarray(words, dtype=np.uint64)).to_indices())


def _box_rows(index, box, n):
    """Sorted rows of the points in a box."""
    if hasattr(index, "cover_box"):
        # A HilbertIndex: the rows come from a few contiguous ranges, already sorted, with no
        # bitmask over every row to clear and scan.
        return np.asarray(index.rows_box(*box))
    return _rows(index.select_box(*box), n)


def _widen(r, margin):
    lo, hi = min(r), max(r)
    pad = (hi - lo) * margin
    return (lo - pad, hi + pad)


def _margins(lo, hi):
    m = lo
    while m < hi:
        yield m
        m *= 2
    yield hi


def _span(r):
    return max(r) - min(r)


def _anchor(prev, cur):
    """The point a zoom from range ``prev`` to ``cur`` keeps fixed, clamped into ``cur``.

    Wheel zooms keep the point under the cursor, so the next step zooms about it too. The centre
    of ``cur`` when the spans are equal (a pan).
    """
    p0, p1 = min(prev), max(prev)
    c0, c1 = min(cur), max(cur)
    shrink = (p1 - p0) - (c1 - c0)
    if shrink <= 0:
        return (c0 + c1) / 2
    f = (c0 * (p1 - p0) - p0 * (c1 - c0)) / shrink
    return min(max(f, c0), c1)


def _zoom(r, anchor, factor):
    lo, hi = min(r), max(r)
    return (anchor + (lo - anchor) / factor, anchor + (hi - anchor) / factor)


def _covers(box, bounds):
    (x0, x1), (y0, y1) = box
    bx0, bx1, by0, by1 = bounds
    return x0 <= bx0 and bx1 <= x1 and y0 <= by0 and by1 <= y1


def _parquet_points(data, projected=False):
    """``data`` as a ``datashader_rs.ParquetPoints``-compatible reader when it is one or the path
    of a Parquet file, else None. ``projected=True`` reads GeoParquet points in Web Mercator
    metres as cartesian coordinates, for the hybrid, which bins float32 offsets from an origin."""
    try:
        from datashader_rs.geoarrow import GeoParquetFile
        from datashader_rs.geoparquet import GeoParquetPoints, is_geoparquet
    except ImportError:
        GeoParquetFile = GeoParquetPoints = None
    if GeoParquetFile is not None:
        if isinstance(data, GeoParquetFile) or (
            projected and isinstance(data, (str, os.PathLike)) and is_geoparquet(data)
        ):
            return GeoParquetPoints(data, projected=projected)
        if projected and isinstance(data, GeoParquetPoints) and data.coordinates != "cartesian":
            return GeoParquetPoints(data.file, projected=True)
    if isinstance(data, (str, os.PathLike)):
        from datashader_rs import read_parquet

        return read_parquet(data)
    if (
        callable(getattr(data, "read", None))
        and callable(getattr(data, "take", None))
        and isinstance(getattr(data, "x_name", None), str)
        and isinstance(getattr(data, "y_name", None), str)
        and hasattr(data, "row_groups")
        and hasattr(data, "bounds")
    ):
        return data
    return None


def _parquet_column(points, name, dtype=None):
    from datashader_rs.parquet import ParquetColumn

    if name not in points.names:
        raise ValueError(f"no column {name!r} in {getattr(points, 'path', points)}")
    return ParquetColumn(points, name, dtype)


def _parquet_columns(renderer, points, aliases):
    """The renderer's columns of a Parquet file, read a box at a time, as ``quantize`` makes them.

    ``aliases`` maps the renderer's column names to the file's. Coordinates keep their type;
    values become float32, category codes int8 (int16 above 127 categories), with the file's
    categories.
    """
    file = lambda name: aliases.get(name, name)  # noqa: E731
    if (file(renderer.x), file(renderer.y)) != (points.x_name, points.y_name):
        raise ValueError(
            f"the renderer's x and y must be the file's coordinates {points.x_name!r} and {points.y_name!r}"
        )
    columns = {name: _parquet_column(points, file(name)) for name in (renderer.x, renderer.y)}
    if renderer.values is not None and renderer.values not in columns:
        columns[renderer.values] = _parquet_column(points, file(renderer.values), np.float32)
    names = renderer.categories
    if renderer.category is not None:
        category = file(renderer.category)
        if points.dtype(category) != "dictionary":
            raise ValueError(f"category column {category!r} is not categorical in {getattr(points, 'path', points)}")
        names = points.categories(category)
        if renderer.categories is not None and list(renderer.categories) != names:
            raise ValueError(f"the renderer's categories differ from the file's {names}")
        columns[renderer.category] = _parquet_column(points, category, np.int8 if len(names) <= 127 else np.int16)
    return columns, names


class ViewportHybrid:
    """Aggregate ``data`` on the server for wide views and in the browser for small ones.

    ``data`` maps column names to arrays (a dict or a DataFrame) and must hold the renderer's
    ``x``, ``y``, ``values`` and ``category`` columns. They are quantized as for a progressive
    start (:func:`datashader_bokeh.progressive.quantize`), and both the server's aggregates and
    the rows sent to the browser come from the quantized columns.

    ``data`` can also be a Parquet file written by ``datashader_rs.write_parquet`` (its path or a
    ``datashader_rs.ParquetPoints``), for datasets larger than memory: aggregates come from
    ``AggregationService.from_parquet``, which reads only the row groups a view meets, boxes read
    their rows from the file, and ``row_column``, selections and hovers give each point's row in
    the data the file was written from. The renderer's ``x`` and ``y`` must be the file's
    coordinate columns; ``aliases`` maps the renderer's column names to the file's where they
    differ.

    ``budget`` is the most rows sent to the browser at once; by default the resolver's
    :func:`~datashader_bokeh.resolver.client_budget` for the browser's capability report (and its
    default for an unknown browser until the report arrives), planned with the throughput the
    browser reports receiving. The shipped box is the view widened on each side by a share of its
    width and height, from ``min_margin`` doubling up to ``max_margin``: the widest that holds at
    most ``box_fraction`` of the budget (all of it when the whole dataset fits), or
    ``min_margin`` when only that fits the whole budget.
    When not even ``min_margin`` fits, the view stays on server aggregates; a box no wider than
    the view is never sent. ``client_rows_allowed=False`` never sends rows, which is plain server
    mode.

    ``aggregate(columns, request)`` and ``index`` default to a ``datashader_rs``
    ``AggregationService`` over the quantized columns and its ``SpatialIndex``; ``index`` needs
    ``count_box(x_range, y_range, limit)`` and ``select_box(x_range, y_range)`` (a uint64
    bitmask); a ``HilbertIndex`` (columns in Hilbert order, ``spatial_index="hilbert"`` on the
    service) gives each box's rows as a few contiguous ranges. The service also answers
    selection and hover requests when ``serve_rows`` is true
    (the default when it is the built-in one). Requests carry ``origin``, the renderer's
    ``origin`` (the smallest finite x and y when it is None): the browser stores every region's
    rows as float32 offsets from it, and the service bins from it with the browser's rule.

    ``background=True`` answers requests on a worker thread and drops answers to views the
    browser has already left (see :meth:`DatashaderRenderer.on_aggregate_request`). ``unlocked``,
    such as Panel's ``panel.io.document.unlocked``, is passed on to it, so that under
    ``panel serve`` large frames are written without holding Bokeh's document lock.

    With ``preview_frames`` (and the built-in service) each request is first answered from the
    service's aggregate pyramid (``AggregationService.preview``), built in the background at
    start: an exact aggregate on a grid at most twice as coarse as the view, sent at once, which
    the exact aggregate replaces when it is done. Views with fewer than ``preview_min_rows`` rows
    are cheap to aggregate exactly and get no preview.

    In a Bokeh server session a box is streamed ``chunk_rows`` rows at a time, at most two chunks
    ahead of the browser's acknowledgements, and ``resident_region`` is set after the last one.
    Outside a session the box is sent at once. ``prefetch_zoom`` (None to turn it off) ships the
    box for the view that many times narrower, about the point the last two requests zoomed
    about, while requests keep narrowing and their own views are still too wide for a box.

    ``extra_columns`` names further columns of ``data`` sent unchanged with every box, such as the
    codes a :class:`~datashader_bokeh.DatashaderLabels` reads. ``row_column`` names a column added
    to every box with each row's position in ``data`` (int32, made for each box rather than kept
    for every row), set as the renderer's ``row_column``, so markers drawn from a box report and
    show the dataset's rows.

    :meth:`serve_labels` answers a :class:`~datashader_bokeh.DatashaderLabels`' requests for the
    anchors of views the browser does not hold, from the service.

    :meth:`close` stops answering for the renderer and its labels and stops a box on its way.

    ``region`` is the box the browser holds or is being sent, or None; ``shipped`` counts the
    boxes sent (``prefetched`` of them before their view was asked for), ``shipped_rows`` their
    rows, ``cancelled`` the boxes stopped part way and ``chunks`` the messages sent.
    """

    def __init__(
        self,
        renderer,
        data,
        *,
        aggregate=None,
        index=None,
        budget: int | None = None,
        min_margin: float = DEFAULT_MIN_MARGIN,
        max_margin: float = DEFAULT_MAX_MARGIN,
        box_fraction: float = DEFAULT_BOX_FRACTION,
        box_seconds: float | None = DEFAULT_BOX_SECONDS,
        chunk_rows: int | None = None,
        prefetch_zoom: float | None = DEFAULT_PREFETCH_ZOOM,
        client_rows_allowed: bool = True,
        serve_rows: bool | None = None,
        limits=DEFAULT_LIMITS,
        background: bool = False,
        unlocked=None,
        preview_frames: bool = True,
        preview_min_rows: int = 1_000_000,
        extra_columns=(),
        row_column: str | None = None,
        aliases=None,
    ):
        if not 0 < min_margin <= max_margin:
            raise ValueError(f"margins must satisfy 0 < min_margin <= max_margin, got {min_margin} and {max_margin}")
        if not 0 < box_fraction <= 1:
            raise ValueError(f"box_fraction must be in (0, 1], got {box_fraction}")
        if chunk_rows is not None and chunk_rows < 1:
            raise ValueError(f"chunk_rows must be positive, got {chunk_rows}")
        if box_seconds is not None and not box_seconds > 0:
            raise ValueError(f"box_seconds must be positive or None, got {box_seconds}")
        if prefetch_zoom is not None and not prefetch_zoom > 1:
            raise ValueError(f"prefetch_zoom must be above 1 or None, got {prefetch_zoom}")
        if budget is not None and budget < 0:
            raise ValueError(f"budget must be non-negative, got {budget}")
        self.renderer = renderer
        self.points = _parquet_points(data, projected=True)
        self.aliases = dict(aliases or {})
        if self.aliases and self.points is None:
            raise ValueError("aliases name the columns of a Parquet file")
        if self.points is not None:
            self.columns, names = _parquet_columns(renderer, self.points, self.aliases)
        else:
            self.columns, names = quantize(renderer, data)
        if renderer.category is not None:
            renderer.categories = names
        self.rows = len(self.columns[renderer.x])
        for name in extra_columns:
            if name not in self.columns:
                if self.points is not None:
                    col = _parquet_column(self.points, self.aliases.get(name, name))
                else:
                    col = np.asarray(data[name])
                if len(col) != self.rows:
                    raise ValueError(f"column {name!r} has {len(col)} rows, expected {self.rows}")
                self.columns[name] = col
        if row_column is not None:
            if self.rows >= 2**31:
                raise ValueError(f"row_column needs fewer than 2**31 rows, got {self.rows}")
            if row_column in self.columns:
                raise ValueError(f"row_column {row_column!r} is already a column of the data")
        self.row_column = row_column
        renderer.row_column = row_column
        self.closed = False
        self.background = background
        self.labels = None
        self.budget = budget
        self.min_margin = float(min_margin)
        self.max_margin = float(max_margin)
        self.box_fraction = float(box_fraction)
        self.box_seconds = None if box_seconds is None else float(box_seconds)
        self._chunk_rows = None if chunk_rows is None else int(chunk_rows)
        self.prefetch_zoom = None if prefetch_zoom is None else float(prefetch_zoom)
        self.client_rows_allowed = client_rows_allowed
        self.limits = limits
        self.region = None
        self.shipped = 0
        self.shipped_rows = 0
        self.prefetched = 0
        self.cancelled = 0
        self.chunks = 0
        self._pending = None
        self._last_view = None
        # The box being streamed: its region, rows and the rows sent so far.
        self._stream = None

        xr = yr = None
        if self.points is not None:
            extent = self.points.extent
            if extent is not None:
                xr, yr = extent[:2], extent[2:]
        elif renderer.origin is None or renderer.data_bounds is None:
            xr, yr = _finite_range(self.columns[renderer.x]), _finite_range(self.columns[renderer.y])
        # Every region's rows are uploaded from this origin, so the server bins them alike.
        self.origin = _init_origin(renderer, xr, yr)

        service = None
        if aggregate is None or index is None:
            if self.points is not None:
                from datashader_rs.server import AggregationService

                service = AggregationService.from_parquet(
                    self.points, origin=self.origin, value_dtype="float32", aliases=self.aliases
                )
            else:
                service = _service(renderer, self.columns, names, self.origin)
        self._aggregate = aggregate or (lambda cols, request: service.handle(request))
        self.index = index if index is not None else service.index
        renderer.source.data = self._subset(np.arange(0))
        renderer.resident_region = None
        renderer.aggregation = "server"
        self.service = service
        preview = None
        if preview_frames and aggregate is None and service is not None:
            preview = lambda request: service.preview(  # noqa: E731
                {**request, "origin": self.origin}, min_rows=preview_min_rows
            )
            service._build_in_background(renderer.agg, renderer._reduction_column)
        renderer.on_aggregate_request(self._answer, background=background, preview=preview, unlocked=unlocked)
        # The rows follow the aggregate that answers the same request.
        self._answered_callbacks = [lambda request: self._ship(), self._resume]
        self._watchers = {
            "received_rows": lambda attr, old, new: self._received(new),
            # Chunks wait while a request is answered, so its aggregate is not queued behind them.
            "aggregate_request": lambda attr, old, new: self._hold(new),
        }
        self._holding = None
        self._answered = -1
        for attr, callback in self._watchers.items():
            renderer.on_change(attr, callback)
        for callback in self._answered_callbacks:
            renderer.on_aggregate_answered(callback)
        if serve_rows is None:
            serve_rows = service is not None and index is None
        self._serves_rows = bool(serve_rows and service is not None)
        # Without tile support the browser is never told tiles are answered, and draws the view.
        if service is not None and getattr(service, "supports_tiles", True):
            renderer.on_tile_request(service)
        if self._serves_rows:
            renderer.on_selection_request(service.select)
            renderer.on_hover_request(service.nearest_rows, cells=service.cell_counts)

    def serve_labels(self, labels):
        """Answers the label requests of ``labels`` (over this renderer) from the service.

        Its ``by`` and ``fine_by`` columns, unless one is the renderer's ``category``, must be
        columns of ``data`` holding integer codes (as ``extra_columns``, so that boxes carry them
        too); ``categories`` and ``fine_categories`` name them. Labels served before stop being
        answered; labels served by another ViewportHybrid before get their last request answered
        again from this one's data.
        """
        if self.service is None:
            raise ValueError("serve_labels needs the built-in AggregationService")
        if labels.points is not self.renderer:
            raise ValueError("the labels must be over this ViewportHybrid's renderer")
        import pandas as pd

        r = self.renderer
        for column, names in ((labels.by, labels.categories), (labels.fine_by, labels.fine_categories)):
            if column is None or column == r.category:
                continue
            try:
                self.service.category_codes(column)
                continue
            except KeyError:
                pass
            if column not in self.columns:
                raise ValueError(f"label column {column!r} is not a column of the data")
            codes = np.asarray(self.columns[column]).astype(np.int32)
            ncat = max(int(codes.max(initial=-1)) + 1, len(names or ()))
            cats = list(names or ()) + [str(i) for i in range(len(names or ()), ncat)]
            self.service.add_columns({column: pd.Categorical.from_codes(codes, categories=cats)})
        if self.labels is labels and labels.server_labels:
            return
        if self.labels is not None and self.labels is not labels:
            self.labels.stop_serving()
        self.labels = labels
        labels.serve(self.service, background=self.background)
        labels.refresh()

    def close(self):
        """Stops answering the renderer's requests and sending it rows.

        The renderer keeps its source and last frame; a box on its way stops, and the worker
        thread of ``background=True`` is shut down once its answer in flight is done. Another
        ``ViewportHybrid`` (or client mode) can then take the renderer over.
        """
        if self.closed:
            return
        self.closed = True
        r = self.renderer
        for attr, callback in self._watchers.items():
            r.remove_on_change(attr, callback)
        answered = getattr(r, "_answered_callbacks", [])
        answered[:] = [c for c in answered if not any(c is mine for mine in self._answered_callbacks)]
        r._stop_aggregate_requests(self._answer)
        if self._serves_rows and getattr(r, "_selection_callback", None) == self.service.select:
            r._selection_callback = None
            r._hover_callback = None
            r._cells_callback = None
        if self.service is not None and getattr(r, "_tile_service", None) is self.service:
            r._tile_service = None
            r.tile_server = False
        self._stream = None
        self._pending = None
        self.region = None
        if self.labels is not None:
            self.labels.stop_serving()
            self.labels = None

    def _client_budget(self):
        r = self.renderer
        extra = extra_bytes_per_row(r, self._subset(np.arange(0)), self.limits)
        return client_budget(
            r.client_capabilities,
            r.agg,
            extra_bytes_per_row=extra,
            limits=self.limits,
            measured=r.measured_bandwidth,
        )

    def _rows_in(self, seconds):
        """Rows the browser receives in ``seconds`` at its bandwidth, or None when unknown."""
        b = self._client_budget()
        if b.mbps is None or b.transfer_bytes_per_row <= 0:
            return None
        return max(int(b.mbps * 1e6 / 8 * seconds / b.transfer_bytes_per_row), 1)

    @property
    def max_rows(self) -> int:
        """Rows the browser may receive at once: ``budget``, or the resolver's budget."""
        if self.budget is not None:
            return int(self.budget)
        return self._client_budget().max_rows

    @property
    def box_rows(self) -> int:
        """Most rows in one box: ``max_rows``, and no more than ``box_seconds`` of transfer."""
        limit = self.max_rows
        if self.box_seconds is not None:
            cap = self._rows_in(self.box_seconds)
            if cap is not None:
                limit = min(limit, cap)
        return limit

    @property
    def chunk_rows(self) -> int:
        """Rows per message of a streamed box: ``chunk_rows``, or about ``CHUNK_SECONDS`` of transfer."""
        if self._chunk_rows is not None:
            return self._chunk_rows
        rows = self._rows_in(CHUNK_SECONDS)
        if rows is None:
            return DEFAULT_CHUNK_ROWS
        return min(max(rows, MIN_CHUNK_ROWS), DEFAULT_CHUNK_ROWS)

    def box_for(self, x_range, y_range):
        """The box to send for a view and its row count, or None when no box with a margin fits."""
        if not self.client_rows_allowed:
            return None
        budget = self.max_rows
        limit = self.box_rows
        # A dataset within the budget may grow to all of it, which ends the requests for good.
        target = limit if self.rows <= limit else min(max(int(budget * self.box_fraction), 1), limit)
        bounds = self.renderer.data_bounds
        found = None
        for margin in _margins(self.min_margin, self.max_margin):
            box = (_widen(x_range, margin), _widen(y_range, margin))
            n = int(self.index.count_box(*box, limit=limit))
            if found is None and n <= limit:
                found = box, n
            elif n <= target:
                found = box, n
            if n > target or n == self.rows or (bounds is not None and _covers(box, bounds)):
                break
        return found

    def _answer(self, request):
        if self.closed:
            return None
        self._pending = None
        xr, yr = request["x_range"], request["y_range"]
        last, self._last_view = self._last_view, (xr, yr)
        narrowing = widening = False
        if last is not None:
            rx, ry = _span(xr) / _span(last[0]), _span(yr) / _span(last[1])
            narrowing, widening = rx < ZOOM_IN and ry < ZOOM_IN, rx > 1 / ZOOM_IN or ry > 1 / ZOOM_IN
        if not self._holds(xr, yr):
            found = None
            prefetch = False
            if not self._on_its_way(xr, yr):
                found = self.box_for(xr, yr)
                if found is None and narrowing:
                    found, prefetch = self._prefetch(last, xr, yr), True
            if found is not None:
                box, n = found
                rows = _box_rows(self.index, box, self.rows)
                if len(rows) != n:
                    raise RuntimeError(f"the index counted {n} rows in {box} but selected {len(rows)}")
                self._pending = (box, self._subset(rows), prefetch)
                log.debug("ViewportHybrid: sending %d rows in %s%s", n, box, " ahead" if prefetch else "")
            elif self._stream is not None and (widening or not self._on_its_way(xr, yr)):
                # Zooming out of the box on its way, or panning off it: it is not needed.
                self._pending = "cancel"
        return self._aggregate(self.columns, {**request, "origin": self.origin})

    def _subset(self, rows):
        """The columns of ``rows`` (sorted row numbers) as the browser gets them."""
        subset = {k: v[rows] for k, v in self.columns.items()}
        if self.row_column is not None:
            ids = rows if self.points is None else self.points.original_rows(rows)
            subset[self.row_column] = np.asarray(ids, dtype=np.int32)
        return subset

    def _on_its_way(self, x_range, y_range):
        """Whether a box still being sent holds the view's centre.

        The user is heading into it (a zoom step it was prefetched for, or a pan that has not
        left it yet): another box would only start the transfer again.
        """
        if self._stream is None:
            return False
        x0, x1, y0, y1 = self._stream["region"]
        cx, cy = (x_range[0] + x_range[1]) / 2, (y_range[0] + y_range[1]) / 2
        return x0 <= cx <= x1 and y0 <= cy <= y1

    def _prefetch(self, last, x_range, y_range):
        """The box for the view one zoom step ahead, or None."""
        if self.prefetch_zoom is None or not self.client_rows_allowed:
            return None
        (lx, ly), z = last, self.prefetch_zoom
        ahead = (_zoom(x_range, _anchor(lx, x_range), z), _zoom(y_range, _anchor(ly, y_range), z))
        if self._holds(*ahead):
            return None
        return self.box_for(*ahead)

    def _holds(self, x_range, y_range):
        """Whether the box the browser holds, or is being sent, covers the view.

        The browser asks for such a view while the box's rows are still on their way, or for
        the view at full resolution after a coarse frame (``server_pixel_ratio``); sending the
        same rows again would only make it drop and upload them again.
        """
        if self.region is None:
            return False
        x0, x1, y0, y1 = self.region
        return x0 <= min(x_range) and max(x_range) <= x1 and y0 <= min(y_range) and max(y_range) <= y1

    def _ship(self):
        pending, self._pending = self._pending, None
        if pending is None or self.closed:
            return
        r = self.renderer
        if pending == "cancel":
            if self._stream is not None:
                self._stream = None
                self.region = None
                self.cancelled += 1
            return
        box, subset, prefetch = pending
        n = len(subset[r.x])
        if self._stream is not None:
            self.cancelled += 1
        self._stream = None
        self.shipped += 1
        self.prefetched += prefetch
        self.shipped_rows += n
        if n == self.rows:
            # Every row fits: the browser's positions are the dataset's, so selections and hovers
            # can run there too.
            self.region = None
            r.incoming_rows = None
            r.source.data = subset
            r.resident_region = None
            r.aggregation = "client"
            self.chunks += 1
            return
        # Cleared first: the old box must never be drawn from the new rows, or the new box from
        # the old ones.
        r.resident_region = None
        self.region = (box[0][0], box[0][1], box[1][0], box[1][1])
        doc = r.document
        if doc is None or doc.session_context is None or n <= self.chunk_rows:
            r.incoming_rows = n
            r.source.data = subset
            r.resident_region = self.region
            self.chunks += 1
            return
        r.incoming_rows = n
        self._stream = {"region": self.region, "subset": subset, "rows": n, "sent": 0, "acked": 0}
        self._send()

    def _hold(self, request):
        r = self.renderer
        if request is None or r._checked_request(request) is None:
            return
        rid = request["id"]
        # Answered already (a synchronous answer runs before this watcher).
        if rid <= self._answered:
            return
        self._holding = rid
        doc = r.document
        if doc is not None and doc.session_context is not None:
            # An answer that never comes (the callback failed) must not stop the box for good.
            doc.add_timeout_callback(lambda: self._release(rid), HOLD_TIMEOUT_MS)

    def _resume(self, request):
        self._answered = max(self._answered, request["id"])
        self._release(self._answered)

    def _release(self, rid):
        # A newer request's answer also ends the hold of one dropped unanswered.
        if self._holding is not None and self._holding <= rid:
            self._holding = None
            if self._stream is not None:
                self._fill(self._stream)

    def _fill(self, s):
        # Until the first chunk is acknowledged nothing follows it: Bokeh would send a stream in
        # the same callback as the reset of the data that carries it twice.
        if self._holding is not None or (s["acked"] == 0 and s["sent"] > 0):
            return
        chunk = self.chunk_rows
        while s["sent"] < s["rows"] and s["sent"] - s["acked"] < CHUNKS_IN_FLIGHT * chunk:
            self._send()

    def _send(self):
        s = self._stream
        start, end = s["sent"], min(s["sent"] + self.chunk_rows, s["rows"])
        s["sent"] = end
        chunk = {k: v[start:end] for k, v in s["subset"].items()}
        self.chunks += 1
        if start == 0:
            self.renderer.source.data = chunk
        else:
            self.renderer.source.stream(chunk)

    def _received(self, rows):
        s = self._stream
        # Only an acknowledgement of this box's chunks moves things on.
        if s is None or rows is None or not s["acked"] < rows <= s["sent"]:
            return
        s["acked"] = rows
        if rows == s["rows"]:
            self._stream = None
            self.renderer.resident_region = s["region"]
            return
        self._fill(s)
