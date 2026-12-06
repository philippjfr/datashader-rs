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

The browser's rows are a subset of the dataset, so their positions are not the dataset's rows:
selections and row hovers keep going to the server (``on_selection_request``,
``on_hover_request``) while the renderer is in server mode, and give the same bitmask over the
whole dataset. When a box holds every row, the renderer switches to client mode instead.

Works in a Bokeh server session.
"""

from __future__ import annotations

import logging

import numpy as np

from .progressive import _finite_range, _service, extra_bytes_per_row, quantize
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


def _covers(box, bounds):
    (x0, x1), (y0, y1) = box
    bx0, bx1, by0, by1 = bounds
    return x0 <= bx0 and bx1 <= x1 and y0 <= by0 and by1 <= y1


class ViewportHybrid:
    """Aggregate ``data`` on the server for wide views and in the browser for small ones.

    ``data`` maps column names to arrays (a dict or a DataFrame) and must hold the renderer's
    ``x``, ``y``, ``values`` and ``category`` columns. They are quantized as for a progressive
    start (:func:`datashader_bokeh.progressive.quantize`), and both the server's aggregates and
    the rows sent to the browser come from the quantized columns.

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
    browser has already left (see :meth:`DatashaderRenderer.on_aggregate_request`).

    With ``preview_frames`` (and the built-in service) each request is first answered from the
    service's aggregate pyramid (``AggregationService.preview``), built in the background at
    start: an exact aggregate on a grid at most twice as coarse as the view, sent at once, which
    the exact aggregate replaces when it is done. Views with fewer than ``preview_min_rows`` rows
    are cheap to aggregate exactly and get no preview.

    ``region`` is the box the browser holds, or None; ``shipped`` counts the boxes sent and
    ``shipped_rows`` their rows.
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
        client_rows_allowed: bool = True,
        serve_rows: bool | None = None,
        limits=DEFAULT_LIMITS,
        background: bool = False,
        preview_frames: bool = True,
        preview_min_rows: int = 1_000_000,
    ):
        if not 0 < min_margin <= max_margin:
            raise ValueError(f"margins must satisfy 0 < min_margin <= max_margin, got {min_margin} and {max_margin}")
        if not 0 < box_fraction <= 1:
            raise ValueError(f"box_fraction must be in (0, 1], got {box_fraction}")
        if budget is not None and budget < 0:
            raise ValueError(f"budget must be non-negative, got {budget}")
        self.renderer = renderer
        self.columns, names = quantize(renderer, data)
        if renderer.category is not None:
            renderer.categories = names
        self.rows = len(self.columns[renderer.x])
        self.budget = budget
        self.min_margin = float(min_margin)
        self.max_margin = float(max_margin)
        self.box_fraction = float(box_fraction)
        self.client_rows_allowed = client_rows_allowed
        self.limits = limits
        self.region = None
        self.shipped = 0
        self.shipped_rows = 0
        self._pending = None

        xr = yr = None
        if renderer.origin is None or renderer.data_bounds is None:
            xr, yr = _finite_range(self.columns[renderer.x]), _finite_range(self.columns[renderer.y])
        if renderer.origin is not None:
            self.origin = tuple(renderer.origin)
        else:
            # Every region's rows are uploaded from this origin, so the server bins them alike.
            self.origin = None if xr is None or yr is None else (xr[0], yr[0])
            renderer.origin = self.origin
        if renderer.data_bounds is None and xr is not None and yr is not None:
            renderer.data_bounds = (*xr, *yr)

        service = None
        if aggregate is None or index is None:
            service = _service(renderer, self.columns, names, self.origin)
        self._aggregate = aggregate or (lambda cols, request: service.handle(request))
        self.index = index if index is not None else service.index
        renderer.source.data = {k: v[:0] for k, v in self.columns.items()}
        renderer.resident_region = None
        renderer.aggregation = "server"
        self.service = service
        preview = None
        if preview_frames and aggregate is None and service is not None:
            preview = lambda request: service.preview(  # noqa: E731
                {**request, "origin": self.origin}, min_rows=preview_min_rows
            )
            column = renderer.category if renderer.agg == "count_cat" else renderer.values
            service._build_in_background(renderer.agg, column)
        renderer.on_aggregate_request(self._answer, background=background, preview=preview)
        # The rows follow the aggregate that answers the same request.
        renderer.on_aggregate_answered(lambda request: self._ship())
        if serve_rows is None:
            serve_rows = service is not None and index is None
        if serve_rows and service is not None:
            renderer.on_selection_request(service.select)
            renderer.on_hover_request(service.nearest_rows)

    @property
    def max_rows(self) -> int:
        """Rows the browser may receive at once: ``budget``, or the resolver's budget."""
        if self.budget is not None:
            return int(self.budget)
        r = self.renderer
        extra = extra_bytes_per_row(r, self.columns, self.limits)
        return client_budget(
            r.client_capabilities,
            r.agg,
            extra_bytes_per_row=extra,
            limits=self.limits,
            measured=r.measured_bandwidth,
        ).max_rows

    def box_for(self, x_range, y_range):
        """The box to send for a view and its row count, or None when no box with a margin fits."""
        if not self.client_rows_allowed:
            return None
        limit = self.max_rows
        # A dataset within the budget may grow to all of it, which ends the requests for good.
        target = limit if self.rows <= limit else max(int(limit * self.box_fraction), 1)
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
        self._pending = None
        found = None
        if not self._holds(request["x_range"], request["y_range"]):
            found = self.box_for(request["x_range"], request["y_range"])
        if found is not None:
            box, n = found
            rows = _box_rows(self.index, box, self.rows)
            if len(rows) != n:
                raise RuntimeError(f"the index counted {n} rows in {box} but selected {len(rows)}")
            self._pending = (box, {k: v[rows] for k, v in self.columns.items()})
            log.debug("ViewportHybrid: sending %d rows in %s", n, box)
        return self._aggregate(self.columns, {**request, "origin": self.origin})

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
        if pending is None:
            return
        box, subset = pending
        r = self.renderer
        n = len(subset[r.x])
        self.shipped += 1
        self.shipped_rows += n
        if n == self.rows:
            # Every row fits: the browser's positions are the dataset's, so selections and hovers
            # can run there too.
            self.region = None
            r.source.data = subset
            r.resident_region = None
            r.aggregation = "client"
            return
        # Cleared first: the old box must never be drawn from the new rows, or the new box from
        # the old ones.
        r.resident_region = None
        r.source.data = subset
        self.region = (box[0][0], box[0][1], box[1][0], box[1][1])
        r.resident_region = self.region
