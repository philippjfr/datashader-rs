"""Progressive start: draw large data from server aggregates at once, then hand over to the browser.

:class:`ProgressiveStart` puts a :class:`~datashader_bokeh.DatashaderRenderer` in server mode, so
the first frame only waits for one aggregate. When the browser's capability report arrives it asks
:func:`~datashader_bokeh.resolver.resolve_for` where the plot should aggregate; if the answer is the
client, it streams the points into the renderer's source in the background, one chunk in flight at a
time, and switches the renderer to client mode once the browser holds every row. The last server
frame stays on screen until the first client frame replaces it, and both come from the same
quantized columns, so the switch does not change a pixel.

Works in a Bokeh server session (the browser acknowledges each chunk through ``received_rows``).
"""

from __future__ import annotations

import logging
import math

import numpy as np

from .renderer import categorical_codes
from .resolver import DEFAULT_LIMITS, client_budget, resolve_for

log = logging.getLogger(__name__)

#: Bounds of the default chunk size; the default is a sixteenth of the rows within them.
MIN_CHUNK_ROWS = 100_000
MAX_CHUNK_ROWS = 2_000_000
#: Largest float32 rounding error of a coordinate, as a fraction of its span, before it stays float64.
COORDINATE_TOLERANCE = 2.0**-20


def quantize(renderer, data):
    """The columns ``renderer`` needs from ``data``, as the browser stores them.

    Values become float32 (datashader-js aggregates float32 values), coordinates too unless that
    loses precision the browser's float32 offsets keep (see ``_coordinates``), category labels
    become int8 codes (int16 above 127 categories). Returns ``(columns, names)`` with ``names``
    the category names in code order, or None.
    """
    columns = {}
    for name in (renderer.x, renderer.y):
        if name not in columns:
            columns[name] = _coordinates(data[name])
    if renderer.values is not None and renderer.values not in columns:
        columns[renderer.values] = np.ascontiguousarray(np.asarray(data[renderer.values]), dtype=np.float32)
    names = renderer.categories
    if renderer.category is not None:
        codes, names = categorical_codes(data[renderer.category], renderer.categories)
        codes = np.asarray(codes)
        ncat = len(names) if names is not None else int(codes.max(initial=-1)) + 1
        columns[renderer.category] = codes.astype(np.int8 if ncat <= 127 else np.int16, copy=False)
    n = len(columns[renderer.x])
    for name, col in columns.items():
        if len(col) != n:
            raise ValueError(f"column {name!r} has {len(col)} rows, expected {n}")
    return columns, names


def _coordinates(col):
    """A coordinate column as float32, or float64 when float32 would move points visibly.

    The browser keeps float64 coordinates as float32 offsets from the data minimum, which holds
    precision far from zero; rounding the absolute values to float32 first does not (a day of
    epoch milliseconds keeps only a few hundred distinct values). Float32 is kept while it moves
    no point by more than ``COORDINATE_TOLERANCE`` of the column's span.
    """
    if getattr(col, "dtype", None) == np.float32:
        # Nothing to lose; returned as is, so large columns are not copied.
        return np.ascontiguousarray(col)
    col = np.asarray(col, dtype=np.float64)
    f32 = col.astype(np.float32)
    finite = np.isfinite(col)
    if finite.any():
        span = float(col[finite].max() - col[finite].min())
        error = float(np.abs(f32[finite].astype(np.float64) - col[finite]).max())
        if error > span * COORDINATE_TOLERANCE:
            return np.ascontiguousarray(col)
    return f32


def _finite_range(col, *, dtype=None):
    if not len(col):
        return None
    with np.errstate(invalid="ignore"):
        if dtype is None:
            lo, hi = float(np.fmin.reduce(col)), float(np.fmax.reduce(col))
        else:
            lo = float(np.fmin.reduce(col, initial=np.inf, dtype=dtype))
            hi = float(np.fmax.reduce(col, initial=-np.inf, dtype=dtype))
    if np.isfinite(lo) and np.isfinite(hi):
        return (lo, hi)
    # Infinite values (or none at all): only now pay for a filtered copy.
    finite = col[np.isfinite(col)]
    return (float(finite.min()), float(finite.max())) if len(finite) else None


def _service(renderer, columns, names, origin):
    """A ``datashader_rs.AggregationService`` over ``columns``, the quantized columns, binning with
    the browser's float32 rule from ``origin`` so that its aggregates equal the browser's."""
    try:
        from datashader_rs.server import AggregationService
    except ImportError as e:
        raise ImportError(
            "aggregating on the server needs datashader_rs; install datashader-rs or pass aggregate="
        ) from e
    extra = {}
    if renderer.values is not None:
        extra[renderer.values] = columns[renderer.values]
    if renderer.category is not None:
        import pandas as pd

        codes = columns[renderer.category]
        cats = names if names is not None else [str(i) for i in range(int(codes.max(initial=-1)) + 1)]
        # The int8 or int16 codes as they are: the service makes its own int32 copy.
        extra[renderer.category] = pd.Categorical.from_codes(codes, categories=cats)
    return AggregationService(columns[renderer.x], columns[renderer.y], extra, value_dtype="float32", origin=origin)


def _init_origin(renderer, xr, yr):
    """Initialise ``renderer.origin`` and ``renderer.data_bounds`` from finite coordinate spans."""
    if renderer.origin is not None:
        origin = tuple(renderer.origin)
    else:
        origin = None if xr is None or yr is None else (xr[0], yr[0])
        renderer.origin = origin
    if renderer.data_bounds is None and xr is not None and yr is not None:
        renderer.data_bounds = (*xr, *yr)
    return origin


def extra_bytes_per_row(renderer, columns, limits=DEFAULT_LIMITS) -> int:
    """Bytes per row ``columns`` take beyond what the resolver assumes for the renderer's reduction."""
    assumed = client_budget(None, renderer.agg, limits=limits).transfer_bytes_per_row
    sent = sum(col.dtype.itemsize for col in columns.values())
    return max(sent - assumed, 0)


class ProgressiveStart:
    """Serve ``data`` through ``renderer`` from server aggregates first, then from the browser.

    ``data`` maps column names to arrays (a dict or a DataFrame) and must hold the renderer's
    ``x``, ``y``, ``values`` and ``category`` columns; the browser receives exactly those.

    ``aggregate(columns, request)`` answers an aggregate request (see
    :meth:`DatashaderRenderer.on_aggregate_request`) from ``columns``, the quantized columns the
    browser will receive; aggregating those rather than the original data is what makes the
    switch invisible. The request also carries ``origin``, the renderer's ``origin`` (set to the
    smallest finite x and y of those columns when it is None): the browser stores coordinates as
    float32 offsets from it. It defaults to a ``datashader_rs.AggregationService`` that bins from
    the same origin with the browser's float32 rule.

    ``aggregation``, ``client_rows_allowed`` and ``limits`` go to the resolver, with the bytes of
    the columns beyond what it assumes for the reduction (``extra_bytes_per_row``); with
    ``client_rows_allowed=False`` no row ever leaves the server.
    ``chunk_rows`` is the number of rows per stream message (default: a sixteenth of the rows,
    between ``MIN_CHUNK_ROWS`` and ``MAX_CHUNK_ROWS``).

    ``state`` goes from 'server' (waiting for the capability report), to 'streaming', to
    'client'; it stays 'server' when the resolver keeps aggregation on the server, and
    ``decision`` holds the resolver's answer.
    """

    def __init__(
        self,
        renderer,
        data,
        *,
        aggregate=None,
        chunk_rows: int | None = None,
        aggregation: str = "auto",
        client_rows_allowed: bool = True,
        limits=DEFAULT_LIMITS,
    ):
        self.renderer = renderer
        self.columns, names = quantize(renderer, data)
        if renderer.category is not None:
            renderer.categories = names
        self.rows = len(self.columns[renderer.x])
        if chunk_rows is None:
            chunk_rows = min(max(math.ceil(self.rows / 16), MIN_CHUNK_ROWS), MAX_CHUNK_ROWS)
        if chunk_rows < 1:
            raise ValueError(f"chunk_rows must be positive, got {chunk_rows}")
        self.chunk_rows = int(chunk_rows)
        self.aggregation = aggregation
        self.client_rows_allowed = client_rows_allowed
        self.limits = limits
        self.decision = None
        self.state = "server"
        self.sent = 0
        xr, yr = _finite_range(self.columns[renderer.x]), _finite_range(self.columns[renderer.y])
        self.origin = _init_origin(renderer, xr, yr)
        if not aggregate:
            service = _service(renderer, self.columns, names, self.origin)
            aggregate = lambda cols, request: service.handle(request)  # noqa: E731
        self._aggregate = aggregate
        renderer.source.data = {k: v[:0] for k, v in self.columns.items()}
        renderer.aggregation = "server"
        renderer.on_aggregate_request(self._answer)
        self._watchers = {
            "capabilities": lambda attr, old, new: self._decide(),
            "received_rows": lambda attr, old, new: self._received(new),
        }
        for attr, callback in self._watchers.items():
            renderer.on_change(attr, callback)
        if renderer.capabilities is not None:
            self._decide()

    def close(self):
        """Stops answering and streaming for the renderer, so another ``ProgressiveStart`` can take it over.

        The renderer keeps its source, mode and last aggregate; ``state`` becomes 'closed'.
        """
        if self.state == "closed":
            return
        for attr, callback in self._watchers.items():
            self.renderer.remove_on_change(attr, callback)
        if self.renderer._aggregate_callback == self._answer:
            self.renderer._aggregate_callback = None
        self.state = "closed"

    def _answer(self, request):
        return self._aggregate(self.columns, {**request, "origin": self.origin})

    @property
    def extra_bytes_per_row(self) -> int:
        """Bytes per row the browser receives beyond what the resolver assumes for the reduction."""
        return extra_bytes_per_row(self.renderer, self.columns, self.limits)

    def _decide(self):
        if self.state != "server":
            return
        self.decision = resolve_for(
            self.renderer,
            self.rows,
            aggregation=self.aggregation,
            client_rows_allowed=self.client_rows_allowed,
            extra_bytes_per_row=self.extra_bytes_per_row,
            limits=self.limits,
        )
        log.debug("ProgressiveStart: %s (%s)", self.decision.mode, self.decision.detail)
        if self.decision.client:
            self.state = "streaming"
            self._send()

    def _received(self, rows):
        # Only the acknowledgement of the chunk in flight moves things on.
        if self.state != "streaming" or rows != self.sent:
            return
        if self.sent < self.rows:
            self._send()
        else:
            self.state = "client"
            self.renderer.aggregation = "client"

    def _send(self):
        start, end = self.sent, min(self.sent + self.chunk_rows, self.rows)
        self.sent = end
        if end == start:
            # No rows at all: switch once the browser has acknowledged the empty source.
            self._received(self.renderer.received_rows)
            return
        chunk = {k: v[start:end] for k, v in self.columns.items()}
        if start == 0:
            # Bokeh serializes the reset in __init__ only after the callback, by which time a stream
            # has extended its columns, so a stream in the same callback (a successor started on a
            # renderer that already has capabilities) would reach the browser twice.
            self.renderer.source.data = chunk
        else:
            self.renderer.source.stream(chunk)
