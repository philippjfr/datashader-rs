"""Range-dependent histograms on the same renderer and transport as points."""

from threading import Lock
from weakref import WeakValueDictionary

import numpy as np
from bokeh.models import (
    ColumnDataSource,
    DataRange1d,
    LogScale,
    LogTicker,
    LogTickFormatter,
    Range1d,
)

from ._unlocked import _panel_unlocked
from .hover import DatashaderHoverTool
from .renderer import MAX_CATEGORIES, MAX_REQUEST_PX, DatashaderRenderer, categorical_codes
from .viewport import _parquet_points

# Keep a single projection per process, only while a server callback uses it.
_projections = WeakValueDictionary()
_projection_lock = Lock()


_NEEDS_RS = "server-mode histograms need datashader-rs 0.2.0 or later (histogram_bins and ParquetPoints.file_id)"


def _require_rs(points=None):
    try:
        from datashader_rs import ParquetPoints, histogram_bins  # noqa: F401
    except ImportError as error:
        raise ImportError(_NEEDS_RS) from error
    if isinstance(points, ParquetPoints) and not hasattr(points, "file_id"):
        raise ImportError(_NEEDS_RS)


def _project(points, name, dtype):
    def read_column():
        values = points.read_offsets(name, np.arange(points.row_groups), origin=None)
        column = np.ascontiguousarray(values, dtype=dtype)
        if column is values:
            column = column.view()
        column.flags.writeable = False
        return column

    file_id = getattr(points, "file_id", None)
    if file_id is None:
        return read_column()
    key = (file_id, name, dtype)
    with _projection_lock:
        column = _projections.get(key)
        if column is None:
            column = read_column()
            _projections[key] = column
        return column


def _columns(source, x, category, weights, categories):
    # Project once, not once per wheel event. Parquet columns stay in Python.
    points = _parquet_points(source)
    if points is not None:
        _require_rs(points)
    if points is not None and category and categories is None:
        categories = points.categories(category)
    if isinstance(source, ColumnDataSource):
        source = source.data

    def read(name, dtype=None):
        if points is not None:
            return _project(points, name, dtype)
        return np.ascontiguousarray(source[name], dtype=dtype)

    data = {x: read(x)}
    if category:
        if points is not None:
            dtype = None if points.dtype(category) in ("float32", "float64") else np.int32
            labels = _project(points, category, dtype)
        else:
            labels = source[category]
        if np.asarray(labels).dtype.kind not in "iu" and not hasattr(labels, "codes") and not hasattr(labels, "cat"):
            # Keep missing labels out of the stacks instead of counting a "nan" category.
            import pandas as pd

            labels = pd.Categorical(labels)
        codes, categories = categorical_codes(labels, categories)
        if categories is None:
            n = int(codes.max(initial=0)) + 1
            if n > MAX_CATEGORIES:
                raise ValueError(f"at most {MAX_CATEGORIES} categories are supported")
            categories = list(map(str, range(n)))
        if not categories:
            categories = ["0"]  # all codes are missing
        data[category] = np.ascontiguousarray(codes, dtype=np.int32)
    if weights:
        data[weights] = read(weights, np.float64)
    if any(len(col) != len(data[x]) for col in data.values()):
        raise ValueError("histogram column lengths differ")
    if points is not None:
        integer = points.dtype(x) not in ("float32", "float64")
    else:
        integer = np.asarray(data[x]).dtype.kind in "iu"
    return data, categories, points is not None, integer


def _extent(values, integer=False):
    lo = float(np.fmin.reduce(values, initial=np.inf, dtype=np.float64))
    hi = float(np.fmax.reduce(values, initial=-np.inf, dtype=np.float64))
    if not np.isfinite([lo, hi]).all():
        finite = values[np.isfinite(values)]
        return _extent(finite, integer) if len(finite) else (0.0, 1.0)
    return (lo - 0.5, hi + 0.5) if lo == hi or integer else (lo, hi)


def add_histogram(
    plot,
    source,
    x,
    *,
    category=None,
    weights=None,
    agg=None,
    categories=None,
    server_threshold=10_000_000,
    log=False,
    hover=True,
    ylim=None,
    **options,
):
    """Draw adaptive bars and manage the plot's y range. Return the renderer.

    Pass a mapping, DataFrame, ColumnDataSource or ParquetPoints as source.
    Category counts stack in color_key order. With weights, agg defaults to sum
    and can also be mean. Set server_threshold=None for standalone HTML.
    ylim fixes either end of the y range (None follows the bars and other layers).
    Integer columns get whole-number bin widths on half-integer edges, unless bins is set.
    """
    ylim = _limits(ylim)
    renderer = DatashaderRenderer(histogram=True)
    _update_histogram(
        renderer,
        source,
        x,
        category=category,
        weights=weights,
        agg=agg,
        categories=categories,
        server_threshold=server_threshold,
        ylim=ylim,
        **options,
    )
    lo, hi, _, _ = renderer.data_bounds
    if isinstance(plot.x_range, DataRange1d):
        plot.x_range = Range1d(lo, hi)
    if log and not isinstance(plot.y_scale, LogScale):
        plot.y_scale = LogScale()
        for axis in plot.yaxis:
            axis.ticker = LogTicker()
            axis.formatter = LogTickFormatter(ticker=axis.ticker)
    plot.y_range = Range1d(
        0.1 if isinstance(plot.y_scale, LogScale) else 0 if ylim[0] is None else ylim[0],
        1 if ylim[1] is None else ylim[1],
    )
    plot.renderers.append(renderer)
    if hover:
        plot.add_tools(DatashaderHoverTool(renderers=[renderer]))
    return renderer


def _limits(ylim):
    return tuple(None if v is None or not np.isfinite(v) else float(v) for v in ylim or (None, None))


def _update_histogram(
    renderer, source, x, *, category, weights, agg, server_threshold, categories=None, ylim=None, **options
):
    ylim = _limits(ylim)
    options["y_limits"] = None if ylim == (None, None) else ylim
    if categories is not None and not category:
        raise ValueError("categories requires a category column")
    reductions = ("sum", "mean") if weights else ("count_cat" if category else "count",)
    agg = agg or reductions[0]
    if agg not in reductions:
        raise ValueError("use count, count_cat with category, or sum/mean with weights")
    bins = options.get("bins")
    if (bins is not None and not 1 <= bins <= MAX_REQUEST_PX) or not options.get("bin_px", 4) > 0:
        raise ValueError(f"expected 1 to {MAX_REQUEST_PX} bins and positive bin_px")
    data, categories, parquet, integer = _columns(source, x, category, weights, categories)
    lo, hi = _extent(data[x], integer)
    server = parquet or (server_threshold is not None and len(data[x]) > server_threshold)
    if not server or renderer.source.data:
        renderer.source.data = {} if server else data
    renderer.update(
        x=x,
        y=x,
        agg=agg,
        category=category,
        categories=categories,
        values=weights,
        aggregation="server" if server else "client",
        integer_x=integer,
        data_bounds=(lo, hi, 0, 1),
        **options,
    )
    if server:
        _require_rs()
        from datashader_rs import histogram_bins

        def answer(request):
            bins = request["width"]
            counts, sums = histogram_bins(
                data[x],
                bins,
                tuple(request["x_range"]),
                categories=data.get(category),
                ncat=len(categories or ()) or 1,
                weights=data.get(weights),
            )
            if sums is not None:
                # Two bin-major planes in a v1 float frame. The browser needs both
                # to display means and to show the raw count on hover.
                return np.concatenate((counts, sums)).reshape(-1, bins)
            return counts.reshape(1, bins, -1) if category else counts.reshape(1, bins)

        renderer.on_aggregate_request(answer, background=True, unlocked=_panel_unlocked())
        # A data-only update doesn't change the browser's request key.
        last = renderer.aggregate_request
        if last is not None and all(
            last.get(k) == getattr(renderer, k) for k in ("agg", "values", "category", "categories")
        ):
            renderer.refresh()
    elif getattr(renderer, "_aggregate_callback", None) is not None:
        renderer.on_aggregate_request(None)
