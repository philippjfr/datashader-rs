"""Range-dependent histograms on the same renderer and transport as points."""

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


def _columns(source, x, category, weights, categories):
    # Project once, not once per wheel event. Parquet columns stay in Python.
    points = _parquet_points(source)
    if points is not None:
        read = points.read
        if category and categories is None:
            categories = points.categories(category)
    else:
        read = (source.data if isinstance(source, ColumnDataSource) else source).__getitem__
    data = {x: np.ascontiguousarray(read(x))}
    if category:
        labels = read(category)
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
        data[weights] = np.ascontiguousarray(read(weights), dtype=np.float64)
    if any(len(col) != len(data[x]) for col in data.values()):
        raise ValueError("histogram column lengths differ")
    return data, categories, points is not None


def _extent(values):
    lo = float(np.fmin.reduce(values, initial=np.inf, dtype=np.float64))
    hi = float(np.fmax.reduce(values, initial=-np.inf, dtype=np.float64))
    if not np.isfinite([lo, hi]).all():
        finite = values[np.isfinite(values)]
        return _extent(finite) if len(finite) else (0.0, 1.0)
    return (lo - 0.5, hi + 0.5) if lo == hi else (lo, hi)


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
    **options,
):
    """Draw adaptive bars and manage the plot's y range. Return the renderer.

    Pass a mapping, DataFrame, ColumnDataSource or ParquetPoints as source.
    Category counts stack in color_key order. With weights, agg defaults to sum
    and can also be mean. Set server_threshold=None for standalone HTML.
    """
    if categories is not None and not category:
        raise ValueError("categories requires a category column")
    reductions = ("sum", "mean") if weights else ("count_cat" if category else "count",)
    agg = agg or reductions[0]
    if agg not in reductions:
        raise ValueError("use count, count_cat with category, or sum/mean with weights")
    bins = options.get("bins")
    if (bins is not None and not 1 <= bins <= MAX_REQUEST_PX) or not options.get("bin_px", 4) > 0:
        raise ValueError(f"expected 1 to {MAX_REQUEST_PX} bins and positive bin_px")
    data, categories, parquet = _columns(source, x, category, weights, categories)
    lo, hi = _extent(data[x])
    server = parquet or (server_threshold is not None and len(data[x]) > server_threshold)
    renderer = DatashaderRenderer(
        histogram=True,
        x=x,
        y=x,
        agg=agg,
        category=category,
        categories=categories,
        values=weights,
        source=ColumnDataSource({} if server else data),
        aggregation="server" if server else "client",
        data_bounds=(lo, hi, 0, 1),
        **options,
    )
    if server:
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
    if isinstance(plot.x_range, DataRange1d):
        plot.x_range = Range1d(lo, hi)
    if log and not isinstance(plot.y_scale, LogScale):
        plot.y_scale = LogScale()
        for axis in plot.yaxis:
            axis.ticker = LogTicker()
            axis.formatter = LogTickFormatter(ticker=axis.ticker)
    plot.y_range = Range1d(0.1 if isinstance(plot.y_scale, LogScale) else 0, 1)
    plot.renderers.append(renderer)
    if hover:
        plot.add_tools(DatashaderHoverTool(renderers=[renderer]))
    return renderer
