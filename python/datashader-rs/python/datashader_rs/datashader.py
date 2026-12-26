"""Run datashader's own ``Canvas.points`` on the Rust kernels.

``register()`` wraps the pandas pipeline of ``datashader.core.bypixel``, so every
``ds.Canvas.points`` call on a pandas DataFrame, including the ones HoloViews and hvPlot make,
checks whether the Rust kernels can produce exactly what datashader would. If they can, the
aggregate is computed in Rust (multi-threaded, with the GIL released) and finalized by
datashader into the same ``xarray.DataArray``; otherwise the call goes to datashader's own
pipeline unchanged. ``unregister()`` puts the original pipeline back.

Accelerated: ``Point`` glyphs (``Canvas.points`` with x and y columns) on linear axes without
antialiasing, with float or integer coordinates, and the reductions ``count()``,
``count(col)``, ``any()``, ``any(col)``, ``sum``, ``min``, ``max``, ``mean`` and
``by(cat, count())`` (``count_cat``) on a categorical column. Everything else falls through.
"""

from __future__ import annotations

import contextlib
import threading

import numpy as np
import pandas as pd

from ._native import points_aggregate, points_count_cat

__all__ = ["accelerated", "is_registered", "register", "unregister"]

_originals: list = []
_state = threading.local()

# Calls that datashader's single-threaded loop answers as fast stay with datashader. Measured
# on an 18-core Apple M5 Pro from 1e5 to 1e7 points at 300x300 to 2000x1500:
# - by(count) below 4e6 rows: the per-category grid is a memory-bound scatter either way,
#   and only the parallel tiled pass pulls ahead.
# - sum and any below 3 points a pixel: sum is the same f64 scatter as datashader's, and any
#   is a count plus a pass over the grid where datashader only writes booleans.
BY_MIN_ROWS = 4_000_000
MIN_POINTS_PER_PIXEL = {"sum": 3, "any": 3}


def _lookup():
    import datashader.data_libraries.pandas  # noqa: F401  (registers the pandas pipeline)
    from datashader.core import bypixel

    return bypixel.pipeline._lookup


def register():
    """Route eligible ``Canvas.points`` calls on pandas DataFrames to the Rust kernels.

    Idempotent. The pipeline datashader had is kept and restored by ``unregister()``.
    """
    lookup = _lookup()
    if lookup.get(pd.DataFrame) is _pipeline:
        return
    _originals.append(lookup[pd.DataFrame])
    lookup[pd.DataFrame] = _pipeline


def unregister():
    """Restore datashader's own pandas pipeline."""
    lookup = _lookup()
    # `_originals` stays populated when another wrapper sits on top of `_pipeline`, so calls
    # already inside `_pipeline`, or through that wrapper, still fall through to it.
    if lookup.get(pd.DataFrame) is _pipeline and _originals:
        lookup[pd.DataFrame] = _originals.pop()


def is_registered():
    """Whether ``register()`` is in effect."""
    return _lookup().get(pd.DataFrame) is _pipeline


@contextlib.contextmanager
def accelerated():
    """``register()`` for the duration of a ``with`` block.

    Leaves the registration as it was before the block, so nesting it, or using it while
    ``register()`` is already in effect, does not unregister early.
    """
    was = is_registered()
    register()
    try:
        yield
    finally:
        if not was:
            unregister()


def _fallback(df, schema, canvas, glyph, summary, *, antialias=False, **kwargs):
    depth = getattr(_state, "depth", 0)
    orig = _originals[max(len(_originals) - 1 - depth, 0)]
    _state.depth = depth + 1
    try:
        return orig(df, schema, canvas, glyph, summary, antialias=antialias, **kwargs)
    finally:
        _state.depth = depth


def _pipeline(df, schema, canvas, glyph, summary, *, antialias=False, **kwargs):
    # Re-entering through a wrapper stacked above `_pipeline` delegates straight to the
    # pipeline that sat below that registration instead of looping back through the wrapper.
    if getattr(_state, "depth", 0) > 0:
        return _fallback(df, schema, canvas, glyph, summary, antialias=antialias, **kwargs)
    plan = None if antialias or kwargs else _plan(df, canvas, glyph, summary)
    if plan is None:
        return _fallback(df, schema, canvas, glyph, summary, antialias=antialias, **kwargs)
    return _run(plan, df, schema, canvas, glyph, summary)


def _numeric(series):
    """A contiguous float32 or float64 numpy array for a column, or None if ineligible."""
    if not isinstance(series, pd.Series) or not isinstance(series.dtype, np.dtype):
        return None
    dtype = series.dtype
    if dtype in (np.float32, np.float64):
        return np.ascontiguousarray(series.to_numpy())
    if dtype.kind in "iu":
        return series.to_numpy().astype(np.float64)
    return None


def _plan(df, canvas, glyph, agg):
    """What to run in Rust for this call, or None when datashader must run it."""
    from datashader import reductions as rd
    from datashader.core import LinearAxis
    from datashader.glyphs import Point

    if type(glyph) is not Point:
        return None
    if type(canvas.x_axis) is not LinearAxis or type(canvas.y_axis) is not LinearAxis:
        return None
    if glyph.x not in df.columns or glyph.y not in df.columns:
        return None

    kind = type(agg)
    if kind.__name__ in MIN_POINTS_PER_PIXEL:
        pixels = canvas.plot_width * canvas.plot_height
        if len(df) < MIN_POINTS_PER_PIXEL[kind.__name__] * pixels:
            return None
    if kind in (rd.count, rd.any):
        if agg.column is not None and agg.column not in df.columns:
            return None
        return ("count", agg.column, kind is rd.any)
    if kind in (rd.sum, rd.min, rd.max, rd.mean):
        if agg.column not in df.columns:
            return None
        return (kind.__name__, agg.column, False)
    if kind in (rd.by, rd.count_cat):
        inner = agg.reduction
        if type(agg.categorizer) is not rd.category_codes:
            return None
        if type(inner) is not rd.count or inner.column is not None:
            return None
        if len(df) < BY_MIN_ROWS:
            return None
        return ("count_cat", agg.cat_column, False)
    return None


def _run(plan, df, schema, canvas, glyph, agg):
    reduction, column, any_ = plan
    xs = _numeric(df[glyph.x])
    ys = _numeric(df[glyph.y])
    if xs is None or ys is None:
        return _fallback(df, schema, canvas, glyph, agg)

    values = codes = None
    ncat = 0
    if reduction == "count_cat":
        cats = list(agg.categorizer.categories(schema))
        ncat = len(cats)
        col = df[column]
        if ncat == 0 or not isinstance(col.dtype, pd.CategoricalDtype):
            return _fallback(df, schema, canvas, glyph, agg)
        raw = col.cat.codes.to_numpy()
        codes = raw.astype(np.int32)
        # datashader's numba kernel indexes the category axis with the raw code, so a missing
        # value (code -1) wraps around and is counted in the last category. Match it.
        if (raw < 0).any():
            codes[codes < 0] += ncat
    elif column is not None:
        values = _numeric(df[column])
        if values is None:
            return _fallback(df, schema, canvas, glyph, agg)

    x_range = canvas.x_range or glyph.compute_x_bounds(df)
    y_range = canvas.y_range or glyph.compute_y_bounds(df)
    canvas.validate_ranges(x_range, y_range)
    width, height = canvas.plot_width, canvas.plot_height

    try:
        if reduction == "count_cat":
            data = points_count_cat(xs, ys, codes, ncat, x_range, y_range, width, height, parallel=True)
        else:
            data = points_aggregate(xs, ys, x_range, y_range, width, height, reduction, values=values, parallel=True)
    except ValueError:
        # Ranges the Rust axis rejects (e.g. empty or infinite): datashader decides.
        return _fallback(df, schema, canvas, glyph, agg)
    if any_:
        data = data > 0

    x_st = canvas.x_axis.compute_scale_and_translate(x_range, width)
    y_st = canvas.y_axis.compute_scale_and_translate(y_range, height)
    kwargs = dict(
        coords={
            glyph.x_label: canvas.x_axis.compute_index(x_st, width),
            glyph.y_label: canvas.y_axis.compute_index(y_st, height),
        },
        dims=[glyph.y_label, glyph.x_label],
        attrs=dict(x_range=x_range, y_range=y_range),
    )
    if reduction == "mean":
        # mean's finalize divides datashader's (sum, count) bases; the kernel returns the
        # quotient, so finalize it as the single-base reductions are.
        from datashader.reductions import FloatingReduction

        return FloatingReduction._finalize([data], **kwargs)
    return agg._build_finalize(schema)([data], cuda=False, **kwargs)
