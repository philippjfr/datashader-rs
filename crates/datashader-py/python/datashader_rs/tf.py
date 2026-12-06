"""Shading and spreading in Rust, matching ``datashader.transfer_functions``.

The functions take numpy arrays (or anything ``np.asarray`` accepts, such as the
``xarray.DataArray`` aggregates of ``ds.Canvas``) and return numpy arrays. Images are
``(height, width)`` uint32 arrays of packed straight-alpha RGBA, row 0 at the bottom of the
y range, the same as ``tf.shade(...).data``.

Aggregates are uint32 counts (0 is empty) or float32/float64 values (NaN is empty).
Categorical aggregates are ``(height, width, ncat)`` uint32 counts, as from
``ds.by('cat', ds.count())`` or ``datashader_rs.points_count_cat``.
"""

from __future__ import annotations

import numpy as np

from ._native import _tf

__all__ = [
    "SETS1TO3",
    "dynspread",
    "normalize",
    "percentile_span",
    "rgb",
    "set_background",
    "shade",
    "spread",
]

#: Datashader's Sets1to3 palette, the default category colours.
SETS1TO3 = [
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#ffff33", "#a65628", "#f781bf",
    "#999999", "#66c2a5", "#fc8d62", "#8da0cb", "#a6d854", "#ffd92f", "#e5c494", "#ffffb3",
    "#fb8072", "#fdb462", "#fccde5", "#d9d9d9", "#ccebc5", "#ffed6f",
]  # fmt: skip

rgb = _tf.rgb


def _array(agg):
    return np.ascontiguousarray(np.asarray(agg))


def shade(
    agg,
    cmap=("lightblue", "darkblue"),
    color_key=None,
    how="eq_hist",
    alpha=255,
    min_alpha=40,
    span=None,
    color_baseline=None,
    rescale_discrete_levels=False,
    *,
    percentiles=None,
    shading="mix",
    lightness=(0.35, 0.9),
    parallel=False,
):
    """Shade an aggregate to a packed RGBA image like ``tf.shade``.

    A 2D aggregate is colormapped with ``cmap``: a list of colours (names, ``'#rrggbb'``
    or ``(r, g, b)``) to interpolate, or one colour whose alpha ramps from ``min_alpha`` to
    ``alpha``. A 3D ``(height, width, ncat)`` count aggregate mixes the ``color_key``
    colours (a list, or a dict keyed by the category coordinate of an xarray aggregate),
    with alpha from ``how`` applied to the per-pixel total. Matplotlib colormaps and 2D
    discrete colour keys are not supported. ``parallel`` spreads the work over threads.

    ``percentiles=(lo, hi)`` sets ``span`` to those percentiles of the non-empty cells (see
    :func:`percentile_span`), so a few extreme cells don't wash out the rest; it needs a 2D
    aggregate and a ``how`` other than ``eq_hist``.

    ``shading`` picks how a 3D aggregate is coloured: ``"mix"`` (datashader's colour mixing
    above), ``"predominance"`` or ``"entropy"``. The last two work in OKLab: the per-pixel
    total, normalised with ``how``, sets the lightness between ``lightness[0]`` (sparsest)
    and ``lightness[1]`` (densest), and every non-empty pixel has alpha ``alpha``.
    ``"predominance"`` takes the hue from the colour of the dominant category and the chroma
    from its purity, rescaled from ``1/ncat`` (grey) to 1 (the key colour's chroma).
    ``"entropy"`` takes hue and chroma from ``cmap`` sampled at the pixel's normalised entropy.
    """
    span = None if span is None else (float(span[0]), float(span[1]))
    data = _array(agg)
    if percentiles is not None:
        if span is not None:
            raise ValueError("give span or percentiles, not both")
        if data.ndim != 2:
            raise ValueError("percentiles needs a 2D aggregate")
        span = percentile_span(data, percentiles, parallel=parallel)
    if data.ndim == 3:
        if color_key is None:
            color_key = SETS1TO3
        if isinstance(color_key, dict):
            if not hasattr(agg, "coords"):
                raise TypeError(
                    "a dict color_key needs an xarray aggregate with category coordinates"
                )
            names = list(agg.coords[agg.dims[-1]].values)
            color_key = [color_key[c] for c in names]
        if data.dtype != np.uint32:
            raise TypeError("categorical aggregates must be uint32 counts")
        if shading != "mix":
            if shading == "entropy":
                colors = [cmap] if isinstance(cmap, str) else list(cmap)
            else:
                colors = list(color_key)
            return _tf.shade_lightness(
                data,
                colors,
                shading,
                how,
                float(alpha),
                span,
                (float(lightness[0]), float(lightness[1])),
                rescale_discrete_levels,
                parallel,
            )
        return _tf.shade_categorical(
            data,
            list(color_key),
            how,
            float(alpha),
            float(min_alpha),
            span,
            None if color_baseline is None else float(color_baseline),
            rescale_discrete_levels,
            parallel,
        )
    if data.ndim != 2:
        raise ValueError("agg must use 2D or 3D coordinates")
    if shading != "mix":
        raise ValueError(f"shading={shading!r} needs a (height, width, ncat) count aggregate")
    if isinstance(cmap, tuple) and cmap and isinstance(cmap[0], str):
        cmap = list(cmap)
    elif not isinstance(cmap, (str, tuple, list)):
        cmap = list(cmap)
    return _tf.shade(
        data, cmap, how, float(alpha), float(min_alpha), span, rescale_discrete_levels, parallel
    )


def set_background(img, color=None):
    """Composite a packed RGBA image over an opaque colour, like ``tf.set_background``."""
    data = _array(img)
    if color is None:
        return data
    return _tf.set_background(data, color)


def spread(img, px=1, shape="circle", how=None, mask=None, *, image=None, parallel=False):
    """Spread pixels like ``tf.spread``.

    ``image`` says whether a uint32 array is a packed RGBA image (operators over, add,
    saturate, source; default over) or a count aggregate (add, max, min, source; default
    add). It defaults to False; pass True for the output of :func:`shade`.
    """
    data = _array(img)
    if mask is not None:
        mask = np.ascontiguousarray(mask, dtype=bool)
    return _tf.spread(data, px, shape, how, mask, bool(image), parallel)


def dynspread(
    img,
    threshold=0.5,
    max_px=3,
    shape="circle",
    how=None,
    *,
    image=None,
    parallel=False,
    return_px=False,
):
    """Spread by the largest radius up to ``max_px`` that keeps the density at or below
    ``threshold``, like ``tf.dynspread``. With ``return_px`` returns ``(array, px)``."""
    out, px = _tf.dynspread(
        _array(img), float(threshold), max_px, shape, how, bool(image), parallel
    )
    return (out, px) if return_px else out


def percentile_span(agg, percentiles=(1, 99), *, parallel=False):
    """The ``percentiles`` (0 to 100) of the non-empty cells of a 2D aggregate as a span
    ``(lo, hi)`` for :func:`shade`, like ``numpy.nanpercentile`` with empty cells (0 counts,
    NaN) left out. None when every cell is empty.

    For a span over the points instead, optionally only the selected ones, see
    :func:`datashader_rs.column_percentile_span`.
    """
    lo, hi = percentiles
    return _tf.percentile_span(_array(agg), (float(lo), float(hi)), parallel)


def normalize(agg, how="eq_hist", span=None, rescale_discrete_levels=False):
    """The transform before colormapping: ``(values, (lo, hi))`` with NaN for empty cells."""
    span = None if span is None else (float(span[0]), float(span[1]))
    return _tf.normalize(_array(agg), how, span, rescale_discrete_levels)
