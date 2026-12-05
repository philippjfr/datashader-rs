"""A Bokeh renderer that aggregates and shades points in the browser with datashader-js."""

import numpy as np
from bokeh.core.properties import (
    Any,
    Bool,
    Color,
    Dict,
    Either,
    Enum,
    Float,
    Instance,
    Int,
    List,
    Nullable,
    Override,
    Readonly,
    String,
)
from bokeh.models import ColumnDataSource, Renderer

from .capabilities import ClientCapabilities

#: Most categories a ``count_cat`` aggregate may have (datashader-js's limit).
MAX_CATEGORIES = 256


def categorical_codes(values, categories=None):
    """Integer codes for a category column and the category names in code order.

    ``values`` may be a pandas ``Categorical`` or categorical ``Series`` (its categories give
    the order), strings or other labels (sorted unique values, as ``astype('category')``
    gives), or integer codes (returned unchanged, with ``categories`` as the names).
    ``categories`` fixes the names and their order; labels not in it get code -1, which is
    not counted. Returns ``(codes, names)``; ``names`` is None for integer codes without
    ``categories``.
    """
    cat = getattr(values, "cat", None)
    if cat is not None:
        values = values.array
    if hasattr(values, "categories") and hasattr(values, "codes"):
        if categories is None:
            names = [str(c) for c in values.categories]
            return np.asarray(values.codes, dtype=np.int16), _check(names)
        values = np.asarray(values.astype(str))
    arr = np.asarray(values)
    if arr.dtype.kind in "iu":
        return arr, None if categories is None else _check(list(categories))
    import pandas as pd

    labels = arr.astype(str)
    names = sorted(pd.unique(labels)) if categories is None else [str(c) for c in categories]
    _check(names)
    return pd.Index(names).get_indexer(labels).astype(np.int16), names


def _check(names):
    if len(names) > MAX_CATEGORIES:
        raise ValueError(f"count_cat supports at most {MAX_CATEGORIES} categories, got {len(names)}")
    return names


class DatashaderRenderer(Renderer):
    """Aggregates the points of a ``ColumnDataSource`` onto the plot frame and shades them.

    The browser aggregates at the frame size times the device pixel ratio on every range
    change, on WebGPU when available and on the CPU otherwise.
    """

    __view_module__ = "datashader_bokeh"

    source = Instance(ColumnDataSource, help="Source holding the point columns.")
    x = String(help="Column with the x coordinates.")
    y = String(help="Column with the y coordinates.")
    values = Nullable(String, help="Column aggregated by sum, mean, min and max.")
    category = Nullable(
        String,
        help="Column with the category of each point, for count_cat. String and pandas categorical "
        "columns are replaced in the source by integer codes, with the names in ``categories``.",
    )
    categories = Nullable(
        List(String), help="Category names in code order; defaults to the sorted labels or max code + 1."
    )
    agg = Enum("count", "sum", "mean", "min", "max", "count_cat", default="count", help="Reduction per pixel.")
    how = Enum("linear", "log", "cbrt", "eq_hist", default="eq_hist", help="Normalization before colormapping.")
    cmap = String(
        default="viridis",
        help="datashader-js colormap name: datashader's viridis, inferno, Greys9, Hot or Elevation, a colorcet "
        "name (fire, bmy, kbc, blues, ...), or mpl_viridis, mpl_inferno, mpl_magma, mpl_blues or magma for "
        "matplotlib's tables.",
    )
    background = Nullable(Color, help="Colour under empty pixels; None leaves them transparent.")
    color_key = Nullable(
        Either(List(Color), Dict(String, Color)),
        help="Category colours for count_cat: a list in code order or a dict of name to colour. "
        "None uses datashader's Sets1to3.",
    )
    alpha = Int(default=255, help="Alpha of the densest pixel (count_cat).")
    min_alpha = Int(default=40, help="Alpha of the sparsest non-empty pixel (count_cat).")
    color_baseline = Nullable(
        Float, help="Subtracted from each category count before mixing colours (count_cat); None uses the minimum."
    )
    spread = Int(
        default=0,
        help="Spread each non-empty pixel to a circle or square of this radius in pixels, as tf.spread; 0 is off.",
    )
    shape = Enum("circle", "square", default="circle", help="Shape used by spread and dynspread.")
    dynspread = Bool(
        default=False,
        help="Spread adaptively as tf.dynspread: grow the radius up to max_px while the share of "
        "non-empty pixels with non-empty neighbours stays below threshold. Overrides spread.",
    )
    threshold = Float(default=0.5, help="dynspread threshold, between 0 and 1.")
    max_px = Int(default=3, help="Largest radius dynspread may choose.")
    backend = String(
        default="auto",
        help="datashader-js backend: 'auto' (WebGPU, then WASM, then the JS CPU loop), 'webgpu', 'wasm' or 'cpu'.",
    )
    active_backend = Readonly(
        Nullable(String), default=None, help="Backend the browser used for the last upload: 'webgpu', 'wasm' or 'cpu'."
    )
    bandwidth_probe = Nullable(
        String,
        help="URL the browser downloads once and times for the bandwidth in ``capabilities``. Without it the "
        "estimate comes from the page's own larger downloads, or the browser's network hint.",
    )
    capabilities = Readonly(
        Nullable(Dict(String, Any)),
        default=None,
        help="What the browser reported on connect (datashader-js ``capabilities()``): WebGPU adapter and limits, "
        "deviceMemory, cores, WASM SIMD and threads, and a bandwidth estimate. None until it arrives; "
        "``client_capabilities`` parses it.",
    )
    level = Override(default="image")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._encode_categories()
        self._initialized = True

    # Not on_change: a Python callback makes every standalone output (save, file_html,
    # json_item) warn that Python callbacks cannot work there.
    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name in ("category", "source") and getattr(self, "_initialized", False):
            self._encode_categories()

    @property
    def client_capabilities(self):
        """``capabilities`` as a :class:`ClientCapabilities`, or None before the browser reported.

        Also None for a report without a valid version: the browser sets ``capabilities``, so a
        caller deciding where to aggregate falls back to its defaults instead of raising.
        """
        if self.capabilities is None:
            return None
        try:
            return ClientCapabilities.from_report(self.capabilities)
        except (TypeError, ValueError):
            return None

    def _encode_categories(self):
        """Replace a string or categorical ``category`` column in the source by int codes."""
        source, name = self.source, self.category
        if source is None or name is None or name not in source.data:
            return
        col = source.data[name]
        if np.asarray(col).dtype.kind in "iu" and getattr(col, "cat", None) is None:
            return
        codes, names = categorical_codes(col, self.categories)
        source.data[name] = codes
        self.categories = names
