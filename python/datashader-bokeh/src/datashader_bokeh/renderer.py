"""A Bokeh renderer that aggregates and shades points in the browser with datashader-js."""

import logging
import math
import struct
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import bokeh.palettes
import numpy as np
from bokeh.core.properties import (
    Alpha,
    Any,
    Bool,
    Bytes,
    Color,
    Datetime,
    Dict,
    Either,
    Enum,
    Float,
    Instance,
    InstanceDefault,
    Int,
    List,
    Nullable,
    Override,
    Readonly,
    String,
    Tuple,
)
from bokeh.document import without_document_lock
from bokeh.events import LegendItemClick
from bokeh.models import ColumnDataSource, CustomJS, GlyphRenderer, LinearColorMapper, Renderer

from .capabilities import Bandwidth, ClientCapabilities
from .resolver import CATEGORICAL_REDUCTIONS, CLIENT_MAX_CATEGORIES
from .selection import (
    MAX_LEN,
    MAX_VERTICES,
    _bools,
    _check_view,
    _number,
    _selection_rows,
    _valid_shape,
    check_cell_request,
    check_hover_request,
    check_selection_request,
    combine_selections,
    decode_selection,
    encode_selection,
    hover_response,
)
from .wire import CODECS, color_sums, encode_aggregate, has_zstd, read_header, sums_need_counts, to_deflate, with_id

#: Most categories a ``count_cat`` aggregate may have (datashader-js's limit).
MAX_CATEGORIES = CLIENT_MAX_CATEGORIES
#: Largest width or height, in device pixels, of an aggregate request answered in server mode.
MAX_REQUEST_PX = 16384
#: Fields of an aggregate request that must match the renderer for it to be answered.
_REQUEST_KEYS = ("agg", "values", "category", "categories")

#: Transfers smaller than this are dominated by latency and are not used for the throughput.
MIN_TRANSFER_BYTES = 64 * 1024
#: Latest transfers the measured throughput is computed over.
TRANSFER_SAMPLES = 8
#: The server's own time is subtracted from a transfer, but at most this share of it, so a
#: misattributed answer time cannot inflate the throughput more than fivefold.
MAX_SERVER_SHARE = 0.8

#: datashader's default categorical colours, used when ``color_key`` is None.
SETS1TO3 = [
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#ffff33", "#a65628", "#f781bf",
    "#999999", "#66c2a5", "#fc8d62", "#8da0cb", "#a6d854", "#ffd92f", "#e5c494", "#ffffb3",
    "#fb8072", "#fdb462", "#fccde5", "#d9d9d9", "#ccebc5", "#ffed6f",
]  # fmt: skip

log = logging.getLogger(__name__)


#: Most tiles one tile request may name.
MAX_TILES_PER_REQUEST = 256
#: The deepest tile zoom (datashader_rs.tiles.MAX_TILE_ZOOM).
MAX_TILE_ZOOM = 24


def tile_id(z, x, y):
    """The id of tile z/x/y in tile frames: ``z << 58 | x << 29 | y`` (datashader_rs.tiles.tile_id)."""
    return z << 58 | x << 29 | y


def _checked_tiles(request, mine, column):
    """A tile request rebuilt from checked fields; raises ValueError if it is invalid."""
    if not isinstance(request, dict) or not isinstance(request.get("id"), int) or request["id"] < 0:
        raise ValueError("a tile request needs a non-negative integer id")
    if any(request.get(k) != v for k, v in mine.items()):
        raise ValueError("request options do not match renderer")
    size = request.get("tile_size")
    margin = request.get("tile_margin", 0)
    if size not in (256, 512):
        raise ValueError(f"tile_size must be 256 or 512, got {size!r}")
    if not isinstance(margin, int) or isinstance(margin, bool) or not 0 <= margin <= 64:
        raise ValueError(f"tile_margin must be an integer from 0 to 64, got {margin!r}")
    tiles = request.get("tiles")
    if not isinstance(tiles, list) or len(tiles) > MAX_TILES_PER_REQUEST:
        raise ValueError(f"tiles must be a list of at most {MAX_TILES_PER_REQUEST} [z, x, y]")
    checked_tiles = []
    for t in tiles:
        if not (isinstance(t, list) and len(t) == 3 and all(isinstance(v, int) and not isinstance(v, bool) for v in t)):
            raise ValueError(f"a tile must be [z, x, y], got {t!r}")
        z, x, y = t
        if not (0 <= z <= MAX_TILE_ZOOM and 0 <= x < 2**z and 0 <= y < 2**z):
            raise ValueError(f"no tile {z}/{x}/{y}")
        checked_tiles.append((z, x, y))
    level = request.get("normalization")
    if level is not None and (not isinstance(level, int) or isinstance(level, bool) or not 0 <= level <= 30):
        raise ValueError(f"normalization must be a grid level from 0 to 30, got {level!r}")
    checked = {
        **mine,
        "column": column,
        "tile_size": size,
        "tile_margin": margin,
        "tiles": checked_tiles,
        "normalization": level,
        "codecs": ["deflate"],
    }
    window = request.get("time_window")
    if window is not None:
        if not _valid_window(window):
            raise ValueError(f"invalid time window {window!r}")
        checked["time_window"] = list(window)
        checked["time_unit"] = "ms"
    return checked


def _validate_predicates(_renderer, predicates):
    for p in predicates or ():
        op, values = p.get("op"), p.get("values")
        if not isinstance(p.get("field"), str) or not isinstance(values, (list, tuple)):
            raise ValueError("a highlight predicate needs a field and a list of values")
        if op == "range":
            if len(values) != 2 or not all(v is None or _number(v) for v in values):
                raise ValueError("a highlight range needs two numeric or null bounds")
            if p.get("closed", "both") not in ("both", "left", "right", "neither"):
                raise ValueError("invalid highlight range closure")
        elif op == "in":
            if not all(isinstance(v, str) or _number(v) for v in values):
                raise ValueError("highlight members must be strings or numbers")
        elif op == "within":
            if not isinstance(p.get("y"), str) or len(values) != 1 or not _valid_shape(values[0]):
                raise ValueError(f"within highlight needs y and one valid shape (at most {MAX_VERTICES} vertices)")
        else:
            return False
    return True


def _valid_window(window):
    """Whether ``window`` is a ``[start, end]`` list of millisecond numbers or None."""
    return isinstance(window, list) and len(window) == 2 and all(v is None or _number(v) for v in window)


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
        own = [str(c) for c in values.categories]
        if categories is None:
            return np.asarray(values.codes, dtype=np.int16), _check(own)
        import pandas as pd

        names = _check([str(c) for c in categories])
        # Remap the codes rather than compare labels: a string array of millions of rows takes
        # rows times the longest label in memory. The appended -1 keeps missing values at -1.
        remap = np.append(pd.Index(names).get_indexer(own), -1).astype(np.int16)
        return remap[np.asarray(values.codes)], names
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


def frame_bytes_per_pixel(agg, ncat, summary=None):
    """Bytes per pixel of a decoded server frame: 4 per plane, one plane per category of a
    full count_cat aggregate, four for colour sums, three for a predominance summary, two for
    entropy, one otherwise."""
    if summary == "color_sum":
        return 4 * 4
    if summary == "predominance":
        return 3 * 4
    if summary == "entropy":
        return 2 * 4
    return max(1, ncat) * 4 if agg == "count_cat" else 4


def uses_color_sums(ncat, width, height, max_pixels, max_bytes, min_categories):
    """Whether a count_cat frame of ``ncat`` categories is sent as colour sums (4 planes) rather
    than counts (``ncat`` planes): with at least ``min_categories`` categories (None: never).
    Below that, counts are smaller on the wire, which matters more than the larger frame sums
    would allow under ``max_bytes``. The size and caps are taken so the rule can grow; the
    browser applies the same rule to size its request."""
    return min_categories is not None and ncat >= 1 and ncat >= min_categories


def capped_frame_size(width, height, max_pixels, max_bytes, bytes_per_pixel):
    """The largest ``(width, height)`` with the aspect of the given size whose pixels and bytes
    stay within ``max_pixels`` and ``max_bytes`` (None for no limit). The browser applies the
    same rule before it asks, so the server only changes requests from older or other clients."""
    cap = math.inf
    if max_pixels is not None and max_pixels > 0:
        cap = max_pixels
    if max_bytes is not None and max_bytes > 0:
        cap = min(cap, max_bytes // bytes_per_pixel)
    if width * height <= cap:
        return width, height
    scale = math.sqrt(cap / (width * height))
    w, h = max(1, math.floor(width * scale)), max(1, math.floor(height * scale))
    # Rounding in the square root can leave the product a pixel row or column over the cap.
    while w * h > cap and max(w, h) > 1:
        w, h = (w - 1, h) if w >= h else (w, h - 1)
    return w, h


class DatashaderRenderer(Renderer):
    """Aggregates the points of a ``ColumnDataSource`` onto the plot frame and shades them.

    The browser aggregates at the frame size times the device pixel ratio on every range
    change, on WebGPU when available and on the CPU otherwise, at a lower resolution when that
    aggregate would take more than ``max_client_bytes``.

    With ``aggregation="server"`` the points stay on the server: on every range or size change
    the browser sends an ``aggregate_request`` and draws the aggregate the server answers
    with (see :meth:`on_aggregate_request`), with the same shading, spreading and hover.
    With a ``resident_region`` as well, views inside it are aggregated from the source's points.
    """

    __view_module__ = "datashader_bokeh"

    source = Instance(
        ColumnDataSource,
        default=InstanceDefault(ColumnDataSource),
        help="Source holding the point columns; may stay empty in server mode.",
    )
    histogram = Bool(default=False, help="Draw bins along x instead of a shaded image. See add_histogram.")
    bins = Nullable(Int, help="Fixed histogram bin count, overriding bin_px.")
    bin_px = Float(default=4, help="Target histogram bin width in CSS pixels.")
    normalize = Bool(default=False, help="Scale visible histogram bars to unit area.")
    integer_x = Nullable(
        Bool,
        help="Histogram x values are integers: bins get whole-number widths on half-integer edges. "
        "None detects integer typed arrays in the browser.",
    )
    y_limits = Nullable(
        Tuple(Nullable(Float), Nullable(Float)),
        help="Fixed histogram y range ends; None for an end follows the visible bars and other layers.",
    )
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
    time = Nullable(
        String,
        help="Column with the time of each point, for ``time_window`` in client mode: datetimes, "
        "which Bokeh sends as milliseconds since the epoch, or numbers of milliseconds. Floored to "
        "whole milliseconds in the browser.",
    )
    time_window = Nullable(
        Tuple(Nullable(Either(Datetime, Float)), Nullable(Either(Datetime, Float))),
        help="Draw only the points with ``start <= time < end`` (None for an open side), in "
        "milliseconds since the epoch or as datetimes. The browser re-aggregates its resident points "
        "on a change; in server mode the aggregate requests carry it as ``time_window`` with "
        "``time_unit`` 'ms', for ``datashader_rs.AggregationService(time=...)``. See ``time_slider``.",
    )
    agg = Enum(
        "count",
        "sum",
        "mean",
        "min",
        "max",
        "count_cat",
        "entropy",
        "purity",
        default="count",
        help="Reduction per pixel. entropy and purity measure how mixed the categories of each pixel are, in "
        "[0, 1]: the Shannon entropy of the category shares divided by ln(ncat), or the share of the most "
        "frequent category. Like count_cat they need ``category``; they are shaded with ``cmap``.",
    )
    how = Enum("linear", "log", "cbrt", "eq_hist", default="eq_hist", help="Normalization before colormapping.")
    cmap = Either(
        String,
        List(Color),
        default="viridis",
        help="Colormap of 2D aggregates and of shading='entropy'. "
        "A datashader-js colormap name: datashader's viridis, inferno, Greys9, Hot or Elevation, a colorcet "
        "name (fire, bmy, kbc, blues, ...), or mpl_viridis, mpl_inferno, mpl_magma, mpl_blues or magma for "
        "matplotlib's tables. A list of colours is interpolated linearly from the lowest to the highest value.",
    )
    background = Nullable(Color, help="Colour under empty pixels; None leaves them transparent.")
    color_key = Nullable(
        Either(List(Color), Dict(String, Color)),
        help="Category colours for count_cat: a list in code order or a dict of name to colour. "
        "None uses datashader's Sets1to3.",
    )
    shading = Enum(
        "mix",
        "predominance",
        "entropy",
        default="mix",
        help="How count_cat is coloured. 'mix' mixes the color_key colours as datashader does, with alpha from "
        "the count. 'predominance' and 'entropy' work in OKLab: the count, normalised with ``how``, sets the "
        "lightness (see ``lightness``) and pixels are opaque at ``alpha``. 'predominance' takes the hue of the "
        "dominant category's colour and its chroma from the purity, rescaled from 1/ncat (grey) to 1; "
        "'entropy' takes hue and chroma from ``cmap`` at the pixel's normalised entropy.",
    )
    lightness = Tuple(
        Float,
        Float,
        default=(0.35, 0.9),
        help="OKLab lightness (0 to 1) of the sparsest and densest pixels for shading='predominance' and "
        "'entropy'. Swap them for a light background.",
    )
    alpha = Int(default=255, help="Alpha of the densest pixel (count_cat).")
    min_alpha = Int(default=40, help="Alpha of the sparsest non-empty pixel (count_cat).")
    color_baseline = Nullable(
        Float, help="Subtracted from each category count before mixing colours (count_cat); None uses the minimum."
    )
    spread = Int(
        default=0,
        help="Spread each non-empty pixel to a circle or square of this radius in pixels, as tf.spread; 0 is off. "
        "Takes precedence over dynspread.",
    )
    shape = Enum("circle", "square", default="circle", help="Shape used by spread and dynspread.")
    dynspread = Bool(
        default=True,
        help="Spread adaptively as tf.dynspread: grow the radius up to max_px while the share of "
        "non-empty pixels with non-empty neighbours stays below threshold, so sparse points stay "
        "visible. Applies when spread is 0.",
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
    aggregation = Enum(
        "client",
        "server",
        default="client",
        help="Where the points are aggregated: 'client' aggregates the source's points in the browser, "
        "'server' asks the server for each view's aggregate through aggregate_request.",
    )
    aggregate_request = Readonly(
        Nullable(Dict(String, Any)),
        default=None,
        help="Set by the browser in server mode, debounced after the view changes: id, x_range, y_range, "
        "width and height in device pixels, agg, values, category and categories. When a count_cat "
        "aggregate is shaded with predominance or entropy and no DatashaderHoverTool shows its per-category "
        "counts, also summary: the shading. The server may then answer with what that shading needs (wire "
        "reductions 'predominance' and 'entropy_count', see datashader_rs.summary) or with the full aggregate. "
        "When count_cat is shaded with 'mix' and no positive color_baseline, summary 'color_sum' with "
        "color_key (one [r, g, b] per category) and hover (whether a DatashaderHoverTool shows the "
        "per-category counts): the server answers with colour sums where server_color_sum_categories says so.",
    )
    static_aggregate = Nullable(
        Bytes, help="A single encoded server frame for standalone output. Disables viewport requests."
    )
    aggregate_response = Nullable(
        Bytes,
        help="The server's encoded aggregate (datashader_bokeh.wire) for an aggregate_request. A response "
        "older than the one drawn last is dropped.",
    )
    aggregate_timing = Nullable(
        Dict(String, Any),
        help="Set by the server just before each aggregate_response it answers a request with (for "
        "background answers in the session callback before, so that it is sent as a message of its own "
        "also where a session combines one callback's changes, unless Panel's unlocked queues it behind "
        "a write in flight and sends it with the frame): id, the request's, and ms, the time from "
        "receiving the request to setting it. The browser times the frame from the arrival of this "
        "message, or of the request plus ms and the round trip where both come in one message, to "
        "measure the link (see server_move_transfer_ms).",
    )
    resident_region = Nullable(
        Tuple(Float, Float, Float, Float),
        help="Server mode only: the box (x0, x1, y0, y1) whose points the source holds, all of them. Views "
        "inside it are aggregated in the browser from the source; views outside it send aggregate_request. "
        "Set by datashader_bokeh.viewport.ViewportHybrid; the source's rows are not the dataset's, so "
        "selections and row hovers still go to the server.",
    )
    incoming_rows = Nullable(
        Int,
        help="Server mode only: rows the source will hold once the box being sent is complete. Set by "
        "datashader_bokeh.viewport.ViewportHybrid; while it is set the browser uploads the source's rows "
        "as they arrive, chunk by chunk into buffers of this size, and draws a view inside "
        "``resident_region`` from them only once every row is uploaded.",
    )
    server_pixel_ratio = Nullable(
        Float,
        help="Server mode: pixels per CSS pixel of the aggregates asked for while the view moves; None asks "
        "at the device's pixel ratio. A lower ratio (1 on a 2x display) asks for a quarter of the cells, "
        "so frames are aggregated, sent, decoded and shaded about four times faster; once the view has "
        "rested for 300 ms it is asked for again at the device's ratio.",
    )
    max_server_pixels = Nullable(
        Int,
        default=4_000_000,
        help="Server mode: most pixels a server frame may have. A view with more device pixels (a 4K "
        "display at pixel ratio 2 has 33M) is asked for at a lower resolution with the same aspect and "
        "drawn scaled to the canvas. None for no limit.",
    )
    max_server_bytes = Nullable(
        Int,
        default=64 * 2**20,
        help="Server mode: most bytes a server frame may take once decoded, 4 per plane and pixel "
        "(one plane per category of a count_cat aggregate, three for a predominance summary, two for "
        "entropy, one otherwise). The default is half the smallest storage binding WebGPU guarantees, "
        "so frames shade on the GPU. None for no limit.",
    )
    server_move_transfer_ms = Nullable(
        Float,
        default=150,
        help="Server mode: about how long a frame asked for while the view moves may take to arrive. The "
        "browser measures the link's throughput from the frames it receives and the wire bytes per pixel "
        "of the current aggregation, and asks for a lower resolution (drawn scaled to the canvas) where a "
        "frame would take longer, so that on a slow link the next request does not wait behind a large "
        "frame. Applies with server_pixel_ratio, under max_server_pixels and max_server_bytes. The round "
        "trip is not counted as time on the link, so the cap depends on the throughput only: for "
        "1600x1200 frames of 1e7-point means it stops binding from roughly 150 to 200 Mbit/s, and on "
        "localhost it changes nothing. None for no limit.",
    )
    server_rest_transfer_ms = Nullable(
        Float,
        default=1000,
        help="Server mode: about how long the full-resolution frame asked for once the view has rested for "
        "300 ms may take to arrive (see server_move_transfer_ms), and a limit on moving frames too. A "
        "view whose moving frame is smaller than this allows is asked for again at rest. None for no limit.",
    )
    server_color_sum_categories = Nullable(
        Int,
        default=8,
        help="Server mode, count_cat shaded with shading='mix' and no positive color_baseline: frames of at "
        "least this many categories are sent as colour sums, 4 planes per pixel (the totals and the red, "
        "green and blue sums of the color_key colours) instead of one per category, and shade to the same "
        "pixels. They decode faster, fit max_server_bytes at a higher resolution and with many categories "
        "take fewer bytes on the wire; with few categories the counts compress better. A DatashaderHoverTool "
        "asks the server for a pixel's per-category counts (on_hover_request with cells); without that "
        "callback such frames are sent as counts. A pixel holding at least ncat points everywhere (where "
        "datashader's default color_baseline may not be 0) also gets the counts. None always sends counts.",
    )
    server_codec = Enum(
        "deflate",
        "zstd",
        default="deflate",
        help="Server mode: wire codec of the aggregates. 'deflate' (the default) is decoded natively by "
        "every browser. 'zstd' (codec 2) makes them 1-27% smaller but takes about twice as long to decode in "
        "the browser (with datashader-wasm), so it pays off on slow links; it is used when the browser has "
        "loaded the WASM decoder and Python has a zstd encoder (datashader-rs or Python 3.14+), else deflate.",
    )
    max_client_bytes = Nullable(
        Int,
        help="Client mode: most bytes the aggregates of a frame may take in the browser, three times one "
        "aggregate while a selection is shown. count_cat shaded with shading='mix' takes 16 bytes per pixel; "
        "with predominance, entropy or a positive color_baseline it takes 4 per category and pixel (a "
        "1900x900 frame of 77 categories needs 520 MB). A view that needs more, or more than a WebGPU "
        "storage buffer can hold on this device, is aggregated at a lower resolution with the same aspect, "
        "below one pixel per CSS pixel if need be, and drawn scaled to the canvas. None uses 192 MB, less "
        "on devices that report under 8 GB of memory (24 MB per GB).",
    )
    data_bounds = Nullable(
        Tuple(Float, Float, Float, Float),
        help="Data extent (x0, x1, y0, y1) for auto-ranging; defaults to the extent of the source's points, "
        "so set it in server mode.",
    )
    origin = Nullable(
        Tuple(Float, Float),
        help="Float64 (x, y) point the browser stores coordinates relative to, as float32 offsets; None uses the "
        "data minimum. A point near a pixel edge can land in either pixel depending on it, so set it to "
        "``AggregationService.origin`` to make server and client aggregates identical when the plot switches "
        "between them, and keep it fixed while points stream in.",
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
    received_rows = Readonly(
        Nullable(Int),
        default=None,
        help="Rows the browser's copy of ``source`` holds, reported after every change and stream. "
        "A progressive start (datashader_bokeh.progressive) sends the next chunk of points when it "
        "catches up.",
    )
    transfer = Readonly(
        Nullable(Dict(String, Any)),
        default=None,
        help="Set by the browser in server mode after it received the answer to an aggregate_request: id, "
        "bytes (the aggregate and any rows sent with it) and ms, from sending the request to the last byte. "
        "``measured_bandwidth`` turns these into the throughput the budget plans with.",
    )
    selection_policy = Enum(
        "mask",
        "geometry",
        help="'mask' selects rows. 'geometry' reports gestures in selection_geometry instead, without "
        "computing or transferring a mask. Taps use the row hover lookup and hover_columns.",
    )
    selection_geometry = Readonly(
        Nullable(Dict(String, Any)),
        default=None,
        help="Last gesture with selection_policy='geometry': id, mode and geometry (rect, poly, tap or "
        "legend), or None on clear. Coordinates are in data units with x0 <= x1 and y0 <= y1 for boxes. "
        "The renderer draws the latest box or lasso while show_selection is true, including in server mode.",
    )
    geometry_clear_id = Int(
        default=0,
        help="Incremented by clear_selection_geometry to cancel pending taps even without a brush.",
    )
    selection = Nullable(
        Bytes,
        help="The current selection as a bitmask over the rows, in the selection wire format v1 "
        "(``datashader_bokeh.selection``). Set by the browser when a box or lasso ran on resident points, "
        "and by Python when it answered a ``selection_request``; ``selection_mask`` decodes it.",
    )
    selection_id = Int(
        default=-1,
        help="Id of the selection request ``selection`` answers; the browser ignores answers older than "
        "the last selection it made.",
    )
    selection_request = Readonly(
        Nullable(Dict(String, Any)),
        default=None,
        help="Set by the browser when a select tool finishes and the points are not resident: id and the "
        "tool's geometry in data coordinates, and the tool's mode. See :meth:`on_selection_request`.",
    )
    show_selection = Bool(
        default=True,
        help="Draw the selected rows over the others when there is a selection. Needs the rows in the browser "
        "(client mode) on a backend that can mask them (WebGPU or WASM); otherwise all rows are drawn alike.",
    )
    highlight_predicates = Nullable(
        List(Dict(String, Any)),
        help="Highlight rows matching every range, within or in predicate, including this chart's own. "
        "In server mode row predicates require on_aggregate_request(..., overlay=service.handle_overlay). "
        "Set [] before the first frame to keep category counts for legend highlights. None uses selection instead.",
    ).asserts(_validate_predicates, "highlight predicate op must be range, in or within")
    overlay_response = Nullable(Bytes, help="Selected-only aggregate for the current base frame in server mode.")
    selection_color = Nullable(
        Color,
        help="Colour of selected rows or brush. None uses the colormap for rows and the tool overlay for brushes.",
    )
    nonselection_color = Nullable(
        Color, help="Colour of the rows that are not selected; None shades them with cmap (or color_key)."
    )
    nonselection_alpha = Alpha(
        default=0.2, help="Opacity of the rows that are not selected while there is a selection, 0 to 1."
    )
    hover_request = Readonly(
        Nullable(Dict(String, Any)),
        default=None,
        help="Set by the browser for a DatashaderHoverTool with rows=True when the points are not "
        "resident: id, x, y, max_dist (data units) and k. See :meth:`on_hover_request`.",
    )
    hover_response = Nullable(
        Dict(String, Any), help="The server's answer to hover_request: id, rows and data (columns to lists)."
    )
    hover_columns = Nullable(
        List(String),
        help="Columns whose values a row hover or tap may show. In server mode only these leave the server; "
        "None allows none, so only the row number is shown.",
    )
    points_renderer = Nullable(
        Instance(GlyphRenderer),
        help="Glyph renderer that draws the rows in view as markers when there are at most points_threshold "
        "of them (client mode, or server mode inside resident_region); the image is not drawn meanwhile. "
        "Its source is filled in the browser with those rows of every column of ``source``, so its glyph "
        "refers to the same column names; it must not be ``source`` itself. See :meth:`add_points`.",
    )
    points_threshold = Int(
        default=0,
        help="Most rows in view that points_renderer draws instead of the image; 0 turns it off. Once the "
        "markers are shown they stay until the view holds more than 1.25 times this many rows.",
    )
    points_density_alpha = Bool(
        default=True,
        help="Fade the markers of points_renderer by how much they overlap in the view, so that dense areas "
        "read darker than sparse ones as on the image: the alpha at which the markers piling up in the "
        "densest cells reach 90% opacity, between 0.15 and 1, times the glyph's own fill and line alpha. "
        "Updated in the browser as the view changes and never sent back to Python. False keeps the "
        "glyph's alpha.",
    )
    points_density_color = Bool(
        default=True,
        help="For a count aggregate, colour each marker of points_renderer as the image of the view would "
        "colour the pixels around it: the rows in view are counted per pixel and normalised with how, as the "
        "image is, and each marker takes the cmap colour of the mean pixel count of the rows within about one "
        "and a half marker widths. An isolated marker gets the colour of a single-count pixel, a dense "
        "cluster that of the dense pixels. Only while the glyph's fill has a single colour, which it gets "
        "back otherwise. Updated in the browser as the view changes and never sent back to Python. False "
        "keeps the glyph's colours.",
    )
    row_column = Nullable(
        String,
        help="Column of ``source`` with each row's position in the whole dataset, for a source that holds "
        "only some of its rows (a ViewportHybrid box): hovered markers report it as their index, and a "
        "selection over the whole dataset is drawn on the markers through it.",
    )
    align_to_map = Either(
        Bool,
        Enum("auto"),
        default="auto",
        help="Snap the aggregated view to the pixel grid of a Web Mercator basemap: its ranges outward to "
        "the edges of the tile pixels of the zoom level nearest the view's resolution (256 per tile and "
        "2^z tiles across at level z, counted in device pixels), so each aggregate cell is a basemap pixel "
        "at integer zoom and a power-of-two block of them otherwise. 'auto' aligns when the plot has a "
        "TileRenderer with a Mercator tile source (hv.Tiles, WMTSTileSource); x and y must then be Web "
        "Mercator metres. See docs/notes/basemap-alignment.md.",
    )
    tile_mode = Bool(
        default=False,
        help="On a Web Mercator basemap, draw whole XYZ tiles instead of the view: each is aggregated once "
        "and cached, so panning and zooming back redraw cached tiles, and all tiles of a zoom shade with "
        "one normalization over the whole world at that zoom, so they agree at their seams. count, sum, "
        "mean, min, max and count_cat (shading 'mix') only; dynspread is not applied (spread is), and a "
        "shown selection or highlight draws the view instead. In server mode the server must answer "
        "tile requests (on_tile_request).",
    )
    tile_size = Nullable(
        Int,
        help="Tile size in device pixels in tile mode, 256 or 512; None picks 512 on screens with a pixel "
        "ratio of 1.5 or more.",
    )
    tile_server = Bool(default=False, help="Whether tile requests are answered; set by on_tile_request.")
    tile_request = Readonly(
        Nullable(Any),
        help="Tile mode in server mode: the tiles and normalization the browser asks for (see on_tile_request).",
    )
    tile_response = Nullable(Bytes, help="The aggregates answering a tile_request.")
    tile_normalization = Nullable(Any, help="The normalization answering a tile_request, or its error.")
    # Like Bokeh's image glyphs: above tiles and grid lines, and among other glyphs in the order
    # the renderers were added. HoloViews puts its tiles at "glyph", above any "image" renderer.
    level = Override(default="glyph")

    # Class defaults so Bokeh's JSON deserialization (which skips __init__) sees the same initial state.
    _aggregate_callback = None
    _aggregate_background = False
    _preview_callback = None
    _unlocked = None
    _overlay_callback = None
    _overlay_base = None
    _pending_base = None
    _overlay_request = None
    _selection_callback = None
    _hover_callback = None
    _cells_callback = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._attach_points()
        self._encode_categories()
        self._answer_seconds = OrderedDict()
        self._request_times = OrderedDict()
        self._transfers = OrderedDict()

    # Not on_change: a Python callback makes every standalone output (save, file_html,
    # json_item) warn that Python callbacks cannot work there.
    def __setattr__(self, name, value):
        # Bokeh suppresses change events for equal assignments. Reapplying a failed
        # brush must still retry, without rerunning successful or pending overlays.
        previous = None
        if name == "highlight_predicates" and getattr(self, "_overlay_base", None) is not None:
            previous = self.highlight_predicates
        super().__setattr__(name, value)
        if previous and self.highlight_predicates is previous and self._overlay_request is None:
            self._update_overlay()
        if name in ("category", "source") and self._initialized:
            self._encode_categories()
        if name in ("points_renderer", "source") and self._initialized:
            self._attach_points()

    def _attach_points(self):
        """Gives ``points_renderer`` an empty source of its own with the columns of ``source``."""
        glyph = self.points_renderer
        if glyph is None:
            return
        columns = self._points_columns()
        if glyph.data_source is self.source or not isinstance(glyph.data_source, ColumnDataSource):
            glyph.data_source = ColumnDataSource({name: [] for name in columns})
        else:
            missing = {name: [] for name in columns if name not in glyph.data_source.data}
            if missing and not any(len(v) for v in glyph.data_source.data.values()):
                glyph.data_source.data = {**glyph.data_source.data, **missing}

    def _points_columns(self):
        """The columns the browser fills points_renderer's source with: those of ``source``, and
        the coordinate and category columns before a server-mode source has them."""
        names = list(self.source.data)
        for name in (self.x, self.y, self.category):
            if name is not None and name not in names:
                names.append(name)
        return names

    def add_points(self, plot, threshold=50_000, **kwargs):
        """Adds a scatter glyph to ``plot`` that draws the rows in view once there are at most
        ``threshold`` of them, and returns its GlyphRenderer.

        ``kwargs`` go to ``plot.scatter`` (size, marker, alpha, ...). Without a ``color``,
        the markers are coloured as the aggregate is: by ``color_key`` for ``count_cat``, for
        ``count`` with the colour the image has around each (``points_density_color``),
        otherwise with the last colour of ``cmap``. Without an ``alpha`` (or ``fill_alpha`` or
        ``line_alpha``), they are faded by how much they overlap (``points_density_alpha``). An
        explicit colour (``color``, ``fill_color`` or ``line_color``) or alpha turns the matching
        option off, and the markers keep it.
        """
        if any(k in kwargs for k in ("alpha", "fill_alpha", "line_alpha")):
            self.points_density_alpha = False
        if any(k in kwargs for k in ("color", "fill_color", "line_color")):
            self.points_density_color = False
        kwargs.setdefault("color", self.points_color())
        kwargs.setdefault("x_range_name", self.x_range_name)
        kwargs.setdefault("y_range_name", self.y_range_name)
        source = ColumnDataSource({name: [] for name in self._points_columns()})
        glyph = plot.scatter(x=self.x, y=self.y, source=source, **kwargs)
        self.points_renderer = glyph
        self.points_threshold = threshold
        return glyph

    def points_color(self):
        """A colour spec for markers of these rows that matches the shading: the category's
        ``color_key`` colour for ``count_cat``, otherwise the last colour of ``cmap`` (black for
        a name Bokeh has no 256-colour palette for)."""
        if self.agg == "count_cat" and self.category is not None:
            names = self.categories or []
            key = self.color_key
            if key is None:
                n = max(len(names), 1)
                palette = [SETS1TO3[i % len(SETS1TO3)] for i in range(n)]
            elif isinstance(key, dict):
                palette = [key[name] for name in names]
            else:
                palette = list(key)
            if palette:
                # Codes are integers, so a linear mapper with one bin per code maps each to its colour.
                mapper = LinearColorMapper(palette=palette, low=-0.5, high=len(palette) - 0.5)
                return {"field": self.category, "transform": mapper}
        cmap = self.cmap
        if isinstance(cmap, list):
            return cmap[-1] if cmap else "black"
        palette = getattr(bokeh.palettes, f"{cmap[:1].upper()}{cmap[1:]}256", None)
        return palette[-1] if palette else "black"

    def on_aggregate_request(self, callback, *, background: bool = False, preview=None, unlocked=None, overlay=None):
        """Answers the browser's aggregate requests in server mode with ``callback(request)``.

        ``callback`` gets the request dict and returns an aggregate for its ranges and size:
        a ``(height, width)`` array (``(height, width, ncat)`` for count_cat) with row 0 at
        the bottom, such as a ``ds.Canvas`` aggregate, or bytes already encoded with
        ``datashader_bokeh.wire``. Returning None sends nothing. Encoded bytes keep their codec,
        except that zstd ones are recompressed with deflate unless the request has
        ``codec: "zstd"`` (see ``server_codec``); a zstd preview that cannot be recompressed is
        not sent.

        The request comes from the browser, so it is checked first: ``agg``, ``values``,
        ``category`` and ``categories`` must equal this renderer's, the ranges must be finite
        and non-empty, and width and height at most ``MAX_REQUEST_PX``; other requests are
        ignored. The dict also has ``column``, the column the reduction reads (``category``
        for count_cat, entropy and purity, otherwise ``values``), so ``datashader_rs.AggregationService.handle``
        can answer it.

        With ``overlay=service.handle_overlay``, changes to ``highlight_predicates`` request
        only the selected rows on the same canvas. The overlay callback receives the checked
        request plus ``x``, ``y`` and ``predicates``. Membership of the displayed categories
        is handled by the browser from the counts, so it never calls either callback.

        With ``background=True`` in a Bokeh server session, ``callback`` runs on a worker
        thread, so the session keeps handling events while it aggregates, and one request is
        answered at a time: a request that arrives meanwhile waits, replacing any request
        already waiting, and an answer overtaken by a newer request is dropped unsent. A pan
        or zoom then costs one answer per view the browser settles on rather than one per
        request, and no bytes go to views it has already left.

        ``preview(request)``, if given, is called first, in the session's thread, and may
        return encoded bytes whose ranges may differ from the request's (such as
        ``datashader_rs.AggregationService.preview``) or None. They are sent at once and the
        browser draws them until ``callback``'s aggregate replaces them. ``stage_counts``
        counts previews and answers sent, and answers dropped for a newer request.

        Bokeh holds the session's document lock until a frame set in a callback is written to
        the socket, which for a frame larger than the socket buffers takes as long as the link
        needs to carry it; the session's other server-side callbacks wait meanwhile.
        ``unlocked``, a context manager factory such as Panel's ``panel.io.document.unlocked``,
        is entered around setting previews and background answers in a server session, unless
        Python callbacks watch ``aggregate_response``, which only Bokeh's own dispatch notifies.
        Under ``panel serve`` (Panel 1.11 and later) it serialises the frame and writes it from
        the event loop, so the lock is released at once. Messages from the browser, such as the
        next request or a widget change, still wait behind the frame on the socket: Bokeh
        replies to each one it reads, and the reply queues behind the frame. A background
        answer written this way runs the ``on_aggregate_answered`` callbacks, and the next
        answer starts, once the socket has written it, so answers do not queue up behind a
        slow link. If ``unlocked`` has a ``queued(doc)`` method, it is called after the context
        exits and returns None if the changes were handed to the socket or to Bokeh, or an
        async function that returns once changes queued behind earlier writes are written.
        """
        self._overlay_callback = overlay
        self._overlay_base = None
        self._pending_base = None
        self._overlay_request = None
        if overlay is not None and self.highlight_predicates is None:
            self.highlight_predicates = []
        self._aggregate_callback = callback
        self._aggregate_background = background
        self._preview_callback = preview
        self._unlocked = unlocked
        if not getattr(self, "_aggregate_watching", False):
            self._aggregate_watching = True
            self.on_change("aggregate_request", lambda attr, old, new: self._answer(new))
            self.on_change("highlight_predicates", lambda attr, old, new: self._update_overlay())
            self.on_change("transfer", lambda attr, old, new: self._record_transfer(new))

    def on_aggregate_answered(self, callback):
        """Calls ``callback(request)`` after each answered aggregate request.

        Runs once the response is set (or nothing was sent because the aggregate callback
        returned None), on the session's thread, also for requests answered in the
        background; not for requests that were dropped or ignored as invalid. A background
        answer written with ``unlocked`` (see :meth:`on_aggregate_request`) runs it once the
        socket has written the response, in a locked callback of its own.
        """
        if not hasattr(self, "_answered_callbacks"):
            self._answered_callbacks = []
        self._answered_callbacks.append(callback)

    def clear_selection_geometry(self):
        """Clear the reported gesture and drawn region, including any pending tap."""
        self.geometry_clear_id += 1
        self.set_from_json("selection_geometry", None)

    def link_legend(self, legend):
        """Report clicks on a Bokeh legend with one item per category in selection_geometry.

        Use selection_policy='geometry' and legend_label matching each category name.
        A legend_field item shared by several labels cannot identify the clicked label.
        """
        # Bokeh deduplicates callbacks by identity on each legend.
        if not hasattr(self, "_legend_callback"):
            self._legend_callback = CustomJS(
                args={"renderer": self},
                code="""
                const labels = cb_obj.item.get_labels_list_from_label_prop()
                if (labels.length == 1) renderer.select_category(labels[0])
                """,
            )
        legend.js_on_event(LegendItemClick, self._legend_callback)

    def on_selection_request(self, callback):
        """Answers the browser's selection requests (server mode) with ``callback(request)``.

        ``request`` is checked first (see ``datashader_bokeh.selection.check_selection_request``):
        ``{"id", "type": "polygon", "polygon"}`` with a vertex array, a validated
        ``Polygon``, ``MultiPolygon`` or ``Circle`` with ``coordinates``, or
        ``{"id", "type": "box", "x_range", "y_range"}``. ``callback`` returns the rows inside
        the geometry as a ``datashader_rs.Selection``, a boolean array or encoded bytes; they are
        combined with the current ``selection`` by the select tool's mode (append, intersect,
        subtract or xor, see ``DatashaderBoxSelectTool``) and become ``selection``. None sends
        nothing. ``datashader_rs.AggregationService.select`` answers
        it with the same spatial index the browser uses for resident points.
        """
        self._selection_callback = callback
        if not getattr(self, "_selection_watching", False):
            self._selection_watching = True
            self.on_change("selection_request", lambda attr, old, new: self._answer_selection(new))

    def on_tile_request(self, service):
        """Answers the browser's tile requests in server mode (``tile_mode``) from ``service``, a
        ``datashader_rs.server.AggregationService`` over Web Mercator metres (or longitude and
        latitude).

        A request names the tiles ``[[z, x, y], ...]`` of one reduction, with ``tile_size`` (256
        or 512), ``tile_margin`` (the cells a spread reaches over the edge), the renderer's
        ``agg``, ``values``, ``category`` and ``categories``, an optional ``time_window``, and in
        ``normalization`` the grid level whose normalization it needs (or None). The tiles are
        answered in one ``tile_response``: the request id as a little-endian u64, then each
        tile's aggregate wire frame with its tile id (``datashader_rs.tiles.tile_id``). The
        normalization is set as ``tile_normalization`` (``{"id", "level", "cells", "span",
        "eq"}``), before the tiles; an invalid request gets ``{"id", "error"}`` there instead.
        """
        if not getattr(service, "supports_tiles", True):
            raise ValueError(f"{type(service).__name__} cannot answer tile requests (no shared normalization)")
        self._tile_service = service
        self.tile_server = True
        if not getattr(self, "_tile_watching", False):
            self._tile_watching = True
            self.on_change("tile_request", lambda attr, old, new: self._answer_tiles(new))

    def _answer_tiles(self, request):
        service = getattr(self, "_tile_service", None)
        if request is None or service is None:
            return
        rid = request.get("id") if isinstance(request, dict) else None
        try:
            checked = _checked_tiles(request, {k: getattr(self, k) for k in _REQUEST_KEYS}, self._reduction_column)
            level = checked.pop("normalization")
            if level is not None:
                norm = service.normalization({**checked, "level": level, "reduction": checked["agg"]})
                self.tile_normalization = {"id": rid, **norm.to_dict()}
            frames = [struct.pack("<Q", rid)]
            for z, x, y in checked.pop("tiles"):
                tile = {**checked, "id": tile_id(z, x, y), "tile": [z, x, y]}
                frames.append(service.handle(tile))
        except (KeyError, TypeError, ValueError) as e:
            log.warning("DatashaderRenderer: cannot answer tile request %r: %s", request, e)
            self.tile_normalization = {"id": rid, "error": str(e)}
            return
        self.tile_response = b"".join(frames)

    def on_hover_request(self, callback, *, cells=None):
        """Answers the browser's nearest-row hover requests (server mode) with ``callback(request)``.

        ``request`` is ``{"id", "x", "y", "max_dist", "k", "columns"}``, with ``columns`` this
        renderer's ``hover_columns``. ``callback`` returns ``{"rows": [...], "data": {column:
        [...]}}`` for the nearest rows, nearest first, or None; columns outside
        ``hover_columns`` are dropped. ``datashader_rs.AggregationService.nearest_rows``
        answers it.

        ``cells(request)``, if given, answers a DatashaderHoverTool's question for the
        per-category counts of one pixel of a colour-sum frame (see
        ``server_color_sum_categories``): ``request`` is ``{"id", "x_range", "y_range", "width",
        "height", "col", "row", "column"}``, the frame's ranges and size, the pixel (row 0 at
        ``y_range[0]``) and the categorical column, plus ``"time_window"`` and ``"time_unit"``
        when the frame was drawn for a time window, and ``cells`` returns the counts of the rows
        inside it, one per category, or None. ``datashader_rs.AggregationService.cell_counts`` answers it. Without
        it, count_cat frames shown by a hover tool are sent as counts.
        """
        self._hover_callback = callback
        self._cells_callback = cells
        if not getattr(self, "_hover_watching", False):
            self._hover_watching = True
            self.on_change("hover_request", lambda attr, old, new: self._answer_hover(new))

    def selection_mask(self, length):
        """``selection`` as a boolean array of ``length`` rows, or None without a selection."""
        if self.selection is None:
            return None
        mask = decode_selection(self.selection, length)
        if len(mask) != length:
            raise ValueError(f"the selection has {len(mask)} rows, expected {length}")
        return mask

    def set_selection(self, mask):
        """Sets ``selection`` from Python: a boolean array, ``datashader_rs.Selection`` or bytes."""
        self.selection = bytes(mask) if isinstance(mask, bytes | bytearray | memoryview) else encode_selection(mask)
        self.selection_id = -1

    def _answer_selection(self, request):
        callback = self._selection_callback
        if self.selection_policy == "geometry" or request is None or callback is None:
            return
        try:
            request = check_selection_request(request)
        except ValueError as e:
            log.warning("DatashaderRenderer: ignoring %s", e)
            return
        mode = request.pop("mode")
        result = callback(request)
        if result is None:
            return
        raw = isinstance(result, bytes | bytearray | memoryview)
        if mode != "replace":
            new = decode_selection(result, MAX_LEN) if raw else _bools(result)
            current = None
            if self.selection is not None:
                # The browser sets these bytes, and a few of them can declare billions of
                # rows: decode only a selection of new's length, and let new replace one of
                # other rows, as combine_selections does.
                if _selection_rows(self.selection) not in (None, len(new)):
                    mode = "replace"
                else:
                    try:
                        current = decode_selection(self.selection, len(new))
                    except ValueError:
                        current = None
            result = combine_selections(current, new, mode)
            raw = False
        if raw:
            buf = bytes(result)
        elif hasattr(result, "encode"):
            buf = result.encode()
        else:
            buf = encode_selection(result)
        # selection_id last: its change tells the browser the answer arrived, also when the
        # bytes equal the previous selection's and setting them sends nothing.
        self.selection = buf
        self.selection_id = request["id"]

    def _answer_hover(self, request):
        if request is not None and "cell" in request:
            self._answer_cell(request)
            return
        callback = self._hover_callback
        if request is None or callback is None:
            return
        tap = request.get("tap") is True
        try:
            request = check_hover_request(request, self.hover_columns)
        except ValueError as e:
            log.warning("DatashaderRenderer: ignoring %s", e)
            return
        result = callback(request)
        rows = {"rows": []} if result is None else result
        response = hover_response(request["id"], rows, self.hover_columns)
        if tap:
            response["tap"] = True
        self.hover_response = response

    def _answer_cell(self, request):
        callback = self._cells_callback
        raw = request
        try:
            request = check_cell_request(request, MAX_REQUEST_PX)
        except ValueError as e:
            log.warning("DatashaderRenderer: ignoring %s", e)
            return
        window = raw.get("time_window") if isinstance(raw, dict) else None
        if window is not None:
            if not _valid_window(window):
                log.warning("DatashaderRenderer: ignoring a cell request with an invalid time window %r", window)
                return
            request = {**request, "time_window": list(window), "time_unit": "ms"}
        counts = None
        if callback is not None and self.category is not None:
            counts = callback({**request, "column": self.category})
        counts = None if counts is None else [int(c) for c in np.asarray(counts).ravel()]
        self.hover_response = {"id": request["id"], "counts": counts}

    @property
    def _reduction_column(self):
        """The column the renderer's reduction reads: ``category`` for categorical reductions, else ``values``."""
        return self.category if self.agg in CATEGORICAL_REDUCTIONS else self.values

    def refresh(self):
        """Answers the last aggregate request again, after the server's data changed."""
        if self.aggregate_request is not None:
            self._answer(self.aggregate_request)

    def _refresh_if_current(self):
        """Answers the last aggregate request again if its reduction and columns still match."""
        last = self.aggregate_request
        if last is not None and all(last.get(k) == getattr(self, k) for k in _REQUEST_KEYS):
            self.refresh()

    def _checked_request(self, request):
        """The browser's request rebuilt from checked fields, or None if it is invalid."""
        try:
            view = _check_view(request, MAX_REQUEST_PX)
            mine = {k: getattr(self, k) for k in _REQUEST_KEYS}
            if not all(request.get(k) == v for k, v in mine.items()):
                raise ValueError("request options do not match renderer")
        except (KeyError, TypeError, ValueError):
            log.warning("DatashaderRenderer: ignoring an invalid aggregate request %r", request)
            return None
        width, height = view["width"], view["height"]
        checked = {**view, **mine, "column": self._reduction_column}
        window = request.get("time_window")
        if window is not None:
            if not _valid_window(window):
                log.warning("DatashaderRenderer: ignoring an invalid time window %r", window)
                return None
            checked["time_window"] = list(window)
            checked["time_unit"] = "ms"
        ncat = len(mine["categories"] or ())
        # A legend change must be answerable locally, even with many categories.
        summary = request.get("summary") if self.highlight_predicates is None else None
        if mine["agg"] == "count_cat" and self.shading != "mix" and summary == self.shading:
            checked["summary"] = self.shading
        elif summary == "color_sum" and self._color_sums_allowed(request, ncat, width, height):
            checked["summary"] = "color_sum"
            checked["color_key"] = [[int(v) for v in c] for c in request["color_key"]]
        raw_codecs = request.get("codecs")
        codecs = ["deflate"]
        if isinstance(raw_codecs, list) and all(isinstance(c, str) for c in raw_codecs):
            codecs = [c for c in raw_codecs if c in CODECS]
        # A compute callback that hands the request to an AggregationService gets zstd only when
        # this renderer picked it; otherwise "zstd" is dropped so the service keeps its own codec
        # (falling back to deflate if that is zstd).
        if self.server_codec == "zstd" and "zstd" in codecs and has_zstd():
            checked["codec"] = "zstd"
        else:
            codecs = [c for c in codecs if c != "zstd"]
        checked["codecs"] = codecs
        bpp = frame_bytes_per_pixel(mine["agg"], ncat, checked.get("summary"))
        if self.histogram:
            if height != 1 or view["x_range"][0] >= view["x_range"][1] or "summary" in checked:
                return None
            if mine["values"] is not None:
                bpp = 16 * max(ncat, 1)  # float64 counts and sums per bin
        size = capped_frame_size(width, height, self.max_server_pixels, self.max_server_bytes, bpp)
        if size != (width, height):
            log.debug("DatashaderRenderer: capping a %dx%d aggregate request to %dx%d", width, height, *size)
            checked["width"], checked["height"] = size
        return checked

    def _color_sums_allowed(self, request, ncat, width, height):
        """Whether a checked count_cat request offering colour sums gets them: shaded with
        'mix' and no positive color_baseline, a colour per category, hovers answered, and
        ``uses_color_sums``."""
        key = request.get("color_key")
        baseline = self.color_baseline
        ok = (
            self.agg == "count_cat"
            and self.shading == "mix"
            and (baseline is None or baseline <= 0)
            and isinstance(key, list)
            and len(key) == ncat
            and all(
                isinstance(c, list)
                and len(c) == 3
                and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 255 for v in c)
                for c in key
            )
        )
        if not ok:
            return False
        if request.get("hover") and self._cells_callback is None:
            return False
        return uses_color_sums(
            ncat, width, height, self.max_server_pixels, self.max_server_bytes, self.server_color_sum_categories
        )

    def _answer(self, request):
        callback = self._aggregate_callback
        if request is None or callback is None:
            return
        received = time.perf_counter()
        request = self._checked_request(request)
        if request is None:
            return
        # A new canvas supersedes an overlay in flight. While the base is pending,
        # selections replace one another without preempting the base computation.
        self._pending_base = request
        self._overlay_base = self._overlay_request = None
        self._request_times[request["id"]] = received
        while len(self._request_times) > 4 * TRANSFER_SAMPLES:
            self._request_times.popitem(last=False)
        preview = self._preview_callback
        if preview is not None:
            buf = preview(request)
            if buf is not None:
                try:
                    buf = self._encoded_answer(buf, request)
                except ValueError:
                    log.warning("DatashaderRenderer: not sending a preview", exc_info=True)
                    buf = None
            if buf is not None:
                unlocked = self._unlocked_factory(self.document)
                with unlocked() if unlocked is not None else nullcontext():
                    self._set_frame(request["id"], buf)
                self.stage_counts["previews"] += 1
        doc = self.document
        if self._aggregate_background and doc is not None and doc.session_context is not None:
            self._queue_answer(doc, request, callback)
            return
        t0 = time.perf_counter()
        result = callback(request)
        self._send_answer(request, result, time.perf_counter() - t0)

    @property
    def stage_counts(self):
        """``{"previews", "answers", "dropped"}``: previews and aggregates sent in server mode,
        and background answers dropped because a newer request was waiting."""
        return self.__dict__.setdefault("_stage_counts", {"previews": 0, "answers": 0, "dropped": 0})

    def _send_answer(self, request, result, seconds):
        self._set_response(request, result, seconds)
        self._answered(request)

    def _set_response(self, request, result, seconds):
        buf = self._response_bytes(request, result, seconds)
        if buf is not None:
            self._set_frame(request.get("id"), buf)
            self.stage_counts["answers"] += 1

    def _response_bytes(self, request, result, seconds):
        """The encoded frame answering ``request`` with ``result``, or None to send nothing."""
        if result is None:
            return None
        rid = request.get("id")
        if seconds is not None:
            self._answer_seconds[rid] = seconds
            while len(self._answer_seconds) > 4 * TRANSFER_SAMPLES:
                self._answer_seconds.popitem(last=False)
        if isinstance(result, bytes | bytearray | memoryview):
            buf = self._encoded_answer(result, request)
        else:
            agg, ncat = request["agg"], None
            if request.get("summary") == "color_sum" and np.ndim(getattr(result, "values", result)) == 3:
                sums = color_sums(result, request["color_key"])
                if not sums_need_counts(sums[0], sums_ncat := np.shape(result)[2]):
                    result, agg, ncat = sums, "color_sum", sums_ncat
            buf = encode_aggregate(
                result,
                agg,
                request["x_range"],
                request["y_range"],
                id=rid,
                codec=request.get("codec", "deflate"),
                ncat=ncat,
            )
        return buf

    def _set_frame(self, rid, buf):
        """Sets ``aggregate_response``, after ``aggregate_timing`` with the time since the request
        arrived. Bokeh sends both in order, so the browser reads the timing as the frame arrives."""
        self._set_timing(rid)
        self.aggregate_response = buf

    def _set_timing(self, rid):
        received = self._request_times.get(rid)
        if received is not None:
            self.aggregate_timing = {"id": rid, "ms": round((time.perf_counter() - received) * 1000, 2)}

    def _update_overlay(self):
        if self._overlay_callback is None or self._overlay_base is None:
            return
        predicates = [
            p
            for p in self.highlight_predicates or ()
            if not (self.agg == "count_cat" and p["field"] == self.category and p["op"] == "in")
        ]
        if self._overlay_request is not None and self._overlay_request["predicates"] == predicates:
            return
        if not predicates:
            self._overlay_request = None
            state = getattr(self, "_background", None)
            if state and state["waiting"] and "predicates" in state["waiting"][0]:
                state["waiting"] = None
            self.overlay_response = None
            return
        request = dict(self._overlay_base, predicates=predicates, x=self.x, y=self.y)
        self._overlay_request = request
        doc = self.document
        if self._aggregate_background and doc is not None and doc.session_context is not None:
            self._queue_answer(doc, request, self._overlay_callback)
        else:
            try:
                result = self._overlay_callback(request)
            except Exception:
                log.exception("DatashaderRenderer: overlay callback failed for request %s", request.get("id"))
                result = None
            self._set_overlay(request, result)

    def _set_overlay(self, request, result):
        if request is self._overlay_request:
            if result is None:
                self._overlay_request = None
            self.overlay_response = self._response_bytes(request, result, None)

    def _answered(self, request):
        # An unlocked write can finish after the next base has already queued.
        if self._overlay_callback is not None and request is self._pending_base:
            self._overlay_base = request
            self._update_overlay()
        for callback in getattr(self, "_answered_callbacks", ()):
            callback(request)

    @staticmethod
    def _encoded_answer(buf, request):
        """Bytes a callback already encoded, with the request's id. The browser listed the
        codecs it reads, and ``_checked_request`` set ``codec`` only if it picked zstd, so a zstd
        frame for any other request (from a cache, say) is recompressed with deflate."""
        if read_header(buf)["codec"] == "zstd" and request.get("codec") != "zstd":
            try:
                buf = to_deflate(buf)
            except ValueError as e:
                raise ValueError(
                    f"the aggregate for request {request['id']} is zstd, which the browser did not "
                    f"negotiate, and could not be recompressed with deflate: {e}"
                ) from e
        return with_id(buf, request["id"])

    def _stop_aggregate_requests(self, callback):
        if self._aggregate_callback != callback:
            return
        self._aggregate_callback = self._preview_callback = None
        background = self.__dict__.pop("_background", None)
        if background is not None and background["pool"] is not None:
            # Its answer in flight is dropped unsent.
            background["closed"] = True
            background["waiting"] = None
            background["pool"].shutdown(wait=False)

    def _queue_answer(self, doc, request, callback):
        state = self.__dict__.setdefault("_background", {"busy": False, "waiting": None, "pool": None})
        state["waiting"] = (request, callback)
        if not state["busy"]:
            self._next_answer(doc, state)

    def _next_answer(self, doc, state):
        if state["waiting"] is None:
            state["busy"] = False
            return
        (request, callback), state["waiting"] = state["waiting"], None
        state["busy"] = True
        if state["pool"] is None:
            state["pool"] = ThreadPoolExecutor(1, thread_name_prefix="datashader-aggregate")

        def done(result, seconds):
            if state.get("closed"):
                return
            gated = False
            try:
                if "predicates" in request:
                    # _set_overlay checks request identity; stage_counts tracks only base frames.
                    self._set_overlay(request, result)
                    return
                if state["waiting"] is not None:
                    # A newer request is waiting: this view is already left, so its bytes are not sent.
                    self.stage_counts["dropped"] += 1
                    return
                buf = self._response_bytes(request, result, seconds)
                if buf is None:
                    self._answered(request)
                    return
                # Send aggregate_timing in its own callback before the frame (see aggregate_timing);
                # running inside unlocked avoids waiting on another write in flight on the socket.
                unlocked = self._unlocked_factory(doc)
                with unlocked() if unlocked is not None else nullcontext():
                    self._set_timing(request.get("id"))
                doc.add_next_tick_callback(lambda: send(buf))
                gated = True
            finally:
                # Also when sending fails, or every later request would wait forever.
                if not gated:
                    self._next_answer(doc, state)

        def send(buf):
            if state.get("closed"):
                return
            gated = False
            try:
                if state["waiting"] is not None:
                    # Overtaken since done(): the browser ignores the timing sent for it.
                    self.stage_counts["dropped"] += 1
                    return
                unlocked = self._unlocked_factory(doc)
                if unlocked is None:
                    self.aggregate_response = buf
                    self.stage_counts["answers"] += 1
                    self._answered(request)
                else:
                    # Only the frame goes outside the lock: the answered callbacks' changes then
                    # reach Python listeners and follow the frame in order, in a locked callback
                    # of their own once it is written.
                    with unlocked():
                        self.aggregate_response = buf
                    self.stage_counts["answers"] += 1
                    queued = getattr(unlocked, "queued", None)
                    _after_write(doc, queued(doc) if queued is not None else None, lambda: finish(request))
                    gated = True
            finally:
                if not gated:
                    self._next_answer(doc, state)

        def finish(request):
            if state.get("closed"):
                return
            try:
                self._answered(request)
            finally:
                self._next_answer(doc, state)

        def work():
            t0 = time.perf_counter()
            try:
                result = callback(request)
            except Exception:
                log.exception("DatashaderRenderer: aggregate callback failed for request %s", request.get("id"))
                result = None
            seconds = time.perf_counter() - t0
            doc.add_next_tick_callback(lambda: done(result, seconds))

        state["pool"].submit(work)

    def _unlocked_factory(self, doc):
        """``unlocked`` (see :meth:`on_aggregate_request`) if it applies to ``doc``, else None."""
        unlocked = self._unlocked
        if unlocked is None or doc is None or doc.session_context is None:
            return None
        if self._callbacks.get("aggregate_response"):
            return None
        return unlocked

    def _record_transfer(self, report):
        """Keeps the browser's timing of one answer, net of the time the server spent on it."""
        if report is None:
            return
        try:
            rid, nbytes, ms = report["id"], report["bytes"], report["ms"]
            ok = (
                isinstance(rid, int)
                and isinstance(nbytes, int)
                and not isinstance(nbytes, bool)
                and isinstance(ms, int | float)
                and math.isfinite(ms)
                and 0 < nbytes < 2**53
                and ms > 0
            )
        except (KeyError, TypeError):
            ok = False
        if not ok:
            log.warning("DatashaderRenderer: ignoring an invalid transfer report %r", report)
            return
        if rid not in self._answer_seconds:
            return
        server_ms = self._answer_seconds[rid] * 1000
        net_ms = max(ms - server_ms, ms * (1 - MAX_SERVER_SHARE))
        # A later report for the same request counts its rows too, so it replaces the earlier one.
        self._transfers.pop(rid, None)
        self._transfers[rid] = (nbytes, net_ms)
        while len(self._transfers) > TRANSFER_SAMPLES:
            self._transfers.popitem(last=False)

    @property
    def measured_bandwidth(self):
        """Throughput the browser reported receiving answers from this server, as a ``Bandwidth``.

        Summed over the latest answers of at least ``MIN_TRANSFER_BYTES``, from the request to the
        last byte less the server's time answering it, so it includes latency and errs low. None
        before any such answer arrived.
        """
        samples = [(b, ms) for b, ms in self._transfers.values() if b >= MIN_TRANSFER_BYTES]
        if not samples:
            return None
        nbytes = sum(b for b, _ in samples)
        ms = sum(t for _, t in samples)
        return Bandwidth(mbps=nbytes * 8 / (ms * 1000), source="received", bytes=nbytes, ms=ms)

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
        if name is None or name not in source.data:
            return
        col = source.data[name]
        if np.asarray(col).dtype.kind in "iu" and getattr(col, "cat", None) is None:
            return
        codes, names = categorical_codes(col, self.categories)
        source.data[name] = codes
        self.categories = names


def _after_write(doc, queued, callback):
    """Runs ``callback()`` in a locked callback of ``doc``'s session once the session's websockets
    have written every message handed to them so far, and ``queued()``, if given, has returned.

    Bokeh's ``WSHandler`` and its ASGI transport write each message holding the socket's
    ``write_lock``, a FIFO lock that Panel's writes from the event loop take as well, so
    acquiring it after them waits for their last byte to be accepted by the socket. Messages
    Bokeh writes itself at the end of a locked callback are written before the document lock is
    released, so a locked ``callback`` follows them too. Changes still queued behind earlier
    writes have not reached the lock yet; ``queued`` waits for those.
    """
    session = getattr(doc.session_context, "session", None)
    if session is None:
        doc.add_next_tick_callback(callback)
        return

    @without_document_lock
    async def drained():
        try:
            if queued is not None:
                await queued()
            for connection in list(session._subscribed_connections):
                lock = getattr(getattr(connection, "_socket", None), "write_lock", None)
                if lock is not None:
                    # Tornado's lock and Bokeh's ASGI _WriteLock both support this form, the
                    # latter not ``async with``.
                    with await lock.acquire():
                        pass
        except Exception:
            log.exception("DatashaderRenderer: waiting for an answer to be written failed")
        finally:
            if not session.destroyed:
                doc.add_next_tick_callback(callback)

    doc.add_next_tick_callback(drained)
