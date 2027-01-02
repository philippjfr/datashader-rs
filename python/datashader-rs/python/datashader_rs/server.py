"""Server-side aggregation for clients that shade the aggregate themselves.

`AggregationService` holds the resident columns of one dataset and answers aggregate
requests (ranges, width, height, reduction, column) with the aggregate wire format that
datashader-js decodes (see ``docs/aggregate-wire-format.md``). Aggregation runs on a named
backend; ``"cpu"`` is the Rust core on rayon, ``"gpu"`` the native wgpu host of
`datashader_rs.gpu` (in builds with it), and other hosts register themselves with
`register_backend`.
"""

from __future__ import annotations

import inspect
import math
import re
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np

from ._native import (
    WIRE_VERSION,
    HilbertIndex,
    Pyramid,
    Selection,
    SpatialIndex,
    _polygon_bounds,
    _project_ranges,
    _radius_meters_bounds,
    _tiles,
    color_sum,
    decode_aggregate,
    encode_aggregate,
    lnglat_to_meters,
    mixing,
    query,
    server_aggregate,
    server_cell_counts,
    summary,
)
from .time import TimeColumn
from .zonal import Zones

__all__ = [
    "REDUCTIONS",
    "WIRE_VERSION",
    "AggregateRequest",
    "AggregationService",
    "CategorySummary",
    "aggregate",
    "backends",
    "data_origin",
    "decode_aggregate",
    "encode_aggregate",
    "register_backend",
]

REDUCTIONS = ("count", "sum", "min", "max", "mean", "count_cat", "entropy", "purity")
#: Reductions of the per-category counts: aggregated as count_cat, then reduced per pixel.
MIXING = ("entropy", "purity")
#: Supported wire-format codecs.
CODECS = ("none", "deflate", "zstd")

Backend = Callable[..., np.ndarray]
_BACKENDS: dict[str, Backend] = {}
#: The summaries of count_cat a request can ask for, by shading, and their wire reductions.
SUMMARIES = {"predominance": "predominance", "entropy": "entropy_count"}
#: What a count_cat request shaded with datashader's default colour mixing asks for: the colour
#: sums of its ``color_key`` (`datashader_rs.color_sum`), 4 planes whatever the categories.
COLOR_SUM = "color_sum"
# Backends that compute summaries themselves (``reduction="predominance"`` or
# ``"entropy_count"``); the others aggregate count_cat and the summary is computed from it on
# the CPU.
_SUMMARY_BACKENDS: set[str] = set()
# Backends that aggregate colour sums themselves (``reduction="color_sum"`` with ``colors``).
_COLOR_SUM_BACKENDS: set[str] = set()


@dataclass(frozen=True)
class CategorySummary:
    """What one shading needs of a count_cat aggregate (see `datashader_rs.summary` and
    `datashader_rs.color_sum`): a ``(planes, height, width)`` uint32 array, its wire reduction
    (``"predominance"``, ``"entropy_count"`` or ``"color_sum"``) and the number of categories.
    `AggregationService` answers requests with ``"summary"`` set with it."""

    data: np.ndarray
    reduction: str
    ncat: int


def register_backend(name: str, fn: Backend, *, summary: bool = False, color_sum: bool = False) -> None:
    """Make ``fn`` available as ``backend=name``.

    ``fn`` is called like `datashader_rs.server.aggregate` without ``backend`` and ``mask``
    (``x, y, *, x_range, y_range, width, height, reduction, values, codes, ncat, origin``,
    with contiguous float32 or float64 columns and int32 codes) and returns the aggregate as
    a numpy array: uint32 for count and count_cat, float with NaN for empty cells otherwise.
    When ``origin`` is not None, ``x`` and ``y`` are float32 offsets from it and the backend
    bins with datashader.js's float32 rule. A backend that takes a ``coordinates`` keyword gets
    ``coordinates="mercator"`` when ``x`` and ``y`` are projected Web Mercator metres (float64),
    so it can keep street-level precision; others get the same float64 columns without it.
    With ``summary=True`` it also builds the
    ``"predominance"`` and ``"entropy_count"`` summaries, and with ``color_sum=True`` the
    ``"color_sum"`` planes of the ``colors`` keyword; otherwise those come from its count_cat.
    """
    _BACKENDS[name] = fn
    for flag, backends_with in ((summary, _SUMMARY_BACKENDS), (color_sum, _COLOR_SUM_BACKENDS)):
        if flag:
            backends_with.add(name)
        else:
            backends_with.discard(name)


def backends() -> list[str]:
    """Names of the registered backends."""
    return list(_BACKENDS)


register_backend("cpu", server_aggregate, color_sum=True)

try:
    from . import gpu as _gpu
except ImportError:
    pass
else:
    register_backend("gpu", _gpu._server_backend, summary=True)


def _float_column(col: Any, dtype: np.dtype | None = None) -> np.ndarray:
    # pyarrow arrays and chunked arrays convert through __array__ (zero-copy when there are
    # no nulls and a single chunk); nulls become NaN.
    if hasattr(col, "to_numpy") and not isinstance(col, np.ndarray):
        try:
            col = col.to_numpy(zero_copy_only=False)
        except TypeError:
            col = col.to_numpy()
    arr = np.asarray(col)
    if dtype is None:
        dtype = arr.dtype if arr.dtype in (np.float32, np.float64) else np.dtype(np.float64)
    return np.ascontiguousarray(arr, dtype=dtype)


def _coordinates(x, y, coordinates):
    """Float coordinate columns as the kernels bin them: 'lnglat' degrees projected to float64
    Web Mercator metres, 'mercator' metres as float64, 'cartesian' as given."""
    if coordinates == "lnglat":
        return lnglat_to_meters(_float_column(x), _float_column(y))
    if coordinates not in ("cartesian", "mercator"):
        raise ValueError(f"unknown coordinates {coordinates!r}")
    x = _float_column(x, np.float64 if coordinates == "mercator" else None)
    return x, _float_column(y, x.dtype)


def data_origin(x, y) -> tuple[float, float]:
    """The origin datashader.js picks on upload: the smallest finite value of each column, NaN
    and infinities ignored, and 0 where there is none."""

    def lo(col):
        arr = np.asarray(col, dtype=np.float64)
        m = float(np.min(arr, where=np.isfinite(arr), initial=np.inf))
        return m if np.isfinite(m) else 0.0

    return (lo(x), lo(y))


def _offsets(col: np.ndarray, origin: float) -> np.ndarray:
    """float32 offsets from ``origin``, subtracted in float64 as datashader.js does."""
    return np.ascontiguousarray(np.asarray(col, dtype=np.float64) - origin, dtype=np.float32)


_PROJECTED_ORIGIN = "origin applies to cartesian coordinates; projected coordinates are binned in float64"


def _origin(origin, x, y, coordinates="cartesian") -> tuple[float, float] | None:
    if origin is None:
        return None
    if coordinates != "cartesian":
        # Projected points are binned in float64 here and in every browser backend, so there
        # is no float32 rule to match; a per-dataset float32 origin would only lose metres.
        raise ValueError(_PROJECTED_ORIGIN)
    if isinstance(origin, str):
        if origin != "min":
            raise ValueError(f"origin must be None, 'min' or (x, y), got {origin!r}")
        return data_origin(x, y)
    ox, oy = map(float, origin)
    if not (np.isfinite(ox) and np.isfinite(oy)):
        raise ValueError(f"origin must be finite, got {origin!r}")
    return (ox, oy)


def _int32_codes(codes: Any) -> np.ndarray:
    """Convert category codes to contiguous int32, mapping values outside int32 or non-integers to -1."""
    arr = np.asarray(codes)
    if arr.dtype in (np.int8, np.uint8, np.int16, np.uint16, np.int32):
        return np.ascontiguousarray(arr, dtype=np.int32)
    i32 = np.iinfo(np.int32)
    if arr.dtype.kind == "i":
        valid = (arr >= i32.min) & (arr <= i32.max)
    elif arr.dtype.kind == "u":
        valid = arr <= i32.max
    elif arr.dtype.kind == "f":
        arr = arr.astype(np.float64, copy=False)
        valid = np.isfinite(arr) & (arr >= i32.min) & (arr <= i32.max) & (np.floor(arr) == arr)
    else:
        raise TypeError(f"category codes must be numeric, got dtype {arr.dtype}")
    out = np.full(arr.shape, -1, dtype=np.int32)
    out[valid] = arr[valid]
    return out


def _extract_categories(col: Any) -> tuple[np.ndarray, list] | None:
    """Raw category codes and labels from a pandas Categorical or Arrow dictionary column, or None."""
    if hasattr(col, "cat"):
        col = col.cat
    if hasattr(col, "codes") and hasattr(col, "categories"):
        return np.asarray(col.codes), list(col.categories)
    arrow_type = getattr(col, "type", None)
    if arrow_type is not None and type(arrow_type).__name__ != "DictionaryType":
        return None
    if hasattr(col, "combine_chunks"):
        col = col.combine_chunks()
    if hasattr(col, "indices") and hasattr(col, "dictionary"):
        idx = col.indices.to_numpy(zero_copy_only=False)
        idx = np.where(np.isnan(idx), -1, idx) if idx.dtype.kind == "f" else idx
        return idx, col.dictionary.to_pylist()
    return None


def aggregate(
    x,
    y,
    *,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    width: int,
    height: int,
    reduction: str = "count",
    values=None,
    codes=None,
    ncat: int | None = None,
    mask=None,
    backend: str = "cpu",
    origin=None,
    colors=None,
    coordinates="cartesian",
    range_coordinates="mercator",
) -> np.ndarray:
    """Aggregate points into a ``(height, width)`` grid, ``(height, width, ncat)`` for
    count_cat, matching ``ds.Canvas.points`` with the same ranges. ``entropy`` and
    ``purity`` (see `datashader_rs.mixing`) aggregate count_cat and reduce each pixel's
    counts to one float64, NaN for empty pixels. ``color_sum`` returns the ``(4, height,
    width)`` colour sums of count_cat with one of ``colors`` per category
    (`datashader_rs.color_sum`).

    ``x``, ``y`` and ``values`` are numpy or Arrow columns (float32 is used as is, anything
    else becomes float64); ``codes`` are int32 category codes for count_cat. ``mask`` is
    an optional boolean array of the rows to include.

    ``origin`` (``(x, y)``, or ``"min"`` for the data minimum) bins like datashader.js in the
    browser instead: coordinates become float32 offsets from the origin, values float32, and
    pixels follow the browser's float32 arithmetic, so the result equals the browser's
    aggregate of the same points uploaded with the same origin.

    ``coordinates="lnglat"`` takes ``x`` and ``y`` as longitude and latitude in degrees and
    projects them to float64 Web Mercator metres first (``datashader.utils.lnglat_to_meters``);
    ``"mercator"`` takes metres and keeps them float64. ``range_coordinates="lnglat"`` gives
    the ranges in degrees too. Projected points always bin in float64, so they take no
    ``origin``.
    """
    x_range, y_range = _project_ranges(tuple(x_range), tuple(y_range), range_coordinates)
    x, y = _coordinates(x, y, coordinates)
    origin = _origin(origin, x, y, coordinates)
    if origin is not None:
        x, y = _offsets(x, origin[0]), _offsets(y, origin[1])
    if values is not None:
        values = _float_column(values, x.dtype)
    return _dispatch(
        x,
        y,
        x_range=x_range,
        y_range=y_range,
        width=width,
        height=height,
        reduction=reduction,
        values=values,
        codes=codes,
        ncat=ncat,
        mask=mask,
        backend=backend,
        origin=origin,
        colors=colors,
        projected=coordinates != "cartesian",
    )


def _takes(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def _dispatch(
    x,
    y,
    *,
    x_range,
    y_range,
    width,
    height,
    reduction,
    values,
    codes,
    ncat,
    mask,
    backend,
    origin,
    colors=None,
    projected=False,
):
    """Runs a backend on converted columns (float32 offsets when ``origin`` is set, float64
    Web Mercator metres when ``projected``)."""
    wire_summaries = tuple(SUMMARIES.values())
    if reduction not in REDUCTIONS and reduction not in (*wire_summaries, COLOR_SUM):
        raise ValueError(f"unknown reduction {reduction!r}, expected one of {REDUCTIONS}")
    measure = None
    on_device = backend in _SUMMARY_BACKENDS and mask is None
    if reduction in MIXING or (reduction in wire_summaries and not on_device):
        measure, reduction = reduction, "count_cat"
    kw = {}
    if reduction == COLOR_SUM:
        if colors is None or ncat is None:
            raise ValueError("color_sum needs colors and a categorical column")
        if backend in _COLOR_SUM_BACKENDS and not isinstance(mask, Selection):
            kw["colors"] = colors
        else:
            measure, reduction = COLOR_SUM, "count_cat"
    try:
        fn = _BACKENDS[backend]
    except KeyError:
        raise ValueError(f"unknown backend {backend!r}, registered: {backends()}") from None
    if codes is not None:
        codes = _int32_codes(codes)
    if isinstance(mask, Selection):
        # The selected kernels iterate set bits directly, without gathering row arrays.
        fn = server_aggregate
        kw["selection"] = mask
    elif mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != x.shape:
            raise ValueError(f"mask has shape {mask.shape}, expected {x.shape}")
        x, y = x[mask], y[mask]
        values = None if values is None else values[mask]
        codes = None if codes is None else codes[mask]
    if origin is not None:
        if not _takes(fn, "origin"):
            raise ValueError(f"backend {backend!r} cannot bin with an origin (browser parity)")
        kw["origin"] = origin
    if projected and _takes(fn, "coordinates"):
        kw["coordinates"] = "mercator"
    out = fn(
        x,
        y,
        x_range=tuple(map(float, x_range)),
        y_range=tuple(map(float, y_range)),
        width=int(width),
        height=int(height),
        reduction=reduction,
        values=values,
        codes=codes,
        ncat=ncat,
        **kw,
    )
    if measure in wire_summaries:
        kind = "entropy" if measure == "entropy_count" else measure
        return CategorySummary(summary(np.ascontiguousarray(out, dtype=np.uint32), kind), measure, int(ncat))
    if measure == COLOR_SUM:
        return CategorySummary(color_sum(np.ascontiguousarray(out, dtype=np.uint32), colors), COLOR_SUM, int(ncat))
    if reduction in (*wire_summaries, COLOR_SUM):
        return CategorySummary(out, reduction, int(ncat))
    if measure is not None:
        out = mixing(np.ascontiguousarray(out, dtype=np.uint32), measure)
    return out


_DIGITS = re.compile(r"-?[0-9]+")


def _count(bound):
    """A window bound, with a string of decimal digits read as an exact count."""
    if isinstance(bound, str) and _DIGITS.fullmatch(bound):
        return int(bound)
    return bound


@dataclass(frozen=True)
class AggregateRequest:
    """One aggregate request from a client.

    As JSON: ``{"id": 3, "x_range": [x0, x1], "y_range": [y0, y1], "width": 800,
    "height": 600, "reduction": "mean", "column": "v"}``; ``column`` names the values
    column for sum/min/max/mean (and optionally count), or the categorical column for
    count_cat. The keys ``agg``, ``values`` and ``category`` are accepted as aliases of
    ``reduction`` and ``column``; a missing or null ``id`` is 0. ``"summary":
    "predominance"`` or ``"entropy"`` on a count_cat request asks for what that shading needs
    (`CategorySummary`) instead of the counts: about a third fewer bytes on the wire than
    count_cat of five categories, and half the decoded bytes. ``"summary": "color_sum"`` with
    ``"color_key"``, one ``[r, g, b]`` per category, asks for the colour sums that datashader's
    default colour mixing needs: 4 planes whatever the number of categories. Where they cannot
    stand in for the counts (every pixel holds at least ``ncat`` points, so datashader's
    default ``color_baseline`` may not be 0) the counts are sent instead.

    ``"time_window": [start, end]`` aggregates only the rows of the service's time column with
    ``start <= t < end`` (null for an open side). The bounds are numbers of ``"time_unit"``
    since the epoch, milliseconds by default (what Bokeh's date sliders and JavaScript's
    ``Date`` use), strings of decimal digits holding such a count exactly (for nanosecond
    bounds past 2^53, which a JSON number would round), or ISO strings.

    ``"tile": [z, x, y]`` asks for XYZ tile ``z/x/y`` (rows from the north) instead of ranges:
    ``"tile_size"`` (256 or 512) pixels a side on the cells of its grid level, widened by
    ``"tile_margin"`` cells on each side (0 to 64, for spreading across the tile's edges), with
    the tile's id (``datashader_rs.tiles.tile_id``) as the request id unless one is given.
    """

    x_range: tuple[float, float]
    y_range: tuple[float, float]
    width: int
    height: int
    reduction: str = "count"
    column: str | None = None
    id: int = 0
    summary: str | None = None
    color_key: tuple[tuple[int, int, int], ...] | None = None
    codec: str | None = None
    codecs: tuple[str, ...] | None = None
    time_window: tuple[Any, Any] | None = None
    time_unit: str = "ms"

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> AggregateRequest:
        summary = d.get("summary")
        key = d.get("color_key") if summary == COLOR_SUM else None
        codec = d.get("codec")
        raw_codecs = d.get("codecs")
        codecs = (
            tuple(c for c in raw_codecs if isinstance(c, str) and c in CODECS)
            if isinstance(raw_codecs, (list, tuple))
            else None
        )
        window = d.get("time_window")
        if window is not None:
            if not isinstance(window, (list, tuple)) or len(window) != 2:
                raise ValueError(f"time_window must be [start, end], got {window!r}")
            window = tuple(_count(v) for v in window)
        tile = d.get("tile")
        if tile is not None:
            width, height, xr, yr, rid = _tile_request(d, tile)
        else:
            xr, yr = _project_ranges(
                tuple(map(float, d["x_range"])),
                tuple(map(float, d["y_range"])),
                d.get("range_coordinates") or "mercator",
            )
            width, height, rid = int(d["width"]), int(d["height"]), int(d.get("id") or 0)
        return cls(
            x_range=xr,
            y_range=yr,
            width=width,
            height=height,
            reduction=str(d.get("reduction") or d.get("agg") or "count"),
            column=d.get("column") or d.get("values") or d.get("category"),
            id=rid,
            summary=summary if summary in SUMMARIES or (summary == COLOR_SUM and key) else None,
            color_key=None if key is None else tuple((int(r), int(g), int(b)) for r, g, b in key),
            codec=codec if codec in CODECS else None,
            codecs=codecs,
            time_window=window,
            time_unit=str(d.get("time_unit") or "ms"),
        )


def _tile_request(d, tile):
    """Width, height, ranges and id of a tile request."""
    if not isinstance(tile, (list, tuple)) or len(tile) != 3 or not all(isinstance(v, int) for v in tile):
        raise ValueError(f"tile must be [z, x, y] integers, got {tile!r}")
    size = d.get("tile_size") or 256
    margin = d.get("tile_margin") or 0
    if size not in (256, 512):
        raise ValueError(f"tile_size must be 256 or 512, got {size!r}")
    if not (isinstance(margin, int) and 0 <= margin <= 64):
        raise ValueError(f"tile_margin must be an integer between 0 and 64, got {margin!r}")
    z, x, y = tile
    if min(z, x, y) < 0:
        raise ValueError(f"tile indices must not be negative, got {tile!r}")
    _, xr, yr, width, height = _tiles.tile_grid(z, x, y, size, margin)
    rid = d.get("id")
    return width, height, xr, yr, _tiles.tile_id(z, x, y) if rid is None else int(rid)


def _or_default(value, default):
    return default if value is None else value


def _shape_item(shape, key):
    try:
        return shape[key]
    except KeyError:
        raise ValueError(f"a {shape.get('type')!r} shape needs {key!r}") from None


def _box_meters(x_range, y_range):
    """A box in degrees in Web Mercator metres, latitudes not clamped (both axes are
    monotone, so the points inside are those of the box in degrees)."""
    x, y = lnglat_to_meters(np.array(x_range, np.float64), np.array(y_range, np.float64))
    return (float(x[0]), float(x[1])), (float(y[0]), float(y[1]))


def _spatial_query(shape, *, strict, coordinates="cartesian"):
    """A selection shape as ``(query, bounds)``: ``query(index)`` returns the bitmask of a
    ``SpatialIndex`` or ``HilbertIndex``, and ``bounds()`` an ``(x_range, y_range)`` holding
    every point it can select.

    Shapes are the select tools' ``{"type": "polygon", "polygon"}`` and ``{"type": "box",
    "x_range", "y_range"}``, the GeoJSON-like ``Box``, ``Circle``, ``Polygon`` and
    ``MultiPolygon`` of ``within`` predicates, and GeoJSON ``Feature`` and
    ``FeatureCollection``. ``strict`` leaves out points on polygon edges.

    ``coordinates`` is the service's: its index holds Web Mercator metres unless it is
    ``"cartesian"``. Boxes and polygons are in the indexed units, like aggregate ranges, or in
    longitude and latitude degrees with ``"range_coordinates": "lnglat"`` in the shape.
    """
    kind = shape.get("type")
    range_coordinates = _or_default(shape.get("range_coordinates"), "mercator")
    if range_coordinates not in ("cartesian", "mercator", "lnglat"):
        raise ValueError(f"range_coordinates must be 'cartesian', 'mercator' or 'lnglat', got {range_coordinates!r}")
    degrees = range_coordinates == "lnglat"
    if kind in ("box", "Box"):
        if "coordinates" in shape:
            (x0, y0), (x1, y1) = shape["coordinates"]
            x_range, y_range = (min(x0, x1), max(x0, x1)), (min(y0, y1), max(y0, y1))
        else:
            x_range, y_range = tuple(_shape_item(shape, "x_range")), tuple(_shape_item(shape, "y_range"))
        if degrees:
            x_range, y_range = _box_meters(x_range, y_range)
        return (lambda index: index.select_box(x_range, y_range)), lambda: (x_range, y_range)
    if kind in ("Circle", "circle", "radius"):
        center = _or_default(shape.get("center"), shape.get("coordinates"))
        if center is None or "radius" not in shape:
            raise ValueError("a circle needs a center and radius")
        (cx, cy), r = center, shape["radius"]
        # Checked here rather than by the index, which a file-backed service never calls
        # when no row group meets the circle. Booleans are Real but not JSON numbers.
        if not (
            all(isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v) for v in (cx, cy, r)) and r >= 0
        ):
            raise ValueError("circle needs a finite center and a finite radius >= 0")
        # An explicit None (JSON null) means the default, as for the browser's shapes.
        units = _or_default(shape.get("units"), "data")
        if units == "meters":
            points = _or_default(shape.get("projection"), "lnglat")
            if points not in ("lnglat", "mercator"):
                raise ValueError(f"projection must be 'lnglat' or 'mercator', got {points!r}")
            # A projected service holds Web Mercator metres whatever the client assumed.
            if coordinates != "cartesian":
                points = "mercator"
            return (
                lambda index: index.select_radius_meters(cx, cy, r, coordinates=points),
                lambda: _radius_meters_bounds(cx, cy, r, coordinates=points),
            )
        if units != "data":
            raise ValueError(f"unknown radius units {units!r}")
        if degrees:
            raise ValueError("a circle in data units takes no range_coordinates; use units='meters'")
        return (lambda index: index.select_radius(cx, cy, r)), lambda: ((cx - r, cx + r), (cy - r, cy + r))
    if kind in ("Polygon", "MultiPolygon") and "polygon" not in shape:
        # Read as GeoJSON, so positions may carry elevation.
        polygon = {"type": kind, "coordinates": _shape_item(shape, "coordinates")}
    elif kind in ("polygon", "multipolygon", "Polygon", "MultiPolygon"):
        polygon = shape["polygon"] if "polygon" in shape else _shape_item(shape, "coordinates")
    elif kind in ("Feature", "FeatureCollection"):
        polygon = {k: v for k, v in shape.items() if k != "range_coordinates"}
    else:
        raise ValueError(f"unknown selection type {kind!r}")
    rc = "lnglat" if degrees else None
    return (
        lambda index: index.select_polygon(polygon, strict=strict, range_coordinates=rc),
        lambda: _polygon_bounds(polygon, range_coordinates=rc),
    )


def _ulps(v: float) -> float:
    return 8 * np.finfo(np.float64).eps * max(abs(v), 1.0)


class AggregationService:
    """Resident columns of one dataset, aggregated on request.

    >>> svc = AggregationService(df["x"], df["y"], {"v": df["v"], "cat": df["cat"]})
    >>> payload = svc.handle({"id": 1, "x_range": [0, 1], "y_range": [0, 1],
    ...                       "width": 800, "height": 600, "reduction": "mean",
    ...                       "column": "v"})

    Columns are converted once: float32 coordinates stay float32, everything else becomes
    float64; categorical columns (pandas Categorical, Arrow dictionary) become int32 codes.
    ``max_cells`` caps ``width * height * ncat`` per request so a client cannot ask for an
    arbitrarily large grid. ``value_dtype="float32"`` sends float aggregates as float32,
    half the bytes at float32 precision, which is what the browser shades in anyway.

    ``predicate_columns`` holds additional numeric columns for ``select_predicates`` and
    ``handle_overlay`` without casting them to the coordinate dtype. Use it for integer
    identifiers such as MMSI numbers or float64 range columns on float32 plots.
    For a field in both mappings, predicates use the original precision in
    ``predicate_columns`` and aggregates use the converted values in ``columns``.

    ``origin`` makes the aggregates identical to the browser's: ``"min"`` (the data minimum,
    as datashader.js picks it) or an ``(x, y)`` pair. The float32 offsets of the coordinates
    from it are kept next to them (``x`` and ``y`` stay absolute), values are binned as
    float32, pixels follow datashader.js's float32 rule, and float aggregates go out as
    float32 unless ``value_dtype`` says otherwise. Give the browser the same origin
    (``DatashaderRenderer.origin = svc.origin``) so that both sides offset from the same
    point. With ``origin=None`` (the default) aggregates match ``ds.Canvas.points``.

    ``coordinates="lnglat"`` projects longitude and latitude columns to float64 Web Mercator
    metres once, here (``"mercator"`` keeps metres as float64); requests then give ranges
    in metres, or in degrees with ``"range_coordinates": "lnglat"``. Projected points bin in
    float64 and take no ``origin``.

    Once ``index`` has been built (by a selection, a hover or by reading it), a request whose
    view holds at most ``index_share`` of the rows aggregates only those rows, found with the
    index, on the CPU; wider views go to ``backend`` over every row. ``index_share=0`` turns
    this off.

    ``spatial_index="hilbert"`` says the columns are already in Hilbert order
    (``RowOrder.hilbert``, applied to every column): ``index`` is then a ``HilbertIndex``,
    and a view's rows are a few contiguous slices rather than a gather over scattered rows.
    The view is checked against ``index_share`` by the rows of those slices, which can hold
    a few more points than the view.

    ``time`` is a timestamp column (numpy ``datetime64``, pandas or Arrow timestamps, or
    integers with ``time_unit``; see `datashader_rs.time.to_epoch`). A request with a
    ``time_window`` then aggregates only the rows inside it, filtered by a bitmask without
    copying any column; a time-sorted column finds the window by binary search. Windowed
    requests skip the pyramid preview and the index shortcut, which cover every row.

    ``codec`` is the wire codec of the responses: ``"deflate"`` (the default), ``"zstd"`` or
    ``"none"``, at ``level`` (``None`` picks the codec's default; ``level`` applies only to
    that codec). zstd goes only to requests whose ``codecs`` list includes ``"zstd"``: with
    ``codec="zstd"``, any other request (including one without ``codecs``) gets deflate, so
    clients without the datashader-wasm decoder still read the response. A request may also
    carry ``codec: "zstd"`` together with such a ``codecs`` list (as datashader-bokeh's
    renderer sends after negotiating) to get zstd from a service of another codec. Any other
    ``codec`` value on a request is ignored.
    """

    #: Whether `normalization` can answer, so the service can back tile mode (`TileService`,
    #: ``DatashaderRenderer.on_tile_request``).
    supports_tiles = True

    def __init__(
        self,
        x,
        y,
        columns: Mapping[str, Any] | None = None,
        *,
        backend: str = "cpu",
        codec: str = "deflate",
        level: int | None = None,
        max_cells: int = 64_000_000,
        value_dtype: str | None = None,
        origin=None,
        coordinates="cartesian",
        index_share: float = 0.1,
        pyramid_budget: int = 256 << 20,
        spatial_index: str = "grid",
        predicate_columns: Mapping[str, Any] | None = None,
        time=None,
        time_unit: str | None = None,
    ):
        self.x, self.y = _coordinates(x, y, coordinates)
        self.coordinates = coordinates
        self.origin = _origin(origin, self.x, self.y, coordinates)
        # What the backend bins: the columns themselves, or their float32 offsets from the
        # origin. x and y stay absolute for anything else that reads them (spatial queries).
        self._bx, self._by = self.x, self.y
        if self.origin is not None:
            self._bx = _offsets(self.x, self.origin[0])
            self._by = _offsets(self.y, self.origin[1])
        self._binned_values: dict[str, np.ndarray] = {}
        if self.y.shape != self.x.shape:
            raise ValueError("x and y must have the same length")
        self._values: dict[str, np.ndarray] = {}
        self._categories: dict[str, tuple[np.ndarray, int]] = {}
        self._category_labels: dict[str, list] = {}
        self._pyramids: dict[tuple[str, str | None], Pyramid | None] = {}
        self._pyramid_lock = threading.Lock()
        self._pyramid_freed = threading.Condition(self._pyramid_lock)
        self._pyramid_builds: dict[tuple[str, str | None], Future] = {}
        self._pyramid_reserved: dict[tuple[str, str | None], int] = {}
        self._columns_version = 0
        self.add_columns(columns or {})
        # Entity ids must not pass through the coordinate dtype (often float32).
        self._predicate_columns = {k: np.ascontiguousarray(v) for k, v in (predicate_columns or {}).items()}
        for name, col in self._predicate_columns.items():
            if col.shape != self.x.shape or col.dtype.kind not in "iuf":
                raise ValueError(f"predicate column {name!r} must be a numeric array of length {len(self)}")
        self.backend = backend
        if codec not in CODECS:
            raise ValueError(f"unknown codec {codec!r}, expected one of {CODECS}")
        self.codec = codec
        self.level = level
        self.max_cells = max_cells
        if value_dtype is None:
            value_dtype = "float64" if self.origin is None else "float32"
        if value_dtype not in ("float32", "float64"):
            raise ValueError(f"value_dtype must be float32 or float64, got {value_dtype!r}")
        self.value_dtype = np.dtype(value_dtype)
        if spatial_index not in ("grid", "hilbert"):
            raise ValueError(f"spatial_index must be 'grid' or 'hilbert', got {spatial_index!r}")
        self.spatial_index = spatial_index
        self._index: SpatialIndex | HilbertIndex | None = None
        if not 0 <= index_share <= 1:
            raise ValueError(f"index_share must be between 0 and 1, got {index_share}")
        self.index_share = float(index_share)
        self.pyramid_budget = int(pyramid_budget)
        self._zones: dict[str, Zones] = {}
        self.time: TimeColumn | None = None
        if time is not None:
            self.time = time if isinstance(time, TimeColumn) else TimeColumn(time, time_unit)
            if len(self.time) != len(self.x):
                raise ValueError(f"time has length {len(self.time)}, expected {len(self.x)}")

    @classmethod
    def from_parquet(cls, source, **kwargs) -> AggregationService:
        """A service over a Parquet file written by `datashader_rs.parquet.write_parquet` (a
        path or a `ParquetPoints`), reading only the row groups each request needs: see
        `datashader_rs.parquet.ParquetAggregationService` for the keywords."""
        from .parquet import ParquetAggregationService

        return ParquetAggregationService(source, **kwargs)

    def __len__(self) -> int:
        return len(self.x)

    def add_columns(self, columns: Mapping[str, Any]) -> None:
        """Adds value or categorical columns, converted as the constructor's ``columns``. A
        column already there is not replaced: its aggregates may be cached in a pyramid."""
        values, categories, labels = {}, {}, {}
        for name, col in columns.items():
            if name in self._values or name in self._categories:
                raise ValueError(f"column {name!r} is already there")
            cat = _extract_categories(col)
            if cat is not None:
                codes, cats = cat
                categories[name] = (_int32_codes(codes), len(cats))
                labels[name] = cats
            else:
                values[name] = _float_column(col, self.x.dtype)
        for name, arr in [*values.items(), *((k, c) for k, (c, _) in categories.items())]:
            if len(arr) != len(self.x):
                raise ValueError(f"column {name!r} has length {len(arr)}, expected {len(self.x)}")
        added = set(values) | set(categories)
        with self._pyramid_lock:
            self._values.update(values)
            self._categories.update(categories)
            self._category_labels.update(labels)
            if added:
                self._columns_version += 1
                for key in [k for k, p in self._pyramids.items() if p is None and k[1] in added]:
                    del self._pyramids[key]

    def category_codes(self, name: str) -> tuple[np.ndarray, int]:
        """The int32 codes of a categorical column and its number of categories."""
        if name not in self._categories:
            raise KeyError(f"no categorical column {name!r}")
        return self._categories[name]

    def aggregate(self, request: AggregateRequest | Mapping[str, Any], mask=None) -> np.ndarray | CategorySummary:
        req = request if isinstance(request, AggregateRequest) else AggregateRequest.from_dict(request)
        mask = self._window_mask(req, mask)
        values, codes, ncat = self._columns_for(req.reduction, req.column, cache=True)
        x, y, backend = self._bx, self._by, self.backend
        take = None if mask is not None else self._view_rows(req)
        if take is not None:
            x, y, backend = take(x), take(y), "cpu"
            values = None if values is None else take(values)
            codes = None if codes is None else take(codes)
        return self._aggregate_rows(req, x, y, values, codes, ncat, mask, backend)

    def _window_mask(self, req: AggregateRequest, mask=None):
        """``mask`` limited to the request's time window, as a `Selection`; ``mask`` itself
        when the request has none."""
        if req.time_window is None:
            return mask
        if self.time is None:
            raise ValueError("a time_window needs a service with a time column (time=...)")
        within = mask
        if mask is not None and not isinstance(mask, Selection):
            within = Selection.from_bools(np.ascontiguousarray(mask, dtype=bool))
        start, end = req.time_window
        return self.time.select(start, end, unit=req.time_unit, within=within)

    def _aggregate_rows(self, req, x, y, values, codes, ncat, mask, backend):
        """Aggregates ``req`` over these binned columns on ``backend``."""
        # Colour sums made from the points take 4 cells a pixel; other backends make them from
        # the counts. The counts a dense view falls back to hold at least ncat points a pixel,
        # so they are no larger than the columns.
        summary_red = self._summary_reduction(req, ncat)
        sums = summary_red == COLOR_SUM and backend in _COLOR_SUM_BACKENDS and not isinstance(mask, Selection)
        cells = req.width * req.height * (4 if sums else ncat or 1)
        if cells > self.max_cells:
            raise ValueError(f"request for {cells} cells exceeds max_cells={self.max_cells}")
        common = dict(
            x_range=req.x_range,
            y_range=req.y_range,
            width=req.width,
            height=req.height,
            codes=codes,
            ncat=ncat,
            mask=mask,
            backend=backend,
            origin=self.origin,
            projected=self.coordinates != "cartesian",
        )
        out = _dispatch(x, y, reduction=summary_red or req.reduction, values=values, colors=req.color_key, **common)
        if isinstance(out, CategorySummary) and out.reduction == COLOR_SUM and _sums_need_counts(out.data[0], ncat):
            out = _dispatch(x, y, reduction="count_cat", values=None, **common)
        return out

    @staticmethod
    def _summary_reduction(req: AggregateRequest, ncat: int | None = None) -> str | None:
        """The wire reduction of the summary ``req`` asks for, or None."""
        if req.summary is None or req.reduction != "count_cat":
            return None
        if req.summary == COLOR_SUM:
            if req.color_key is None or (ncat is not None and len(req.color_key) < ncat):
                return None
            return COLOR_SUM
        return SUMMARIES[req.summary]

    def _view_rows(self, req: AggregateRequest):
        """A function that takes the rows the index finds around the request's view from a
        column, or None when there are too many.

        For sums and means the rows are in row order, so that float sums add up in the order
        of a scan over every row; Hilbert ranges always are.
        """
        if self._index is None or self.index_share == 0:
            return None
        limit = int(len(self) * self.index_share)
        box = _view_box(req, self.origin)
        if isinstance(self._index, HilbertIndex):
            cover = self._index.cover_box(*box)
            if int((cover[:, 1] - cover[:, 0]).sum()) > limit:
                return None
            return lambda col: _take_ranges(col, cover)
        if self._index.count_box(*box, limit=limit) > limit:
            return None
        rows = self._index.rows_box(*box)
        if req.reduction in ("sum", "mean"):
            rows.sort()
        return lambda col: col[rows]

    def handle(self, request: AggregateRequest | Mapping[str, Any], mask=None) -> bytes:
        """Aggregate and encode one request; the bytes carry the request id back."""
        req = request if isinstance(request, AggregateRequest) else AggregateRequest.from_dict(request)
        return self.encode(self.aggregate(req, mask=mask), req)

    def normalization(self, request: Mapping[str, Any]):
        """The colour normalization every tile of one grid level shades with (see
        `datashader_rs.tiles.normalization`): ``{"level": 12, "reduction": "count", "column":
        None, "time_window": [start, end], "time_unit": "ms"}``, or ``"tile_zoom"`` and
        ``"tile_size"`` instead of ``level``. count_cat, entropy and purity count the points of
        the window (their tiles shade the totals). A service with ``coordinates="cartesian"``
        is taken to hold Web Mercator metres, as a Bokeh plot over a basemap does."""
        from .tiles import normalization

        if "level" in request:
            level = int(request["level"])
        else:
            level = int(request["tile_zoom"]) + (1 if request.get("tile_size") == 512 else 0)
        reduction = str(request.get("reduction") or request.get("agg") or "count")
        column = request.get("column") or request.get("values")
        if reduction in ("count_cat", *MIXING):
            reduction, column = "count", None
        values = None
        if reduction != "count":
            if column not in self._values:
                raise ValueError(f"{reduction} needs a values column, got {column!r}")
            values = self._values[column]
        window = request.get("time_window")
        mask = None
        if window is not None:
            if self.time is None:
                raise ValueError("a time_window needs a service with a time column (time=...)")
            start, end = (_count(v) for v in window)
            mask = self.time.select(start, end, unit=str(request.get("time_unit") or "ms"))
        return normalization(self.x, self.y, values, reduction, level, mask)

    def encode(self, agg: np.ndarray | CategorySummary, request: AggregateRequest | Mapping[str, Any]) -> bytes:
        """Encodes an aggregate of ``request`` as `handle` sends it. A count_cat aggregate
        for a request that asks for the summary is summarized first."""
        req = request if isinstance(request, AggregateRequest) else AggregateRequest.from_dict(request)
        return self._encode(agg, req, req.x_range, req.y_range)

    def _codec_for(self, req: AggregateRequest) -> str:
        # Requests are untrusted: a client may only opt in to zstd, and only by listing it in
        # ``codecs``. It can never ask for "none", and a request without ``codecs`` comes from a
        # client that may predate codec 2, so it gets deflate.
        zstd_ok = req.codecs is not None and "zstd" in req.codecs
        if req.codec == "zstd" and zstd_ok:
            return "zstd"
        if self.codec == "zstd" and not zstd_ok:
            return "deflate"
        return self.codec

    def _encode(self, agg, req: AggregateRequest, x_range, y_range) -> bytes:
        codec = self._codec_for(req)
        if not isinstance(agg, CategorySummary):
            agg = _summarize(agg, req, agg.shape[-1])
        if isinstance(agg, CategorySummary):
            return encode_aggregate(
                np.ascontiguousarray(agg.data, dtype=np.uint32),
                agg.reduction,
                x_range,
                y_range,
                id=req.id,
                codec=codec,
                level=self.level if codec == self.codec else None,
                ncat=agg.ncat,
            )
        if agg.dtype.kind == "f" and agg.dtype != self.value_dtype:
            agg = agg.astype(self.value_dtype)
        return encode_aggregate(
            agg,
            req.reduction,
            x_range,
            y_range,
            id=req.id,
            codec=codec,
            level=self.level if codec == self.codec else None,
        )

    def _columns_for(self, reduction: str, column: str | None, *, cache: bool = False):
        """The binned values or codes a reduction reads: ``(values, codes, ncat)``."""
        if reduction == "count_cat" or reduction in MIXING:
            if column not in self._categories:
                raise ValueError(f"{reduction} needs a categorical column, got {column!r}")
            codes, ncat = self._categories[column]
            return None, codes, ncat
        if column is not None:
            if column not in self._values:
                raise ValueError(f"unknown values column {column!r}")
            values = self._values[column]
            if self.origin is not None and values.dtype != np.float32:
                cached = self._binned_values.get(column)
                if cached is not None:
                    values = cached
                else:
                    values = values.astype(np.float32)
                    if cache:
                        # Converted on first exact aggregate and kept: the browser holds values as float32.
                        self._binned_values[column] = values
            return values, None, None
        if reduction != "count":
            raise ValueError(f"{reduction} needs a values column")
        return None, None, None

    def pyramid(self, reduction: str, column: str | None = None, *, build: bool = True) -> Pyramid | None:
        """The aggregate pyramid (`Pyramid`) of a reduction, built on first use and kept.

        It aggregates what `aggregate` bins (the offsets from ``origin`` when it is set). All
        kept pyramids together take at most ``pyramid_budget`` bytes: building one drops the
        least recently used others until it fits. None when the budget is 0 or, with
        ``build=False``, while it is not built yet. Safe to call from several threads: one of
        them builds, the others wait for it, and nobody holds a lock while it builds.
        """
        key = (reduction, column)
        if self.pyramid_budget <= 0:
            return None
        with self._pyramid_lock:
            if key in self._pyramids:
                self._pyramids[key] = self._pyramids.pop(key)
                return self._pyramids[key]
            if not build:
                return None
            done = self._pyramid_builds.get(key)
            mine = done is None
            if mine:
                done = self._pyramid_builds[key] = Future()
        if not mine:
            # The build's own result: another build may already have evicted it from the cache.
            return done.result()
        p = None
        try:
            p = self._build_pyramid(key)
            return p
        finally:
            with self._pyramid_lock:
                del self._pyramid_builds[key]
            done.set_result(p)

    def _build_pyramid(self, key: tuple[str, str | None]) -> Pyramid | None:
        """Builds and keeps the pyramid of ``key``, or None if its columns or the budget
        cannot make one."""
        reduction, column = key
        with self._pyramid_lock:
            col_ver = self._columns_version
        try:
            values, codes, ncat = self._columns_for(reduction, column)
            need = Pyramid.nbytes_for(reduction, self.pyramid_budget, ncat=ncat)
        except ValueError:
            with self._pyramid_lock:
                if self._columns_version == col_ver:
                    self._pyramids[key] = None
            return None
        with self._pyramid_lock:
            # Builds of other reductions running now hold their share of the budget too. If
            # this one does not fit beside them, wait for them: a pyramid built in what they
            # leave over would be kept, too coarse to preview, after they free the budget.
            while (busy := sum(self._pyramid_reserved.values())) and busy + need > self.pyramid_budget:
                self._pyramid_freed.wait()
            while self._pyramids:
                held = sum(p.nbytes for p in self._pyramids.values() if p is not None)
                if held + busy + need <= self.pyramid_budget:
                    break
                del self._pyramids[next(iter(self._pyramids))]
            held = sum(p.nbytes for p in self._pyramids.values() if p is not None)
            budget = max(0, min(need, self.pyramid_budget - held - busy))
            self._pyramid_reserved[key] = budget
        p = None
        try:
            p = self._new_pyramid(reduction, values, codes, ncat, budget)
        except ValueError:
            pass
        finally:
            with self._pyramid_lock:
                del self._pyramid_reserved[key]
                self._pyramids[key] = p
                self._pyramid_freed.notify_all()
        return p

    def _new_pyramid(self, reduction, values, codes, ncat, budget) -> Pyramid:
        """Builds the pyramid of ``reduction`` over the binned columns in ``budget`` bytes."""
        return Pyramid(self._bx, self._by, reduction, values=values, codes=codes, ncat=ncat, budget=budget)

    def preview(
        self,
        request: AggregateRequest | Mapping[str, Any],
        *,
        min_rows: int = 1_000_000,
        max_coarsening: float = 4.0,
    ) -> bytes | None:
        """An instant approximation of `handle`'s answer from the aggregate pyramid, or None.

        The aggregate is exact on the pyramid's grid, whose cells are no smaller than the
        request's pixels and at most twice their size (unless the pyramid's base is coarser),
        and covers the requested ranges with whole cells; the encoded ranges are those of the
        cells, and the id is the request's, so a client draws it in place and replaces it with
        the exact aggregate when that arrives. None when the pyramid is not built yet (the
        first call starts building it on a background thread), its base is more than
        ``max_coarsening`` pixels across, or the spatial index (once built) finds fewer than
        ``min_rows`` rows in the view, where the exact aggregate is cheap.
        """
        req = request if isinstance(request, AggregateRequest) else AggregateRequest.from_dict(request)
        if req.time_window is not None:
            return None
        p = self.pyramid(req.reduction, req.column, build=False)
        if p is None:
            self._build_in_background(req.reduction, req.column)
            return None
        if self._index is not None and min_rows > 0:
            if self._index.count_box(tuple(req.x_range), tuple(req.y_range), limit=min_rows) < min_rows:
                return None
        ox, oy = self.origin if self.origin is not None else (0.0, 0.0)
        f = p.query(
            (req.x_range[0] - ox, req.x_range[1] - ox),
            (req.y_range[0] - oy, req.y_range[1] - oy),
            req.width,
            req.height,
            max_coarsening,
        )
        if f is None:
            return None
        x_range = (f["x_range"][0] + ox, f["x_range"][1] + ox)
        y_range = (f["y_range"][0] + oy, f["y_range"][1] + oy)
        return self._encode(f["data"], req, x_range, y_range)

    def _build_in_background(self, reduction: str, column: str | None) -> None:
        key = (reduction, column)
        with self._pyramid_lock:
            if self.pyramid_budget <= 0 or key in self._pyramids or key in self._pyramid_builds:
                return
        threading.Thread(target=self.pyramid, args=key, daemon=True, name="datashader-pyramid").start()

    @property
    def index(self) -> SpatialIndex | HilbertIndex:
        """The spatial index over ``x`` and ``y``, built on first use."""
        if self._index is None:
            if self.spatial_index == "hilbert":
                self._index = HilbertIndex(self.x, self.y)
            else:
                self._index = SpatialIndex(self.x, self.y)
        return self._index

    def select(self, request: Mapping[str, Any]) -> Selection:
        """Select rows by box, circle, polygon or GeoJSON, including polygon holes.

        Shapes are in the units of the indexed points (Web Mercator metres when the service
        was built with ``coordinates="lnglat"`` or ``"mercator"``), like aggregate ranges. With
        ``"range_coordinates": "lnglat"`` boxes, polygons and GeoJSON are in longitude and
        latitude degrees and select the rows they would on the unprojected points.

        A circle takes a center and radius in data units. For a great-circle radius use
        ``units="meters"`` and a center in degrees; ``projection`` says whether a
        ``"cartesian"`` service holds ``"lnglat"`` degrees (the default) or ``"mercator"``
        metres, and a projected service always uses its metres.
        """
        return self._select_shape(request, strict=False)

    def _select_shape(self, shape, *, strict):
        query, _ = _spatial_query(shape, strict=strict, coordinates=self.coordinates)
        return Selection.from_words(len(self), query(self.index))

    def select_predicates(self, predicates, *, x="x", y="y") -> Selection:
        """Intersect range, membership and spatial predicates on resident columns.

        Coordinate names refer to the index. Other fields name value, categorical or
        predicate-only columns. Categorical members are labels, not dictionary indices.
        """
        if len(self.x) != len(self):
            raise ValueError("highlight predicates require resident columns")
        columns = {**self._values, **self._predicate_columns, x: self.x, y: self.y}
        parts = []
        spatial = None
        box = {}
        for p in predicates:
            name, op, args = p["field"], p["op"], p["values"]
            if op == "within":
                (shape,) = args
                if (name, p["y"]) != (x, y):
                    raise ValueError("within needs the indexed coordinates")
                region = self._select_shape(shape, strict=True)
                spatial = region if spatial is None else spatial & region
            elif op == "range":
                lo, hi = args
                closed = p.get("closed", "both")
                if closed not in ("both", "left", "right", "neither"):
                    raise ValueError(f"unknown range closure {closed!r}")
                if closed == "both" and lo is not None and hi is not None:
                    if name in (x, y) and name not in box:
                        box[name] = (lo, hi)
                    else:
                        parts.append(dict(where=name, op="between", args=[lo, hi]))
                else:
                    if lo is not None:
                        parts.append(dict(where=name, op="ge" if closed in ("left", "both") else "gt", args=[lo]))
                    if hi is not None:
                        parts.append(dict(where=name, op="le" if closed in ("right", "both") else "lt", args=[hi]))
            elif op == "in":
                if name in self._categories:
                    columns[name] = self.category_codes(name)[0]
                    members = set(args)
                    args = [i for i, label in enumerate(self._category_labels[name]) if label in members]
                parts.append(dict(where=name, op="in", args=args))
            else:
                raise ValueError(f"unsupported highlight predicate {op!r}")
        if x in box and y in box:
            region = self.select(dict(type="box", x_range=box[x], y_range=box[y]))
            spatial = region if spatial is None else spatial & region
        else:
            parts.extend(dict(where=name, op="between", args=bounds) for name, bounds in box.items())
        if not parts:
            return spatial if spatial is not None else Selection.full(len(self))
        if spatial is not None:
            parts.insert(0, {"rows": spatial})
        return query({"and": parts}, columns)

    def add_zones(self, name: str, polygons, *, coordinates: str | None = None, max_cells: int | None = None) -> Zones:
        """Registers polygons (anything `datashader_rs.Zones` reads, or a `Zones`) under
        ``name`` for `zonal` requests and returns them. ``coordinates`` is that of the
        polygons: a service built with ``coordinates="lnglat"`` holds Web Mercator metres, and
        polygons in degrees are matched as the unprojected points would be."""
        zones = (
            polygons if isinstance(polygons, Zones) else Zones(polygons, coordinates=coordinates, max_cells=max_cells)
        )
        self._zones[name] = zones
        return zones

    def zones(self, name: str) -> Zones:
        """The polygons registered under ``name``."""
        if name not in self._zones:
            raise KeyError(f"no zones {name!r}; register them with add_zones")
        return self._zones[name]

    def zonal(self, request: Mapping[str, Any], mask=None) -> np.ndarray:
        """One value per polygon of a registered set of zones, as `Zones.aggregate` computes it.

        ``request`` is ``{"zones": "counties", "reduction": "mean", "column": "v"}`` with
        optional ``time_window`` and ``time_unit`` (as in `AggregateRequest`) and
        ``predicates`` (as in `select_predicates`, with ``x`` and ``y`` naming the coordinate
        fields), so a browser gets the values of the current time window and selection.
        ``mask`` (a `Selection` or bool array) limits the rows further. Once ``index`` is
        built, polygons covering at most ``index_share`` of the rows read only those rows.
        """
        zones = self.zones(str(request.get("zones")))
        reduction = str(request.get("reduction") or "count")
        column = request.get("column")
        if mask is not None and not isinstance(mask, Selection):
            mask = Selection.from_bools(np.ascontiguousarray(mask, dtype=bool))
        predicates = request.get("predicates")
        if predicates:
            chosen = self.select_predicates(predicates, x=request.get("x", "x"), y=request.get("y", "y"))
            mask = chosen if mask is None else mask & chosen
        window = request.get("time_window")
        if window is not None:
            if self.time is None:
                raise ValueError("a time_window needs a service with a time column (time=...)")
            if not isinstance(window, (list, tuple)) or len(window) != 2:
                raise ValueError(f"time_window must be [start, end], got {window!r}")
            start, end = (_count(v) for v in window)
            mask = self.time.select(start, end, unit=str(request.get("time_unit") or "ms"), within=mask)
        ncat = None
        if reduction == "count_cat":
            if column not in self._categories:
                raise ValueError(f"count_cat needs a categorical column, got {column!r}")
            values, ncat = self._categories[column]
        elif column is not None:
            if column not in self._values:
                raise ValueError(f"unknown values column {column!r}")
            values = self._values[column]
        else:
            values = None
        units = "cartesian" if self.coordinates == "cartesian" else "mercator"
        return zones.aggregate(
            self.x,
            self.y,
            reduction,
            values,
            coordinates=units,
            selection=mask,
            rows=self._zone_rows(zones, units),
            ncat=ncat,
        )

    def _zone_rows(self, zones: Zones, units: str):
        """The rows the index finds in the zones' extent, or None when there are too many."""
        if self._index is None or self.index_share == 0:
            return None
        extent = zones.extent
        if extent is None:
            return np.zeros(0, np.uint32)
        x0, y0, x1, y1 = extent
        if zones.coordinates == "lnglat" and units == "mercator":
            # Beyond the clamp of lnglat_to_meters the box would miss polar points.
            if y0 <= -89.9 or y1 >= 89.9:
                return None
            # Widened like Geographic::bounds, so a point whose Mercator value rounds back onto
            # the extent's edge in degrees is never left out.
            (x0, x1), (y0, y1) = lnglat_to_meters(np.array([x0, x1]), np.array([y0, y1]))
            x0, x1, y0, y1 = (float(v) for v in (x0, x1, y0, y1))
            if not all(np.isfinite([x0, x1, y0, y1])):
                return None
            x0, y0 = x0 - _ulps(x0), y0 - _ulps(y0)
            x1, y1 = x1 + _ulps(x1), y1 + _ulps(y1)
        elif zones.coordinates == "mercator" and units == "cartesian":
            return None
        box = ((float(x0), float(x1)), (float(y0), float(y1)))
        limit = int(len(self) * self.index_share)
        if isinstance(self._index, HilbertIndex):
            cover = self._index.cover_box(*box)
            return cover if int((cover[:, 1] - cover[:, 0]).sum()) <= limit else None
        if self._index.count_box(*box, limit=limit) > limit:
            return None
        rows = self._index.rows_box(*box)
        rows.sort()
        return rows

    def handle_zonal(self, request: Mapping[str, Any], mask=None) -> bytes:
        """`zonal` encoded as a v1 aggregate frame (docs/aggregate-wire-format.md) of height 1
        and one column per polygon (``x_range`` is ``[0, zones]``), with ``ncat`` counts per
        polygon for count_cat, carrying the request's ``id``. Counts are uint32 and float
        results follow ``value_dtype``."""
        out = self.zonal(request, mask)
        n = len(self.zones(str(request.get("zones"))))
        req = AggregateRequest.from_dict(
            {
                "id": request.get("id"),
                "x_range": [0, max(n, 1)],
                "y_range": [0, 1],
                "range_coordinates": "cartesian",
                "width": n,
                "height": 1,
                "reduction": request.get("reduction") or "count",
                "codec": request.get("codec"),
                "codecs": request.get("codecs"),
            }
        )
        if out.dtype == np.uint64:
            if out.size and int(out.max()) > np.iinfo(np.uint32).max:
                raise ValueError("a zone holds more than 2^32 - 1 points, which the wire format cannot carry")
            out = out.astype(np.uint32)
        if out.size > self.max_cells:
            raise ValueError(f"zonal response of {out.size} cells exceeds max_cells={self.max_cells}")
        return self._encode(out.reshape(1, *out.shape), req, req.x_range, req.y_range)

    def handle_overlay(self, request: Mapping[str, Any]) -> bytes:
        """Encode only the rows matching every predicate, on the base frame's canvas."""
        selected = self.select_predicates(request["predicates"], x=request.get("x", "x"), y=request.get("y", "y"))
        return self.handle(request, mask=selected)

    def cell_counts(self, request: Mapping[str, Any]) -> list[int]:
        """The per-category counts of one pixel of a count_cat aggregate, the breakdown its
        colour sums do not keep, for a hover.

        ``request`` has ``x_range``, ``y_range``, ``width`` and ``height`` of the aggregate, the
        categorical ``column`` and the pixel's ``col`` and ``row`` (row 0 at ``y_range[0]``),
        as ``DatashaderRenderer.on_hover_request`` passes it with ``cells``. The points are
        binned exactly as `aggregate` bins them; once the spatial index is built only the rows
        around the pixel are scanned. With ``time_window`` (and ``time_unit``, as in
        `AggregateRequest`) only the rows inside the window are counted.
        """
        column = request.get("column")
        if column not in self._categories:
            raise ValueError(f"cell counts need a categorical column, got {column!r}")
        codes, ncat = self._categories[column]
        x_range, y_range, width, height, col, row = _parse_cell_request(request)
        window = request.get("time_window")
        bounds = None
        if window is not None:
            if self.time is None:
                raise ValueError("a time_window needs a service with a time column (time=...)")
            if not isinstance(window, (list, tuple)) or len(window) != 2:
                raise ValueError(f"time_window must be [start, end], got {window!r}")
            start, end = (_count(v) for v in window)
            bounds = self.time.bounds(start, end, unit=str(request.get("time_unit") or "ms"))
            if bounds is None:
                return [0] * ncat
        x, y = self._bx, self._by
        times = None if bounds is None else self.time.values
        if self._index is not None:
            pixel = _pixel_request(x_range, y_range, width, height, col, row)
            take = self._view_rows(pixel)
            if take is not None:
                x, y, codes = take(x), take(y), take(codes)
                times = None if times is None else take(times)
        if bounds is not None:
            keep = (times >= bounds[0]) & (times <= bounds[1])
            x, y, codes = x[keep], y[keep], codes[keep]
        counts = server_cell_counts(x, y, codes, ncat, x_range, y_range, width, height, col, row, origin=self.origin)
        return counts.tolist()

    def _nearest(self, request: Mapping[str, Any]) -> np.ndarray:
        return self.index.nearest(
            float(request["x"]),
            float(request["y"]),
            int(request.get("k", 1)),
            request.get("max_dist"),
        )

    def nearest_rows(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """The ``k`` rows nearest to ``(x, y)`` within ``max_dist``, with their column values.

        ``request`` has ``x``, ``y``, optional ``k`` (1), ``max_dist`` and ``columns``, as
        ``DatashaderRenderer.on_hover_request`` passes it. Returns ``{"rows": [...], "data":
        {column: [...]}}``, nearest first; ``columns`` may name ``x``, ``y``, values columns
        and categorical columns (as integer codes). Unknown columns are left out.
        """
        rows = self._nearest(request).astype(np.int64)
        cols = {
            "x": self.x,
            "y": self.y,
            **self._values,
            **{k: c for k, (c, _) in self._categories.items()},
        }
        data = {c: cols[c][rows].tolist() for c in request.get("columns") or () if c in cols}
        return {"rows": rows.tolist(), "data": data}


def _view_box(
    req: AggregateRequest, origin: tuple[float, float] | None
) -> tuple[tuple[float, float], tuple[float, float]]:
    # Widened by a pixel and by the rounding of float32 offsets: with an origin, points are
    # binned from their offsets, which can bring a point just outside the view onto it.
    (x0, x1), (y0, y1) = sorted(req.x_range), sorted(req.y_range)
    ox, oy = origin or (0.0, 0.0)

    def pad(lo, hi, n, o):
        ulp = np.spacing(np.float32(max(abs(lo - o), abs(hi - o))))
        return max((hi - lo) / n, 4.0 * float(ulp))

    px, py = pad(x0, x1, req.width, ox), pad(y0, y1, req.height, oy)
    return ((x0 - px, x1 + px), (y0 - py, y1 + py))


def _summarize(counts: np.ndarray, req: AggregateRequest, ncat: int) -> np.ndarray | CategorySummary:
    wanted = AggregationService._summary_reduction(req, ncat)
    if wanted == COLOR_SUM:
        counts = np.ascontiguousarray(counts, dtype=np.uint32)
        sums = color_sum(counts, req.color_key[:ncat])
        return counts if _sums_need_counts(sums[0], ncat) else CategorySummary(sums, wanted, ncat)
    if wanted is not None:
        counts = np.ascontiguousarray(counts, dtype=np.uint32)
        return CategorySummary(summary(counts, req.summary), wanted, ncat)
    return counts


def _parse_cell_request(request: Mapping[str, Any]):
    x_range = (float(request["x_range"][0]), float(request["x_range"][1]))
    y_range = (float(request["y_range"][0]), float(request["y_range"][1]))
    x_range, y_range = _project_ranges(x_range, y_range, request.get("range_coordinates") or "mercator")
    width, height = int(request["width"]), int(request["height"])
    col, row = int(request["col"]), int(request["row"])
    return x_range, y_range, width, height, col, row


def _pixel_request(x_range, y_range, width, height, col, row) -> AggregateRequest:
    px0 = x_range[0] + (x_range[1] - x_range[0]) * col / width
    py0 = y_range[0] + (y_range[1] - y_range[0]) * row / height
    return AggregateRequest(
        x_range=(px0, px0 + (x_range[1] - x_range[0]) / width),
        y_range=(py0, py0 + (y_range[1] - y_range[0]) / height),
        width=1,
        height=1,
    )


def _sums_need_counts(totals: np.ndarray, ncat: int) -> bool:
    """Whether colour sums cannot stand in for the counts with datashader's default
    ``color_baseline`` (datashader-core's ``color_sum::needs_counts``): it is the smallest count
    of any pixel and category, 0 only once a pixel holds fewer points than there are categories."""
    return ncat > 1 and totals.size > 0 and int(totals.min()) >= ncat


def _take_ranges(col: np.ndarray, ranges: np.ndarray) -> np.ndarray:
    """The rows of ``[start, end)`` ranges of a column, a view when there is one range."""
    if len(ranges) == 1:
        return col[int(ranges[0, 0]) : int(ranges[0, 1])]
    if len(ranges) == 0:
        return col[:0]
    return np.concatenate([col[int(a) : int(b)] for a, b in ranges])
