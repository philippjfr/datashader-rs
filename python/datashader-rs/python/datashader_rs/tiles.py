"""Web Mercator tiles: the map's pixel grid, a normalization tiles share, and a tile service.

A web map at tile zoom ``z`` draws the Web Mercator square as ``2^z`` by ``2^z`` tiles of 256
pixels. Grid level ``z`` has a cell for each of those pixels; a 512-pixel tile at zoom ``z``
has the cells of level ``z + 1``. :func:`map_grid` snaps a view to the cells of the level
closest to its resolution, so every aggregate cell is one tile pixel, and :func:`tile_grid`
gives the cells of one tile. Both compute cell edges with one expression, so a tile and a
view over the same cells have bit-identical ranges.

:func:`normalization` is the colour normalization every tile of one grid level is shaded
with: the span and ``eq_hist`` table of all non-empty cells of the dataset at that level, so
tiles agree across seams. :func:`shade_tile` shades an aggregate with it, and
:class:`TileService` renders, encodes (PNG or the aggregate wire format) and caches tiles of
an :class:`~datashader_rs.server.AggregationService`, with a Tornado handler for Bokeh, Panel
or any map client. See ``docs/notes/basemap-alignment.md``.
"""

from __future__ import annotations

import json
import math
import re
import struct
import threading
import zlib
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._native import _tiles

__all__ = [
    "HALF_WORLD",
    "WORLD",
    "Normalization",
    "TileService",
    "encode_png",
    "grid_level",
    "map_grid",
    "normalization",
    "resolve_cmap",
    "shade_tile",
    "snap_to_level",
    "tile_bounds",
    "tile_grid",
    "tile_id",
    "tile_of_id",
    "tiles_covering",
]

HALF_WORLD = math.pi * 6378137.0
WORLD = 2.0 * HALF_WORLD

tile_bounds = _tiles.tile_bounds
snap_to_level = _tiles.snap_to_level
map_grid = _tiles.map_grid
grid_level = _tiles.grid_level
tiles_covering = _tiles.tiles_covering
tile_grid = _tiles.tile_grid
tile_id = _tiles.tile_id
tile_of_id = _tiles.tile_of_id

HOWS = ("eq_hist", "linear", "log", "cbrt")
TILE_SIZES = (256, 512)
MAX_MARGIN = 64


@dataclass(frozen=True)
class Normalization:
    """The colour normalization of one grid level (see :func:`normalization`).

    ``span`` is ``(min, max)`` over the non-empty cells (None when there are none), and ``eq``
    the ``eq_hist`` table: ``step`` tables map a value to ``y`` at the last ``x`` at or below it,
    the others interpolate like ``np.interp``.
    """

    level: int
    cells: int
    span: tuple[float, float] | None
    eq: dict | None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Normalization:
        span = d.get("span")
        return cls(int(d["level"]), int(d["cells"]), None if span is None else tuple(map(float, span)), d.get("eq"))

    def to_dict(self) -> dict:
        return {"level": self.level, "cells": self.cells, "span": self.span, "eq": self.eq}

    def transform(self, values: np.ndarray, how: str) -> tuple[np.ndarray, float, float]:
        """``values`` (NaN or 0 counts for empty cells already masked to NaN) mapped as
        ``how`` maps them, and the ends ``lo`` and ``hi`` of the colormap."""
        if how not in HOWS:
            raise ValueError(f"unknown how {how!r}, expected one of {HOWS}")
        v = np.asarray(values, dtype=np.float64)
        if self.span is None:
            return np.full(v.shape, np.nan), np.nan, np.nan
        lo, hi = self.span
        if how == "eq_hist":
            x, y = np.asarray(self.eq["x"], np.float64), np.asarray(self.eq["y"], np.float64)
            if self.eq["step"]:
                idx = np.clip(np.searchsorted(x, v, side="right") - 1, 0, len(x) - 1)
                out = y[idx]
            else:
                out = np.interp(v, x, y)
            out = np.where(np.isnan(v), np.nan, out)
            return out, float(y[0]), float(y[-1])
        fn = {"linear": lambda d: d, "log": np.log1p, "cbrt": np.cbrt}[how]
        with np.errstate(invalid="ignore"):
            out = fn(np.clip(v, lo, hi) - lo)
        return out, float(fn(0.0)), float(fn(hi - lo))


def normalization(x, y, values=None, reduction="count", level=0, mask=None, *, parallel=True) -> Normalization:
    """The :class:`Normalization` of ``reduction`` at grid ``level`` over points in Web
    Mercator metres (only the rows of ``mask``, a `Selection`, when given): the values of the
    non-empty cells of the whole square at that level, computed from the points without a
    grid. Datasets whose extent at ``level`` spans more than 2^53 cells are counted at the
    deepest level within that (``level`` of the result)."""
    x = np.ascontiguousarray(x)
    y = np.ascontiguousarray(y)
    if values is not None:
        values = np.ascontiguousarray(values)
        if values.dtype != x.dtype:
            values = values.astype(np.float64)
            x, y = x.astype(np.float64), y.astype(np.float64)
    return Normalization.from_dict(_tiles._normalization(x, y, values, reduction, int(level), mask, parallel))


def resolve_cmap(cmap):
    """A named colormap as a list of colours: colorcet's (``"fire"``, ``"bmy"``, ...), then
    datashader's (``"viridis"``, ``"inferno"``, ...), then matplotlib's, whichever is installed,
    as datashader-js names them. Lists and single colours pass through."""
    if not isinstance(cmap, str):
        return list(cmap)
    try:
        import colorcet

        if cmap in colorcet.palette:
            return list(colorcet.palette[cmap])
    except ImportError:
        pass
    try:
        import datashader.colors as dscolors

        found = getattr(dscolors, cmap, None)
        if isinstance(found, list):
            return found
    except ImportError:
        pass
    try:
        from matplotlib import colormaps

        name = cmap[4:] if cmap.startswith("mpl_") else cmap
        if name in colormaps:
            table = colormaps[name](np.linspace(0, 1, 256))[:, :3]
            return ["#{:02x}{:02x}{:02x}".format(*(round(c * 255) for c in rgb)) for rgb in table]
    except ImportError:
        pass
    return cmap


def _totals_alpha(totals, norm, how, alpha, min_alpha):
    t, lo, hi = norm.transform(np.where(totals == 0, np.nan, totals.astype(np.float64)), how)
    rng = hi - lo
    with np.errstate(invalid="ignore"):
        scaled = np.clip((t - lo) / rng, 0, 1) if rng > 0 else np.ones_like(t)
    a = np.floor(min_alpha + (alpha - min_alpha) * scaled)
    return np.where(totals == 0, 0, np.nan_to_num(a)).astype(np.uint32)


def shade_tile(
    agg,
    norm: Normalization,
    *,
    how="eq_hist",
    cmap="viridis",
    color_key=None,
    alpha=255,
    min_alpha=40,
    color_baseline=0.0,
    spread=0,
    shape="circle",
    margin=0,
):
    """A tile's aggregate shaded with the level's ``norm``, as packed RGBA (row 0 at the south,
    like ``tf.shade``). ``spread`` pixels of spreading need the aggregate widened by ``margin``
    cells, which are cropped off afterwards. count_cat mixes ``color_key`` with
    ``color_baseline`` 0 by default (datashader's default is the image's minimum, which a tile
    cannot share with its neighbours)."""
    from . import tf

    data = np.asarray(agg)
    if data.ndim == 3:
        totals = data.sum(axis=2, dtype=np.uint64)
        span = norm.span if how != "eq_hist" and norm.span is not None else None
        img = tf.shade(
            data,
            color_key=color_key,
            how="linear" if span is None else how,
            alpha=alpha,
            min_alpha=min_alpha,
            span=span,
            color_baseline=color_baseline,
        )
        img = np.asarray(img, dtype=np.uint32)
        a = _totals_alpha(totals, norm, how, alpha, min_alpha)
        img = (img & np.uint32(0x00FFFFFF)) | (a << np.uint32(24))
    else:
        empty = data == 0 if data.dtype.kind in "ui" else np.isnan(data)
        t, lo, hi = norm.transform(np.where(empty, np.nan, data.astype(np.float64)), how)
        if not (np.isfinite(lo) and np.isfinite(hi)):
            img = np.zeros(data.shape, np.uint32)
        else:
            img = np.asarray(
                tf.shade(t, cmap=resolve_cmap(cmap), how="linear", alpha=alpha, min_alpha=min_alpha, span=(lo, hi)),
                np.uint32,
            )
    if spread:
        img = np.asarray(tf.spread(img, px=int(spread), shape=shape), np.uint32)
    if margin:
        img = img[margin:-margin, margin:-margin]
    return np.ascontiguousarray(img)


def encode_png(img) -> bytes:
    """A packed RGBA image (row 0 at the bottom, as :func:`shade_tile` returns it) as PNG."""
    img = np.ascontiguousarray(np.asarray(img, dtype=np.uint32)[::-1])
    h, w = img.shape
    rgba = img.view(np.uint8).reshape(h, w * 4)
    raw = np.empty((h, w * 4 + 1), np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = rgba

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    head = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", head)
        + chunk(b"IDAT", zlib.compress(raw.tobytes(), 6))
        + chunk(b"IEND", b"")
    )


_DIGITS = re.compile(r"-?[0-9]+")


def _query_bound(v):
    """A time bound from a query argument: digit strings stay exact (nanoseconds past 2^53),
    other numbers are floats and anything else is left for the service to read as ISO."""
    if v in (None, "", "null"):
        return None
    if _DIGITS.fullmatch(v):
        return v
    try:
        return float(v)
    except ValueError:
        return v


def _spec_key(spec: Mapping[str, Any]) -> str:
    return json.dumps(spec, sort_keys=True, default=str)


class TileService:
    """Renders XYZ tiles of an :class:`~datashader_rs.server.AggregationService` and caches them.

    ``spec`` is the aggregation (``reduction``, ``column``, ``time_window``, ``time_unit``) and
    ``style`` the shading (``how``, ``cmap``, ``color_key``, ``alpha``, ``min_alpha``,
    ``spread``); both default to this service's and may be given per call. :meth:`png` returns
    a shaded tile, :meth:`wire` its aggregate in the aggregate wire format (with the tile's
    :func:`tile_id` as the frame id) for a browser that shades it with :meth:`normalization`.

    Encoded tiles are kept in an LRU cache of at most ``cache_bytes``, keyed by the tile, its
    size and margin, the aggregation and, for PNG, the style; the normalization of each grid
    level and aggregation is cached too. :meth:`invalidate` drops everything (call it when the
    service's data changes); a new time window, colormap or aggregation simply has other keys.
    """

    def __init__(
        self,
        service,
        *,
        tile_size: int = 256,
        reduction: str = "count",
        column: str | None = None,
        how: str = "eq_hist",
        cmap="fire",
        color_key=None,
        alpha: int = 255,
        min_alpha: int = 40,
        spread: int = 0,
        cache_bytes: int = 256 << 20,
        max_zoom: int = 22,
    ):
        if tile_size not in TILE_SIZES:
            raise ValueError(f"tile_size must be one of {TILE_SIZES}, got {tile_size}")
        if service.coordinates == "cartesian":
            raise ValueError("tiles need a service with coordinates='lnglat' or 'mercator'")
        if not getattr(service, "supports_tiles", True):
            raise ValueError(f"{type(service).__name__} cannot render tiles (no shared normalization)")
        self.service = service
        self.tile_size = tile_size
        self.max_zoom = int(max_zoom)
        self.spec = {"reduction": reduction, "column": column}
        self.style = {
            "how": how,
            "cmap": cmap,
            "color_key": color_key,
            "alpha": alpha,
            "min_alpha": min_alpha,
            "spread": spread,
        }
        self.cache_bytes = int(cache_bytes)
        self._tiles: OrderedDict[tuple, bytes] = OrderedDict()
        self._bytes = 0
        self._norms: OrderedDict[tuple, Normalization] = OrderedDict()
        self._lock = threading.Lock()
        self.stats = {"hits": 0, "misses": 0, "evictions": 0, "normalizations": 0}

    def invalidate(self) -> None:
        """Drops every cached tile and normalization."""
        with self._lock:
            self._tiles.clear()
            self._norms.clear()
            self._bytes = 0

    def _spec(self, spec):
        out = {**self.spec, "time_window": None, "time_unit": "ms", **(spec or {})}
        if out.get("time_window") is not None:
            out["time_window"] = list(out["time_window"])
        return out

    def _style(self, style):
        return {**self.style, **(style or {})}

    def _check(self, z, x, y, tile_size):
        if not 0 <= z <= self.max_zoom:
            raise ValueError(f"zoom must be between 0 and {self.max_zoom}, got {z}")
        if tile_size not in TILE_SIZES:
            raise ValueError(f"tile_size must be one of {TILE_SIZES}, got {tile_size}")
        tile_bounds(z, x, y)

    def normalization(self, z: int, *, tile_size: int | None = None, spec=None) -> Normalization:
        """The normalization tiles of zoom ``z`` shade with (cached)."""
        tile_size = tile_size or self.tile_size
        if not 0 <= z <= self.max_zoom:
            raise ValueError(f"zoom must be between 0 and {self.max_zoom}, got {z}")
        if tile_size not in TILE_SIZES:
            raise ValueError(f"tile_size must be one of {TILE_SIZES}, got {tile_size}")
        spec = self._spec(spec)
        level = z + (1 if tile_size == 512 else 0)
        key = (level, _spec_key(spec))
        with self._lock:
            norm = self._norms.get(key)
            if norm is not None:
                self._norms.move_to_end(key)
                return norm
        norm = self.service.normalization({**spec, "level": level})
        with self._lock:
            self.stats["normalizations"] += 1
            self._norms[key] = norm
            while len(self._norms) > 256:
                self._norms.popitem(last=False)
        return norm

    def _request(self, z, x, y, tile_size, margin, spec):
        return {
            "tile": [z, x, y],
            "tile_size": tile_size,
            "tile_margin": margin,
            "reduction": spec["reduction"],
            "column": spec["column"],
            "time_window": spec["time_window"],
            "time_unit": spec["time_unit"],
        }

    def _cached(self, key, make):
        with self._lock:
            buf = self._tiles.get(key)
            if buf is not None:
                self._tiles.move_to_end(key)
                self.stats["hits"] += 1
                return buf
        buf = make()
        with self._lock:
            self.stats["misses"] += 1
            if key not in self._tiles:
                self._tiles[key] = buf
                self._bytes += len(buf)
                while self._bytes > self.cache_bytes and len(self._tiles) > 1:
                    _, old = self._tiles.popitem(last=False)
                    self._bytes -= len(old)
                    self.stats["evictions"] += 1
        return buf

    def wire(self, z: int, x: int, y: int, *, tile_size: int | None = None, margin: int = 0, spec=None) -> bytes:
        """Tile ``z/x/y`` as an aggregate wire frame, ``margin`` cells wider on every side."""
        tile_size = tile_size or self.tile_size
        self._check(z, x, y, tile_size)
        if not 0 <= margin <= MAX_MARGIN:
            raise ValueError(f"margin must be between 0 and {MAX_MARGIN}")
        spec = self._spec(spec)
        key = ("wire", z, x, y, tile_size, margin, _spec_key(spec))
        return self._cached(key, lambda: self.service.handle(self._request(z, x, y, tile_size, margin, spec)))

    def png(self, z: int, x: int, y: int, *, tile_size: int | None = None, spec=None, style=None) -> bytes:
        """Tile ``z/x/y`` shaded with the normalization of its zoom, as PNG."""
        tile_size = tile_size or self.tile_size
        self._check(z, x, y, tile_size)
        spec, style = self._spec(spec), self._style(style)
        key = ("png", z, x, y, tile_size, _spec_key(spec), _spec_key(style))

        def make():
            norm = self.normalization(z, tile_size=tile_size, spec=spec)
            margin = int(style["spread"])
            agg = self.service.aggregate(self._request(z, x, y, tile_size, margin, spec))
            if hasattr(agg, "data") and not isinstance(agg, np.ndarray):
                raise ValueError("PNG tiles take count, sum, mean, min, max or count_cat")
            img = shade_tile(
                agg,
                norm,
                how=style["how"],
                cmap=style["cmap"],
                color_key=style["color_key"],
                alpha=style["alpha"],
                min_alpha=style["min_alpha"],
                spread=style["spread"],
                margin=margin,
            )
            return encode_png(img)

        return self._cached(key, make)

    def handler(self, prefix: str = "/tiles"):
        """A Tornado ``(pattern, handler)`` pair serving ``/{z}/{x}/{y}.png`` and
        ``/{z}/{x}/{y}.wire``, plus ``/normalization/{z}.json``, under ``prefix``, for Bokeh's or
        Panel's ``extra_patterns`` or any Tornado application. Query arguments ``how``, ``cmap``,
        ``reduction``, ``column``, ``time_start`` and ``time_end`` (numbers of ``time_unit``,
        milliseconds by default) override the defaults, so a client changes the colormap or
        window by changing the URL (and so the cache key)."""
        from tornado.web import HTTPError, RequestHandler

        svc = self

        class TileHandler(RequestHandler):
            def _options(self):
                q = {k: self.get_argument(k) for k in self.request.arguments}
                spec, style = {}, {}
                for k in ("reduction", "column", "time_unit"):
                    if k in q:
                        spec[k] = q[k]
                if "time_start" in q or "time_end" in q:
                    spec["time_window"] = [_query_bound(q.get("time_start")), _query_bound(q.get("time_end"))]
                for k in ("how", "cmap"):
                    if k in q:
                        style[k] = q[k]
                if "spread" in q:
                    style["spread"] = int(q["spread"])
                size = int(q.get("tile_size", svc.tile_size))
                return spec, style, size

            def get(self, path):
                try:
                    spec, style, size = self._options()
                    parts = path.split("/")
                    if parts[0] == "normalization" and len(parts) == 2 and parts[1].endswith(".json"):
                        z = int(parts[1][:-5])
                        body = json.dumps(svc.normalization(z, tile_size=size, spec=spec).to_dict()).encode()
                        kind = "application/json"
                    elif len(parts) == 3:
                        z, x = int(parts[0]), int(parts[1])
                        name, _, ext = parts[2].partition(".")
                        if ext == "png":
                            body, kind = svc.png(z, x, int(name), tile_size=size, spec=spec, style=style), "image/png"
                        elif ext == "wire":
                            margin = int(self.get_argument("margin", "0"))
                            body = svc.wire(z, x, int(name), tile_size=size, margin=margin, spec=spec)
                            kind = "application/octet-stream"
                        else:
                            raise ValueError(f"unknown tile format {ext!r}")
                    else:
                        raise ValueError(f"unknown tile path {path!r}")
                except ValueError as e:
                    raise HTTPError(400, str(e)) from None
                self.set_header("Content-Type", kind)
                # Tornado answers a repeated request with 304 from the body's ETag.
                self.set_header("Cache-Control", "no-cache")
                self.set_header("Access-Control-Allow-Origin", "*")
                self.write(body)

        return rf"{prefix.rstrip('/')}/(.*)", TileHandler
