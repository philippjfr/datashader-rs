"""GeoParquet files served a batch of row groups at a time.

`ParquetAggregationService` (and `AggregationService.from_parquet`) open a GeoParquet path by
its geometry type: points through `GeoParquetPoints`, which gives the geometry column to the
points service as x and y columns, and multipoints, lines and polygons through
`GeoParquetGlyphService`. Both read only the row groups whose bounds (from the bbox covering
columns' statistics, the native coordinates' statistics, or the geometry read once) meet a
view, tile or selection.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from ._native import _parquet_key_value, _project_axis, mixing
from .geoarrow import Geometry, GeoParquetFile
from .parquet import ParquetPoints, _combine
from .server import MIXING, AggregateRequest, AggregationService, _offsets, _summarize

__all__ = ["GeoParquetGlyphService", "GeoParquetPoints", "is_geoparquet", "open_geoparquet"]


def is_geoparquet(path) -> bool:
    """Whether ``path`` is a Parquet file with GeoParquet metadata, reading only its footer."""
    if not isinstance(path, (str, os.PathLike)):
        return False
    try:
        with open(path, "rb") as fh:
            fh.seek(-8, os.SEEK_END)
            tail = fh.read(8)
            if tail[4:] != b"PAR1":
                return False
            n = int.from_bytes(tail[:4], "little")
            fh.seek(-8 - n, os.SEEK_END)
            footer = fh.read(n)
    except OSError:
        return False
    # The key "geo" as a thrift binary (length 3, "geo") rules most files out without
    # parsing; a column or value spelled "geo" matches it too, so the metadata decides.
    if b"\x03geo" not in footer:
        return False
    try:
        return any(k == "geo" for k, _ in _parquet_key_value(footer))
    except ValueError:
        return False


def open_geoparquet(source, column: str | None = None) -> GeoParquetFile:
    return source if isinstance(source, GeoParquetFile) else GeoParquetFile(source, column)


class GeoParquetPoints(ParquetPoints):
    """The point geometry of a GeoParquet file with `ParquetPoints`' interface, so that
    `ParquetAggregationService` serves it: the geometry is the columns ``<column>.x`` and
    ``<column>.y`` (NaN for null and empty points), the other columns are its attributes, and
    rows are file rows. Coordinates come from the CRS.

    Native points of files `read_geoparquet` reads in place are views on the map; WKB and
    files read with pyarrow are decoded a batch of row groups at a time, the batch kept only
    until its other coordinate is read.

    ``projected=True`` reads longitude and latitude as Web Mercator metres and reports
    ``coordinates="cartesian"``, for readers that bin float32 offsets from an origin, such as
    datashader-bokeh's ViewportHybrid.
    """

    def __init__(self, source, column: str | None = None, *, projected: bool = False):
        self.file = f = open_geoparquet(source, column)
        if f.type != "point":
            raise ValueError(f"{f.path}: GeoParquetPoints reads point geometry, not {f.type}")
        self.path = f.path
        self.file_id = f.file_id
        self.coordinates = "cartesian" if projected else f.coordinates
        self._project_lnglat = projected and f.coordinates == "lnglat"
        self.num_rows = f.num_rows
        self.metadata = {}
        self.x_name, self.y_name = f"{f.column}.x", f"{f.column}.y"
        self.row_ids = None
        self.group_rows = f.group_rows
        self.group_start = f.group_start
        self.bounds = f.bounds.copy()
        self.bytes_read = 0
        self.groups_read = 0
        self._cached: tuple[tuple[int, ...], str, Geometry] | None = None

    def __repr__(self) -> str:
        return f"GeoParquetPoints({self.file!r})"

    @property
    def names(self) -> list[str]:
        return [self.x_name, self.y_name, *self.file.names]

    def _coordinate(self, name: str) -> bool:
        return name in (self.x_name, self.y_name)

    def _field(self, name: str) -> dict:
        if self._coordinate(name):
            lo, hi = (0, 1) if name == self.x_name else (2, 3)
            return {"type": "float64", "min": self.bounds[:, lo], "max": self.bounds[:, hi], "categories": None}
        if name not in self.file.names:
            raise KeyError(f"no column {name!r} in {self.path}")
        f = self.file._fields[name]
        kind = self.file.dtype(name)
        cats = self.file.categories(name) if kind == "dictionary" else None
        return {"type": kind, "min": f["stat_min"], "max": f["stat_max"], "categories": cats}

    def dtype(self, name: str) -> str:
        return self._field(name)["type"]

    def categories(self, name: str) -> list[str] | None:
        return self._field(name)["categories"]

    def column_range(self, name: str) -> tuple[float, float] | None:
        f = self._field(name)
        if f["type"] == "dictionary" or not np.isfinite(f["min"]).any():
            return None
        return float(np.nanmin(f["min"])), float(np.nanmax(f["max"]))

    def finite_min(self, name: str) -> float | None:
        if self._coordinate(name):
            lo = self._field(name)["min"]
            lo = lo[np.isfinite(lo)]
            return float(lo.min()) if len(lo) else None
        return super().finite_min(name)

    def _geometry(self, groups, name) -> Geometry:
        # Keeps a batch only until its other coordinate is read, so x then y decodes WKB once
        # without holding the batch between requests.
        key = tuple(int(g) for g in groups)
        if self._cached is not None and self._cached[0] == key and self._cached[1] != name:
            geometry = self._cached[2]
            self._cached = None
            return geometry
        geometry = self.file.geometry(key)
        self._cached = (key, name, geometry)
        return geometry

    def _read_raw(self, name, groups):
        groups = np.arange(self.row_groups) if groups is None else np.asarray(groups, np.int64)
        self.groups_read += len(groups)
        if not self._coordinate(name):
            return self.file.read(name, groups)
        g = self._geometry(groups, name)
        x, y = g.xy()
        col = x if name == self.x_name else y
        self.bytes_read += 8 * len(col)
        if g.valid is not None:
            col = np.where(g.valid, col, np.nan)
        if self._project_lnglat:
            col = _project_axis(np.ascontiguousarray(col, dtype=np.float64), name == self.y_name)
        return col

    def read_offsets(self, name: str, groups, origin: float | None) -> np.ndarray:
        col = self.read(name, groups)
        return col if origin is None else _offsets(col, origin)


class GeoParquetGlyphService(AggregationService):
    """Aggregates the multipoints, lines or polygons of a GeoParquet file (a path or a
    `GeoParquetFile`), reading only the row groups whose bounds meet each request's view or
    tile, at most ``memory_budget`` bytes of geometry at a time (partial aggregates add up as
    in `ParquetAggregationService`).

    Requests are `AggregateRequest`s: count, sum, mean, min and max of a numeric column and
    count_cat, entropy and purity of a categorical one, all per row (a geometry adds its value
    to each pixel it covers). Longitude and latitude are drawn in Web Mercator metres, so
    ranges are metres (or degrees with ``"range_coordinates": "lnglat"``). Selections, hovers
    and previews of lines and polygons are not supported.
    """

    supports_tiles = False

    def __init__(
        self,
        source,
        *,
        column: str | None = None,
        codec: str = "deflate",
        level: int | None = None,
        max_cells: int = 64_000_000,
        value_dtype: str | None = None,
        memory_budget: int = 1 << 30,
        aliases: Mapping[str, str] | None = None,
        **kwargs,
    ):
        unused = {k for k, v in kwargs.items() if v is not None and k not in ("backend", "pyramid_budget")}
        if unused:
            raise TypeError(f"GeoParquetGlyphService does not take {sorted(unused)}")
        self.file = f = open_geoparquet(source, column)
        if f.type == "point":
            raise ValueError("point geometry is served by ParquetAggregationService")
        empty = np.empty(0)
        super().__init__(
            empty,
            empty,
            codec=codec,
            level=level,
            max_cells=max_cells,
            value_dtype=value_dtype,
            coordinates="mercator" if f.coordinates == "lnglat" else f.coordinates,
            index_share=0,
        )
        self.memory_budget = int(memory_budget)
        self.aliases = dict(aliases or {})
        self.kind = f.kind
        self._category_names = {}
        self._value_names = []
        for name in f.names:
            kind = f.dtype(name)
            if kind == "dictionary":
                self._category_names[name] = f.categories(name)
            elif kind != "other":
                self._value_names.append(name)

    def __len__(self) -> int:
        return len(self.file)

    def normalization(self, request: Mapping[str, Any]):
        raise NotImplementedError("tile normalizations are not available for GeoParquet lines and polygons")

    def add_columns(self, columns: Mapping[str, Any]) -> None:
        if columns:
            raise ValueError("columns of a GeoParquet service come from its file")

    def _columns_for(self, reduction: str, column: str | None, **_):
        column = self.aliases.get(column, column)
        if reduction == "count_cat" or reduction in MIXING:
            if column not in self._category_names:
                raise ValueError(f"{reduction} needs a categorical column, got {column!r}")
            return None, column, len(self._category_names[column])
        if column is not None:
            if column not in self._value_names:
                raise ValueError(f"unknown values column {column!r}")
            return column, None, None
        if reduction != "count":
            raise ValueError(f"{reduction} needs a values column")
        return None, None, None

    def _batches(self, groups):
        # Vertices are unknown until read; budget a generous 64 bytes a row.
        max_rows = max(1, self.memory_budget // 64)
        start, held = 0, 0
        rows = self.file.group_rows
        for i, g in enumerate(groups):
            n = int(rows[g])
            if held and held + n > max_rows:
                yield groups[start:i]
                start, held = i, 0
            held += n
        if start < len(groups):
            yield groups[start:]

    def aggregate(self, request: AggregateRequest | Mapping[str, Any], mask=None) -> np.ndarray:
        req = request if isinstance(request, AggregateRequest) else AggregateRequest.from_dict(request)
        if mask is not None or req.time_window is not None:
            raise ValueError("masks and time windows are not supported for GeoParquet lines and polygons")
        values, codes, ncat = self._columns_for(req.reduction, req.column)
        if req.width * req.height * max(1, ncat or 1) > self.max_cells:
            raise ValueError(f"aggregate exceeds {self.max_cells} cells")
        f = self.file
        groups = f.groups_box(req.x_range, req.y_range)
        if codes is not None:
            parts = ["count_cat"]
        elif req.reduction == "mean":
            parts = ["sum", "count"]
        else:
            parts = [req.reduction]
        acc = dict.fromkeys(parts)
        view = dict(x_range=req.x_range, y_range=req.y_range, width=req.width, height=req.height)
        batches = list(self._batches(groups)) or [groups]
        for batch in batches:
            geom = f.geometry(batch).to_mercator()
            v = None if values is None else np.asarray(f.read(values, batch), dtype=np.float64)
            c = None if codes is None else np.asarray(f.read(codes, batch), dtype=np.int32)
            for r in parts:
                if r == "count_cat":
                    part = geom.count_cat(c, ncat, **view)
                else:
                    part = geom.aggregate(reduction=r, values=v if r != "count" else None, **view)
                acc[r] = _combine(r, acc[r], part)
        if req.reduction == "mean":
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(acc["count"] > 0, acc["sum"] / acc["count"], np.nan)
        if codes is None:
            return acc[req.reduction]
        counts = np.ascontiguousarray(acc["count_cat"], dtype=np.uint32)
        if req.reduction in MIXING:
            return mixing(counts, req.reduction)
        return _summarize(counts, replace(req), ncat)

    def category_codes(self, name: str) -> tuple[np.ndarray, int]:
        name = self.aliases.get(name, name)
        if name not in self._category_names:
            raise KeyError(f"no categorical column {name!r}")
        return self.file.read(name), len(self._category_names[name])

    def preview(self, *args, **kwargs):
        return None

    def pyramid(self, *args, **kwargs):
        return None

    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError(f"selections and hovers of GeoParquet {self.kind} are not supported")

    select = select_predicates = handle_overlay = cell_counts = nearest_rows = _unsupported
