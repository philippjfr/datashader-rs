"""Point datasets larger than memory, as Parquet files sorted along a Hilbert curve.

`write_parquet` sorts the points by their position along a Hilbert curve (`RowOrder.hilbert`)
and writes them in row groups of consecutive curve positions, so that each row group covers a
compact patch of the plane and its x and y statistics bound that patch. Each point's row in
the input is kept in a ``row`` column, so selections and hovers answer with input rows.

`read_parquet` memory-maps such a file without pyarrow (`ParquetPoints`): a view touches only
the row groups whose bounds meet it, numbers are read in place from the map, and categorical
columns are decoded a row group at a time. `ParquetAggregationService` (also
`AggregationService.from_parquet`) answers aggregate, preview, selection and hover requests
from it, holding at most ``memory_budget`` bytes of rows at once, so the file can be larger
than memory: the operating system keeps the row groups in use in its page cache.

The files are plain Parquet (uncompressed, one data page per column chunk, categorical
columns as dictionary-encoded strings) that pyarrow, DuckDB or polars read as well; values are
64-byte aligned in the file so that they can be viewed in place. Files written by other tools
are readable only if they are laid out the same way.
"""

from __future__ import annotations

import json
import mmap
import os
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from ._native import (
    ParquetWriter,
    PyramidBuilder,
    RowOrder,
    Selection,
    SpatialIndex,
    _parquet_codes,
    _parquet_floats,
    _parquet_layout,
    _polygon_bounds,
    _project_axis,
    mixing,
    partitions,
    server_cell_counts,
)
from .server import (
    _PROJECTED_ORIGIN,
    MIXING,
    AggregateRequest,
    AggregationService,
    CategorySummary,
    _extract_categories,
    _float_column,
    _offsets,
    _parse_cell_request,
    _pixel_request,
    _spatial_query,
    _summarize,
    _view_box,
)

__all__ = [
    "DEFAULT_GROUP_ROWS",
    "ParquetAggregationService",
    "ParquetColumn",
    "ParquetPoints",
    "RowGroupIndex",
    "read_parquet",
    "write_parquet",
]

#: Key of the footer's key-value metadata that describes the layout (JSON).
METADATA_KEY = "datashader"
FORMAT_VERSION = 1
#: Rows per row group: 64k rows are 256 KB per float32 column, small enough that a deep zoom
#: reads little more than it shows and large enough that the footer stays small (about 400
#: bytes per row group).
DEFAULT_GROUP_ROWS = 1 << 16

_DTYPES = {
    "float32": np.float32,
    "float64": np.float64,
    "int32": np.int32,
    "int64": np.int64,
    "uint32": np.uint32,
}


def _categories(col) -> tuple[np.ndarray, list[str]] | None:
    """Codes and category names of a pandas Categorical or an Arrow dictionary column."""
    if isinstance(col, tuple) and len(col) == 2:
        codes, cats = col
        return np.asarray(codes), [str(c) for c in cats]
    cat = _extract_categories(col)
    if cat is None:
        return None
    codes, cats = cat
    return codes, [str(c) for c in cats]


def _field(name: str, col) -> tuple[tuple[str, str, list[str] | None], Any]:
    """The writer's field for a column and a function from row numbers to its values."""
    cat = _categories(col)
    if cat is not None:
        codes, cats = cat
        return (name, "dictionary", cats), lambda idx: np.asarray(codes[idx], dtype=np.int32)
    arr = np.asarray(col)
    if arr.dtype in (np.float32, np.float64):
        kind = arr.dtype.name
    elif arr.dtype.kind in "iub" and arr.dtype.itemsize <= 4 and arr.dtype != np.uint32:
        kind = "int32"
    elif arr.dtype == np.uint32:
        kind = "uint32"
    elif arr.dtype.kind in "iu":
        kind = "int64"
    else:
        kind = "float64"
    dtype = _DTYPES[kind]
    return (name, kind, None), lambda idx: np.ascontiguousarray(arr[idx], dtype=dtype)


def write_parquet(
    path,
    x,
    y,
    columns: Mapping[str, Any] | None = None,
    *,
    names: tuple[str, str] = ("x", "y"),
    row_ids: str | None = "row",
    row_group_rows: int = DEFAULT_GROUP_ROWS,
    order: str = "hilbert",
) -> None:
    """Writes points to ``path`` as Parquet, by default sorted along a Hilbert curve (see the module).

    ``order="hilbert"`` reorders the rows for 2D views. ``order="none"`` keeps the input order
    and cuts row groups of ``row_group_rows`` consecutive rows, which is what a 1D series for
    datashader-bokeh's curve ``source=`` needs: pass ``x`` already sorted ascending.

    ``x`` and ``y`` are read into memory (float32 stays float32, anything else becomes float64,
    and ``y`` is stored in ``x``'s dtype); ``columns`` maps further names to columns of the same length: numbers,
    or categories as pandas Categoricals, Arrow dictionary arrays or ``(codes, categories)``
    pairs (codes -1 for missing). They are gathered a row group at a time, so they can be
    memory-mapped arrays (``numpy.load(mmap_mode="r")``, `read_ipc` columns) larger than
    memory. ``names`` names the coordinate columns; ``row_ids`` names the column of each
    point's row in the input (None leaves it out). With the Hilbert order, points with a NaN or
    infinite coordinate go last; ``order="none"`` writes them where they are.

    Row groups hold at most ``row_group_rows`` rows. With the Hilbert order a quadtree cell of
    the curve with more points is split among its four children, and consecutive children are
    merged while they fit (`partitions` with ``aligned=True``), so sparse areas get smaller row
    groups.
    """
    if row_group_rows < 1:
        raise ValueError(f"row_group_rows must be positive, got {row_group_rows}")
    if order not in ("hilbert", "none"):
        raise ValueError(f"order must be 'hilbert' or 'none', got {order!r}")
    x = _float_column(x)
    y = _float_column(y, x.dtype)
    n = len(x)
    if len(y) != n:
        raise ValueError("x and y must have the same length")
    if n >= 2**32:
        raise ValueError("write_parquet takes fewer than 2**32 points")
    columns = dict(columns or {})
    taken = [*names, *([row_ids] if row_ids else [])]
    if len(set(taken)) != len(taken) or set(taken) & set(columns):
        raise ValueError(f"column names must be unique, got {[*taken, *columns]}")
    fields = [(names[0], x.dtype.name, None), (names[1], x.dtype.name, None)]
    getters = [lambda idx: x[idx], lambda idx: y[idx]]
    for name, col in columns.items():
        if len(col) != n if not isinstance(col, tuple) else len(col[0]) != n:
            raise ValueError(f"column {name!r} does not have {n} rows")
        field, get = _field(name, col)
        fields.append(field)
        getters.append(get)
    if row_ids:
        fields.append((row_ids, "uint32", None))
        getters.append(lambda idx: idx)
    meta: dict[str, Any] = {
        "version": FORMAT_VERSION,
        "x": names[0],
        "y": names[1],
        "row_ids": row_ids,
        "order": order,
        "row_group_rows": int(row_group_rows),
    }
    if order == "hilbert":
        meta["finite_rows"] = int(np.count_nonzero(np.isfinite(x) & np.isfinite(y)))
        hilb = RowOrder.hilbert(x, y)
        # Row groups follow the curve's quadtree (`partitions(aligned=True)`), so each covers a
        # few neighbouring cells: fixed-size groups that run from a dense cell into a sparse one
        # have bounds that span both and are read for views of either.
        spans, _ = partitions(hilb.apply(x), hilb.apply(y), row_group_rows, aligned=True)
        row_order = np.asarray(hilb.order)
    else:
        spans = [(s, min(s + row_group_rows, n)) for s in range(0, n, row_group_rows)]
        row_order = None
    writer = ParquetWriter(os.fspath(path), fields, [(METADATA_KEY, json.dumps(meta))])
    try:
        for start, end in spans:
            if row_order is not None:
                idx = row_order[int(start) : int(end)]
            else:
                idx = np.arange(int(start), int(end), dtype=np.uint32)
            writer.write_row_group([get(idx) for get in getters])
    finally:
        writer.close()


class ParquetPoints:
    """A Parquet file of points written by `write_parquet`, memory-mapped (see the module).

    Other Parquet files open too when their columns are uncompressed, with one version 1 data
    page per column chunk, numbers PLAIN-encoded without nulls and strings
    dictionary-encoded; ``x`` and ``y`` name their coordinate columns when the file does not.
    Row groups prune views only as well as their bounds are compact, which needs rows sorted
    by location. Columns that cannot be read report why in `ValueError`.

    `ParquetAggregationService` reads a dataset through this class's interface only: ``len``,
    ``x_name``, ``y_name``, ``row_ids``, ``names``, `dtype`, `categories`, `column_range`,
    ``bounds``, ``group_rows``, ``group_start``, ``row_groups``, ``extent``, `groups_box`,
    `read`, `read_offsets`, `take`, `original_rows` and `batches`. Another reader of row
    groups (pyarrow's, for compressed files) can stand in for it by providing the same, and
    may add `finite_min` to find ``origin="min"`` without reading every row group.

    ``file_id`` identifies the mapped file by device, inode, size and modification time
    in nanoseconds at open, so readers can share projections across sessions.

    ``bounds`` is an ``(n_groups, 4)`` array of each row group's ``x0, x1, y0, y1`` (NaN for
    groups without a finite point), ``group_rows`` and ``group_start`` the rows of each group
    and the file row it starts at. Rows are numbered in file order; `original_rows` maps them
    to rows of the input. ``bytes_read`` and ``groups_read`` count the column chunks read.
    """

    def __init__(self, path, *, x: str | None = None, y: str | None = None, coordinates="cartesian"):
        if coordinates not in ("cartesian", "lnglat", "mercator"):
            raise ValueError(f"unknown coordinates {coordinates!r}")
        self.coordinates = coordinates
        self.path = os.fspath(path)
        with open(self.path, "rb") as fh:
            stat = os.fstat(fh.fileno())
            # Identify the mapped file, even if its path is replaced while a plot is open.
            self.file_id = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if stat.st_size == 0:
                raise ValueError("empty Parquet file")
            self._map = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._buf = np.frombuffer(self._map, np.uint8)
        layout = _parquet_layout(self._buf)
        self.num_rows: int = layout["num_rows"]
        self._fields = {f["name"]: f for f in layout["fields"]}
        self.metadata: dict = json.loads(layout["key_value"].get(METADATA_KEY, "{}"))
        self.x_name: str = x or self.metadata.get("x", "x")
        self.y_name: str = y or self.metadata.get("y", "y")
        row_ids = self.metadata.get("row_ids")
        self.row_ids: str | None = row_ids if row_ids in self._fields else None
        for name in (self.x_name, self.y_name):
            f = self._fields.get(name)
            if f is None:
                raise ValueError(f"no coordinate column {name!r} in {self.path}; name it with x= or y=")
            if f["reason"] is not None:
                raise ValueError(
                    f"coordinate column {name!r} of {self.path} is not readable: {f['reason']}. "
                    "Write the points with datashader_rs.write_parquet, or rewrite the file "
                    "uncompressed with one data page per column chunk."
                )
            if f["type"] not in ("float32", "float64"):
                raise ValueError(f"coordinate column {name!r} is {f['type']}, not float")
        if coordinates == "lnglat":
            if self.x_name == self.y_name:
                raise ValueError("longitude and latitude must be different columns")
            # Both transforms are monotone, so pruning needs only footer statistics.
            for name in (self.x_name, self.y_name):
                for key in ("min", "max"):
                    self._fields[name][key] = self._project(name, self._fields[name][key])
        self.group_rows = layout["group_rows"].astype(np.int64)
        self.group_start = layout["group_first_row"].astype(np.int64)
        fx, fy = self._fields[self.x_name], self._fields[self.y_name]
        self.bounds = np.column_stack([fx["min"], fx["max"], fy["min"], fy["max"]])
        self.bytes_read = 0
        self.groups_read = 0
        self._finite_bounds()

    def _finite_bounds(self) -> None:
        """Makes ``bounds`` those of each row group's points with both coordinates finite.

        Statistics bound each column on its own, so a row with one coordinate NaN or infinite
        widens them, and some files have none. `write_parquet` puts such rows last, from
        ``finite_rows`` on, in groups of their own that no view needs; the other groups of a
        file whose statistics are missing or not finite get their bounds from their points,
        which reads their coordinates once.
        """
        b = self.bounds
        unknown = ~np.isfinite(b).all(axis=1)
        finite_rows = self.metadata.get("finite_rows")
        if finite_rows is not None:
            tail = self.group_start >= int(finite_rows)
            b[tail] = np.nan
            unknown &= ~tail
        for g in np.flatnonzero(unknown & (self.group_rows > 0)):
            xs, ys = self.read(self.x_name, [g]), self.read(self.y_name, [g])
            ok = np.isfinite(xs) & np.isfinite(ys)
            if ok.any():
                xs, ys = xs[ok], ys[ok]
                b[g] = (xs.min(), xs.max(), ys.min(), ys.max())
            else:
                b[g] = np.nan
        self.bytes_read = self.groups_read = 0

    def __len__(self) -> int:
        return self.num_rows

    def __repr__(self) -> str:
        cols = ", ".join(f"{n}: {self.dtype(n)}" for n in self._fields)
        return f"ParquetPoints({self.path!r}, num_rows={self.num_rows}, row_groups={self.row_groups}, {cols})"

    @property
    def row_groups(self) -> int:
        return len(self.group_rows)

    @property
    def names(self) -> list[str]:
        return list(self._fields)

    @property
    def extent(self) -> tuple[float, float, float, float] | None:
        """``(x0, x1, y0, y1)`` of the points with finite coordinates, from ``bounds``, or None."""
        b = self.bounds
        if not np.isfinite(b).all(axis=1).any():
            return None
        with np.errstate(invalid="ignore"):
            return (
                float(np.nanmin(b[:, 0])),
                float(np.nanmax(b[:, 1])),
                float(np.nanmin(b[:, 2])),
                float(np.nanmax(b[:, 3])),
            )

    def column_range(self, name: str) -> tuple[float, float] | None:
        """``(min, max)`` of a numeric column's non-NaN values, from the statistics, or None."""
        f = self._field(name)
        if f["type"] == "dictionary" or not np.isfinite(f["min"]).any():
            return None
        return float(np.nanmin(f["min"])), float(np.nanmax(f["max"]))

    def finite_min(self, name: str) -> float | None:
        """The smallest finite value of a float column, or None when it has none.

        Taken from the statistics of each row group whose minimum is finite; groups whose
        minimum is missing or ``-inf`` are read, since that hides their finite minimum. A
        ``+inf`` minimum means the group has no finite value.
        """
        lo = np.asarray(self._field(name)["min"], dtype=np.float64)
        known = np.isfinite(lo)
        m = float(lo[known].min()) if known.any() else np.inf
        hidden = (np.isnan(lo) | (lo == -np.inf)) & (self.group_rows > 0)
        return _finite_min_of_groups(self, name, np.flatnonzero(hidden), m)

    def _field(self, name: str) -> dict:
        try:
            f = self._fields[name]
        except KeyError:
            raise KeyError(f"no column {name!r} in {self.path}") from None
        if f["reason"] is not None:
            raise TypeError(f"column {name!r} is not readable: {f['reason']}")
        return f

    def dtype(self, name: str) -> str:
        """``float32``, ``float64``, ``int32``, ``int64``, ``uint32``, ``dictionary`` or
        ``other`` (not readable)."""
        if self.coordinates != "cartesian" and name in (self.x_name, self.y_name):
            return "float64"
        try:
            return self._fields[name]["type"]
        except KeyError:
            raise KeyError(f"no column {name!r} in {self.path}") from None

    def categories(self, name: str) -> list[str] | None:
        """The categories of a dictionary column, indexed by its codes."""
        return self._field(name)["categories"]

    def groups_box(self, x_range, y_range) -> np.ndarray:
        """The row groups whose bounds meet the box (bounds included), in file order."""
        (x0, x1), (y0, y1) = sorted(x_range), sorted(y_range)
        b = self.bounds
        with np.errstate(invalid="ignore"):
            hit = (b[:, 0] <= x1) & (b[:, 1] >= x0) & (b[:, 2] <= y1) & (b[:, 3] >= y0)
        return np.flatnonzero(hit)

    def _project(self, name, data):
        if self.coordinates == "lnglat" and name in (self.x_name, self.y_name):
            return _project_axis(data, name == self.y_name)
        if self.coordinates == "mercator" and name in (self.x_name, self.y_name):
            return data.astype(np.float64, copy=False)
        return data

    def read(self, name: str, groups=None) -> np.ndarray:
        """A column over the row groups ``groups`` (all by default), concatenated in file order.

        Unprojected numbers of one row group are a read-only view on the map; categorical
        columns are int32 codes, -1 for missing.
        """
        return self._project(name, self._read_raw(name, groups))

    def _read_raw(self, name, groups):
        f = self._field(name)
        groups = np.arange(self.row_groups) if groups is None else np.asarray(groups, np.int64)
        rows = self.group_rows[groups]
        self.groups_read += len(groups)
        self.bytes_read += int(f["size"][groups].sum())
        if f["type"] == "dictionary":
            out = np.empty(int(rows.sum()), np.int32)
            chunks = np.column_stack([f["values"][groups], f["values_len"][groups], f["levels"][groups], rows]).astype(
                np.int64
            )
            _parquet_codes(self._buf, np.ascontiguousarray(chunks), out)
            return out
        dtype = np.dtype(_DTYPES[f["type"]])
        parts = []
        for g, n in zip(groups, rows, strict=True):
            offset = int(f["values"][g])
            if offset % dtype.itemsize:
                part = self._buf[offset : offset + int(n) * dtype.itemsize].copy().view(dtype)
            else:
                part = np.frombuffer(self._buf, dtype, int(n), offset)
            parts.append(part)
        if len(parts) == 1:
            return parts[0]
        if not parts:
            return np.empty(0, dtype)
        return np.concatenate(parts)

    def read_offsets(self, name: str, groups, origin: float | None) -> np.ndarray:
        """A float column over row groups as `read` gives it, or with ``origin`` as float32
        offsets from it (``datashader_rs.server``'s rule), gathered in parallel in one pass."""
        f = self._field(name)
        groups = np.asarray(groups, np.int64)
        if (
            (self.coordinates != "cartesian" and name in (self.x_name, self.y_name))
            or (origin is None and len(groups) == 1)
            or f["type"] not in ("float32", "float64")
        ):
            col = self.read(name, groups)
            return col if origin is None else _offsets(col, origin)
        self.groups_read += len(groups)
        self.bytes_read += int(f["size"][groups].sum())
        offsets = np.ascontiguousarray(f["values"][groups], dtype=np.int64)
        counts = np.ascontiguousarray(self.group_rows[groups], dtype=np.int64)
        return _parquet_floats(self._buf, offsets, counts, f["type"] == "float64", origin)

    def group_of(self, rows) -> np.ndarray:
        """The row group of each file row."""
        return np.searchsorted(self.group_start, np.asarray(rows, np.int64), side="right") - 1

    def take(self, name: str, rows, *, batch_rows: int | None = None) -> np.ndarray:
        """The values of a column at file rows, reading only their row groups.

        When ``batch_rows`` is set, touched row groups are read in batches of at most
        ``batch_rows`` rows (a single larger group on its own) into an output-sized array so
        sparse selections across many groups never materialize the full column at once.
        """
        rows = np.asarray(rows, np.int64)
        if len(rows) == 0:
            return self.read(name, [])[:0]
        if rows.min() < 0 or rows.max() >= self.num_rows:
            raise IndexError(f"rows out of range for {self.num_rows} rows")
        group = self.group_of(rows)
        groups, inverse = np.unique(group, return_inverse=True)
        if batch_rows is None or int(self.group_rows[groups].sum()) <= batch_rows:
            data = self.read(name, groups)
            # Position of each group's first row within the concatenation.
            starts = np.concatenate([[0], np.cumsum(self.group_rows[groups])[:-1]])
            return data[starts[inverse] + rows - self.group_start[group]]
        f = self._field(name)
        dtype = np.int32 if f["type"] == "dictionary" else np.dtype(_DTYPES[self.dtype(name)])
        out = np.empty(len(rows), dtype=dtype)
        for batch in self.batches(groups, batch_rows):
            mask = (group >= batch[0]) & (group <= batch[-1])
            b_rows = rows[mask]
            b_group = group[mask]
            data = self.read(name, batch)
            starts = np.concatenate([[0], np.cumsum(self.group_rows[batch])[:-1]])
            pos = np.searchsorted(batch, b_group)
            out[mask] = data[starts[pos] + b_rows - self.group_start[b_group]]
        return out

    def original_rows(self, rows, *, batch_rows: int | None = None) -> np.ndarray:
        """The input rows (int64) of file rows: their ``row_ids`` values, or the file rows
        themselves when the file has none."""
        rows = np.asarray(rows, np.int64)
        if self.row_ids is None:
            return rows
        return self.take(self.row_ids, rows, batch_rows=batch_rows).astype(np.int64)

    def batches(self, groups, max_rows: int) -> Iterator[np.ndarray]:
        """``groups`` in runs of at most ``max_rows`` rows (a larger group on its own)."""
        groups = np.asarray(groups, np.int64)
        start, held = 0, 0
        for i, g in enumerate(groups):
            n = int(self.group_rows[g])
            if held and held + n > max_rows:
                yield groups[start:i]
                start, held = i, 0
            held += n
        if start < len(groups):
            yield groups[start:]


def _finite_min_of_groups(points, name, groups, m=np.inf):
    for g in groups:
        col = points.read(name, [int(g)])
        m = min(m, float(np.min(col, where=np.isfinite(col), initial=np.inf)))
    return m if np.isfinite(m) else None


def _finite_min(points, name):
    """`ParquetPoints.finite_min` of a reader, or of a reader without it from its row groups."""
    finite_min = getattr(points, "finite_min", None)
    if finite_min is not None:
        return finite_min(name)
    return _finite_min_of_groups(points, name, np.flatnonzero(np.asarray(points.group_rows) > 0))


def read_parquet(path, *, x: str | None = None, y: str | None = None, coordinates=None) -> ParquetPoints:
    """Memory-maps a Parquet file written by `write_parquet` (see `ParquetPoints`).

    A GeoParquet file of points, when ``x`` and ``y`` are not given, opens as
    `datashader_rs.geoparquet.GeoParquetPoints`, with the coordinates of its CRS.
    """
    from .geoparquet import GeoParquetPoints, is_geoparquet

    if x is None and y is None and is_geoparquet(path):
        points = GeoParquetPoints(path)
        if coordinates is not None and coordinates != points.coordinates:
            raise ValueError(f"{path} holds {points.coordinates} coordinates (from its CRS), not {coordinates}")
        return points
    return ParquetPoints(path, x=x, y=y, coordinates=coordinates or "cartesian")


class ParquetColumn:
    """A column of a `ParquetPoints` that reads rows only when indexed with row numbers, for
    code that takes a few rows of a column at a time (``ViewportHybrid`` shipping a box).
    ``dtype`` is what indexing returns; ``numpy.asarray`` reads the whole column."""

    def __init__(self, points: ParquetPoints, name: str, dtype=None):
        self.points = points
        self.name = name
        stored = np.int32 if points.dtype(name) == "dictionary" else _DTYPES[points.dtype(name)]
        self.dtype = np.dtype(stored if dtype is None else dtype)

    def __len__(self) -> int:
        return len(self.points)

    def __getitem__(self, rows) -> np.ndarray:
        rows = np.asarray(rows)
        if rows.dtype == bool:
            rows = np.flatnonzero(rows)
        return self.points.take(self.name, rows).astype(self.dtype, copy=False)

    def __array__(self, dtype=None, copy=None):
        return self.points.read(self.name).astype(dtype or self.dtype, copy=False)


def _distance_to_boxes(bounds: np.ndarray, x: float, y: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        dx = np.maximum(np.maximum(bounds[:, 0] - x, x - bounds[:, 1]), 0)
        dy = np.maximum(np.maximum(bounds[:, 2] - y, y - bounds[:, 3]), 0)
        d = np.hypot(dx, dy)
    return np.where(np.isnan(d), np.inf, d)


class RowGroupIndex:
    """Box, polygon and nearest-row queries over a `ParquetPoints`, with the answers of
    ``SpatialIndex`` in file rows: row groups whose bounds miss the query are skipped, groups
    inside it count whole, and only the points of the groups on its edge are tested.

    ``batch_rows`` bounds the rows read at once.
    """

    def __init__(self, points: ParquetPoints, batch_rows: int = 1 << 24):
        self.points = points
        self.batch_rows = int(batch_rows)

    def __len__(self) -> int:
        return len(self.points)

    def _split(self, x_range, y_range):
        (x0, x1), (y0, y1) = sorted(map(float, x_range)), sorted(map(float, y_range))
        groups = self.points.groups_box((x0, x1), (y0, y1))
        b = self.points.bounds[groups]
        inside = (b[:, 0] >= x0) & (b[:, 1] <= x1) & (b[:, 2] >= y0) & (b[:, 3] <= y1)
        return groups, inside, (x0, x1, y0, y1)

    def _batch_file_rows(self, batch: np.ndarray, hit: np.ndarray) -> np.ndarray:
        p = self.points
        first = np.concatenate([[0], np.cumsum(p.group_rows[batch])[:-1]])
        g = np.searchsorted(first, hit, side="right") - 1
        return p.group_start[batch][g] + hit - first[g]

    def _edge_rows(self, groups, box) -> Iterator[np.ndarray]:
        """File rows inside ``box`` of these row groups, one batch at a time."""
        p = self.points
        # Compared in float64, as the core index compares.
        x0, x1, y0, y1 = map(np.float64, box)
        for batch in p.batches(groups, self.batch_rows):
            xs, ys = p.read(p.x_name, batch), p.read(p.y_name, batch)
            hit = np.flatnonzero((xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1))
            yield self._batch_file_rows(batch, hit)

    def count_box(self, x_range, y_range, limit: int | None = None) -> int:
        """Points inside the box; with ``limit``, any count above it once it is passed."""
        groups, inside, box = self._split(x_range, y_range)
        n = int(self.points.group_rows[groups[inside]].sum())
        if limit is not None and n > limit:
            return n
        for rows in self._edge_rows(groups[~inside], box):
            n += len(rows)
            if limit is not None and n > limit:
                break
        return n

    def rows_box(self, x_range, y_range) -> np.ndarray:
        """Sorted file rows of the points inside the box."""
        groups, inside, box = self._split(x_range, y_range)
        p = self.points
        parts = [np.arange(p.group_start[g], p.group_start[g] + p.group_rows[g]) for g in groups[inside]]
        parts.extend(self._edge_rows(groups[~inside], box))
        return np.sort(np.concatenate(parts)) if parts else np.empty(0, np.int64)

    def cover_box(self, x_range, y_range) -> np.ndarray:
        """``[start, end)`` file rows of the row groups that meet the box, as ``(n, 2)``."""
        groups = self.points.groups_box(x_range, y_range)
        start = self.points.group_start[groups]
        return np.column_stack([start, start + self.points.group_rows[groups]]).astype(np.uint64)

    def select_box(self, x_range, y_range) -> np.ndarray:
        """The rows inside the box as a uint64 bitmask over every file row."""
        return np.asarray(Selection.from_indices(len(self), self.rows_box(x_range, y_range)).words)

    def rows_query(self, x_range, y_range, query) -> np.ndarray:
        """Sorted file rows that ``query(SpatialIndex)`` selects among the points of the row
        groups that meet the box, which must hold every point the query can select."""
        if not (x_range[0] <= x_range[1] and y_range[0] <= y_range[1]):
            # An empty shape's bounds are inverted; groups_box would sort them into everything.
            return np.empty(0, np.int64)
        groups = self.points.groups_box(x_range, y_range)
        p, out = self.points, []
        for batch in p.batches(groups, self.batch_rows):
            xs, ys = p.read(p.x_name, batch), p.read(p.y_name, batch)
            hit = np.asarray(Selection.from_words(len(xs), query(SpatialIndex(xs, ys))).to_indices(), np.int64)
            out.append(self._batch_file_rows(batch, hit))
        return np.concatenate(out) if out else np.empty(0, np.int64)

    def rows_polygon(self, polygon) -> np.ndarray:
        """Sorted file rows inside a polygon (``SpatialIndex.select_polygon``'s argument)."""
        x_range, y_range = _polygon_bounds(polygon)
        return self.rows_query(x_range, y_range, lambda index: index.select_polygon(polygon))

    def nearest(self, x: float, y: float, k: int = 1, max_dist: float | None = None) -> np.ndarray:
        """The file rows of the ``k`` points nearest to ``(x, y)`` within ``max_dist``,
        nearest first, reading row groups from the nearest bounds out until no farther group
        can hold a nearer point."""
        if k < 0:
            raise OverflowError("can't convert negative int to unsigned")
        if k == 0:
            return np.empty(0, np.int64)
        p = self.points
        d = _distance_to_boxes(p.bounds, float(x), float(y))
        order = np.argsort(d, kind="stable")
        limit = np.inf if max_dist is None else float(max_dist)
        best_d = np.empty(0)
        best_r = np.empty(0, np.int64)
        for g in order:
            kth = best_d[k - 1] if len(best_d) >= k else limit
            if d[g] > kth or not np.isfinite(d[g]):
                break
            xs = p.read(p.x_name, [g]).astype(np.float64)
            ys = p.read(p.y_name, [g]).astype(np.float64)
            dist = np.hypot(xs - x, ys - y)
            keep = np.flatnonzero(dist <= limit)
            best_d = np.concatenate([best_d, dist[keep]])
            best_r = np.concatenate([best_r, p.group_start[g] + keep])
            top = np.lexsort((best_r, best_d))[:k]
            best_d, best_r = best_d[top], best_r[top]
        return best_r


def _combine(reduction: str, acc, part):
    if acc is None:
        return part
    if reduction in ("count", "count_cat"):
        acc += part
        return acc
    if reduction == "min":
        return np.fmin(acc, part)
    if reduction == "max":
        return np.fmax(acc, part)
    # sum: NaN marks an empty cell.
    return np.where(np.isnan(acc), part, np.where(np.isnan(part), acc, acc + part))


class ParquetAggregationService(AggregationService):
    """An `AggregationService` over a Parquet file written by `write_parquet` (a path, a
    `ParquetPoints` or another reader with its interface), for datasets larger than memory.

    A GeoParquet file (a path or a `datashader_rs.GeoParquetFile`) is served by its geometry
    type: points by this class (`datashader_rs.geoparquet.GeoParquetPoints`), multipoints,
    lines and polygons by `datashader_rs.geoparquet.GeoParquetGlyphService`, which this
    constructor returns instead.

    Every request reads only the row groups whose bounds meet its view (widened by a pixel, as
    the in-memory service widens its index lookups); a view holding more than
    ``memory_budget`` bytes of the columns it needs is aggregated in batches of row groups and
    the partial aggregates are added up, so wide views cost a pass over the file but never
    more memory than that. `preview` answers wide views at once from the pyramid, which is
    built the same way, a batch of row groups at a time, in the background.

    Aggregates equal the in-memory service's over the same points: bit for bit for counts,
    count_cat and its summaries, min and max, up to summation order for sum and mean.
    `select` answers with a `Selection` over the input rows (the file's ``row_ids``), and
    `nearest_rows` with input rows too.

    ``aliases`` maps names that requests use to the file's columns, for clients that name
    the columns differently. The other keywords are `AggregationService`'s; ``origin="min"``
    takes the finite minimum from the row group statistics, reading only the groups whose
    statistics do not give it (all of them for a reader without `ParquetPoints.finite_min`).
    """

    def __new__(cls, source, **kwargs):
        from .geoarrow import GeoParquetFile
        from .geoparquet import GeoParquetGlyphService, GeoParquetPoints, is_geoparquet

        if is_geoparquet(source):
            source = GeoParquetFile(source)
        if isinstance(source, GeoParquetFile):
            if source.type != "point":
                coordinates = kwargs.pop("coordinates", None)
                if coordinates is not None and coordinates != source.coordinates:
                    raise ValueError(f"{source.path} holds {source.coordinates} coordinates (from its CRS)")
                return GeoParquetGlyphService(source, **kwargs)
            source = GeoParquetPoints(source)
        self = super().__new__(cls)
        self._source = source
        return self

    def __init__(
        self,
        source,
        *,
        backend: str = "cpu",
        codec: str = "deflate",
        level: int | None = None,
        max_cells: int = 64_000_000,
        value_dtype: str | None = None,
        origin=None,
        coordinates=None,
        pyramid_budget: int = 256 << 20,
        memory_budget: int = 1 << 30,
        aliases: Mapping[str, str] | None = None,
    ):
        source = getattr(self, "_source", source)
        if isinstance(source, (str, os.PathLike)):
            source = read_parquet(source, coordinates=coordinates or "cartesian")
        elif coordinates is not None and coordinates != getattr(source, "coordinates", "cartesian"):
            raise ValueError("set coordinates when opening the ParquetPoints source")
        self.points = source
        p = self.points
        self.aliases = dict(aliases or {})
        for name in self.aliases.values():
            p.dtype(name)
        dtype = np.dtype(_DTYPES[p.dtype(p.x_name)])
        if origin is not None and getattr(p, "coordinates", "cartesian") != "cartesian":
            # Checked here too so that origin="min" does not scan the file first.
            raise ValueError(_PROJECTED_ORIGIN)
        if isinstance(origin, str):
            if origin != "min":
                raise ValueError(f"origin must be None, 'min' or (x, y), got {origin!r}")
            # `data_origin`'s rule: each column's finite minimum, or 0 when it has none.
            lo = [_finite_min(p, p.x_name), _finite_min(p, p.y_name)]
            origin = tuple(0.0 if v is None else v for v in lo)
        empty = np.empty(0, dtype)
        super().__init__(
            empty,
            empty,
            backend=backend,
            codec=codec,
            level=level,
            max_cells=max_cells,
            value_dtype=value_dtype,
            origin=origin,
            coordinates=getattr(p, "coordinates", "cartesian"),
            index_share=0,
            pyramid_budget=pyramid_budget,
        )
        self._dtype = dtype
        self.memory_budget = int(memory_budget)
        skip = {p.x_name, p.y_name, p.row_ids}
        self._value_names = [n for n in p.names if n not in skip and p.dtype(n) not in ("dictionary", "other")]
        self._category_names = {n: len(p.categories(n)) for n in p.names if p.dtype(n) == "dictionary"}
        self._index = RowGroupIndex(p)

    # A normalization bins every point of the file at the level in one sparse pass, which a
    # batch of row groups at a time cannot do without holding every occupied cell.
    supports_tiles = False

    def normalization(self, request: Mapping[str, Any]):
        raise NotImplementedError(
            "tile normalizations are not available for a Parquet-backed service; "
            "draw the view instead of tiles (tile_mode=False)"
        )

    def __len__(self) -> int:
        return len(self.points)

    def zonal(self, request: Mapping[str, Any], mask=None):
        raise NotImplementedError(
            "zonal requests need the points in memory; use an AggregationService, or datashader_rs.Zones "
            "over the file's row groups"
        )

    @property
    def index(self) -> RowGroupIndex:
        return self._index

    def add_columns(self, columns: Mapping[str, Any]) -> None:
        if columns:
            raise ValueError("columns of a Parquet-backed service come from its file")

    def category_codes(self, name: str) -> tuple[np.ndarray, int]:
        """The int32 codes of a categorical column (the whole column, in file order)."""
        name = self.aliases.get(name, name)
        if name not in self._category_names:
            raise KeyError(f"no categorical column {name!r}")
        return self.points.read(name), self._category_names[name]

    def _columns_for(self, reduction: str, column: str | None):
        """``(values column, codes column, ncat)`` a reduction reads, by file column name."""
        column = self.aliases.get(column, column)
        if reduction == "count_cat" or reduction in MIXING:
            if column not in self._category_names:
                raise ValueError(f"{reduction} needs a categorical column, got {column!r}")
            return None, column, self._category_names[column]
        if column is not None:
            if column not in self._value_names:
                raise ValueError(f"unknown values column {column!r}")
            return column, None, None
        if reduction != "count":
            raise ValueError(f"{reduction} needs a values column")
        return None, None, None

    def _bytes_per_row(self, values: str | None, codes: str | None) -> int:
        n = 2 * self._dtype.itemsize * (2 if self.origin is not None else 1)
        if self.coordinates != "cartesian":
            n += 16
        if values is not None:
            n += 8 + 8
        if codes is not None:
            n += 4
        return n

    def _read(self, groups, values: str | None, codes: str | None):
        """The binned columns of row groups: coordinates (offsets from the origin when it is
        set), values as the in-memory service converts them, and int32 codes."""
        p = self.points
        ox, oy = self.origin or (None, None)
        x, y = p.read_offsets(p.x_name, groups, ox), p.read_offsets(p.y_name, groups, oy)
        v = c = None
        if values is not None:
            v = _float_column(p.read(values, groups), self._dtype)
            if self.origin is not None and v.dtype != np.float32:
                v = v.astype(np.float32)
        if codes is not None:
            c = p.read(codes, groups)
        return x, y, v, c

    def _view_groups(self, req: AggregateRequest) -> np.ndarray:
        return self.points.groups_box(*_view_box(req, self.origin))

    def aggregate(self, request: AggregateRequest | Mapping[str, Any], mask=None) -> np.ndarray | CategorySummary:
        """As `AggregationService.aggregate`; ``mask`` is over file rows."""
        req = request if isinstance(request, AggregateRequest) else AggregateRequest.from_dict(request)
        if req.time_window is not None:
            raise ValueError("time windows need an in-memory AggregationService with a time column")
        values, codes, ncat = self._columns_for(req.reduction, req.column)
        groups = self._view_groups(req)
        p = self.points
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != (len(p),):
                raise ValueError(f"mask has shape {mask.shape}, expected {(len(p),)}")

        def mask_of(batch):
            if mask is None:
                return None
            spans = zip(p.group_start[batch], p.group_rows[batch], strict=True)
            return np.concatenate([mask[s : s + n] for s, n in spans] or [np.empty(0, bool)])

        max_rows = max(1, self.memory_budget // self._bytes_per_row(values, codes))
        batches = list(p.batches(groups, max_rows))
        if len(batches) <= 1:
            batch = batches[0] if batches else groups
            x, y, v, c = self._read(batch, values, codes)
            return self._aggregate_rows(req, x, y, v, c, ncat, mask_of(batch), self.backend)
        # Too many rows at once: aggregate a reduction whose partial results add up.
        if codes is not None:
            parts = ["count_cat"]
        elif req.reduction == "mean":
            parts = ["sum", "count"]
        else:
            parts = [req.reduction]
        acc = dict.fromkeys(parts)
        for batch in batches:
            x, y, v, c = self._read(batch, values, codes)
            m = mask_of(batch)
            for r in parts:
                sub = replace(req, reduction=r, summary=None, color_key=None)
                part = self._aggregate_rows(sub, x, y, v, c, ncat, m, self.backend)
                acc[r] = _combine(r, acc[r], part)
        if req.reduction == "mean":
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(acc["count"] > 0, acc["sum"] / acc["count"], np.nan)
        if codes is None:
            return acc[req.reduction]
        counts = np.ascontiguousarray(acc["count_cat"], dtype=np.uint32)
        if req.reduction in MIXING:
            return mixing(counts, req.reduction)
        return _summarize(counts, req, ncat)

    def _new_pyramid(self, reduction, values, codes, ncat, budget):
        """Builds the pyramid a batch of row groups at a time (`PyramidBuilder`)."""
        p = self.points
        ext = p.extent
        if ext is None:
            raise ValueError("no point has finite coordinates")
        x0, x1, y0, y1 = ext
        if self.origin is not None:
            # Offsets are monotonic in the coordinates, so the extremes of the offsets are the
            # offsets of the extremes: the square `Pyramid` would take over the offsets.
            f = lambda v, o: float(_offsets(np.array([v]), o)[0])  # noqa: E731
            x0, x1 = f(x0, self.origin[0]), f(x1, self.origin[0])
            y0, y1 = f(y0, self.origin[1]), f(y1, self.origin[1])
        side = max(x1 - x0, y1 - y0)
        builder = PyramidBuilder(reduction, (x0, y0, side if side > 0 else 1.0), ncat=ncat, budget=budget)
        max_rows = max(1, self.memory_budget // self._bytes_per_row(values, codes))
        for batch in p.batches(np.arange(p.row_groups), max_rows):
            x, y, v, c = self._read(batch, values, codes)
            builder.add(x, y, v, c)
        return builder.finish()

    def _build_pyramid(self, key):
        if not self.points.row_groups:
            with self._pyramid_lock:
                self._pyramids[key] = None
            return None
        return super()._build_pyramid(key)

    def select(self, request: Mapping[str, Any]) -> Selection:
        """The input rows inside a shape (see `AggregationService.select`), reading only the
        row groups that meet its bounds."""
        query, bounds = _spatial_query(request, strict=False, coordinates=self.coordinates)
        if request.get("type") == "box" and "x_range" in request:
            rows = self._index.rows_box(*bounds())
        else:
            rows = np.sort(self._index.rows_query(*bounds(), query))
        return Selection.from_indices(len(self), self.points.original_rows(rows))

    def cell_counts(self, request: Mapping[str, Any]) -> list[int]:
        """See `AggregationService.cell_counts`; reads only the pixel's row groups."""
        if request.get("time_window") is not None:
            raise ValueError("time windows need an in-memory AggregationService with a time column")
        column = self.aliases.get(request.get("column"), request.get("column"))
        if column not in self._category_names:
            raise ValueError(f"cell counts need a categorical column, got {column!r}")
        ncat = self._category_names[column]
        x_range, y_range, width, height, col, row = _parse_cell_request(request)
        pixel = _pixel_request(x_range, y_range, width, height, col, row)
        x, y, _, codes = self._read(self._view_groups(pixel), None, column)
        counts = server_cell_counts(x, y, codes, ncat, x_range, y_range, width, height, col, row, origin=self.origin)
        return counts.tolist()

    def nearest_rows(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """See `AggregationService.nearest_rows`; ``rows`` are input rows."""
        rows = self._nearest(request)
        p = self.points
        readable = {p.x_name, p.y_name, *self._value_names, *self._category_names}
        alias = {"x": p.x_name, "y": p.y_name, **self.aliases}
        data = {}
        for c in request.get("columns") or ():
            name = alias.get(c, c)
            if name in readable:
                col = p.take(name, rows)
                if name in self._value_names:
                    # As the in-memory service holds them: in the coordinates' precision.
                    col = _float_column(col, self._dtype)
                data[c] = col.tolist()
        return {"rows": p.original_rows(rows).tolist(), "data": data}
