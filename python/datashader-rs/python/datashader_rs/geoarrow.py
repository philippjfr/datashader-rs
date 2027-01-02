"""GeoArrow and GeoParquet geometry: points, lines and polygons without splitting columns by hand.

`Geometry` is one geometry column in the GeoArrow layout the kernels read: separate ``x`` and
``y`` (or interleaved ``(n, 2)`` pairs), offsets innermost first and the rows that are not
null. It comes from

- `from_arrow`: a pyarrow ``Array``, ``ChunkedArray``, ``Table`` or ``RecordBatch`` with a
  GeoArrow column (extension name ``geoarrow.point``, ``geoarrow.linestring``,
  ``geoarrow.polygon``, their ``multi`` forms or ``geoarrow.wkb``, registered or as field
  metadata), any object exporting the Arrow PyCapsule interface (GeoPandas' ``to_arrow``,
  polars, DuckDB, arro3), or a GeoPandas ``GeoSeries``/``GeoDataFrame``. Needs pyarrow.
- `ArrowTable.geometry` (``read_ipc``): GeoArrow columns of Arrow IPC data, no pyarrow needed.
- `read_geoparquet`: a GeoParquet file (`GeoParquetFile`), memory-mapped and read a row group
  at a time.

Native encodings are read in place (a view on the input, or on the file's map) when they are
one chunk of float64 coordinates; WKB is decoded once, in both byte orders, with Z and M
dropped and single geometries promoted to their multi type when a column mixes them.

A CRS of longitude and latitude (EPSG:4326, OGC:CRS84) sets ``coordinates="lnglat"``, and
`Geometry.aggregate` draws it in Web Mercator metres (`Geometry.to_mercator` projects the
vertices once); EPSG:3857 is ``"mercator"``, no or an unknown CRS ``"cartesian"``. Other CRSs
raise ValueError naming them: reproject first (GeoPandas ``to_crs``). GeoParquet without a
``crs`` is OGC:CRS84, as the specification says.
"""

from __future__ import annotations

import json
import mmap
import os
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._native import (
    GeoParquetLayout,
    Selection,
    _crs_coordinates,
    _decode_wkb,
    _geo_metadata,
    _geoarrow_extension,
    _geometry,
    _parquet_codes,
    _parquet_layout,
    _project_axis,
    _project_ranges,
    mixing,
)

__all__ = ["GeoParquetFile", "Geometry", "from_arrow", "read_geoparquet", "write_geoparquet"]

#: Glyph family of each geometry type: what `Geometry.aggregate` draws.
KINDS = {
    "point": "points",
    "multipoint": "points",
    "linestring": "lines",
    "multilinestring": "lines",
    "polygon": "polygons",
    "multipolygon": "polygons",
}
_LEVELS = {"point": 0, "linestring": 1, "multipoint": 1, "polygon": 2, "multilinestring": 2, "multipolygon": 3}
_KERNEL = {"points": "multipoint", "lines": "line", "polygons": "polygon"}


class Geometry:
    """A geometry column in the GeoArrow layout; see the module.

    ``type`` is ``point``, ``linestring``, ``polygon``, ``multipoint``, ``multilinestring`` or
    ``multipolygon``, ``kind`` the glyph it draws with (``points``, ``lines`` or ``polygons``),
    ``coordinates`` what ``x`` and ``y`` hold (``cartesian``, ``mercator`` or ``lnglat``).
    ``x`` and ``y`` are float64; ``y`` is None and ``x`` is ``(n, 2)`` when interleaved.
    ``offsets`` are int32 or int64, innermost first (polygons: rings, then polygons, then
    multipolygons). ``valid`` marks the rows that are not null, or is None when none is; a
    null row's offsets may span vertices (Arrow allows it), so aggregation skips it by
    selection. Points have one vertex per row, NaN for an empty point.
    """

    def __init__(self, type, x, y, offsets, valid=None, coordinates="cartesian"):
        if type not in KINDS:
            raise ValueError(f"unknown geometry type {type!r}")
        if coordinates not in ("cartesian", "mercator", "lnglat"):
            raise ValueError(f"unknown coordinates {coordinates!r}")
        if len(offsets) != _LEVELS[type]:
            raise ValueError(f"{type} geometry needs {_LEVELS[type]} offset arrays, got {len(offsets)}")
        self.type = type
        self.x = x
        self.y = y
        self.offsets = list(offsets)
        self.valid = valid
        self.coordinates = coordinates

    @property
    def kind(self) -> str:
        return KINDS[self.type]

    @property
    def interleaved(self) -> bool:
        return self.y is None

    def __len__(self) -> int:
        if self.offsets:
            return len(self.offsets[-1]) - 1
        return len(self.x)

    def __repr__(self) -> str:
        return f"Geometry({self.type}, rows={len(self)}, coordinates={self.coordinates!r})"

    def xy(self) -> tuple[np.ndarray, np.ndarray]:
        """Separate x and y (a strided view of interleaved coordinates)."""
        if self.y is None:
            return self.x[:, 0], self.x[:, 1]
        return self.x, self.y

    def vertex_range(self) -> tuple[int, int]:
        """The vertices the rows reach (offsets may start past the first)."""
        start, stop = 0, len(self)
        for o in reversed(self.offsets):
            start, stop = int(o[start]), int(o[stop])
        return start, stop

    def to_mercator(self, parallel: bool = True) -> Geometry:
        """This geometry in Web Mercator metres: longitude and latitude projected once into a
        copy; other coordinates returned as they are."""
        if self.coordinates != "lnglat":
            return self
        x, y = self.xy()
        x = _project_axis(np.ascontiguousarray(x, dtype=np.float64), False)
        y = _project_axis(np.ascontiguousarray(y, dtype=np.float64), True)
        return Geometry(self.type, x, y, self.offsets, self.valid, "mercator")

    def bounds(self) -> tuple[float, float, float, float] | None:
        """``(x0, x1, y0, y1)`` of the finite vertices of the rows that are not null, in
        ``coordinates``."""
        x, y = self.xy()
        if self.valid is None:
            a, b = self.vertex_range()
            x, y = x[a:b], y[a:b]
        elif not self.offsets:
            valid = np.asarray(self.valid, dtype=bool)
            x, y = x[: len(valid)][valid], y[: len(valid)][valid]
        else:
            lo = np.flatnonzero(self.valid)
            hi = lo + 1
            for o in reversed(self.offsets):
                o = np.asarray(o)
                lo, hi = o[lo], o[hi]
            idx = _ranges(lo, hi)
            x, y = x[idx], y[idx]
        ok = np.isfinite(x) & np.isfinite(y)
        if not ok.any():
            return None
        x, y = x[ok], y[ok]
        return float(x.min()), float(x.max()), float(y.min()), float(y.max())

    def selection(self, selection=None):
        """``selection`` (rows) restricted to the rows that are not null."""
        if self.valid is None:
            return selection
        valid = Selection.from_bools(np.ascontiguousarray(self.valid, dtype=bool))
        return valid if selection is None else selection & valid

    def _run(
        self, x_range, y_range, width, height, reduction, values, codes, ncat, parallel, selection, range_coordinates
    ):
        geom = self.to_mercator(parallel)
        if range_coordinates is not None and range_coordinates != "mercator":
            x_range, y_range = _project_ranges(tuple(x_range), tuple(y_range), range_coordinates)
        x, y = geom.x, geom.y
        if y is None:
            x = np.ascontiguousarray(x, dtype=np.float64).ravel()
        else:
            x, y = np.ascontiguousarray(x, dtype=np.float64), np.ascontiguousarray(y, dtype=np.float64)
        offsets = [np.ascontiguousarray(o) for o in geom.offsets]
        if values is not None:
            values = np.ascontiguousarray(values, dtype=np.float64)
            if len(values) != len(self):
                raise ValueError(f"values has length {len(values)}, expected {len(self)}")
        if codes is not None:
            codes = np.ascontiguousarray(codes, dtype=np.int32)
        return _geometry(
            _KERNEL[self.kind],
            x,
            y,
            offsets,
            tuple(map(float, x_range)),
            tuple(map(float, y_range)),
            int(width),
            int(height),
            reduction,
            values,
            codes,
            int(ncat),
            parallel,
            "auto",
            self.selection(selection),
        )

    def aggregate(
        self,
        x_range,
        y_range,
        width,
        height,
        reduction="count",
        values=None,
        parallel=True,
        selection=None,
        range_coordinates=None,
    ) -> np.ndarray:
        """A ``(height, width)`` aggregate of the rows, drawn as points, lines or polygons by
        type (`multipoints_aggregate`, `lines_aggregate`, `polygons_aggregate`). Longitude
        and latitude are drawn in Web Mercator metres; ranges are metres, or degrees with
        ``range_coordinates="lnglat"``. ``values`` has one value per row."""
        return self._run(
            x_range, y_range, width, height, reduction, values, None, 0, parallel, selection, range_coordinates
        )

    def count_cat(
        self, codes, ncat, x_range, y_range, width, height, parallel=True, selection=None, range_coordinates=None
    ) -> np.ndarray:
        """A ``(height, width, ncat)`` count per category (int32 ``codes`` per row)."""
        return self._run(
            x_range, y_range, width, height, "count", None, codes, ncat, parallel, selection, range_coordinates
        )

    def mixing(self, codes, ncat, x_range, y_range, width, height, measure, **kwargs) -> np.ndarray:
        """`count_cat` reduced to per-pixel entropy or purity."""
        return mixing(self.count_cat(codes, ncat, x_range, y_range, width, height, **kwargs), measure)


def _from_dict(d: Mapping[str, Any], base: np.ndarray | None = None) -> Geometry:
    """A `Geometry` from the dict the native readers return; ``(offset, length)`` buffers are
    views on ``base``."""

    def buf(v, dtype):
        if isinstance(v, tuple):
            out = np.frombuffer(base, dtype, v[1], v[0])
            out.flags.writeable = False
            return out
        return v

    x = buf(d["x"], np.float64)
    y = None if d["y"] is None else buf(d["y"], np.float64)
    if d["interleaved"]:
        x = x.reshape(-1, 2)
    offsets = [buf(v, np.dtype(t)) for t, v in d["offsets"]]
    return Geometry(d["type"], x, y, offsets, d["valid"], d["coordinates"])


# ---------------------------------------------------------------------------
# Arrow (pyarrow and the PyCapsule interface)
# ---------------------------------------------------------------------------


def _extension(field) -> tuple[str, str | None] | None:
    """The extension name and metadata of a pyarrow field, registered or not."""
    t = field.type
    name = getattr(t, "extension_name", None)
    if name is not None:
        meta = t.__arrow_ext_serialize__()
        return name, meta.decode() if meta else None
    md = field.metadata or {}
    name = md.get(b"ARROW:extension:name")
    if name is None:
        return None
    meta = md.get(b"ARROW:extension:metadata")
    return name.decode(), meta.decode() if meta else None


def _geo_extension(field):
    ext = _extension(field)
    if ext is None:
        return None
    info = _geoarrow_extension(*ext)
    if info is not None and info["crs_error"] is not None:
        raise ValueError(f"column {field.name!r}: {info['crs_error']}")
    return info


def _bitmap_valid(a) -> np.ndarray | None:
    if a.null_count == 0:
        return None
    return a.is_valid().to_numpy(zero_copy_only=False)


def _f64(a) -> np.ndarray:
    import pyarrow as pa

    if a.type != pa.float64():
        raise ValueError(f"GeoArrow coordinates must be float64, got {a.type}")
    data = a.buffers()[1]
    if data is None:
        return np.empty(0)
    out = np.frombuffer(data, np.float64, len(a), a.offset * 8)
    return out


def _native(a, type_name: str, coordinates: str) -> Geometry:
    """A native GeoArrow array read in place: list levels, then struct or interleaved xy."""
    import pyarrow as pa

    valid = _bitmap_valid(a)
    offsets = []
    start, stop = 0, len(a)
    for _ in range(_LEVELS[type_name]):
        if not (pa.types.is_list(a.type) or pa.types.is_large_list(a.type)):
            raise ValueError(f"{type_name} geometry needs {_LEVELS[type_name]} list levels")
        if offsets and a.slice(start, stop - start).null_count:
            raise ValueError("null parts inside a geometry are not supported")
        o = a.offsets.to_numpy()
        offsets.insert(0, o)
        start, stop = int(o[start]), int(o[stop])
        a = a.values
    if a.slice(start, stop - start).null_count and offsets:
        raise ValueError("null coordinates inside a geometry are not supported")
    if pa.types.is_struct(a.type) and a.type.num_fields >= 2:
        x, y = _f64(a.field(0)), _f64(a.field(1))
    elif pa.types.is_fixed_size_list(a.type) and a.type.list_size in (2, 3, 4):
        size = a.type.list_size
        flat = _f64(a.values.slice(a.offset * size, len(a) * size)).reshape(-1, size)
        x, y = (flat, None) if size == 2 else (flat[:, 0], flat[:, 1])
    else:
        raise ValueError(f"expected GeoArrow coordinates (struct of x and y, or fixed-size list), got {a.type}")
    return Geometry(type_name, x, y, offsets, valid, coordinates)


def _wkb(a, coordinates: str, parallel: bool = True, geometry_type: str | None = None) -> Geometry:
    import pyarrow as pa

    if pa.types.is_binary(a.type):
        odt = np.int32
    elif pa.types.is_large_binary(a.type):
        odt = np.int64
    else:
        raise ValueError(f"geoarrow.wkb must be binary or large_binary, got {a.type}")
    _, obuf, dbuf = a.buffers()
    offsets = np.frombuffer(obuf, odt, len(a) + 1, a.offset * np.dtype(odt).itemsize)
    data = np.frombuffer(dbuf, np.uint8) if dbuf is not None else np.empty(0, np.uint8)
    valid = _bitmap_valid(a)
    return _from_dict(_decode_wkb(offsets, data, valid, parallel, coordinates, geometry_type))


def _geopandas(obj):
    """A GeoSeries or GeoDataFrame's geometry as a pyarrow array and its field."""
    import geopandas
    import pyarrow as pa

    series = obj.geometry if hasattr(obj, "set_geometry") else obj
    # A table keeps the GeoArrow extension as field metadata when pyarrow has no extension
    # type registered for it; a bare array would lose it.
    frame = geopandas.GeoDataFrame(geometry=series.rename("geometry"))
    try:
        table = pa.table(frame.to_arrow(geometry_encoding="geoarrow", index=False))
    except (ValueError, NotImplementedError):
        # Mixed geometry types have no native encoding.
        table = pa.table(frame.to_arrow(geometry_encoding="WKB", index=False))
    return table.column("geometry"), table.schema.field("geometry")


def from_arrow(data, column: str | None = None, *, parallel: bool = True) -> Geometry:
    """The geometry of an Arrow object (see the module); ``column`` names it in a table (the
    first GeoArrow column by default)."""
    if sys.modules.get("geopandas") is not None:
        import geopandas

        if isinstance(data, (geopandas.GeoSeries, geopandas.GeoDataFrame)):
            if column is not None and hasattr(data, "set_geometry"):
                data = data[column]
            arr, field = _geopandas(data)
            return _array(arr, field, parallel)
    import pyarrow as pa

    if isinstance(data, (pa.Array, pa.ChunkedArray)):
        field = pa.field(column or "geometry", data.type)
        return _array(data, field, parallel)
    if not isinstance(data, (pa.Table, pa.RecordBatch)):
        if hasattr(data, "__arrow_c_stream__"):
            data = pa.table(data)
        elif hasattr(data, "__arrow_c_array__"):
            schema_capsule, _ = data.__arrow_c_array__()
            field = pa.Field._import_from_c_capsule(schema_capsule)
            if not pa.types.is_struct(field.type) or _geo_extension(field) is not None:
                # One geometry array (GeoSeries.to_arrow), not a batch of columns.
                return _array(pa.array(data), field.with_name(column or field.name or "geometry"), parallel)
            data = pa.record_batch(data)
        else:
            raise TypeError(f"cannot read GeoArrow geometry from {type(data).__name__}")
    schema = data.schema
    if column is None:
        for f in schema:
            if _geo_extension(f) is not None:
                column = f.name
                break
        else:
            raise ValueError("no GeoArrow geometry column in the table")
    field = schema.field(column)
    return _array(data.column(column), field, parallel)


def _array(arr, field, parallel: bool) -> Geometry:
    import pyarrow as pa

    info = _geo_extension(field)
    if info is None:
        raise ValueError(f"column {field.name!r} is not a GeoArrow column (no geoarrow.* extension)")
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.chunk(0) if arr.num_chunks == 1 else arr.combine_chunks()
    if isinstance(arr, pa.ExtensionArray):
        arr = arr.storage
    if info["encoding"] == "wkb":
        return _wkb(arr, info["coordinates"], parallel)
    return _native(arr, info["encoding"], info["coordinates"])


# ---------------------------------------------------------------------------
# GeoParquet
# ---------------------------------------------------------------------------

_NUMERIC = {"float32": np.float32, "float64": np.float64, "int32": np.int32, "int64": np.int64, "uint32": np.uint32}


class GeoParquetFile:
    """A GeoParquet file, memory-mapped; see `read_geoparquet`.

    Files whose geometry is uncompressed with PLAIN values (as `write_geoparquet` writes them,
    or pyarrow with ``compression="none", use_dictionary=False``) are read in place without
    pyarrow, from version 1 or 2 data pages. Other files (compressed or dictionary-encoded in
    any row group) are read with pyarrow, a row group at a time; ``engine`` says which
    (``"native"`` or ``"pyarrow"``).

    ``column`` is the geometry column (the primary one by default), ``type`` its geometry
    type (for WKB without ``geometry_types`` in the metadata, the common type of every row
    group's geometry, which opening the file reads once),
    ``kind`` the glyph it draws with and ``coordinates`` its CRS resolved. ``bounds`` is an
    ``(n_groups, 4)`` array of each row group's ``x0, x1, y0, y1`` in Web Mercator metres when
    the CRS is longitude and latitude, from the statistics of the bbox covering columns, or
    of the native coordinate columns, and otherwise from the geometry, read once. ``groups_read``
    counts the row groups read.
    """

    def __init__(self, path, column: str | None = None):
        self.path = os.fspath(path)
        with open(self.path, "rb") as fh:
            st = os.fstat(fh.fileno())
            self.file_id = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
            if st.st_size == 0:
                raise ValueError("empty Parquet file")
            self._map = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._buf = np.frombuffer(self._map, np.uint8)
        layout = _parquet_layout(self._buf)
        kv = layout["key_value"]
        if "geo" not in kv:
            raise ValueError(f"{self.path} is not GeoParquet (no 'geo' metadata)")
        self.metadata = _geo_metadata(kv["geo"])
        self.column = column or self.metadata["primary_column"]
        meta = self.metadata["columns"].get(self.column)
        if meta is None:
            raise ValueError(f"no geometry column {self.column!r} in {self.path}")
        if meta["crs_error"] is not None:
            raise ValueError(f"{self.path}: {meta['crs_error']}")
        self._meta = meta
        self.coordinates: str = meta["coordinates"]
        self.encoding: str = meta["encoding"]
        self.num_rows: int = layout["num_rows"]
        self.group_rows = layout["group_rows"].astype(np.int64)
        self.group_start = layout["group_first_row"].astype(np.int64)
        self._fields = {f["name"]: f for f in layout["fields"]}
        self._native = GeoParquetLayout(self._buf)
        self._pq = None
        self._attributes = None
        self._categories_cache: dict[str, list[str]] = {}
        self.engine = "native"
        self.groups_read = 0
        self._hint: str | None = meta["geometry_type"]
        try:
            self._native.check(self._buf, self.column)
        except ValueError as e:
            if "not readable here" not in str(e):
                raise
            try:
                import pyarrow.parquet as pq
            except ImportError:
                raise ValueError(f"{e}; install pyarrow to read this file") from None
            self._pq = pq.ParquetFile(self.path, memory_map=True)
            self.engine = "pyarrow"
        rows = np.where(self.group_rows > 0, self.group_rows, np.iinfo(np.int64).max)
        probe = [int(np.argmin(rows))] if len(rows) else []
        first = self._read_geometry(probe)
        self._scanned: dict[int, tuple | None] = {}
        self.type: str = meta["geometry_type"] or self._scan_type(first)
        self.groups_read = 0
        self.bounds = self._group_bounds()
        self._scanned = {}

    def __len__(self) -> int:
        return self.num_rows

    def __repr__(self) -> str:
        return (
            f"GeoParquetFile({self.path!r}, {self.column}: {self.type} ({self.encoding}), "
            f"rows={self.num_rows}, row_groups={self.row_groups}, coordinates={self.coordinates!r})"
        )

    @property
    def kind(self) -> str:
        return KINDS[self.type]

    @property
    def row_groups(self) -> int:
        return len(self.group_rows)

    @property
    def names(self) -> list[str]:
        """The attribute columns (top-level columns other than the geometry columns)."""
        geo = set(self.metadata["columns"])
        out = []
        for f in self._fields.values():
            top = f["path"][0]
            # pandas writes its index as __index_level_0__; it is not an attribute.
            if top not in geo and top not in out and len(f["path"]) == 1 and not top.startswith("__index_level_"):
                out.append(top)
        return out

    def _scan_type(self, probe: Geometry) -> str:
        """The type of WKB geometry whose metadata lists no ``geometry_types``: the common type
        of every row group's, read once a group at a time (keeping each group's bounds)."""
        if len(probe) and (probe.valid is None or probe.valid.any()) and self.row_groups == 1:
            return probe.type
        kind = None
        for g in range(self.row_groups):
            if not self.group_rows[g]:
                continue
            geom = self._read_geometry([g], kind)
            if geom.valid is None or geom.valid.any():
                kind = geom.type
            self._scanned[g] = geom.bounds()
            del geom
        self._hint = kind
        return kind or "point"

    def _leaf_stats(self, path: str):
        f = self._fields.get(path)
        if f is None:
            return None
        return f["stat_min"], f["stat_max"]

    def _group_bounds(self) -> np.ndarray:
        n = self.row_groups
        b = np.full((n, 4), np.nan)
        cov = self._meta["covering"]
        if cov is not None:
            stats = [self._leaf_stats(p) for p in cov]
            if all(s is not None for s in stats):
                b = np.column_stack([stats[0][0], stats[2][1], stats[1][0], stats[3][1]])
        elif self.encoding != "wkb":
            xs = [f for f in self._fields.values() if f["path"][0] == self.column and f["path"][-1] == "x"]
            ys = [f for f in self._fields.values() if f["path"][0] == self.column and f["path"][-1] == "y"]
            if xs and ys:
                b = np.column_stack([xs[0]["stat_min"], xs[0]["stat_max"], ys[0]["stat_min"], ys[0]["stat_max"]])
        b = np.array(b, dtype=np.float64)
        unknown = ~np.isfinite(b).all(axis=1) & (self.group_rows > 0)
        for g in np.flatnonzero(unknown):
            bb = self._scanned[g] if g in self._scanned else self._read_geometry([g]).bounds()
            b[g] = np.nan if bb is None else bb
        self.groups_read = 0
        if self.coordinates == "lnglat":
            # Both projections are monotone, so the projected bounds bound the projected vertices.
            b[:, :2] = _project_axis(np.ascontiguousarray(b[:, :2]).ravel(), False).reshape(-1, 2)
            b[:, 2:] = _project_axis(np.ascontiguousarray(b[:, 2:]).ravel(), True).reshape(-1, 2)
        return b

    @property
    def extent(self) -> tuple[float, float, float, float] | None:
        """``(x0, x1, y0, y1)`` over ``bounds``, or None."""
        b = self.bounds[np.isfinite(self.bounds).all(axis=1)]
        if not len(b):
            return None
        return float(b[:, 0].min()), float(b[:, 1].max()), float(b[:, 2].min()), float(b[:, 3].max())

    def groups_box(self, x_range, y_range) -> np.ndarray:
        """The row groups whose bounds meet the box (in the units of ``bounds``)."""
        (x0, x1), (y0, y1) = sorted(x_range), sorted(y_range)
        b = self.bounds
        with np.errstate(invalid="ignore"):
            hit = (b[:, 0] <= x1) & (b[:, 1] >= x0) & (b[:, 2] <= y1) & (b[:, 3] >= y0)
        return np.flatnonzero(hit)

    def _read_geometry(self, groups, geometry_type: str | None = None) -> Geometry:
        # WKB decodes as at least the column's type, so that every batch has it.
        hint = geometry_type or self._hint
        groups = [int(g) for g in groups]
        self.groups_read += len(groups)
        if self._pq is None:
            return _from_dict(self._native.geometry(self._buf, self.column, groups, True, hint), self._buf)
        if not groups:
            kind = hint or "point"
            offsets = [np.zeros(1, np.int64) for _ in range(_LEVELS[kind])]
            return Geometry(kind, np.empty(0), np.empty(0), offsets, None, self.coordinates)
        import pyarrow as pa

        arr = self._pq.read_row_groups(groups, columns=[self.column]).column(0)
        arr = arr.chunk(0) if arr.num_chunks == 1 else arr.combine_chunks()
        if isinstance(arr, pa.ExtensionArray):
            arr = arr.storage
        if self.encoding == "wkb":
            return _wkb(arr, self.coordinates, geometry_type=hint)
        return _native(arr, self.encoding, self.coordinates)

    def geometry(self, groups=None) -> Geometry:
        """The geometry of row groups ``groups`` (all by default), in file order, in the file's
        coordinates (`Geometry.to_mercator` projects longitude and latitude)."""
        groups = range(self.row_groups) if groups is None else groups
        return self._read_geometry(groups)

    def _pyarrow_file(self):
        if self._pq is not None:
            return self._pq
        if self._attributes is None:
            import pyarrow.parquet as pq

            self._attributes = pq.ParquetFile(self.path, memory_map=True)
        return self._attributes

    def dtype(self, name: str) -> str:
        """``float32``, ``float64``, ``int32``, ``int64``, ``uint32``, ``dictionary`` (strings)
        or ``other``. Columns only pyarrow reads are ``float64`` when numeric."""
        f = self._fields.get(name)
        if f is None:
            raise KeyError(f"no column {name!r} in {self.path}")
        if f["reason"] is None and self._pq is None:
            return f["type"]
        try:
            import pyarrow as pa

            t = self._pyarrow_file().schema_arrow.field(name).type
        except (ImportError, KeyError):
            return "other"
        if pa.types.is_dictionary(t):
            t = t.value_type
        if pa.types.is_string(t) or pa.types.is_large_string(t):
            return "dictionary"
        if pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_boolean(t):
            return "float64"
        return "other"

    def categories(self, name: str) -> list[str] | None:
        """The categories of a string or dictionary column, or None for numbers. Read with
        pyarrow, they are the sorted distinct strings of the whole column."""
        f = self._fields.get(name)
        if f is None:
            raise KeyError(f"no column {name!r} in {self.path}")
        if self._pq is None and f["reason"] is None:
            return f["categories"]
        if self.dtype(name) != "dictionary":
            return None
        return self._pyarrow_categories(name, self._pyarrow_file())

    def _pyarrow_categories(self, name, pf):
        import pyarrow as pa

        t = pf.schema_arrow.field(name).type
        if pa.types.is_dictionary(t):
            t = t.value_type
        if not (pa.types.is_string(t) or pa.types.is_large_string(t)):
            return None
        if name not in self._categories_cache:
            col = pf.read(columns=[name]).column(0)
            self._categories_cache[name] = sorted(set(col.drop_null().to_pylist()))
        return self._categories_cache[name]

    def read(self, name: str, groups=None) -> np.ndarray:
        """An attribute column over row groups ``groups`` (all by default): numbers as float64
        (NaN for nulls) or their own dtype, categorical columns as int32 codes into
        `categories` (-1 for missing)."""
        groups = np.arange(self.row_groups) if groups is None else np.asarray(groups, np.int64)
        if self._pq is not None:
            return self._read_pyarrow(name, groups, self._pq)
        f = self._fields.get(name)
        if f is None:
            raise KeyError(f"no column {name!r} in {self.path}")
        if f["reason"] is not None:
            try:
                pf = self._pyarrow_file()
            except ImportError:
                raise ValueError(f"column {name!r} is not readable without pyarrow: {f['reason']}") from None
            return self._read_pyarrow(name, groups, pf)
        rows = self.group_rows[groups]
        if f["type"] == "dictionary":
            out = np.empty(int(rows.sum()), np.int32)
            chunks = np.column_stack([f["values"][groups], f["values_len"][groups], f["levels"][groups], rows]).astype(
                np.int64
            )
            _parquet_codes(self._buf, np.ascontiguousarray(chunks), out)
            return out
        dtype = np.dtype(_NUMERIC[f["type"]])
        parts = [
            self._buf[int(f["values"][g]) : int(f["values"][g]) + int(n) * dtype.itemsize].copy().view(dtype)
            for g, n in zip(groups, rows, strict=True)
        ]
        if not parts:
            return np.empty(0, dtype)
        return np.concatenate(parts) if len(parts) != 1 else parts[0]

    def _read_pyarrow(self, name, groups, pf):
        import pyarrow as pa

        col = pf.read_row_groups([int(g) for g in groups], columns=[name]).column(0)
        cats = self._pyarrow_categories(name, pf)
        if cats is not None:
            if pa.types.is_dictionary(col.type):
                col = col.cast(col.type.value_type)
            values = col.to_numpy(zero_copy_only=False)
            index = {c: i for i, c in enumerate(cats)}
            return np.array([index.get(v, -1) if v is not None else -1 for v in values], np.int32)
        return np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float64)


def read_geoparquet(path, column: str | None = None) -> GeoParquetFile:
    """Opens a GeoParquet file (`GeoParquetFile`); ``column`` picks a geometry column other
    than the primary one."""
    return GeoParquetFile(path, column)


def _crs_json(crs) -> Any:
    """GeoParquet's ``crs`` value (PROJJSON) for ``crs``: a pyproj CRS's own, a dict as it is,
    and an ``AUTHORITY:CODE`` string's from pyproj, or without pyproj the PROJJSON of the
    longitude and latitude or Web Mercator CRS it resolves to."""
    if crs is None:
        return None
    if hasattr(crs, "to_json_dict"):
        return crs.to_json_dict()
    if isinstance(crs, Mapping):
        return dict(crs)
    text = str(crs)
    coordinates = _crs_coordinates(json.dumps(text))
    try:
        import pyproj
    except ImportError:
        pyproj = None
    if pyproj is not None:
        return pyproj.CRS.from_user_input(text).to_json_dict()
    from ._projjson import PROJJSON

    key = text.upper()
    if key in PROJJSON:
        return PROJJSON[key]
    if coordinates == "lnglat":
        return PROJJSON["OGC:CRS84" if "CRS84" in key or "CRS:84" in key else "EPSG:4326"]
    if coordinates == "mercator":
        return PROJJSON["EPSG:3857"]
    raise ValueError(f"cannot write CRS {text!r} without pyproj; pass a pyproj CRS or PROJJSON")


def write_geoparquet(
    path,
    geometry,
    columns: Mapping[str, Any] | None = None,
    *,
    column: str = "geometry",
    crs="auto",
    row_group_rows: int = 1 << 16,
    order: str = "hilbert",
) -> None:
    """Writes ``geometry`` (a `Geometry`, or anything `from_arrow` reads) and ``columns`` to
    ``path`` as GeoParquet 1.1 with a native encoding, laid out for `read_geoparquet` to read
    in place without pyarrow (uncompressed, PLAIN, values 64-byte aligned), and for
    pyarrow, GeoPandas, DuckDB or GDAL.

    ``order="hilbert"`` sorts the rows along a Hilbert curve of their first vertex (Web
    Mercator metres for longitude and latitude) so row groups cover compact areas and prune
    well; ``"none"`` keeps them in order. Rows go in groups of at most ``row_group_rows``.
    ``crs`` is written as the geometry's CRS: by default (``"auto"``) the one its
    ``coordinates`` name (OGC:CRS84 for ``"lnglat"``, EPSG:3857 for ``"mercator"``, none for
    ``"cartesian"``), otherwise a pyproj CRS, a PROJJSON dict, an ``AUTHORITY:CODE`` string or
    None for an unknown CRS. Null rows are written as empty
    geometries (points as NaN). ``columns`` are numbers or categories, as for
    `datashader_rs.write_parquet`.
    """
    from ._native import ParquetWriter, RowOrder, partitions
    from .parquet import _field

    if not isinstance(geometry, Geometry):
        geometry = from_arrow(geometry)
    if row_group_rows < 1:
        raise ValueError(f"row_group_rows must be positive, got {row_group_rows}")
    if order not in ("hilbert", "none"):
        raise ValueError(f"order must be 'hilbert' or 'none', got {order!r}")
    n = len(geometry)
    x, y = (np.ascontiguousarray(c, dtype=np.float64) for c in geometry.xy())
    offsets = [np.asarray(o, dtype=np.int64) for o in geometry.offsets]
    valid = geometry.valid
    columns = dict(columns or {})
    if column in columns:
        raise ValueError(f"column name {column!r} is taken by the geometry")
    fields = [(column, f"geometry:{geometry.type}", None)]
    getters = []
    for name, col in columns.items():
        if len(col) != n if not isinstance(col, tuple) else len(col[0]) != n:
            raise ValueError(f"column {name!r} does not have {n} rows")
        field, get = _field(name, col)
        fields.append(field)
        getters.append(get)
    # The vertex range of each row, outermost offsets down to vertices.
    if offsets:
        lo = np.arange(n, dtype=np.int64)
        hi = lo + 1
        for o in reversed(offsets):
            lo, hi = o[lo], o[hi]
        if valid is not None:
            hi = np.where(valid, hi, lo)
    else:
        lo = np.arange(n, dtype=np.int64)
        hi = lo + 1
    if order == "hilbert" and n:
        first = np.where(hi > lo, np.minimum(lo, max(len(x) - 1, 0)), 0)
        kx, ky = (x[first], y[first]) if len(x) else (np.zeros(n), np.zeros(n))
        kx = np.where(hi > lo, kx, np.nan)
        ky = np.where(hi > lo, ky, np.nan)
        if geometry.coordinates == "lnglat":
            kx, ky = _project_axis(kx, False), _project_axis(ky, True)
        hilb = RowOrder.hilbert(kx, ky)
        spans, _ = partitions(hilb.apply(kx), hilb.apply(ky), row_group_rows, aligned=True)
        row_order = np.asarray(hilb.order, dtype=np.int64)
    else:
        spans = [(s, min(s + row_group_rows, n)) for s in range(0, n, row_group_rows)]
        row_order = None
    bbox = None
    meta_crs = crs
    if isinstance(crs, str) and crs == "auto":
        meta_crs = {"lnglat": "OGC:CRS84", "mercator": "EPSG:3857", "cartesian": None}[geometry.coordinates]
    col_meta: dict[str, Any] = {"encoding": geometry.type, "geometry_types": [_TYPE_NAMES[geometry.type]]}
    if meta_crs != "OGC:CRS84":
        col_meta["crs"] = _crs_json(meta_crs)
    bb = geometry.bounds()
    if bb is not None:
        bbox = [bb[0], bb[2], bb[1], bb[3]]
        col_meta["bbox"] = bbox
    geo = {"version": "1.1.0", "primary_column": column, "columns": {column: col_meta}}
    writer = ParquetWriter(os.fspath(path), fields, [("geo", json.dumps(geo))])
    try:
        for start, end in spans:
            idx = row_order[int(start) : int(end)] if row_order is not None else np.arange(int(start), int(end))
            a, b = lo[idx], hi[idx]
            if offsets:
                # Gather the rows' vertices and rebuild their offsets from 0, level by level.
                geo_offsets = _gather_offsets(offsets, idx, valid)
                take = _ranges(a, b)
                gx, gy = x[take], y[take]
            else:
                geo_offsets = []
                gx, gy = x[idx].copy(), y[idx].copy()
                if valid is not None:
                    gx[~valid[idx]] = np.nan
                    gy[~valid[idx]] = np.nan
            writer.write_row_group(
                [(np.ascontiguousarray(gx), np.ascontiguousarray(gy), geo_offsets), *[get(idx) for get in getters]]
            )
    finally:
        writer.close()


_TYPE_NAMES = {
    "point": "Point",
    "linestring": "LineString",
    "polygon": "Polygon",
    "multipoint": "MultiPoint",
    "multilinestring": "MultiLineString",
    "multipolygon": "MultiPolygon",
}


def _gather_offsets(offsets: Sequence[np.ndarray], rows: np.ndarray, valid) -> list[np.ndarray]:
    """Offsets (innermost first) of ``rows`` of a geometry, rebased to start at 0; null rows
    are empty."""
    out = []
    entries = rows
    lens_valid = None if valid is None else valid[rows]
    for level, o in enumerate(reversed(offsets)):
        a, b = o[entries], o[entries + 1]
        if level == 0 and lens_valid is not None:
            b = np.where(lens_valid, b, a)
        counts = b - a
        new = np.zeros(len(entries) + 1, np.int64)
        np.cumsum(counts, out=new[1:])
        out.insert(0, new)
        entries = _ranges(a, b)
    return out


def _ranges(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The concatenation of ``arange(a[i], b[i])``."""
    counts = (b - a).astype(np.int64)
    total = int(counts.sum())
    starts = np.cumsum(counts) - counts
    return np.repeat(a.astype(np.int64) - starts, counts) + np.arange(total, dtype=np.int64)
