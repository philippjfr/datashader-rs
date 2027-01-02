"""Columns from Arrow IPC data as numpy arrays that view the input in place.

`read_ipc` parses an Arrow IPC stream or file (bytes, any buffer, or a path, which is
memory-mapped) without pyarrow. A column is a view on the input when it is one record batch
without nulls; otherwise it is assembled into a new array:

- float32, float64 and integer columns keep their dtype; nulls become NaN, so an integer
  column with nulls is returned as float64.
- dictionary-encoded string columns are int32 codes, with -1 for nulls, and their strings
  are `ArrowTable.categories(name)`. Codes stored as int8 or int16 are widened to int32.

Columns of other types (strings, lists, booleans, ...) are parsed past and listed in
`names`, but reading them raises TypeError. Compressed IPC bodies are not supported.
"""

from __future__ import annotations

import mmap
import os
from collections.abc import Iterator, Mapping

import numpy as np

from ._native import _geoarrow_extension, _ipc_geometry, _ipc_layout

__all__ = ["ArrowTable", "read_ipc"]

_DTYPES = {
    "float32": np.float32,
    "float64": np.float64,
    "int8": np.int8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "uint8": np.uint8,
    "uint16": np.uint16,
    "uint32": np.uint32,
    "uint64": np.uint64,
}


def _valid(buf: np.ndarray, offset: int, n: int) -> np.ndarray:
    bits = buf[offset : offset + (n + 7) // 8]
    return np.unpackbits(bits, bitorder="little", count=n).astype(bool)


class ArrowTable(Mapping):
    """The columns of an Arrow IPC buffer, by name. See `read_ipc`."""

    def __init__(self, buf: np.ndarray, layout: dict):
        self._buf = buf
        self.num_rows: int = layout["num_rows"]
        self._fields = {f["name"]: f for f in layout["fields"]}
        self._cache: dict[str, np.ndarray] = {}

    @property
    def names(self) -> list[str]:
        """Every column name, readable or not."""
        return list(self._fields)

    def dtype(self, name: str) -> str:
        """The Arrow type of a column, e.g. ``float32`` or ``dictionary<int8, utf8>``."""
        f = self._field(name)
        if f["index"] is not None:
            return f"dictionary<{f['index']}, {f['type']}>"
        return f["type"]

    def categories(self, name: str) -> list[str] | None:
        """The strings of a dictionary-encoded column, indexed by its codes."""
        return self._field(name)["categories"]

    def metadata(self, name: str) -> dict[str, str]:
        """The custom metadata of a column's field, e.g. ``ARROW:extension:name``."""
        return dict(self._field(name)["metadata"])

    @property
    def geometry_columns(self) -> list[str]:
        """The GeoArrow columns (``geoarrow.*`` extension names), in schema order."""
        out = []
        for name, f in self._fields.items():
            ext = f["metadata"].get("ARROW:extension:name")
            if ext is not None and ext.startswith("geoarrow."):
                out.append(name)
        return out

    def geometry(self, name: str | None = None, *, parallel: bool = True):
        """The `datashader_rs.geoarrow.Geometry` of a GeoArrow column (the first by default):
        native coordinates and offsets of one record batch are views on the input, several
        batches are joined into a copy and WKB is decoded once. Raises ValueError for a CRS
        that is neither longitude and latitude nor Web Mercator."""
        from .geoarrow import _from_dict

        if name is None:
            cols = self.geometry_columns
            if not cols:
                raise ValueError("no GeoArrow geometry column in the Arrow data")
            name = cols[0]
        f = self._field(name)
        _geoarrow_extension(
            f["metadata"].get("ARROW:extension:name", ""), f["metadata"].get("ARROW:extension:metadata")
        )
        return _from_dict(_ipc_geometry(self._buf, name, parallel), self._buf)

    def _field(self, name: str) -> dict:
        try:
            return self._fields[name]
        except KeyError:
            raise KeyError(f"no column {name!r} in the Arrow data") from None

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._cache:
            self._cache[name] = self._read(self._field(name))
        return self._cache[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._fields)

    def __len__(self) -> int:
        return len(self._fields)

    def __repr__(self) -> str:
        cols = ", ".join(f"{n}: {self.dtype(n)}" for n in self._fields)
        return f"ArrowTable(num_rows={self.num_rows}, {cols})"

    def codes(self, name: str) -> np.ndarray:
        """Category codes as int32 for `points_count_cat`: a dictionary column's codes, or
        an integer column's values, with -1 for nulls and values that do not fit."""
        f = self._field(name)
        if f["index"] is not None:
            return self[name]
        if f["type"] not in _DTYPES or f["type"].startswith("float"):
            raise TypeError(f"column {name!r} has type {f['type']}; categories need integers or a dictionary")
        return self._read(f, codes=True)

    def _read(self, f: dict, codes: bool = False) -> np.ndarray:
        dictionary = f["index"] is not None
        codes = codes or dictionary
        type_name = f["index"] if dictionary else f["type"]
        if type_name not in _DTYPES:
            raise TypeError(f"column {f['name']!r} has unsupported type {self.dtype(f['name'])}")
        if dictionary and f["categories"] is None:
            raise TypeError(f"column {f['name']!r} has a dictionary of {f['type']}, not strings")
        dtype = np.dtype(_DTYPES[type_name])
        chunks = f["chunks"]
        if not chunks:
            return np.empty(0, np.int32 if codes else dtype)
        nulls = sum(c[1] for c in chunks)
        if len(chunks) == 1 and nulls == 0 and (not codes or dtype == np.int32):
            n, _, _, offset = chunks[0]
            if (self._buf.ctypes.data + offset) % dtype.itemsize == 0:
                view = np.frombuffer(self._buf, dtype, n, offset)
                view.flags.writeable = False
                return view
        if codes:
            out_dtype, fill = np.dtype(np.int32), -1
        elif nulls and dtype.kind in "iu":
            out_dtype, fill = np.dtype(np.float64), np.nan
        else:
            out_dtype, fill = dtype, np.nan
        out = np.empty(self.num_rows, out_dtype)
        at = 0
        for n, null_count, validity, offset in chunks:
            # Copy through bytes so an unaligned chunk is never viewed as its dtype.
            raw = self._buf[offset : offset + n * dtype.itemsize].copy().view(dtype)
            part = out[at : at + n]
            if codes and dtype.itemsize >= 4 and dtype != np.int32:
                i32 = np.iinfo(np.int32)
                part[:] = np.where((raw >= i32.min) & (raw <= i32.max), raw, -1)
            else:
                part[:] = raw
            if null_count:
                part[~_valid(self._buf, validity, n)] = fill
            at += n
        out.flags.writeable = False
        return out


def read_ipc(source) -> ArrowTable:
    """Read an Arrow IPC stream or file from bytes, a buffer or a path (memory-mapped)."""
    if isinstance(source, (str, os.PathLike)):
        with open(source, "rb") as fh:
            if os.fstat(fh.fileno()).st_size == 0:
                raise ValueError("empty Arrow IPC file")
            source = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    buf = np.frombuffer(source, np.uint8)
    return ArrowTable(buf, _ipc_layout(buf))
