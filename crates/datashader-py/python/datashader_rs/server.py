"""Server-side aggregation for clients that shade the aggregate themselves.

`AggregationService` holds the resident columns of one dataset and answers aggregate
requests (ranges, width, height, reduction, column) with the aggregate wire format that
datashader-js decodes (see ``docs/aggregate-wire-format.md``). Aggregation runs on a named
backend; ``"cpu"`` is the Rust core on rayon, ``"gpu"`` the native wgpu host of
`datashader_rs.gpu` (in builds with it), and other hosts register themselves with
`register_backend`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._native import (
    WIRE_VERSION,
    Selection,
    SpatialIndex,
    decode_aggregate,
    encode_aggregate,
    server_aggregate,
)

__all__ = [
    "REDUCTIONS",
    "WIRE_VERSION",
    "AggregateRequest",
    "AggregationService",
    "aggregate",
    "backends",
    "decode_aggregate",
    "encode_aggregate",
    "register_backend",
]

REDUCTIONS = ("count", "sum", "min", "max", "mean", "count_cat")

Backend = Callable[..., np.ndarray]
_BACKENDS: dict[str, Backend] = {}


def register_backend(name: str, fn: Backend) -> None:
    """Make ``fn`` available as ``backend=name``.

    ``fn`` is called like `datashader_rs.server.aggregate` without ``backend`` and ``mask``
    (``x, y, *, x_range, y_range, width, height, reduction, values, codes, ncat``, with
    contiguous float32 or float64 columns and int32 codes) and returns the aggregate as a
    numpy array: uint32 for count and count_cat, float with NaN for empty cells otherwise.
    """
    _BACKENDS[name] = fn


def backends() -> list[str]:
    """Names of the registered backends."""
    return list(_BACKENDS)


def _cpu(x, y, *, x_range, y_range, width, height, reduction, values, codes, ncat):
    return server_aggregate(
        x, y, x_range, y_range, width, height, reduction, values, codes, ncat, parallel=True
    )


register_backend("cpu", _cpu)

try:
    from . import gpu as _gpu
except ImportError:
    pass
else:
    register_backend("gpu", _gpu._server_backend)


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


def _codes(col: Any) -> tuple[np.ndarray, int]:
    """int32 category codes and the number of categories from a pandas or Arrow column."""
    if hasattr(col, "cat"):
        col = col.cat
    if hasattr(col, "codes") and hasattr(col, "categories"):
        return np.ascontiguousarray(col.codes, dtype=np.int32), len(col.categories)
    if hasattr(col, "combine_chunks"):
        col = col.combine_chunks()
    if hasattr(col, "indices") and hasattr(col, "dictionary"):
        idx = col.indices.to_numpy(zero_copy_only=False)
        idx = np.where(np.isnan(idx), -1, idx) if idx.dtype.kind == "f" else idx
        return np.ascontiguousarray(idx, dtype=np.int32), len(col.dictionary)
    raise TypeError("categorical columns must be pandas Categorical or Arrow dictionary arrays")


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
) -> np.ndarray:
    """Aggregate points into a ``(height, width)`` grid, ``(height, width, ncat)`` for
    count_cat, matching ``ds.Canvas.points`` with the same ranges.

    ``x``, ``y`` and ``values`` are numpy or Arrow columns (float32 is used as is, anything
    else becomes float64); ``codes`` are int32 category codes for count_cat. ``mask`` is
    an optional boolean array of the rows to include.
    """
    if reduction not in REDUCTIONS:
        raise ValueError(f"unknown reduction {reduction!r}, expected one of {REDUCTIONS}")
    try:
        fn = _BACKENDS[backend]
    except KeyError:
        raise ValueError(f"unknown backend {backend!r}, registered: {backends()}") from None
    x = _float_column(x)
    y = _float_column(y, x.dtype)
    if values is not None:
        values = _float_column(values, x.dtype)
    if codes is not None:
        codes = np.ascontiguousarray(codes, dtype=np.int32)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != x.shape:
            raise ValueError(f"mask has shape {mask.shape}, expected {x.shape}")
        x, y = x[mask], y[mask]
        values = None if values is None else values[mask]
        codes = None if codes is None else codes[mask]
    return fn(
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
    )


@dataclass(frozen=True)
class AggregateRequest:
    """One aggregate request from a client.

    As JSON: ``{"id": 3, "x_range": [x0, x1], "y_range": [y0, y1], "width": 800,
    "height": 600, "reduction": "mean", "column": "v"}``; ``column`` names the values
    column for sum/min/max/mean (and optionally count), or the categorical column for
    count_cat. The keys ``agg``, ``values`` and ``category`` are accepted as aliases of
    ``reduction`` and ``column``; a missing or null ``id`` is 0.
    """

    x_range: tuple[float, float]
    y_range: tuple[float, float]
    width: int
    height: int
    reduction: str = "count"
    column: str | None = None
    id: int = 0

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> AggregateRequest:
        return cls(
            x_range=(float(d["x_range"][0]), float(d["x_range"][1])),
            y_range=(float(d["y_range"][0]), float(d["y_range"][1])),
            width=int(d["width"]),
            height=int(d["height"]),
            reduction=str(d.get("reduction") or d.get("agg") or "count"),
            column=d.get("column") or d.get("values") or d.get("category"),
            id=int(d.get("id") or 0),
        )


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
    """

    def __init__(
        self,
        x,
        y,
        columns: Mapping[str, Any] | None = None,
        *,
        backend: str = "cpu",
        codec: str = "deflate",
        level: int = 1,
        max_cells: int = 64_000_000,
        value_dtype: str = "float64",
    ):
        self.x = _float_column(x)
        self.y = _float_column(y, self.x.dtype)
        if self.y.shape != self.x.shape:
            raise ValueError("x and y must have the same length")
        self._values: dict[str, np.ndarray] = {}
        self._categories: dict[str, tuple[np.ndarray, int]] = {}
        for name, col in (columns or {}).items():
            if _is_categorical(col):
                codes, ncat = _codes(col)
                self._categories[name] = (codes, ncat)
            else:
                self._values[name] = _float_column(col, self.x.dtype)
        for name, arr in [
            *self._values.items(),
            *((k, c) for k, (c, _) in self._categories.items()),
        ]:
            if len(arr) != len(self.x):
                raise ValueError(f"column {name!r} has length {len(arr)}, expected {len(self.x)}")
        self.backend = backend
        self.codec = codec
        self.level = level
        self.max_cells = max_cells
        if value_dtype not in ("float32", "float64"):
            raise ValueError(f"value_dtype must be float32 or float64, got {value_dtype!r}")
        self.value_dtype = np.dtype(value_dtype)
        self._index: SpatialIndex | None = None

    def __len__(self) -> int:
        return len(self.x)

    def aggregate(self, request: AggregateRequest | Mapping[str, Any], mask=None) -> np.ndarray:
        req = (
            request
            if isinstance(request, AggregateRequest)
            else AggregateRequest.from_dict(request)
        )
        values = codes = ncat = None
        if req.reduction == "count_cat":
            if req.column not in self._categories:
                raise ValueError(f"count_cat needs a categorical column, got {req.column!r}")
            codes, ncat = self._categories[req.column]
        elif req.column is not None:
            if req.column not in self._values:
                raise ValueError(f"unknown values column {req.column!r}")
            values = self._values[req.column]
        elif req.reduction != "count":
            raise ValueError(f"{req.reduction} needs a values column")
        cells = req.width * req.height * (ncat or 1)
        if cells > self.max_cells:
            raise ValueError(f"request for {cells} cells exceeds max_cells={self.max_cells}")
        return aggregate(
            self.x,
            self.y,
            x_range=req.x_range,
            y_range=req.y_range,
            width=req.width,
            height=req.height,
            reduction=req.reduction,
            values=values,
            codes=codes,
            ncat=ncat,
            mask=mask,
            backend=self.backend,
        )

    def handle(self, request: AggregateRequest | Mapping[str, Any], mask=None) -> bytes:
        """Aggregate and encode one request; the bytes carry the request id back."""
        req = (
            request
            if isinstance(request, AggregateRequest)
            else AggregateRequest.from_dict(request)
        )
        agg = self.aggregate(req, mask=mask)
        if agg.dtype.kind == "f" and agg.dtype != self.value_dtype:
            agg = agg.astype(self.value_dtype)
        return encode_aggregate(
            agg,
            req.reduction,
            req.x_range,
            req.y_range,
            id=req.id,
            codec=self.codec,
            level=self.level,
        )

    @property
    def index(self) -> SpatialIndex:
        """The spatial index over ``x`` and ``y``, built on first use."""
        if self._index is None:
            self._index = SpatialIndex(self.x, self.y)
        return self._index

    def select(self, request: Mapping[str, Any]) -> Selection:
        """The rows inside a polygon or box, as a `Selection` over all rows.

        ``request`` is ``{"type": "polygon", "polygon": vertices}`` (an ``(n, 2)`` array, a
        list of rings or of polygons, as `SpatialIndex.select_polygon`) or ``{"type": "box",
        "x_range": (x0, x1), "y_range": (y0, y1)}``, as ``DatashaderRenderer.on_selection_request``
        passes it. The query is the core index the browser runs on resident points, so both
        give the same bitmask for the same coordinates.
        """
        kind = request.get("type")
        if kind == "polygon":
            words = self.index.select_polygon(np.asarray(request["polygon"], dtype=np.float64))
        elif kind == "box":
            words = self.index.select_box(tuple(request["x_range"]), tuple(request["y_range"]))
        else:
            raise ValueError(f"unknown selection type {kind!r}, expected 'polygon' or 'box'")
        return Selection.from_words(len(self), words)

    def nearest_rows(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """The ``k`` rows nearest to ``(x, y)`` within ``max_dist``, with their column values.

        ``request`` has ``x``, ``y``, optional ``k`` (1), ``max_dist`` and ``columns``, as
        ``DatashaderRenderer.on_hover_request`` passes it. Returns ``{"rows": [...], "data":
        {column: [...]}}``, nearest first; ``columns`` may name ``x``, ``y``, values columns
        and categorical columns (as integer codes). Unknown columns are left out.
        """
        rows = self.index.nearest(
            float(request["x"]),
            float(request["y"]),
            int(request.get("k", 1)),
            request.get("max_dist"),
        )
        rows = rows.astype(np.int64)
        cols = {
            "x": self.x,
            "y": self.y,
            **self._values,
            **{k: c for k, (c, _) in self._categories.items()},
        }
        data = {c: cols[c][rows].tolist() for c in request.get("columns") or () if c in cols}
        return {"rows": rows.tolist(), "data": data}


def _is_categorical(col: Any) -> bool:
    dtype = getattr(col, "dtype", None)
    if dtype is not None and str(dtype) == "category":
        return True
    if hasattr(col, "codes") and hasattr(col, "categories"):
        return True
    arrow_type = getattr(col, "type", None)
    return arrow_type is not None and type(arrow_type).__name__ == "DictionaryType"
