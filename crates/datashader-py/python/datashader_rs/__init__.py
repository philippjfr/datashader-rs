"""Datashader-compatible 2D point aggregation implemented in Rust.

`points_aggregate` and `points_count_cat` give the same grids as ``ds.Canvas.points`` with
explicit ranges and linear axes. On macOS, `datashader_rs.metal` runs the same aggregation
on the GPU. `datashader_rs.tf` shades and spreads aggregates like
``datashader.transfer_functions``.

`Selection` is a row bitmask with set operations and a compact wire encoding shared with
datashader-wasm; `select` builds one from a test on a column. `SpatialIndex` answers box,
polygon, radius and nearest-neighbour selection queries. `datashader_rs.server` aggregates
for clients that shade the aggregate themselves and encodes it in the aggregate wire format.
`RowOrder` reorders rows by location so that spatial selections encode compactly.
"""

from ._native import (
    RowOrder,
    Selection,
    SpatialIndex,
    __version__,
    auto_strategy,
    decode_aggregate,
    encode_aggregate,
    points_aggregate,
    points_count_cat,
    select,
)
from .server import AggregationService

__all__ = [
    "AggregationService",
    "RowOrder",
    "Selection",
    "SpatialIndex",
    "__version__",
    "auto_strategy",
    "decode_aggregate",
    "encode_aggregate",
    "points_aggregate",
    "points_count_cat",
    "select",
]
