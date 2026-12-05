"""Datashader-compatible 2D point aggregation implemented in Rust.

`points_aggregate` and `points_count_cat` give the same grids as ``ds.Canvas.points`` with
explicit ranges and linear axes. On macOS, `datashader_rs.metal` runs the same aggregation
on the GPU. `SpatialIndex` answers box, polygon, radius and nearest-neighbour selection
queries. `datashader_rs.server` aggregates for clients that shade the aggregate themselves
and encodes it in the aggregate wire format.
"""

from ._native import (
    SpatialIndex,
    __version__,
    auto_strategy,
    decode_aggregate,
    encode_aggregate,
    points_aggregate,
    points_count_cat,
)
from .server import AggregationService

__all__ = [
    "AggregationService",
    "SpatialIndex",
    "__version__",
    "auto_strategy",
    "decode_aggregate",
    "encode_aggregate",
    "points_aggregate",
    "points_count_cat",
]
