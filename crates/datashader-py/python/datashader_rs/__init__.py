"""Datashader-compatible 2D point aggregation implemented in Rust.

`points_aggregate` and `points_count_cat` give the same grids as ``ds.Canvas.points`` with
explicit ranges and linear axes. On macOS, `datashader_rs.metal` runs the same aggregation
on the GPU.

`Selection` is a row bitmask with set operations and a compact wire encoding shared with
datashader-wasm; `select` builds one from a test on a column.
"""

from ._native import (
    Selection,
    __version__,
    auto_strategy,
    points_aggregate,
    points_count_cat,
    select,
)

__all__ = [
    "Selection",
    "__version__",
    "auto_strategy",
    "points_aggregate",
    "points_count_cat",
    "select",
]
