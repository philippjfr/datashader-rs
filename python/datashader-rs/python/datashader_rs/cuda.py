"""CUDA (NVIDIA GPU) implementation of datashader's 2D point aggregation. Prototype.

Only present in builds with the ``cuda`` cargo feature; importing it otherwise raises
ImportError. Needs the CUDA driver and NVRTC at runtime, no toolkit at build time.
"""

try:
    from ._native import _cuda as _native
except ImportError:
    raise ImportError("datashader_rs.cuda requires a build with the 'cuda' feature") from None

device_info = _native.device_info
memory_limit = _native.memory_limit

__all__ = ["device_info", "is_available", "memory_limit", "points_aggregate", "points_count_cat"]


def is_available():
    """True if a CUDA device can be used."""
    try:
        device_info()
    except RuntimeError:
        return False
    return True


def points_aggregate(x, y, x_range, y_range, width, height, reduction, values=None, timings=False):
    """Aggregate points on the GPU onto a ``(height, width)`` grid.

    ``x``, ``y`` and ``values`` are contiguous 1D arrays, all float32 or all float64.
    ``reduction`` is count, sum, min, max or mean; ``count`` returns uint32, the others
    float64 with NaN for empty bins. Bins match `datashader_rs.points_aggregate` exactly.
    With ``timings`` returns ``(grid, dict)`` with upload, aggregate and readback seconds.
    """
    return _native.points_aggregate(
        x,
        y,
        tuple(map(float, x_range)),
        tuple(map(float, y_range)),
        width,
        height,
        reduction,
        values,
        timings,
    )


def points_count_cat(x, y, codes, ncat, x_range, y_range, width, height):
    """Per-category count into a ``(height, width, ncat)`` uint32 grid.

    ``x`` and ``y`` are float64, ``codes`` int32; negative or ``>= ncat`` codes are skipped.
    """
    return _native.points_count_cat(
        x, y, codes, ncat, tuple(map(float, x_range)), tuple(map(float, y_range)), width, height
    )
