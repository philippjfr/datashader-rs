"""Datashader's 2D point aggregation on any GPU through wgpu: Vulkan, Metal or DX12.

The kernels are the WGSL shared with datashader-js's WebGPU backend in the browser. `Points`
keeps data resident on the GPU for any number of views; `points_aggregate` and
`points_count_cat` upload, aggregate and drop the points in one call. Counts, ``count_cat``,
minima and maxima match `datashader_rs.points_aggregate` except for points within float32
rounding of a bin edge, which may land one bin away. Sums and means accumulate in 96-bit
fixed point and are deterministic.

Present in builds with the ``gpu`` cargo feature (the default); importing it otherwise
raises ImportError. `is_available` reports whether a device can be opened. Set
``VK_ICD_FILENAMES`` to pick a Vulkan driver, e.g. lavapipe for software rendering.
"""

try:
    from ._native import _gpu as _native
except ImportError:
    raise ImportError("datashader_rs.gpu requires a build with the 'gpu' feature") from None

MAX_CATEGORIES = _native.MAX_CATEGORIES
Points = _native.Points
device_info = _native.device_info
memory_limit = _native.memory_limit

__all__ = [
    "MAX_CATEGORIES",
    "Points",
    "device_info",
    "is_available",
    "memory_limit",
    "points_aggregate",
    "points_count_cat",
]


def is_available():
    """True if a GPU adapter can be opened."""
    try:
        device_info()
    except RuntimeError:
        return False
    return True


def points_aggregate(x, y, x_range, y_range, width, height, reduction, values=None, timings=False):
    """Aggregate points on the GPU onto a ``(height, width)`` grid.

    ``x``, ``y`` and ``values`` are contiguous 1D arrays, all float32 or all float64.
    ``reduction`` is count, sum, min, max or mean; ``count`` returns uint32, the others
    float64 with NaN for empty bins. With ``timings`` returns ``(grid, dict)`` with upload,
    aggregate, readback and (when the adapter supports timestamps) kernel seconds.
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
    """Per-category count on the GPU into a ``(height, width, ncat)`` uint32 grid.

    ``codes`` are int32; negative or ``>= ncat`` codes are skipped. ``ncat`` is at most
    `MAX_CATEGORIES`.
    """
    return _native.points_count_cat(
        x, y, codes, ncat, tuple(map(float, x_range)), tuple(map(float, y_range)), width, height
    )
