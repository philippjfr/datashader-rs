"""Metal (Apple GPU) implementation of datashader's 2D point aggregation.

Only available on macOS; importing it elsewhere raises ImportError.
"""

import mmap
import weakref

import numpy as np

try:
    from ._native import _metal as _native
except ImportError:
    raise ImportError("datashader_rs.metal requires macOS with Metal") from None

chunk_points = _native.chunk_points
device_info = _native.device_info
memory_limit = _native.memory_limit
pixel_indices = _native.pixel_indices

__all__ = [
    "GpuPoints",
    "chunk_points",
    "memory_limit",
    "aligned_empty",
    "device_info",
    "is_available",
    "pixel_indices",
    "points_aggregate",
]

PAGE = mmap.PAGESIZE

# Data pointer -> bytes of the mapping, for arrays made by `aligned_empty`. Metal's no-copy
# buffers need page-aligned memory whose length is a multiple of the page size, which only
# an allocation we made ourselves is known to satisfy.
_REGIONS: dict[int, int] = {}


def is_available():
    """True if a Metal device can be created."""
    try:
        device_info()
    except RuntimeError:
        return False
    return True


def aligned_empty(n, dtype=np.float32):
    """Uninitialized 1D array in page-aligned memory, usable by the GPU without a copy.

    The mapping is rounded up to whole pages, so the GPU may read past the end of the array
    but never past the mapping.
    """
    dtype = np.dtype(dtype)
    region = max(-(-n * dtype.itemsize // PAGE), 1) * PAGE
    arr = np.frombuffer(mmap.mmap(-1, region), dtype=dtype, count=n)
    ptr = arr.ctypes.data
    _REGIONS[ptr] = region
    weakref.finalize(arr, _REGIONS.pop, ptr, None)
    return arr


def _zero_copy_ok(*arrays):
    return all(
        a is None
        or (
            a.dtype == np.float32
            and a.flags.c_contiguous
            and a.ctypes.data in _REGIONS
            and -(-a.nbytes // PAGE) * PAGE <= _REGIONS[a.ctypes.data]
        )
        for a in arrays
    )


def points_aggregate(
    x,
    y,
    x_range,
    y_range,
    width,
    height,
    reduction,
    values=None,
    strategy="auto",
    mapping="offset",
    zero_copy=True,
    timings=False,
):
    """Aggregate points on the GPU onto a ``(height, width)`` grid.

    ``x``, ``y`` and ``values`` are 1D float32 or float64 arrays; float64 is converted on the
    CPU. ``reduction`` is count, sum, min, max or mean. ``count`` returns uint32, the others
    float64 with NaN for empty bins. ``strategy`` is auto, global, tg, private or tiled.
    ``mapping`` is offset, gpu_offset or f32. With ``zero_copy``, float32 arrays from
    `aligned_empty` are used in place. With ``timings`` returns ``(grid, dict)``.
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
        strategy,
        mapping,
        zero_copy and mapping != "offset" and _zero_copy_ok(x, y, values),
        timings,
    )


class GpuPoints:
    """Points resident on the device, aggregated repeatedly for different views.

    With ``mapping="offset"`` coordinates are stored relative to their minimum. Zero-copy
    needs float32 arrays from `aligned_empty` and ``mapping`` other than ``"offset"``; the
    arrays then stay live and must not be modified.
    """

    def __init__(self, x, y, values=None, mapping="offset", zero_copy=False):
        zero_copy = zero_copy and mapping != "offset" and _zero_copy_ok(x, y, values)
        self._native = _native.GpuPoints(x, y, values, mapping, zero_copy)
        self._keepalive = (x, y, values)

    def __len__(self):
        return self._native.n

    @property
    def origin(self):
        return self._native.origin

    @property
    def upload_seconds(self):
        return self._native.upload_seconds

    @property
    def upload_kinds(self):
        return self._native.upload_kinds

    def aggregate(self, x_range, y_range, width, height, reduction, strategy="auto", timings=False):
        return self._native.aggregate(
            tuple(map(float, x_range)),
            tuple(map(float, y_range)),
            width,
            height,
            reduction,
            strategy,
            timings,
        )
