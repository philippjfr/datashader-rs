"""Datashader's 2D point aggregation on any GPU through wgpu: Vulkan, Metal or DX12.

The kernels are the WGSL shared with datashader-js's WebGPU backend in the browser. `Points`
keeps data resident on the GPU for any number of views; `points_aggregate` and
`points_count_cat` upload, aggregate and drop the points in one call. Counts, ``count_cat``,
minima and maxima match `datashader_rs.points_aggregate` except for points within float32
rounding of a bin edge, which may land one bin away. Sums and means accumulate in 96-bit
fixed point and are deterministic.

`Points.aggregate` and `Points.count_cat` take a ``selection`` (a `datashader_rs.Selection`)
to aggregate only the selected rows, or the others with ``unselected=True``;
`Points.count_split` counts both sides as two categories per pixel. The selection is written
to a mask on the GPU next to the points, which are not uploaded again.
`Points.assign_label` uses the same mask to write a label into the selected rows' codes on
the GPU (live labeling); `Points.read_codes` reads the label column back.

Present in builds with the ``gpu`` cargo feature (the default); importing it otherwise
raises ImportError. `is_available` reports whether a device can be opened. Set
``VK_ICD_FILENAMES`` to pick a Vulkan driver, e.g. lavapipe for software rendering.

`datashader_rs.server` registers this module as ``backend="gpu"``; the columns of an
`AggregationService` then stay resident on the GPU between requests.
"""

import threading
import weakref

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
    "points_mixing",
]


def is_available():
    """True if a GPU adapter can be opened."""
    try:
        device_info()
    except RuntimeError:
        return False
    return True


def points_aggregate(
    x,
    y,
    x_range,
    y_range,
    width,
    height,
    reduction,
    values=None,
    timings=False,
    *,
    coordinates="cartesian",
    range_coordinates="mercator",
):
    """Aggregate points on the GPU onto a ``(height, width)`` grid.

    ``x``, ``y`` and ``values`` are contiguous 1D arrays, all float32 or all float64.
    ``reduction`` is count, sum, min, max or mean; ``count`` returns uint32, the others
    float64 with NaN for empty bins. With ``timings`` returns ``(grid, dict)`` with upload,
    aggregate, readback and (when the adapter supports timestamps) kernel seconds.

    ``coordinates="lnglat"`` takes longitude and latitude, projected to Web Mercator metres in
    float64 on the host and uploaded with the residuals of their float32 offsets, so views
    at street level bin like float64. ``"mercator"`` takes metres and uploads them the same
    way. ``range_coordinates="lnglat"`` gives the ranges in degrees.
    """
    from ._native import _project_ranges

    x_range, y_range = _project_ranges(tuple(x_range), tuple(y_range), range_coordinates)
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
        coordinates,
    )


def points_count_cat(
    x, y, codes, ncat, x_range, y_range, width, height, *, coordinates="cartesian", range_coordinates="mercator"
):
    """Per-category count on the GPU into a ``(height, width, ncat)`` uint32 grid.

    ``codes`` are int32; negative or ``>= ncat`` codes are skipped. ``ncat`` is at most
    `MAX_CATEGORIES`. ``coordinates`` and ``range_coordinates`` are as in `points_aggregate`.
    """
    return _native.points_count_cat(
        x,
        y,
        codes,
        ncat,
        tuple(map(float, x_range)),
        tuple(map(float, y_range)),
        width,
        height,
        coordinates=coordinates,
        range_coordinates=range_coordinates,
    )


def points_mixing(
    x,
    y,
    codes,
    ncat,
    x_range,
    y_range,
    width,
    height,
    measure,
    *,
    coordinates="cartesian",
    range_coordinates="mercator",
):
    """Entropy or purity of the categories of each pixel on the GPU, ``(height, width)`` float64.

    The same measures as `datashader_rs.mixing`, computed in float32 on the device from the
    per-category counts, which are not read back. NaN marks empty pixels. ``coordinates``
    and ``range_coordinates`` are as in `points_aggregate`.
    """
    return _native.points_mixing(
        x,
        y,
        codes,
        ncat,
        tuple(map(float, x_range)),
        tuple(map(float, y_range)),
        width,
        height,
        measure,
        coordinates=coordinates,
        range_coordinates=range_coordinates,
    )


# Points uploaded for server requests, most recently used last. Entries hold weak references
# to the source arrays, so a hit means the very same arrays are still alive; arrays changed in
# place are not detected.
_RESIDENT_SLOTS = 4
_resident_cache = []
_resident_lock = threading.RLock()


def _evict_dead(ref):
    with _resident_lock:
        # Compare weakrefs by identity: `==` compares the referents (numpy arrays).
        _resident_cache[:] = [e for e in _resident_cache if not any(r is ref for r in e[0][0])]


def _resident(x, y, values=None, codes=None, origin=None, coordinates="cartesian"):
    arrays = (x, y, values, codes)
    key = (origin, coordinates)

    def same(refs):
        return refs[1] == key and all(
            (r is None and a is None) or (r is not None and r() is a) for r, a in zip(refs[0], arrays, strict=True)
        )

    with _resident_lock:
        for entry in list(_resident_cache):
            if same(entry[0]):
                for i, cur in enumerate(_resident_cache):
                    if cur is entry:
                        _resident_cache.append(_resident_cache.pop(i))
                        break
                return entry[1]
        # Evict before uploading, so the evicted buffers are freed before the new upload is
        # checked against the memory limit.
        _resident_cache[:] = [e for e in _resident_cache if all(r is None or r() is not None for r in e[0][0])]
        del _resident_cache[: max(0, len(_resident_cache) - _RESIDENT_SLOTS + 1)]
    try:
        pts = Points(x, y, values=values, codes=codes, origin=origin, coordinates=coordinates)
    except ValueError:
        # Retry once after clearing cached uploads in case the upload hit the memory limit
        # (memory, validation and unsupported-operation errors share ValueError).
        with _resident_lock:
            _resident_cache.clear()
        pts = Points(x, y, values=values, codes=codes, origin=origin, coordinates=coordinates)
    refs = (tuple(None if a is None else weakref.ref(a, _evict_dead) for a in arrays), key)
    with _resident_lock:
        _resident_cache.append((refs, pts))
        del _resident_cache[:-_RESIDENT_SLOTS]
    return pts


def _server_backend(
    x, y, *, x_range, y_range, width, height, reduction, values, codes, ncat, origin=None, coordinates="cartesian"
):
    """The ``"gpu"`` backend of `datashader_rs.server`.

    With ``origin``, ``x`` and ``y`` are float32 offsets from it: they are uploaded as they
    are (origin 0) and the ranges shifted by the origin in float64, so the kernels bin them
    with the same float32 rule as datashader.js. With ``coordinates="mercator"`` they are Web
    Mercator metres, uploaded with their residuals so deep zooms bin like float64.
    """
    zero = None
    if origin is not None:
        x_range = (x_range[0] - origin[0], x_range[1] - origin[0])
        y_range = (y_range[0] - origin[1], y_range[1] - origin[1])
        zero = (0.0, 0.0)
    if reduction == "count_cat":
        pts = _resident(x, y, codes=codes, origin=zero, coordinates=coordinates)
        return pts.count_cat(ncat, x_range, y_range, width, height)
    if reduction in ("predominance", "entropy_count"):
        pts = _resident(x, y, codes=codes, origin=zero, coordinates=coordinates)
        kind = "entropy" if reduction == "entropy_count" else reduction
        return pts.summary(ncat, x_range, y_range, width, height, kind)
    pts = _resident(x, y, values=values, origin=zero, coordinates=coordinates)
    return pts.aggregate(x_range, y_range, width, height, reduction)
