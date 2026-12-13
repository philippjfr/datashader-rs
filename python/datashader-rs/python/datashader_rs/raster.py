"""Regular-grid raster resampling, matching ``datashader.Canvas.raster``."""

from __future__ import annotations

import sys

import numpy as np

from ._native import _raster

__all__ = ["raster"]

_NODATA_ATTRS = ("_FillValue", "missing_value", "fill_value", "nodata", "NODATA")


def _is_dataarray(obj) -> bool:
    xr = sys.modules.get("xarray")
    return xr is not None and isinstance(obj, xr.DataArray)


def _calc_bbox(xs: np.ndarray, ys: np.ndarray, xres: float, yres: float):
    """Match ``datashader.utils.calc_bbox`` for uniformly spaced 1D cell-center coordinates."""
    xbound = float(xs.max() if xres < 0 else xs.min())
    ybound = float(ys.min() if yres < 0 else ys.max())
    nx, ny = len(xs), len(ys)
    x0, x1 = xbound, xbound + nx * xres
    y0, y1 = ybound, ybound - ny * yres
    xmin, xmax = (x0, x1) if x0 <= x1 else (x1, x0)
    ymin, ymax = (y0, y1) if y0 <= y1 else (y1, y0)
    xpad, ypad = xres / 2.0, yres / 2.0
    return xmin - xpad, ymin + ypad, xmax - xpad, ymax + ypad


def _linear_index(lo: float, hi: float, n: int) -> np.ndarray:
    """Match ``datashader.core.LinearAxis.compute_index``."""
    s = n / (hi - lo)
    t = -lo * s
    return (np.arange(n) + 0.5 - t) / s


def _normalize_agg(agg) -> str:
    if isinstance(agg, str):
        return agg
    agg_cls = agg if isinstance(agg, type) else type(agg)
    return agg_cls.__name__


def _to_contiguous_float(arr: np.ndarray) -> np.ndarray:
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D array, found {arr.ndim} dimensions")
    if arr.dtype == np.float32:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.dtype == np.float64:
        return np.ascontiguousarray(arr, dtype=np.float64)
    raise TypeError(f"Expected float32 or float64 array, got {arr.dtype}")


def raster(
    source,
    width: int,
    height: int,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    *,
    src_x_range: tuple[float, float] | None = None,
    src_y_range: tuple[float, float] | None = None,
    agg: str = "mean",
    interpolate: str = "linear",
    nodata: float | None = None,
    parallel: bool = True,
):
    """Resample a regular 2D grid onto a ``(height, width)`` canvas.

    Matches ``datashader.Canvas(width, height, x_range, y_range).raster(...)`` for 2D
    ``float32`` and ``float64`` grids.

    Parameters
    ----------
    source : numpy.ndarray or xarray.DataArray
        2D ``float32`` or ``float64`` regular grid. When an ``xarray.DataArray`` is passed,
        its coordinate ranges and axis orientations are read from its coordinates and an
        ``xarray.DataArray`` is returned; otherwise a 2D ``numpy.ndarray`` is returned.
    width, height : int
        Target canvas dimensions.
    x_range, y_range : tuple[float, float], optional
        Target canvas bounds ``(lo, hi)``. Defaults to the source raster's outer extent.
    src_x_range, src_y_range : tuple[float, float], optional
        Outer bounds of ``source``. Either pair may be descending (``lo > hi``) to indicate
        a flipped axis; the output preserves the source's axis orientation. For a
        ``DataArray``, inferred from its 1D coordinates when omitted. For a NumPy array,
        defaults to ``x_range``/``y_range`` if given, or ``(0, width)``/``(0, height)``.
    agg : str or datashader Reduction, default ``"mean"``
        Downsampling reduction: ``mean``, ``min``, ``max``, ``first``, ``last``, ``mode``,
        ``std``, or ``var``. Like datashader, ``std`` and ``var`` of a ``float64`` grid are
        computed in ``float32`` and return ``float32``.
    interpolate : str, default ``"linear"``
        Upsampling interpolation: ``nearest`` or ``linear``.
    nodata : float, optional
        Sentinel value treated as missing alongside non-finite values. Cells with no valid
        contributions or outside the source extent are ``NaN``.
    parallel : bool, default ``True``
        Run row resampling in parallel with rayon.
    """
    agg_name = _normalize_agg(agg)

    if _is_dataarray(source):
        if source.ndim != 2:
            raise ValueError(f"Raster resampling expects a 2D DataArray, found {source.ndim} dimensions")
        ydim, xdim = source.dims
        src_h, src_w = source.shape
        xvals = np.asarray(source[xdim].values, dtype=np.float64)
        yvals = np.asarray(source[ydim].values, dtype=np.float64)

        if src_x_range is None or src_y_range is None:
            if src_w < 2 or src_h < 2:
                raise ValueError(
                    "DataArray coordinates need at least 2 cells per axis unless src_x_range and src_y_range are given"
                )
            xres = float((xvals[-1] - xvals[0]) / (src_w - 1))
            yres = float((yvals[0] - yvals[-1]) / (src_h - 1))
            left, bottom, right, top = _calc_bbox(xvals, yvals, xres, yres)
            inferred_sx = (right, left) if xres < 0 else (left, right)
            inferred_sy = (top, bottom) if yres > 0 else (bottom, top)
        else:
            xres = float((src_x_range[1] - src_x_range[0]) / src_w)
            yres = float((src_y_range[0] - src_y_range[1]) / src_h)
            left, right = min(src_x_range), max(src_x_range)
            bottom, top = min(src_y_range), max(src_y_range)
            inferred_sx = src_x_range
            inferred_sy = src_y_range

        sx_range = inferred_sx if src_x_range is None else (float(src_x_range[0]), float(src_x_range[1]))
        sy_range = inferred_sy if src_y_range is None else (float(src_y_range[0]), float(src_y_range[1]))
        vx_range = (min(sx_range), max(sx_range)) if x_range is None else (float(x_range[0]), float(x_range[1]))
        vy_range = (min(sy_range), max(sy_range)) if y_range is None else (float(y_range[0]), float(y_range[1]))

        arr = _to_contiguous_float(np.asarray(source.data))
        out = _raster(
            arr,
            sx_range,
            sy_range,
            vx_range,
            vy_range,
            width,
            height,
            agg=agg_name,
            interpolate=interpolate,
            nodata=nodata,
            parallel=parallel,
        )

        x_flip = sx_range[0] > sx_range[1]
        y_flip = sy_range[0] > sy_range[1]

        if np.allclose([left, right], vx_range) and len(xvals) == width:
            xs = source[xdim].values
        else:
            xs = _linear_index(vx_range[0], vx_range[1], width)
            if x_flip:
                xs = xs[::-1]

        if np.allclose([bottom, top], vy_range) and len(yvals) == height:
            ys = source[ydim].values
        else:
            ys = _linear_index(vy_range[0], vy_range[1], height)
            if y_flip:
                ys = ys[::-1]

        attrs: dict = dict(res=xres, x_range=vx_range, y_range=vy_range)
        for key in _NODATA_ATTRS:
            if key in source.attrs:
                attrs["nodata"] = source.attrs[key]
                break
        if "nodata" not in attrs and "nodatavals" in source.attrs:
            try:
                attrs["nodata"] = source.attrs["nodatavals"][0]
            except Exception:
                pass

        xr = sys.modules["xarray"]
        return xr.DataArray(out, coords={xdim: xs, ydim: ys}, dims=[ydim, xdim], attrs=attrs)

    arr = _to_contiguous_float(np.asarray(source))
    src_h, src_w = arr.shape
    if src_x_range is None:
        sx_range = (float(x_range[0]), float(x_range[1])) if x_range is not None else (0.0, float(src_w))
    else:
        sx_range = (float(src_x_range[0]), float(src_x_range[1]))

    if src_y_range is None:
        sy_range = (float(y_range[0]), float(y_range[1])) if y_range is not None else (0.0, float(src_h))
    else:
        sy_range = (float(src_y_range[0]), float(src_y_range[1]))

    vx_range = (min(sx_range), max(sx_range)) if x_range is None else (float(x_range[0]), float(x_range[1]))
    vy_range = (min(sy_range), max(sy_range)) if y_range is None else (float(y_range[0]), float(y_range[1]))

    return _raster(
        arr,
        sx_range,
        sy_range,
        vx_range,
        vy_range,
        width,
        height,
        agg=agg_name,
        interpolate=interpolate,
        nodata=nodata,
        parallel=parallel,
    )
