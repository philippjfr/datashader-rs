"""Points in polygons: count, sum, mean, min, max or per-category counts of points per polygon.

`Zones` holds polygons (GeoArrow, spatialpandas, shapely or GeoPandas) and a raster of their
ids, built once; each aggregation then costs one raster lookup per point and an exact
point-in-polygon test only for points in cells that a boundary crosses. `zonal` aggregates a
table of points into polygons in one call, and `zonal_frame` returns a GeoDataFrame with the
result as a column.

A point exactly on an edge belongs to the polygon on its right, or above it on a horizontal
edge, as datashader assigns a point on a pixel boundary to the next pixel, so polygons sharing
an edge never both count it. Points count in every polygon that contains them, so overlapping
polygons each count a point in their overlap.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._native import Selection, _Zones
from .geometry import _prepare
from .time import TimeColumn

__all__ = ["Zones", "zonal", "zonal_frame"]

UNITS = ("cartesian", "lnglat", "mercator")
REDUCTIONS = ("count", "sum", "min", "max", "mean", "count_cat")

_CRS_UNITS = {4326: "lnglat", 4269: "lnglat", 3857: "mercator", 900913: "mercator"}


def _units(name: str, what: str) -> str:
    if name not in UNITS:
        raise ValueError(f"{what} must be one of {UNITS}, got {name!r}")
    return name


def _crs_units(polygons) -> str | None:
    """'lnglat' or 'mercator' for a GeoPandas object in EPSG:4326 or EPSG:3857, else None."""
    crs = getattr(polygons, "crs", None)
    if crs is None:
        return None
    try:
        epsg = crs.to_epsg()
    except Exception:
        return None
    return _CRS_UNITS.get(epsg)


def _geometry(polygons):
    """The geometry column of a GeoDataFrame, or the polygons as given."""
    geometry = getattr(polygons, "geometry", None)
    if geometry is not None and type(polygons).__name__ == "GeoDataFrame":
        return geometry
    return polygons


def _columns(x, y):
    from .server import _float_column

    x = _float_column(x)
    y = _float_column(y, x.dtype)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be one-dimensional and of the same length")
    return x, y


def _mask(n, selection, time, time_window, time_unit):
    """The rows to aggregate as a `Selection`, or None for every row."""
    if selection is not None and not isinstance(selection, Selection):
        selection = Selection.from_bools(np.ascontiguousarray(selection, dtype=bool))
    if selection is not None and len(selection) != n:
        raise ValueError(f"selection has {len(selection)} rows, expected {n}")
    if time_window is None:
        return selection
    if time is None:
        raise ValueError("a time_window needs a time column (time=...)")
    tc = time if isinstance(time, TimeColumn) else TimeColumn(time, time_unit)
    if len(tc) != n:
        raise ValueError(f"time has {len(tc)} rows, expected {n}")
    start, end = time_window
    return tc.select(start, end, unit=time_unit, within=selection)


class Zones:
    """Polygons to aggregate points into, with their raster of ids built once.

    ``polygons`` is a GeoArrow polygon or multipolygon array (PyArrow), a spatialpandas
    ``PolygonArray`` or ``MultiPolygonArray``, a GeoPandas ``GeoSeries`` or ``GeoDataFrame``,
    an array of shapely geometries, or a tuple ``(coords, offsets)`` as
    ``shapely.to_ragged_array`` returns it. Each row is one zone; holes and multipolygons are
    filled by the even-odd rule. Missing and empty geometries are zones that hold no points.

    ``coordinates`` says what the vertices are: ``"cartesian"`` (the units of the points),
    ``"lnglat"`` degrees or ``"mercator"`` metres; a GeoPandas object in EPSG:4326 or
    EPSG:3857 says it itself. Points in Web Mercator metres then land in a zone in degrees as
    their longitude and latitude would (edges are straight in degrees), and points in degrees
    are projected for zones in metres.

    The raster has cells about 1/32 of the median zone's size a side, at most ``max_cells``
    (2^23 by default, 32 MB). Its resolution changes the speed, never the result.
    """

    def __init__(self, polygons, *, coordinates: str | None = None, max_cells: int | None = None):
        polygons = _geometry(polygons)
        self.coordinates = _units(coordinates or _crs_units(polygons) or "cartesian", "coordinates")
        self.index = getattr(polygons, "index", None)
        x, y, offsets, _, valid = _prepare(polygons, "polygon", None, None)
        self._native = _Zones(x, y, offsets, max_cells)
        # spatialpandas null rows: keep them empty whatever their offsets say.
        self._valid = None if valid is None else valid.to_bools()

    def __len__(self) -> int:
        return len(self._native)

    def __repr__(self) -> str:
        w, h = self.grid_shape
        return f"Zones({len(self)} zones, {self.coordinates}, raster {w}x{h})"

    @property
    def grid_shape(self) -> tuple[int, int]:
        """``(width, height)`` of the raster in cells."""
        return self._native.grid_shape

    @property
    def extent(self) -> tuple[float, float, float, float] | None:
        """``(x0, y0, x1, y1)`` of all zones, or None when none has a vertex."""
        return self._native.extent

    @property
    def mixed_cells(self) -> int:
        """Raster cells that a boundary crosses, or that several zones cover."""
        return self._native.mixed_cells

    @property
    def nbytes(self) -> int:
        """Bytes held by the raster and its lists of zones."""
        return self._native.nbytes

    def raster(self) -> np.ndarray:
        """The ``(height, width)`` uint32 raster of zone ids, row 0 at ``extent[1]``: a zone
        id, 2^32 - 1 where no zone reaches and 2^32 - 2 where points are tested."""
        return self._native.raster()

    def zones_at(self, x: float, y: float) -> list[int]:
        """The zones containing one point, given in the zones' coordinates."""
        return self._native.zones_at(float(x), float(y))

    def _point_units(self, coordinates):
        return (self.coordinates, _units(coordinates or "cartesian", "point coordinates"))

    def _finish(self, out):
        if self._valid is not None:
            out[~self._valid] = np.nan if out.dtype.kind == "f" else 0
        return out

    def aggregate(
        self,
        x,
        y,
        reduction: str = "count",
        values=None,
        *,
        coordinates: str | None = None,
        selection=None,
        time=None,
        time_window=None,
        time_unit: str | None = None,
        rows=None,
        ncat: int | None = None,
        parallel: bool = True,
    ) -> np.ndarray:
        """One value per zone: ``count`` (uint64; with ``values``, of the non-NaN values),
        ``sum``, ``min``, ``max`` or ``mean`` (float64, NaN for a zone without values), or
        ``count_cat`` with ``values`` a categorical column or int codes: a ``(zones, ncat)``
        uint64 array (``ncat`` categories: those of a categorical, or the largest code plus one
        unless given).

        ``coordinates`` says what ``x`` and ``y`` are (see the class). ``selection`` (a
        `Selection` or a bool array) and ``time_window`` (``[start, end)`` of the ``time``
        column, see `datashader_rs.time`) limit the points; ``rows`` limits them to an
        ``(n, 2)`` array of row ranges (`HilbertIndex.cover_box`) or a uint32 array of rows
        (`SpatialIndex.rows_box`).

        With ``parallel=True`` each worker sums its own points first, so sums and means can
        round differently from a serial pass.
        """
        if reduction not in REDUCTIONS:
            raise ValueError(f"reduction must be one of {REDUCTIONS}, got {reduction!r}")
        x, y = _columns(x, y)
        mask = _mask(len(x), selection, time, time_window, time_unit)
        kw = dict(units=self._point_units(coordinates), selection=mask, rows=rows, parallel=parallel)
        if reduction == "count_cat":
            if values is None:
                raise ValueError("count_cat needs a categorical column or int codes as values")
            codes, found = _codes(values)
            ncat = found if ncat is None else int(ncat)
            return self._finish(self._native.count_cat(x, y, codes, ncat, **kw))
        if values is not None:
            from .server import _float_column

            values = _float_column(values, x.dtype)
            if values.shape != x.shape:
                raise ValueError(f"values has {len(values)} rows, expected {len(x)}")
        elif reduction != "count":
            raise ValueError(f"{reduction} needs values")
        return self._finish(self._native.aggregate(x, y, reduction, values, **kw))

    def count_cat(self, x, y, categories, **kwargs) -> np.ndarray:
        """Points per zone and category: ``aggregate(x, y, "count_cat", categories)``."""
        return self.aggregate(x, y, "count_cat", categories, **kwargs)

    def locate(self, x, y, *, coordinates: str | None = None, parallel: bool = True) -> np.ndarray:
        """The first zone (lowest id) containing each point, or -1, as int64."""
        x, y = _columns(x, y)
        return self._native.locate(x, y, units=self._point_units(coordinates), parallel=parallel)


def _codes(values) -> tuple[np.ndarray, int]:
    from .server import _extract_categories, _int32_codes

    cat = _extract_categories(values)
    if cat is not None:
        codes, labels = cat
        return _int32_codes(codes), len(labels)
    codes = _int32_codes(values)
    return codes, int(codes.max(initial=-1)) + 1


def _labels(values) -> list | None:
    from .server import _extract_categories

    cat = _extract_categories(values)
    return None if cat is None else cat[1]


def zonal(
    points,
    polygons,
    reduction: str = "count",
    column: str | None = None,
    *,
    x: str = "x",
    y: str = "y",
    coordinates: str = "cartesian",
    polygon_coordinates: str | None = None,
    time: str | None = None,
    time_window=None,
    time_unit: str | None = None,
    selection=None,
    max_cells: int | None = None,
    parallel: bool = True,
) -> np.ndarray:
    """Aggregate a table of points (a pandas DataFrame, a PyArrow Table or a dict of arrays)
    into polygons, one value per polygon in polygon order.

    ``reduction`` is ``count``, ``sum``, ``min``, ``max``, ``mean`` or ``count_cat`` of the
    ``column``; see `Zones.aggregate`. ``x`` and ``y`` name the coordinate columns and
    ``coordinates`` says what they hold; ``polygon_coordinates`` does the same for the
    polygons (see `Zones`, which ``polygons`` may also be). ``time`` names a timestamp
    column for ``time_window``.

    >>> counts = zonal(pings, counties, polygon_coordinates="lnglat", coordinates="lnglat")
    """
    zones = (
        polygons
        if isinstance(polygons, Zones)
        else Zones(polygons, coordinates=polygon_coordinates, max_cells=max_cells)
    )
    values = None if column is None else points[column]
    return zones.aggregate(
        points[x],
        points[y],
        reduction,
        values,
        coordinates=coordinates,
        selection=selection,
        time=None if time is None else points[time],
        time_window=time_window,
        time_unit=time_unit,
        parallel=parallel,
    )


def zonal_frame(
    points, polygons, reduction: str = "count", column: str | None = None, *, name: str | None = None, **kwargs: Any
):
    """A copy of a GeoDataFrame (or a GeoSeries, made into one) with the `zonal` result as a
    column named ``name`` (by default the reduction, or ``"{reduction}_{column}"``). A
    ``count_cat`` result becomes one column per category, named after the category labels.
    Needs GeoPandas."""
    import geopandas as gpd

    frame = polygons.copy() if isinstance(polygons, gpd.GeoDataFrame) else gpd.GeoDataFrame(geometry=polygons)
    out = zonal(points, frame, reduction, column, **kwargs)
    if reduction == "count_cat":
        labels = _labels(points[column]) or list(range(out.shape[1]))
        for j, label in enumerate(labels):
            frame[label if name is None else f"{name}_{label}"] = out[:, j]
        return frame
    frame[name or (reduction if column is None else f"{reduction}_{column}")] = out
    return frame
