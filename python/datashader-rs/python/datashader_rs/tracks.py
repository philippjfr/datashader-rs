"""Tracks: paths built from points that share a track id, such as AIS ship positions.

``Tracks(x, y, ids, time)`` groups the rows by id, orders each track by time and breaks it
where consecutive points are more than ``max_gap`` apart in time or ``max_jump`` apart in
space, so a ship that goes dark is not joined across the map. It keeps references to the
columns (after projecting longitudes and latitudes) and an index of ``uint32`` positions:
when the rows are already grouped by id and ordered by time, as a Parquet file of tracks
usually is, only the offsets of tracks and parts.

Aggregation draws each part as a path, a segment taking the value and category of its first
point, exactly like datashader's ``Canvas.line`` over the ordered points with a NaN row at
every break. ``reduction="count_tracks"`` counts the tracks crossing each pixel rather than
the segments. Selections are whole tracks: every row of every track with a segment in the
region, see `TrackSelection`.
"""

from __future__ import annotations

import datetime
from typing import NamedTuple

import numpy as np

from ._native import Selection, _project_ranges, _Tracks, lnglat_to_meters

__all__ = ["TrackSelection", "Tracks"]


class TrackSelection(NamedTuple):
    """A whole-track selection.

    ``rows`` is every row of the selected tracks (a `Selection` over rows, the usual wire
    format), ``tracks`` the same tracks as a `Selection` over track indices (pass it as
    ``tracks=`` to `Tracks.aggregate` to draw only them), and ``ids`` their ids.
    """

    rows: Selection
    tracks: Selection
    ids: np.ndarray


def _series(a):
    """The values of a pandas Series or Index, or an array."""
    return getattr(a, "array", a)


def _pandas_dtype(values):
    """Whether ``values`` has a pandas extension dtype (categorical, tz-aware datetime, ...)."""
    dtype = getattr(values, "dtype", None)
    return dtype is not None and not isinstance(dtype, np.dtype)


def _ids(ids):
    """``(array, codes, labels)`` for the native index: int64 ids, or int32 codes with the
    labels they stand for (categoricals, strings and other objects)."""
    values = _series(ids)
    if _pandas_dtype(values):
        import pandas as pd

        if isinstance(values.dtype, pd.CategoricalDtype):
            codes = np.ascontiguousarray(np.asarray(values.codes), dtype=np.int32)
            return codes, True, np.asarray(values.categories)
    arr = np.asarray(values)
    if arr.dtype.kind in "iub":
        return np.ascontiguousarray(arr, dtype=np.int64), False, None
    if arr.dtype.kind in "US":
        labels, codes = np.unique(arr, return_inverse=True)
        return np.ascontiguousarray(codes.ravel(), dtype=np.int32), True, labels
    import pandas as pd

    codes, labels = pd.factorize(arr, use_na_sentinel=True)
    return np.ascontiguousarray(codes, dtype=np.int32), True, np.asarray(labels)


def _times(time, max_gap):
    """``(times, max_gap, unit)``: int64 for integers and datetimes (``unit`` the datetime
    unit), float64 otherwise, with ``max_gap`` in the same unit."""
    if time is None:
        return None, None, None
    values = _series(time)
    if _pandas_dtype(values):
        import pandas as pd

        if isinstance(values.dtype, pd.DatetimeTZDtype):
            values = values.tz_convert("UTC").tz_localize(None)
    arr = np.asarray(values)
    unit = None
    if arr.dtype.kind == "M":
        unit = np.datetime_data(arr.dtype)[0]
        times = np.ascontiguousarray(arr.view(np.int64))
    elif arr.dtype.kind in "iu":
        times = np.ascontiguousarray(arr, dtype=np.int64)
    else:
        times = np.ascontiguousarray(arr, dtype=np.float64)
    if max_gap is not None:
        if isinstance(max_gap, (datetime.timedelta, np.timedelta64)):
            if unit is None:
                raise ValueError("a timedelta max_gap needs a datetime time column")
            gap = getattr(max_gap, "to_timedelta64", None)
            gap = gap() if gap is not None else np.timedelta64(max_gap)
            max_gap = gap / np.timedelta64(1, unit)
        max_gap = float(max_gap)
    return times, max_gap, unit


def _projection(coordinates):
    """Whether ``coordinates`` (None, 'cartesian', 'mercator' or 'lnglat') are degrees."""
    if coordinates not in (None, "cartesian", "mercator", "lnglat"):
        raise ValueError(f"coordinates must be 'cartesian', 'mercator' or 'lnglat', got {coordinates!r}")
    return coordinates == "lnglat"


class Tracks:
    """Tracks over point columns; see the module docs.

    ``x`` and ``y`` are float32 or float64 arrays (pandas columns work too), in data units,
    Web Mercator metres (``coordinates="mercator"``) or longitude and latitude in degrees
    (``coordinates="lnglat"``, projected to metres once here). ``ids`` is the track id of
    each row: integers, or a categorical, strings or other objects (factorized, a missing
    id belonging to no track). ``time`` orders each track: datetimes, integers (epoch
    nanoseconds or milliseconds, say) or floats (seconds); without it, rows keep their order.
    Drop rows with a missing time (NaT or NaN) first: they sort to one end of their track.

    ``max_gap`` breaks a track between consecutive points further apart in time: a
    ``timedelta`` for a datetime column, otherwise a number in the column's unit. ``max_jump``
    breaks it between points further apart than that distance in the coordinates (Web
    Mercator metres for geographic coordinates, which overstate distances on the ground by
    ``1 / cos(latitude)``).

    Modifying the columns in place afterwards gives wrong results; build a new `Tracks`.
    """

    def __init__(
        self,
        x,
        y,
        ids,
        time=None,
        *,
        max_gap=None,
        max_jump=None,
        coordinates="cartesian",
        parallel=True,
    ):
        if coordinates not in ("cartesian", "mercator", "lnglat"):
            raise ValueError(f"coordinates must be 'cartesian', 'mercator' or 'lnglat', got {coordinates!r}")
        x, y = (np.asarray(_series(a)) for a in (x, y))
        if coordinates == "lnglat":
            x, y = lnglat_to_meters(
                np.ascontiguousarray(x, dtype=np.float64), np.ascontiguousarray(y, dtype=np.float64)
            )
        elif x.dtype != y.dtype or x.dtype not in (np.float32, np.float64):
            x, y = (np.ascontiguousarray(a, dtype=np.float64) for a in (x, y))
        else:
            x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
        id_array, codes, self._labels = _ids(ids)
        self._label_codes = None
        times, max_gap, self._unit = _times(time, max_gap)
        if max_jump is not None:
            max_jump = float(max_jump)
        self._native = _Tracks(
            x, y, id_array, times, codes=codes, max_gap=max_gap, max_jump=max_jump, parallel=parallel
        )
        self.x, self.y = x, y
        self._times = times
        self.coordinates = coordinates

    @classmethod
    def from_dataframe(cls, df, x, y, track, time=None, **kwargs):
        """Tracks over columns of a DataFrame, named by ``x``, ``y``, ``track`` and ``time``."""
        return cls(df[x], df[y], df[track], None if time is None else df[time], **kwargs)

    def __len__(self):
        return len(self._native)

    def __repr__(self):
        return f"Tracks({len(self)} rows, {self.count} tracks, {self.num_parts} parts)"

    @property
    def count(self):
        """Number of tracks."""
        return self._native.count

    @property
    def num_parts(self):
        """Number of parts after breaking at gaps and jumps, at least one per track."""
        return self._native.num_parts

    @property
    def nbytes(self):
        """Bytes held by the index, not counting the columns it refers to."""
        return self._native.nbytes

    @property
    def order(self):
        """The rows in track order as uint32, or None when that is the input order."""
        return self._native.order

    @property
    def ids(self):
        """The id of each track, in track order (the order ids first appear)."""
        return self._id_values(self._native.ids)

    def _id_values(self, ids):
        return ids if self._labels is None else self._labels[ids]

    def _id_codes(self, ids):
        ids = np.asarray(ids)
        if self._labels is None:
            return np.ascontiguousarray(ids, dtype=np.int64)
        if self._label_codes is None:
            self._label_codes = {v: i for i, v in enumerate(self._labels.tolist())}
        codes = [self._label_codes.get(v) for v in ids.ravel().tolist()]
        return np.array([c for c in codes if c is not None], dtype=np.int64)

    def rows_of(self, track):
        """The rows of track ``track`` (an index into `ids`), in track order."""
        return self._native.rows_of(int(track))

    def _ranges(self, x_range, y_range, range_coordinates):
        if range_coordinates is None:
            return tuple(x_range), tuple(y_range)
        return _project_ranges(tuple(x_range), tuple(y_range), range_coordinates)

    def aggregate(
        self,
        x_range,
        y_range,
        width,
        height,
        reduction="count",
        values=None,
        *,
        parallel=True,
        selection=None,
        tracks=None,
        range_coordinates=None,
    ):
        """Aggregate the tracks onto a ``(height, width)`` grid.

        ``reduction`` is ``count``, ``sum``, ``min``, ``max`` or ``mean`` of ``values`` (one
        per row; a segment takes the value of its first point), or ``count_tracks``, the
        number of tracks crossing each pixel. ``selection`` (over rows) keeps the segments
        starting at selected rows; ``tracks`` (a `TrackSelection` or a `Selection` over
        tracks) draws only those tracks, skipping the others without reading them.
        ``range_coordinates="lnglat"`` gives the ranges in degrees.
        """
        x_range, y_range = self._ranges(x_range, y_range, range_coordinates)
        if values is not None:
            values = np.ascontiguousarray(_series(values), dtype=np.float64)
        return self._native.aggregate(
            x_range,
            y_range,
            width,
            height,
            reduction,
            values,
            None,
            0,
            parallel,
            selection,
            self._track_selection(tracks),
        )

    def count_cat(
        self,
        codes,
        ncat,
        x_range,
        y_range,
        width,
        height,
        *,
        parallel=True,
        selection=None,
        tracks=None,
        range_coordinates=None,
    ):
        """Count segments by the int32 category code of their first point, as a
        ``(height, width, ncat)`` grid."""
        x_range, y_range = self._ranges(x_range, y_range, range_coordinates)
        codes = np.ascontiguousarray(_series(codes), dtype=np.int32)
        return self._native.aggregate(
            x_range,
            y_range,
            width,
            height,
            "count",
            None,
            codes,
            ncat,
            parallel,
            selection,
            self._track_selection(tracks),
        )

    def _track_selection(self, tracks):
        if tracks is None or isinstance(tracks, Selection):
            return tracks
        if isinstance(tracks, TrackSelection):
            return tracks.tracks
        raise TypeError("tracks must be a TrackSelection or a Selection over tracks")

    def _result(self, tracks):
        return TrackSelection(self._native.rows(tracks), tracks, self._id_values(self._native.selected_ids(tracks)))

    def _point(self, x, y, coordinates):
        if _projection(coordinates):
            px, py = lnglat_to_meters(np.array([x], dtype=np.float64), np.array([y], dtype=np.float64))
            return float(px[0]), float(py[0])
        return float(x), float(y)

    def select_box(self, x_range, y_range, *, range_coordinates=None, parallel=True):
        """Every track with a segment in the box, boundary included."""
        x_range, y_range = self._ranges(x_range, y_range, range_coordinates)
        return self._result(self._native.select_box(x_range, y_range, parallel))

    def select_polygon(self, polygon, *, coordinates=None, parallel=True):
        """Every track with a segment that meets the polygon (an ``(n, 2)`` array, a list of
        rings or of polygons, a GeoJSON Polygon or MultiPolygon, WKT, WKB or a shapely
        geometry; filled with the even-odd rule). ``coordinates="lnglat"`` projects its
        vertices from degrees; edges stay straight in metres."""
        _projection(coordinates)
        return self._result(self._native.select_polygon(polygon, coordinates, parallel))

    def select_radius(self, x, y, r, *, coordinates=None, parallel=True):
        """Every track with a segment within ``r`` of ``(x, y)``. ``r`` is in the aggregate's
        units (metres for geographic tracks); ``coordinates="lnglat"`` gives the centre in
        degrees."""
        x, y = self._point(x, y, coordinates)
        return self._result(self._native.select_radius(x, y, float(r), parallel))

    def select_rows(self, selection):
        """Every track with a selected row: a predicate selection (`datashader_rs.select`) or a
        boolean mask over rows widened to whole tracks."""
        if not isinstance(selection, Selection):
            selection = Selection.from_bools(np.ascontiguousarray(selection, dtype=bool))
        return self._result(self._native.expand(selection))

    def select_ids(self, ids):
        """The tracks with the given ids; unknown ids are ignored."""
        return self._result(self._native.with_ids(self._id_codes(np.atleast_1d(ids))))

    def nearest(self, x, y, max_dist, *, coordinates=None):
        """The index of the track nearest to ``(x, y)`` within ``max_dist`` (in aggregate
        units), or None."""
        x, y = self._point(x, y, coordinates)
        hit = self._native.nearest(x, y, float(max_dist))
        return None if hit is None else hit[0]

    @property
    def _ground(self):
        return self.coordinates != "cartesian"

    def _time_value(self, row):
        if self._times is None:
            return None
        t = self._times[row]
        return np.datetime64(int(t), self._unit) if self._unit else t

    def summary(self, track):
        """``id``, ``points``, ``parts``, ``start``, ``end`` (times of the first and last
        points, None without times) and ``length`` of one track. The length is in metres on
        the ground for geographic coordinates, in data units otherwise."""
        s = self._native.summary(int(track), self._ground)
        return {
            "id": self._id_values(np.array([s["id"]]))[0],
            "points": s["points"],
            "parts": s["parts"],
            "start": self._time_value(s["first"]),
            "end": self._time_value(s["last"]),
            "length": s["length"],
        }

    def summaries(self, *, parallel=True):
        """`summary` of every track as a pandas DataFrame indexed by track."""
        import pandas as pd

        s = self._native.summaries(self._ground, parallel)
        out = {"id": self._id_values(s["id"]), "points": s["points"], "parts": s["parts"]}
        if self._times is not None:
            start, end = self._times[s["first"]], self._times[s["last"]]
            if self._unit:
                start, end = start.view(f"M8[{self._unit}]"), end.view(f"M8[{self._unit}]")
            out["start"], out["end"] = start, end
        out["length"] = s["length"]
        return pd.DataFrame(out)
