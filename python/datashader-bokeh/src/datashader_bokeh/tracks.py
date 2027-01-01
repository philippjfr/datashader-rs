"""Serve tracks (``datashader_rs.Tracks``) to a DatashaderRenderer with whole-track selection."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np

from .renderer import categorical_codes

log = logging.getLogger(__name__)

#: The hover columns a TrackAggregationService answers, for ``hover_columns`` and tooltips.
TRACK_HOVER_COLUMNS = ("track", "points", "start", "end", "length")

#: Tooltip rows for a DatashaderHoverTool(rows=True) over tracks.
TRACK_TOOLTIPS = [
    ("track", "@{track}"),
    ("points", "@{points}"),
    ("start", "@{start}"),
    ("end", "@{end}"),
    ("length", "@{length}{0,0.0}"),
]


def _plain(v):
    if v is None:
        return None
    if isinstance(v, np.datetime64):
        import pandas as pd

        return None if np.isnat(v) else str(pd.Timestamp(v))
    if isinstance(v, np.generic):
        return v.item()
    return v


class TrackAggregationService:
    """Answers a server-mode DatashaderRenderer for tracks, selecting whole tracks.

    ``tracks`` is a ``datashader_rs.Tracks``. ``values`` maps column names to one value per
    row for sum, mean, min and max; ``categories`` maps column names to one category per row
    (a pandas Categorical, labels or integer codes) for count_cat, entropy and purity. With
    ``density="tracks"`` a count request counts the tracks crossing each pixel rather than
    their segments.

    `attach` wires it to a renderer: aggregate requests, box, lasso and tap selections (every
    row of each track with a segment in the region, combined by the tool's mode), the
    highlight of the selected tracks (an overlay drawing only those tracks, no rows read for
    the others) and hover (the track nearest the cursor with its number of points, time span
    and length). ``selected_ids`` holds the ids of the selected tracks.
    """

    def __init__(self, tracks, *, values=None, categories=None, density="segments", track_column="track"):
        if density not in ("segments", "tracks"):
            raise ValueError(f"density must be 'segments' or 'tracks', got {density!r}")
        self.tracks = tracks
        self.density = density
        self.track_column = track_column
        n = len(tracks)
        self._values = {}
        for name, v in (values or {}).items():
            v = np.ascontiguousarray(getattr(v, "array", v), dtype=np.float64)
            if len(v) != n:
                raise ValueError(f"values column {name!r} has {len(v)} rows, expected {n}")
            self._values[name] = v
        self._categories = {}
        for name, c in (categories or {}).items():
            codes, names = categorical_codes(c)
            codes = np.ascontiguousarray(codes, dtype=np.int32)
            if len(codes) != n:
                raise ValueError(f"category column {name!r} has {len(codes)} rows, expected {n}")
            if names is not None:
                names, ncat = list(names), len(names)
            else:
                ncat = int(codes.max()) + 1 if len(codes) and codes.max() >= 0 else 0
            self._categories[name] = (codes, names, ncat)
        self.selected_ids = None
        self._listeners = {}

    def __len__(self):
        return len(self.tracks)

    def category_names(self, column):
        return self._categories[column][1]

    def _labels(self):
        return getattr(self.tracks, "_labels", None) is not None

    def aggregate(self, request, *, tracks=None):
        """The aggregate a request asks for, of only ``tracks`` (a selection over tracks) if given."""
        from datashader_rs import mixing
        from datashader_rs.server import AggregateRequest

        req = request if isinstance(request, AggregateRequest) else AggregateRequest.from_dict(request)
        ncat = self._categories[req.column][2] if req.column in self._categories else 0
        if req.width * req.height * max(1, ncat) > 64_000_000:
            raise ValueError("track aggregate exceeds 64 million cells")
        view = dict(x_range=req.x_range, y_range=req.y_range, width=req.width, height=req.height, tracks=tracks)
        if req.reduction in ("count_cat", "entropy", "purity"):
            if req.column not in self._categories:
                raise ValueError(f"{req.reduction} needs a categorical column, got {req.column!r}")
            codes, _, ncat = self._categories[req.column]
            counts = self.tracks.count_cat(codes, ncat, **view)
            return counts if req.reduction == "count_cat" else mixing(counts, req.reduction)
        if req.reduction == "count":
            return self.tracks.aggregate(reduction="count_tracks" if self.density == "tracks" else "count", **view)
        if req.column not in self._values:
            raise ValueError(f"{req.reduction} needs a values column, got {req.column!r}")
        return self.tracks.aggregate(reduction=req.reduction, values=self._values[req.column], **view)

    def handle(self, request, *, tracks=None):
        """``aggregate`` encoded in the aggregate wire format."""
        from datashader_rs import encode_aggregate
        from datashader_rs.server import AggregateRequest, CategorySummary, _summarize

        req = request if isinstance(request, AggregateRequest) else AggregateRequest.from_dict(request)
        codec = "zstd" if req.codec == "zstd" and "zstd" in (req.codecs or ()) else "deflate"
        agg = self.aggregate(req, tracks=tracks)
        if req.summary and req.reduction == "count_cat":
            agg = _summarize(agg, req, agg.shape[-1])
            if isinstance(agg, CategorySummary):
                return encode_aggregate(
                    agg.data, agg.reduction, req.x_range, req.y_range, id=req.id, codec=codec, ncat=agg.ncat
                )
        return encode_aggregate(agg, req.reduction, req.x_range, req.y_range, id=req.id, codec=codec)

    def handle_overlay(self, request):
        """Encode only the tracks whose id is in the request's predicates (see `highlight`)."""
        from datashader_rs import Selection

        sel = None
        for p in request.get("predicates") or ():
            if p.get("field") != self.track_column or p.get("op") != "in":
                raise ValueError(f"a track overlay takes 'in' predicates on {self.track_column!r}")
            found = self._select_ids(p["values"]).tracks
            sel = found if sel is None else sel & found
        return self.handle(request, tracks=sel if sel is not None else Selection(self.tracks.count))

    def _select_ids(self, ids):
        return self.tracks.select_ids(np.asarray(list(ids), dtype=object) if self._labels() else np.asarray(ids))

    def select(self, request: Mapping[str, Any]):
        """Every row of every track with a segment in the request's region, as a
        ``datashader_rs.Selection`` over rows (``DatashaderRenderer.on_selection_request``).

        Regions are the select tools' ``polygon`` and ``box``, and the GeoJSON-like
        ``Polygon``, ``MultiPolygon`` and ``Circle`` (a tap sends a small circle) in the
        tracks' coordinates."""
        kind = request.get("type")
        if kind == "polygon":
            found = self.tracks.select_polygon(np.asarray(request["polygon"], dtype=np.float64))
        elif kind == "box":
            found = self.tracks.select_box(tuple(request["x_range"]), tuple(request["y_range"]))
        elif kind in ("Polygon", "MultiPolygon"):
            found = self.tracks.select_polygon({"type": kind, "coordinates": request["coordinates"]})
        elif kind == "Circle":
            if request.get("units") not in (None, "data"):
                raise ValueError("tracks take circles with a radius in data units")
            (x, y), r = request["coordinates"], request["radius"]
            found = self.tracks.select_radius(float(x), float(y), float(r))
        else:
            raise ValueError(
                f"unknown selection type {kind!r}, expected 'polygon', 'box', 'Polygon', 'MultiPolygon' or 'Circle'"
            )
        return found.rows

    def nearest_rows(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """The track nearest to ``(x, y)`` within ``max_dist``: its first row, and ``track``,
        ``points``, ``start``, ``end`` and ``length`` (km for map coordinates, data units otherwise)
        as hover columns."""
        t = self.tracks.nearest(float(request["x"]), float(request["y"]), float(request.get("max_dist") or 0.0))
        if t is None:
            return {"rows": [], "data": {}}
        s = self.tracks.summary(t)
        length = s["length"] / 1000 if self.tracks.coordinates != "cartesian" else s["length"]
        data = {
            "track": _plain(s["id"]),
            "points": s["points"],
            "start": _plain(s["start"]),
            "end": _plain(s["end"]),
            "length": float(length),
        }
        row = int(self.tracks.rows_of(t)[0])
        return {"rows": [row], "data": {k: [v] for k, v in data.items()}}

    def highlight(self, selection):
        """The ``highlight_predicates`` that draw the tracks of a row selection (the encoded
        bytes a renderer holds, or a ``datashader_rs.Selection``), and records their ids."""
        from datashader_rs import Selection

        if selection is None:
            self.selected_ids = None
            return []
        if not isinstance(selection, Selection):
            selection = Selection.decode(bytes(selection), len(self.tracks))
        found = self.tracks.select_rows(selection)
        self.selected_ids = found.ids
        return [{"field": self.track_column, "op": "in", "values": [_plain(v) for v in found.ids]}]

    def attach(self, renderer, **options):
        """Answer ``renderer``'s aggregate, selection and hover requests and highlight the
        selected tracks. ``options`` go to ``on_aggregate_request`` (``background``,
        ``preview``, ``unlocked``)."""
        renderer.hover_columns = list(TRACK_HOVER_COLUMNS)
        renderer.on_aggregate_request(self.handle, overlay=self.handle_overlay, **options)
        renderer.on_selection_request(self.select)
        renderer.on_hover_request(self.nearest_rows)
        if renderer.id in self._listeners:
            return renderer

        def changed(attr, old, new):
            try:
                renderer.highlight_predicates = self.highlight(new)
            except ValueError as e:
                log.warning("TrackAggregationService: ignoring selection: %s", e)

        renderer.on_change("selection", changed)
        self._listeners[renderer.id] = changed
        return renderer
