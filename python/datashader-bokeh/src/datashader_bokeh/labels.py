"""Cluster labels over the points of a DatashaderRenderer."""

import logging
import math

from bokeh.core.properties import (
    Any,
    Bool,
    Color,
    Dict,
    Float,
    Instance,
    Int,
    List,
    NonNegative,
    Nullable,
    Override,
    Readonly,
    Required,
    String,
)
from bokeh.models import Renderer

from .renderer import DatashaderRenderer, categorical_codes

log = logging.getLogger(__name__)

#: Most cells per side of a label grid the browser may ask the server for.
MAX_LABEL_CELLS = 4096
#: Most previous anchors a label request may carry.
MAX_PREVIOUS = 4096


class DatashaderLabels(Renderer):
    """Names the clusters of a categorical column where they are dense in the current view.

    The labels are computed in the browser from the DatashaderRenderer's ``source``: no rows are
    sent twice, and when ``by`` is the renderer's ``category`` the points it already holds are
    aggregated again on a coarse grid (``cell_size`` screen pixels per cell). Each category's
    density on that grid is smoothed and split into dense regions; every region that holds at
    least ``min_share`` of the category's visible points gets a label at its density peak, so
    a category split into islands is labelled on each of them. Labels are placed without
    overlap, most points first, next to their anchor with a leader line when they don't fit
    on it, and laid out again after every pan or zoom, keeping their previous position while
    it is still on the cluster.

    With ``fine_by`` (a finer column, such as subtypes of the cell types in ``by``), a coarse
    group whose dense regions cover ``fine_coverage`` of the view is labelled by its fine
    categories instead, so zooming into a cluster names its parts.

    String or categorical ``by`` and ``fine_by`` columns are replaced in the source by integer
    codes, with the names in ``categories`` and ``fine_categories``. Where the browser does not
    hold the rows (server mode outside a ``resident_region``) it asks the server for the anchors
    of the view (``label_request``), computed from the same grid with the same rules, and places
    them itself; see :meth:`serve` and :meth:`on_label_request`. Without a server answering, no
    labels are drawn there.
    """

    __view_module__ = "datashader_bokeh"

    points = Required(Instance(DatashaderRenderer), help="The renderer whose source and points are labelled.")
    by = Nullable(String, help="Category column to label; None labels the renderer's ``category``.")
    categories = Nullable(
        List(String),
        help="Names of the ``by`` codes; None uses the renderer's ``categories`` when ``by`` is its category.",
    )
    fine_by = Nullable(String, help="A finer category column shown when a coarse group fills the view.")
    fine_categories = Nullable(List(String), help="Names of the ``fine_by`` codes.")
    text_color = Color(default="#1f1f1f", help="Colour of the label text.")
    halo_color = Nullable(
        Color, help="Outline drawn around the text; None uses the renderer's background or the plot's."
    )
    halo_width = NonNegative(Float, default=2.5, help="Width of the outline in pixels; 0 draws none.")
    category_colors = Bool(default=False, help="Colour each label like its category in the renderer's ``color_key``.")
    font_size = NonNegative(
        Float, default=15, help="Font size in CSS pixels of the label with the most visible points."
    )
    min_font_size = Nullable(
        NonNegative(Float),
        default=11,
        help="Font size of the label with the fewest visible points; the others scale with the square root "
        "of their share. None draws every label at ``font_size``.",
    )
    font_weight = String(default="bold", help="CSS font weight.")
    font_family = String(default="sans-serif", help="CSS font family.")
    max_labels = NonNegative(Int, default=60, help="Most labels drawn at once.")
    cell_size = NonNegative(Int, default=8, help="Screen pixels per cell of the density grid labels are found on.")
    smooth = NonNegative(Int, default=1, help="Radius in cells of the smoothing of each category's density.")
    threshold = Float(default=0.15, help="Share of a category's peak density that bounds its dense regions.")
    min_share = Float(default=0.1, help="Share of a category's visible points a region needs to be labelled.")
    min_count = NonNegative(Int, default=10, help="Points a region needs to be labelled.")
    min_purity = Float(
        default=0.2,
        help="Share of all points in a region that must be of its category, so a category "
        "sprinkled through another's cluster is not labelled there.",
    )
    fine_coverage = Float(
        default=0.2, help="Share of the view a coarse group must cover before its fine categories are shown."
    )
    gap = NonNegative(Float, default=4, help="Pixels kept between labels.")
    leader_lines = Bool(default=True, help="Draw a line from an offset label to its anchor.")
    server_labels = Bool(
        default=False,
        help="Whether the server answers label_request; set by on_label_request. Without it no labels are "
        "drawn where the browser does not hold the rows.",
    )
    label_request = Readonly(
        Nullable(Dict(String, Any)),
        default=None,
        help="Set by the browser in server mode when the view is not resident: id, x_range, y_range, width and "
        "height of the label grid in cells, and previous, the anchors of the last layout as [level, category, "
        "x, y] in data coordinates. See :meth:`on_label_request`.",
    )
    label_response = Nullable(
        Dict(String, Any),
        help="The server's answer to label_request: id and the anchors as lists level, category, x, y (data "
        "coordinates), count, cells and previous, as datashader_rs.cluster_label_anchors returns them, and "
        "parents with fine_by; or id and error.",
    )
    level = Override(default="annotation")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._encode()
        self._initialized = True

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name in ("by", "fine_by", "points") and getattr(self, "_initialized", False):
            self._encode()
            self.__dict__.pop("_parents", None)

    def on_label_request(self, counts, *, codes=None, background: bool = False):
        """Answers the browser's label requests in server mode.

        ``counts(column, request)`` returns the ``(height, width, ncat)`` count_cat grid of a
        categorical column over the request's ``x_range``, ``y_range``, ``width`` and ``height``,
        row 0 at the bottom, binned as the browser bins (an ``AggregationService`` with the
        renderer's ``origin``). The anchors are found on it with
        ``datashader_rs.cluster_label_anchors`` and this model's options. With ``fine_by``,
        ``codes(column)`` returns a column's int32 codes and number of categories over every row,
        for ``datashader_rs.label_parents``. ``None`` stops answering.

        With ``background=True`` in a Bokeh server session the anchors are computed on a worker
        thread, one request at a time; a request that arrives meanwhile replaces any already
        waiting.
        """
        self._label_counts = counts
        self._label_codes = codes
        self._label_background = background
        self.__dict__.pop("_parents", None)
        self.server_labels = counts is not None
        if counts is not None and not getattr(self, "_label_watching", False):
            self._label_watching = True
            self.on_change("label_request", lambda attr, old, new: self._answer_labels(new))

    def serve(self, service, *, background: bool = False):
        """Answers label requests from a ``datashader_rs.AggregationService`` that holds ``by`` (the
        renderer's ``category`` when None) and ``fine_by`` as categorical columns."""

        def counts(column, request):
            return service.aggregate({**request, "agg": "count_cat", "column": column})

        self.on_label_request(counts, codes=service.category_codes, background=background)

    def refresh(self):
        """Answers the last label request again, after the server's data changed; the browser
        lays the labels out again when the anchors differ."""
        self.__dict__.pop("_parents", None)
        if self.label_request is not None:
            self._answer_labels(self.label_request)

    def _checked_label_request(self, request):
        """The request's fields with this model's options, or None if it is invalid."""
        try:
            rid = request["id"]
            width, height = request["width"], request["height"]
            ranges = [[float(v) for v in request[k]] for k in ("x_range", "y_range")]
            previous = [[float(v) for v in p] for p in request.get("previous") or ()]
            ok = (
                isinstance(rid, int)
                and 0 <= rid < 2**53
                and all(isinstance(n, int) and 0 < n <= MAX_LABEL_CELLS for n in (width, height))
                and all(len(r) == 2 and r[0] != r[1] and all(map(math.isfinite, r)) for r in ranges)
                and len(previous) <= MAX_PREVIOUS
                and all(len(p) == 4 and all(map(math.isfinite, p)) for p in previous)
            )
        except (KeyError, TypeError, ValueError):
            ok = False
        if not ok:
            log.warning("DatashaderLabels: ignoring an invalid label request %r", request)
            return None
        by = self.by if self.by is not None else self.points.category
        if by is None:
            return None
        return {
            "id": rid,
            "x_range": ranges[0],
            "y_range": ranges[1],
            "width": width,
            "height": height,
            "previous": previous,
            "by": by,
            "fine_by": self.fine_by,
            "options": {
                k: getattr(self, k)
                for k in ("smooth", "threshold", "min_share", "min_count", "min_purity", "fine_coverage")
            },
        }

    def _answer_labels(self, request):
        counts = getattr(self, "_label_counts", None)
        if request is None or counts is None:
            return
        job = self._checked_label_request(request)
        if job is None:
            return
        doc = self.document
        if getattr(self, "_label_background", False) and doc is not None and doc.session_context is not None:
            self._queue_labels(doc, job)
            return
        self.label_response = self._label_answer(
            job, counts, getattr(self, "_label_codes", None), self._parents_cache()
        )

    def _label_answer(self, job, counts, codes, parents):
        try:
            return {"id": job["id"], **label_anchors(job, counts, codes, parents)}
        except Exception:
            log.exception("DatashaderLabels: label request %s failed", job["id"])
            return {"id": job["id"], "error": True}

    def _parents_cache(self):
        return self.__dict__.setdefault("_parents", {})

    def _queue_labels(self, doc, job):
        state = self.__dict__.setdefault("_label_worker", {"busy": False, "waiting": None, "pool": None})
        state["waiting"] = job
        if not state["busy"]:
            self._next_labels(doc, state)

    def _next_labels(self, doc, state):
        if state["waiting"] is None:
            state["busy"] = False
            return
        job, state["waiting"] = state["waiting"], None
        state["busy"] = True
        if state["pool"] is None:
            from concurrent.futures import ThreadPoolExecutor

            state["pool"] = ThreadPoolExecutor(1, thread_name_prefix="datashader-labels")
        # Taken here on the session thread: a worker must not fill the cache of data served after
        # its job was queued with parents of the old codes.
        counts, codes, parents = self._label_counts, getattr(self, "_label_codes", None), self._parents_cache()

        def done(response):
            try:
                # A newer request is waiting: the browser has moved on and waits for that one.
                if state["waiting"] is None and self._label_counts is counts:
                    self.label_response = response
            finally:
                self._next_labels(doc, state)

        def work():
            response = self._label_answer(job, counts, codes, parents)
            doc.add_next_tick_callback(lambda: done(response))

        state["pool"].submit(work)

    def stop_serving(self):
        """Stops answering label requests; a worker thread finishes its request and exits."""
        self._label_counts = None
        self._label_codes = None
        self.server_labels = False
        state = self.__dict__.pop("_label_worker", None)
        if state is not None and state["pool"] is not None:
            state["waiting"] = None
            state["pool"].shutdown(wait=False)

    def _encode(self):
        """Replace string or categorical label columns in the source by int codes."""
        import numpy as np

        points = self.points
        if points is None or points.source is None:
            return
        data = points.source.data
        for column, names_attr in (("by", "categories"), ("fine_by", "fine_categories")):
            name = getattr(self, column)
            if name is None or name not in data or name == points.category:
                continue
            col = data[name]
            if np.asarray(col).dtype.kind in "iu" and getattr(col, "cat", None) is None:
                continue
            codes, names = categorical_codes(col, getattr(self, names_attr))
            data[name] = codes
            setattr(self, names_attr, names)


def label_anchors(job, counts, codes=None, parents_cache=None):
    """The anchors of one checked label request as lists, in data coordinates, from the count
    grids ``counts(column, request)`` returns: as datashader-js ``labelAnchors`` computes them
    in the browser from its own grid of the view."""
    import numpy as np
    from datashader_rs import cluster_label_anchors, label_parents

    request = {k: job[k] for k in ("x_range", "y_range", "width", "height")}

    def grid(column):
        agg = counts(column, request)
        return np.ascontiguousarray(getattr(agg, "values", agg), dtype=np.uint32)

    coarse_grid = grid(job["by"])
    width, height = job["width"], job["height"]
    (x0, x1), (y0, y1) = job["x_range"], job["y_range"]
    sx, sy = width / (x1 - x0), height / (y1 - y0)
    prev = np.asarray(job["previous"], dtype=np.float64).reshape(-1, 4)
    scaled = prev.copy()
    scaled[:, 2] = (prev[:, 2] - x0) * sx
    scaled[:, 3] = (prev[:, 3] - y0) * sy
    fine = parents = None
    if job["fine_by"] is not None:
        if codes is None:
            raise ValueError("fine_by labels on the server need codes")
        fine = grid(job["fine_by"])
        key = (job["by"], job["fine_by"])
        cache = {} if parents_cache is None else parents_cache
        if key not in cache:
            (coarse, ncoarse), (finer, nfine) = codes(job["by"]), codes(job["fine_by"])
            cache[key] = label_parents(
                np.asarray(coarse, dtype=np.int32), np.asarray(finer, dtype=np.int32), ncoarse, nfine
            )
        parents = cache[key]
        if len(parents) < fine.shape[2]:
            parents = np.pad(parents, (0, fine.shape[2] - len(parents)), constant_values=-1)
    out = cluster_label_anchors(coarse_grid, fine, parents, previous=scaled, **job["options"])
    kept = out["previous"]
    # A kept anchor goes back exactly where it was, not through a round trip of the scaling.
    x = np.where(kept >= 0, prev[np.maximum(kept, 0), 2] if len(prev) else 0.0, x0 + out["x"] / sx)
    y = np.where(kept >= 0, prev[np.maximum(kept, 0), 3] if len(prev) else 0.0, y0 + out["y"] / sy)
    return {
        "level": out["level"].tolist(),
        "category": out["category"].tolist(),
        "x": x.tolist(),
        "y": y.tolist(),
        "count": out["count"].tolist(),
        "cells": out["cells"].tolist(),
        "previous": kept.tolist(),
        "parents": None if parents is None else parents.tolist(),
    }
