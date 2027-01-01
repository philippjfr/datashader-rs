"""Generates the shared parity fixtures: datasets and datashader's aggregates of them.

Run from the repository root with datashader from conda-forge:

    pixi run -e rust python tests/fixtures/parity/generate.py          # rewrite
    pixi run -e rust python tests/fixtures/parity/generate.py --check  # recompute the aggregates of the committed data

``--part points``, ``--part geometry``, ``--part geo``, ``--part time`` or ``--part tracks``
limits either to one part; the geometry cases need GeoPandas, shapely and spatialpandas and the
track cases shapely, which the pixi environment does not install:

    pixi exec -s python=3.14 -s datashader=0.19.1 -s shapely \
        python tests/fixtures/parity/generate.py --part tracks

The geo part (``geo/``) holds longitude and latitude datasets whose oracle is datashader on
``datashader.utils.lnglat_to_meters`` of the points. The time part (``time/``) holds datasets
with an int64 timestamp column whose oracle is datashader on the rows inside a time window.

Every backend (core, the PyO3 module, the native wgpu host, WASM, JS CPU and WebGPU) reads
the same files; see README.md for what each one is held to.

Each case has two expected aggregates, one per way a backend can store coordinates:

* ``float64``: datashader on the float64 data and ranges as given.
* ``float32``: datashader on float32 offsets from the finite minimum of each coordinate, with
  the ranges shifted by the same origin and rounded to float32. This is how datashader.js,
  datashader-wasm (dtype float32) and the wgpu hosts store points.

The two differ only for the points placed one float64 ulp outside a range bound, which the
float32 offsets round onto it. Random points within 1e-3 pixels of an interior pixel edge of
any canvas are dropped, so float32 and float64 pixel arithmetic agree on every other point.
Values are multiples of 1/8 small enough that every partial sum is exact in float32, so sum,
min and max are exact on every backend regardless of summation order.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import datashader as ds
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EDGE_MARGIN = 1e-3

BASE_X = (-2.0, 2.5)
BASE_Y = (-1.5, 2.0)
SIZES = [(37, 23), (32, 24), (1, 1), (3, 70)]
# A zoomed range for "rand": most points fall outside it.
ZOOM = ((-0.45, 0.8), (0.31, 1.07), (32, 24))

REDUCTIONS = ["count", "sum", "min", "max", "mean"]
# Reductions of the count_cat aggregate that datashader does not have; see `mixing`.
MIXING = ["entropy", "purity"]


def shifted(rng_, dx, dy):
    (x0, x1), (y0, y1) = rng_
    return (x0 + dx, x1 + dx), (y0 + dy, y1 + dy)


INF = np.inf
# One cell per column of a 10x1 canvas over x in [0, 10), each cell's values in point order:
# a sum holding both infinities is NaN, and min/max rank -0.0 below 0.0. Datashader's CPU
# path restarts a NaN sum at the next value and keeps the first of two zeros, both
# order-dependent, so the cells are ordered for its answer to agree with the order-free rule:
# infinities come after the finite values, and the min and max cases each leave out the
# mixed-zero cell whose first zero is the wrong one (cell 0 for min, cell 9 for max).
EDGE_CELLS = [
    [0.0, -0.0],
    [-0.0, -0.0],
    [0.0],
    [2.0, INF, -INF],
    [INF, -INF],
    [INF, 1.0, INF],
    [-INF, 3.0],
    [1.5, np.nan, 2.0],
    [],
    [-0.0, 0.0],
]
EDGE_Y = (0.0, 1.0)
EDGE_CASES = [
    ((0.0, 10.0), EDGE_Y, 10, 1, "10x1", ["count", "sum", "mean"]),
    ((1.0, 10.0), EDGE_Y, 9, 1, "9x1-right", ["min"]),
    ((0.0, 9.0), EDGE_Y, 9, 1, "9x1-left", ["max"]),
]


# name: n random points, categories, values, the origin the data is moved to, extra canvases.
DATASETS = {
    "rand": {
        "n": 6000,
        "ncat": 5,
        "values": True,
        "shift": (0.0, 0.0),
        "seed": 0,
        "zoom": True,
    },
    # Far from zero: float32 offsets keep the resolution raw float32 would lose.
    "far": {
        "n": 3000,
        "ncat": 3,
        "values": True,
        "shift": (1e6, -5e5),
        "seed": 1,
        "zoom": False,
    },
    # Coordinates only.
    "nocols": {
        "n": 2000,
        "ncat": 0,
        "values": False,
        "shift": (0.0, 0.0),
        "seed": 2,
        "zoom": False,
    },
    # Most points in a few tight clusters, so some cells hold hundreds of points.
    "clustered": {
        "n": 2000,
        "ncat": 2,
        "values": True,
        "shift": (0.0, 0.0),
        "seed": 3,
        "zoom": False,
        "clusters": 3,
    },
    "empty": {
        "n": 0,
        "ncat": 2,
        "values": True,
        "shift": (0.0, 0.0),
        "seed": 4,
        "zoom": False,
    },
    # Hand-placed: infinities, NaN values and signed zeros, see EDGE_CELLS.
    "edge_values": {
        "ncat": 0,
        "values": True,
        "cells": EDGE_CELLS,
        "cases": EDGE_CASES,
    },
}


def cases_of(spec):
    """(x_range, y_range, width, height, label, reductions) of each canvas of a dataset."""
    if "cells" in spec:
        return spec["cases"]
    aggs = (REDUCTIONS if spec["values"] else ["count"]) + (["count_cat", *MIXING] if spec["ncat"] else [])
    return [(*c, aggs) for c in canvases(spec)]


def canvases(spec):
    dx, dy = spec["shift"]
    xr, yr = shifted((BASE_X, BASE_Y), dx, dy)
    out = [(xr, yr, w, h, f"{w}x{h}") for w, h in SIZES]
    if spec["zoom"]:
        zx, zy = shifted(ZOOM[:2], dx, dy)
        w, h = ZOOM[2]
        out.append((zx, zy, w, h, f"{w}x{h}-zoom"))
    return out


def finite_min(a):
    a = a[np.isfinite(a)]
    return float(a.min()) if len(a) else 0.0


def f32_view(x, y, xr, yr):
    """Coordinates and ranges as the float32 backends store them."""
    ox, oy = finite_min(x), finite_min(y)
    fx, fy = (x - ox).astype(np.float32), (y - oy).astype(np.float32)
    fxr = tuple(float(np.float32(b - ox)) for b in xr)
    fyr = tuple(float(np.float32(b - oy)) for b in yr)
    return fx, fy, fxr, fyr


def near_interior_edge(v, lo, hi, n):
    """Whether `v` is strictly inside [lo, hi] and within EDGE_MARGIN pixels of a pixel edge."""
    v = np.asarray(v, dtype=np.float64)
    scale = n / (hi - lo)
    f = v * scale + (-lo * scale)
    inside = (v > lo) & (v < hi)
    return inside & (np.abs(f - np.round(f)) < EDGE_MARGIN)


def ambiguous(x, y, spec):
    """Points close to an interior pixel edge of any canvas, in either coordinate view."""
    bad = np.zeros(len(x), dtype=bool)
    for xr, yr, w, h, _ in canvases(spec):
        fx, fy, fxr, fyr = f32_view(x, y, xr, yr)
        for vx, vy, rx, ry in [(x, y, xr, yr), (fx, fy, fxr, fyr)]:
            bad |= near_interior_edge(vx, *rx, w) | near_interior_edge(vy, *ry, h)
    return bad


def boundary_points(spec):
    """Points on, and one float64 ulp outside, every range bound, at safe positions."""
    pts = []
    for xr, yr, *_ in canvases(spec):
        (x0, x1), (y0, y1) = xr, yr
        for bx in [x0, x1, np.nextafter(x0, -np.inf), np.nextafter(x1, np.inf)]:
            pts.append((bx, None))
        for by in [y0, y1, np.nextafter(y0, -np.inf), np.nextafter(y1, np.inf)]:
            pts.append((None, by))
        pts += [(x0, y0), (x1, y1), (x0, y1), (x1, y0)]
    return pts


def cell_dataset(cells):
    x = [i + 0.5 for i, vs in enumerate(cells) for _ in vs]
    v = [val for vs in cells for val in vs]
    return {"x": np.array(x), "y": np.full(len(x), 0.5), "v": np.array(v)}


def make_dataset(name, spec):
    if "cells" in spec:
        return cell_dataset(spec["cells"])
    rng = np.random.default_rng(spec["seed"])
    dx, dy = spec["shift"]
    n = spec["n"]
    x = np.empty(0)
    y = np.empty(0)
    if n:
        if spec.get("clusters"):
            centres = rng.uniform(-1.0, 1.5, (spec["clusters"], 2))
            k = rng.integers(0, spec["clusters"], n)
            x = centres[k, 0] + rng.normal(0, 2e-4, n)
            y = centres[k, 1] + rng.normal(0, 2e-4, n)
            spread = rng.random(n) < 0.2
            x[spread] = rng.normal(0.2, 1.2, spread.sum())
            y[spread] = rng.normal(0.1, 1.0, spread.sum())
        else:
            x = rng.normal(0.2, 1.2, n)
            y = rng.normal(0.1, 1.0, n)
        x, y = x + dx, y + dy
        x[rng.random(n) < 0.02] = np.nan
        y[rng.random(n) < 0.02] = np.nan
        # Far outside every range, on each side.
        x[:4] = [dx - 50, dx + 50, dx, dx]
        y[:4] = [dy, dy, dy - 50, dy + 50]
        keep = ~ambiguous(x, y, spec)
        x, y = x[keep], y[keep]

        bx, by = [], []
        for px, py in boundary_points(spec):
            # Fill the free coordinate with a random one that is safe for every canvas.
            for _ in range(1000):
                cx = px if px is not None else rng.uniform(-1.0, 1.5) + dx
                cy = py if py is not None else rng.uniform(-1.0, 1.5) + dy
                if not ambiguous(np.array([cx]), np.array([cy]), spec)[0]:
                    break
            else:
                raise RuntimeError(f"{name}: no safe position for boundary point {(px, py)}")
            bx.append(cx)
            by.append(cy)
        x = np.concatenate([x, bx])
        y = np.concatenate([y, by])
        # The boundary points themselves must not sit near an interior edge either.
        assert not ambiguous(x, y, spec).any(), name

    m = len(x)
    out = {"x": x, "y": y}
    if spec["values"]:
        v = rng.integers(-400, 800, m) / 8.0
        v[rng.random(m) < 0.02] = np.nan
        out["v"] = v
    if spec["ncat"]:
        c = rng.integers(0, spec["ncat"], m).astype(np.int32)
        c[rng.random(m) < 0.03] = -1
        out["c"] = c
    return out


def mixing(counts, agg):
    """The numpy reference for entropy and purity of a (height, width, ncat) count aggregate.

    entropy: -sum(p ln p) / ln(ncat) over the non-zero shares p = c / n of each pixel, 0 for
    ncat == 1. purity: max(c) / n. Both are NaN where n == 0.
    """
    c = counts.astype(np.float64)
    n = c.sum(axis=-1)
    ncat = counts.shape[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        if agg == "purity":
            h = c.max(axis=-1) / n
        else:
            p = c / n[..., None]
            plogp = np.where(c > 0, p * np.log(np.where(c > 0, p, 1.0)), 0.0)
            h = -plogp.sum(axis=-1) / np.log(ncat) if ncat > 1 else np.zeros(n.shape)
    # Empty pixels get np.nan rather than 0 / 0, whose sign differs between x86 and arm64, so
    # the fixtures are the same bytes on every machine. + 0.0 turns the -0.0 of a pure pixel
    # into 0.0.
    return np.where(n > 0, np.clip(h, 0.0, 1.0) + 0.0, np.nan)


def expected(data, spec, view, xr, yr, w, h, agg):
    if agg in MIXING:
        counts, ranges = expected(data, spec, view, xr, yr, w, h, "count_cat")
        return mixing(counts, agg).astype("<f8"), ranges
    x, y = data["x"], data["y"]
    v = data.get("v")
    if view == "float32":
        x, y, xr, yr = f32_view(x, y, xr, yr)
        v = None if v is None else v.astype(np.float32)
    df = pd.DataFrame({"x": x, "y": y})
    if v is not None:
        df["v"] = v
    if agg == "count_cat":
        # datashader counts code -1 (missing) in the last category; every backend here skips
        # it instead, so the expectation leaves those rows out.
        keep = data["c"] >= 0
        df = df[keep].copy()
        df["c"] = pd.Categorical.from_codes(data["c"][keep], categories=list(range(spec["ncat"])))
        red = ds.by("c", ds.count())
    elif agg == "count":
        red = ds.count("v") if v is not None else ds.count()
    else:
        red = getattr(ds, agg)("v")
    cvs = ds.Canvas(plot_width=w, plot_height=h, x_range=xr, y_range=yr)
    out = cvs.points(df, "x", "y", agg=red).values
    if agg in ("count", "count_cat"):
        return out.astype("<u4"), (xr, yr)
    # inf + -inf gives a negative NaN on x86 and a positive one on arm64: write one NaN so the
    # fixtures are the same bytes on every machine.
    out = np.where(np.isnan(out), np.nan, out)
    return out.astype("<f8"), (xr, yr)


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def load_committed(name):
    """A dataset as committed: regenerating it can differ in the last bits across platforms,
    since numpy's normal sampler goes through the platform's libm."""
    cols = json.loads((HERE / "manifest.json").read_text())["datasets"][name]["columns"]
    dtypes = {"float64": "<f8", "int32": "<i4"}
    return {k: np.fromfile(HERE / c["file"], dtype=dtypes[c["dtype"]]) for k, c in cols.items()}


def line_cases():
    import xarray as xr
    from datashader.datatypes import RaggedArray

    # Binary fractions keep both vertices and clipped intersections away from
    # ambiguous pixel edges. The canvas covers [0, 6] x [0, 5].
    nan = np.nan
    x = np.array(
        [
            [-2.25, 2.25, 7.25, nan, 3.25, 3.25],
            [5.75, 1.25, 1.125, 1.375, -2.25, -3.25],
            [0.25, 4.25, 5.25, 3.25, 0.25, 0.25],
        ]
    )
    y = np.array(
        [
            [1.25, 1.25, 1.25, 2.25, -2.25, 6.25],
            [4.25, 2.25, 2.125, 2.375, 4.25, 2.25],
            [0.25, 4.25, 2.25, 1.25, nan, 4.25],
        ]
    )
    offsets = [0, 6, 6, 7, 12, 18]
    for name in (
        "LineAxis0",
        "LineAxis0Multi",
        "LinesAxis1",
        "LinesAxis1XConstant",
        "LinesAxis1YConstant",
        "LinesAxis1Ragged",
        "LineAxis1Geometry",
        "LinesXarrayCommonX",
    ):
        axis = int(not name.startswith("LineAxis0"))
        xs, ys = x, y
        if name == "LineAxis0":
            xs, ys = x.ravel(), y.ravel()
        elif name in ("LinesAxis1XConstant", "LinesXarrayCommonX"):
            xs = x[2]
        elif name == "LinesAxis1YConstant":
            ys = y[1]
        ragged = name in ("LinesAxis1Ragged", "LineAxis1Geometry")
        rows = len(offsets) - 1 if ragged else len(x) if axis else xs.shape[-1]
        v = np.resize([1.25, -2.0, 4.125, nan, 0.75], rows)
        codes = np.arange(rows) % 2
        df = pd.DataFrame(dict(v=v, c=pd.Categorical(codes)))
        kw = dict(axis=axis)
        if ragged:
            xs, ys = x.ravel(), y.ravel()
            parts = [slice(a, b) for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
            if name == "LineAxis1Geometry" and ds.core.spatialpandas:
                from spatialpandas import GeoDataFrame
                from spatialpandas.geometry import LineArray

                xy = np.column_stack((xs, ys))
                df = GeoDataFrame(df.assign(g=LineArray([xy[p].ravel() for p in parts])))
                kw = dict(geometry="g")
            else:
                for key, arr in [("x", xs), ("y", ys)]:
                    df[key] = RaggedArray([arr[p] for p in parts])
                    kw[key] = key
        else:
            for key, arr in [("x", xs), ("y", ys)]:
                if arr.ndim == 1:
                    if axis:
                        kw[key] = arr
                    else:
                        df[key] = arr
                        kw[key] = key
                else:
                    columns = arr.T if axis else arr
                    kw[key] = [f"{key}{i}" for i in range(len(columns))]
                    for col, values in zip(kw[key], columns, strict=True):
                        df[col] = values
        if name == "LinesXarrayCommonX":
            dataset = xr.Dataset(dict(y=(("r", "x"), ys), v=("r", v)), coords=dict(x=xs, r=np.arange(rows)))
        expected = {}
        canvas = ds.Canvas(6, 5, (0.0, 6.0), (0.0, 5.0))
        for reduction in [*REDUCTIONS, "count_v", "count_cat"]:
            agg = {"count": ds.count(), "count_v": ds.count("v"), "count_cat": ds.count_cat("c")}.get(reduction)
            if agg is None:
                agg = getattr(ds, reduction)("v")
            # xarray has no pandas categorical column. Use its equivalent
            # XConstant layout for the category reference.
            if name == "LinesXarrayCommonX" and reduction != "count_cat":
                grid = canvas.line(dataset, "x", "y", agg)
            else:
                grid = canvas.line(df, agg=agg, **kw)
            expected[reduction] = grid.values.ravel().tolist()
        yield dict(
            name=name,
            rows=rows,
            axis=axis,
            x=xs.ravel().tolist(),
            y=ys.ravel().tolist(),
            v=v.tolist(),
            codes=codes.tolist(),
            offsets=offsets if ragged else None,
            expected=expected,
        )


# Polygon and multipoint fixtures: a canvas with one data unit per pixel, whose bounds are
# exact in float32, and one with an irregular scale.
GEOMETRY_CANVASES = [
    ((0.0, 12.0), (0.0, 10.0), 12, 10, "12x10"),
    ((-1.7, 13.1), (-0.9, 11.3), 17, 13, "17x13"),
]
GEOMETRY_REDUCTIONS = [*REDUCTIONS, "count_v", "count_cat"]
GEOMETRY_NCAT = 3


def _pixel(v, lo, hi, n):
    return (np.asarray(v, dtype=np.float64) - lo) * (n / (hi - lo))


def _near(f, margin=EDGE_MARGIN):
    return np.abs(f - np.round(f)) < margin


def _vertex_ties(xy, canvases=GEOMETRY_CANVASES):
    """Vertices near a pixel edge or centre inside a canvas, except exactly on its bounds."""
    for xr, yr, w, h, _ in canvases:
        for v, (lo, hi), n in [(xy[:, 0], xr, w), (xy[:, 1], yr, h)]:
            f = _pixel(v, lo, hi, n)
            inside = (v > lo) & (v < hi)
            if (inside & (_near(f) | _near(f - 0.5))).any():
                return True
            if (((v == lo) | (v == hi)) & _near(f - 0.5)).any():
                return True
    return False


def _polygon_ties(rings):
    """Whether float32 coordinates or float32 edge arithmetic could change a pixel of this
    polygon: a vertex near a pixel edge or centre, an edge that float32 could make
    horizontal, or an edge crossing a row of pixel centres near one of them."""
    if rings and _vertex_ties(np.concatenate(rings)):
        return True
    for xr, yr, w, h, _ in GEOMETRY_CANVASES:
        for ring in rings:
            cx = _pixel(ring[:, 0], *xr, w) - 0.5
            cy = _pixel(ring[:, 1], *yr, h) - 0.5
            for x0, y0, x1, y1 in zip(cx[:-1], cy[:-1], cx[1:], cy[1:], strict=True):
                if y0 != y1 and abs(y1 - y0) < 1e-5:
                    return True
                lo, hi = sorted((y0, y1))
                for yi in range(max(0, int(np.ceil(lo))), min(h, int(np.floor(hi)) + 1)):
                    # A shallow edge moves its crossing further when a vertex moves.
                    slope = abs((x1 - x0) / (y1 - y0))
                    xc = x0 + (yi - y0) * (x1 - x0) / (y1 - y0)
                    if -1 <= xc <= w and _near(xc, EDGE_MARGIN * (1 + slope)):
                        return True
    return False


def _area(ring):
    """Twice the signed shoelace area, positive when counterclockwise."""
    r = np.asarray(ring, dtype=np.float64)
    return np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1])


def _ring(points, ccw=True):
    """A closed ring with the requested orientation."""
    r = np.array(points, dtype=np.float64)
    if (_area(r) > 0) != ccw:
        r = r[::-1]
    return np.vstack([r, r[:1]])


def _oriented(rows):
    """The rows with every shell wound counterclockwise and every hole clockwise, as
    spatialpandas orients them. datashader fills a hole wound like its shell
    (https://github.com/holoviz/datashader/issues/1580) and resolves pixel-centre ties by edge
    direction; datashader-rs fills every polygon as if oriented, which is datashader's result
    on these rows."""

    def orient(ring, ccw):
        area = _area(ring)
        return ring[::-1] if (area < 0 if ccw else area > 0) else ring

    out = []
    for parts in rows:
        if parts is not None:
            parts = [[orient(p[0], True)] + [orient(r, False) for r in p[1:]] for p in parts]
        out.append(parts)
    return out


def _wound_like_shell(parts):
    def sign(ring):
        return np.sign(_area(ring))

    return any(sign(r) != 0 and sign(r) == sign(p[0]) for p in parts or [] for r in p[1:])


def _placed(rng, parts, fixed=False):
    """Move a multipolygon by a small random offset until no vertex or edge is near a tie."""
    shift = np.zeros(2)
    for _ in range(2000):
        moved = [[ring + shift for ring in part] for part in parts]
        if not _polygon_ties([ring for part in moved for ring in part]):
            return moved
        if fixed:
            raise RuntimeError(f"polygon {parts} is near a pixel tie")
        shift = rng.uniform(-0.05, 0.05, 2)
    raise RuntimeError(f"no tie-free position for {parts}")


def _star(rng, cx, cy, r, k):
    angles = np.sort(rng.uniform(0, 2 * np.pi, k))
    radii = r * rng.uniform(0.35, 1.0, k)
    return np.column_stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)])


def polygon_rows(rng):
    """(name, parts) per row. Shells wind counterclockwise and holes clockwise unless the name
    says otherwise; None is a null geometry."""

    def poly(shell, *holes, ccw=True):
        return [_ring(shell, ccw)] + [_ring(h, not ccw) for h in holes]

    rows = [
        ("convex", [poly([(1.3, 1.2), (4.6, 1.7), (2.2, 4.4)])]),
        ("concave", [poly([(6.2, 0.6), (10.7, 0.9), (10.4, 3.8), (8.6, 2.3), (6.6, 3.6)])]),
        (
            "hole",
            [poly([(0.6, 5.3), (5.7, 5.4), (5.4, 9.6), (0.7, 9.3)], [(1.8, 6.4), (3.3, 8.4), (4.2, 6.6)])],
        ),
        (
            "multipolygon",
            [poly([(7.3, 5.2), (8.7, 5.4), (8.1, 6.7)]), poly([(9.6, 7.2), (11.4, 7.6), (10.2, 9.3)])],
        ),
        (
            "overlapping parts",
            [
                poly([(6.4, 4.3), (9.6, 4.6), (9.3, 8.8), (6.7, 8.4)]),
                poly([(8.3, 6.2), (11.6, 6.4), (11.3, 9.7), (8.6, 9.4)]),
            ],
        ),
        ("overlapping rows", [poly([(2.6, 3.3), (7.7, 2.6), (6.3, 6.8), (3.4, 6.1)])]),
        ("clipped left", [poly([(-3.3, 2.6), (1.7, 3.2), (1.4, 5.7), (-2.2, 5.3)])]),
        ("clipped right", [poly([(10.6, 3.3), (14.2, 2.8), (13.7, 6.6), (11.3, 5.7)])]),
        ("clipped bottom", [poly([(4.3, -2.6), (7.7, -1.8), (6.6, 1.3), (4.7, 0.8)])]),
        ("clipped top", [poly([(3.4, 8.6), (6.7, 8.3), (7.2, 12.6), (3.7, 13.3)])]),
        ("clipped corner", [poly([(10.7, 8.2), (13.6, 8.6), (13.3, 11.8), (10.3, 11.4)])]),
        ("covers canvas", [poly([(-5.3, -4.2), (17.4, -3.6), (16.7, 14.3), (-4.6, 13.7)])]),
        (
            "outside",
            [
                poly([(-6.3, 1.2), (-2.4, 1.6), (-3.2, 4.3)]),
                poly([(14.6, 1.2), (18.4, 1.6), (17.2, 4.3)]),
                poly([(3.6, -6.2), (8.4, -5.6), (7.2, -2.3)]),
                poly([(3.6, 12.6), (8.4, 13.2), (7.2, 16.3)]),
            ],
        ),
        ("diagonal sliver", [poly([(-2.3, 8.8), (1.15, 12.4), (1.25, 12.3)])]),
        ("horizontal sliver", [poly([(2.2, 7.62), (9.4, 7.66), (9.3, 7.81), (2.3, 7.77)])]),
        ("vertical sliver", [poly([(11.15, 0.3), (11.35, 0.4), (11.4, 4.6), (11.2, 4.5)])]),
        ("one pixel", [poly([(5.2, 0.2), (5.7, 0.3), (5.6, 0.7)])]),
        ("long sliver", [poly([(0.3, 0.15), (11.6, 9.55), (11.62, 9.6), (0.32, 0.2)])]),
        (
            "hole same winding",
            [
                poly([(1.1, 1.1), (6.9, 1.2), (6.8, 4.9), (1.2, 4.8)])[:1]
                + [_ring([(2.1, 2.2), (4.9, 2.1), (4.8, 3.9), (2.2, 3.8)])]
            ],
        ),
        ("clockwise shell", [poly([(7.2, 1.3), (11.3, 1.6), (10.6, 4.4)], ccw=False)]),
        ("bowtie", [[np.array([(1.3, 5.2), (5.6, 9.3), (5.7, 5.3), (1.4, 9.4), (1.3, 5.2)])]]),
        (
            "island in hole",
            [
                poly(
                    [(6.3, 5.3), (11.7, 5.4), (11.6, 9.7), (6.4, 9.6)],
                    [(7.2, 6.2), (10.8, 6.3), (10.7, 8.8), (7.3, 8.7)],
                )
                + [_ring([(8.2, 7.1), (9.8, 7.2), (9.1, 8.1)])]
            ],
        ),
        ("empty", []),
        ("null", None),
    ]
    out = []
    for name, parts in rows:
        out.append((name, None if parts is None else _placed(rng, parts)))
    # Exactly on the upper bounds of the 12x10 canvas, which are exact in float32 too.
    out.append(("on bounds", _placed(rng, [poly([(9.3, 8.4), (12.0, 8.7), (12.0, 10.0), (9.6, 10.0)])], fixed=True)))
    for i in range(200):
        cx, cy = rng.uniform(-2.0, 14.0), rng.uniform(-2.0, 12.0)
        parts = []
        for _ in range(1 if rng.random() < 0.8 else int(rng.integers(2, 4))):
            px, py = cx + rng.uniform(-2, 2), cy + rng.uniform(-2, 2)
            r = rng.uniform(0.3, 2.5)
            shell = _star(rng, px, py, r, int(rng.integers(3, 10)))
            part = [_ring(shell)]
            if rng.random() < 0.2:
                part.append(_ring(_star(rng, px, py, 0.3 * r, int(rng.integers(3, 6))), ccw=False))
            parts.append(part)
        out.append((f"random {i}", _placed(rng, parts)))
    # Holes wound like their shell, which datashader fills (see _oriented).
    square = [(7.4, 5.3), (11.6, 5.2), (11.7, 9.6), (7.3, 9.7)]
    inner = [(8.3, 6.4), (10.6, 6.3), (10.7, 8.6), (8.4, 8.7)]
    out.append(("clockwise shell, hole same winding", _placed(rng, [[_ring(square, False), _ring(inner, False)]])))
    out.append(
        (
            "multipolygon, hole same winding",
            _placed(
                rng,
                [
                    [
                        _ring([(0.4, 0.3), (4.6, 0.4), (4.5, 4.6), (0.3, 4.4)]),
                        _ring([(1.3, 1.4), (3.6, 1.2), (2.4, 3.3)]),
                    ],
                    poly([(5.3, 0.4), (9.6, 0.6), (9.4, 4.7), (5.4, 4.3)], [(6.3, 1.3), (8.6, 1.4), (7.4, 3.6)]),
                ],
            ),
        )
    )
    return out


def _ragged(rows):
    """Interleaved vertices and GeoArrow multipolygon offsets (rings, polygons,
    multipolygons) for rows of parts of rings."""
    xy, rings, polygons, multi = [], [0], [0], [0]
    for parts in rows:
        for part in parts or []:
            for ring in part:
                xy.append(ring)
                rings.append(rings[-1] + len(ring))
            polygons.append(len(rings) - 1)
        multi.append(len(polygons) - 1)
    xy = np.concatenate(xy) if xy else np.empty((0, 2))
    return xy, rings, polygons, multi


def _values(rng, n):
    v = rng.integers(-400, 800, n) / 8.0
    v[rng.random(n) < 0.05] = np.nan
    return v, rng.integers(0, GEOMETRY_NCAT, n).astype(np.int32)


def _geometry_reference(kind, rows, v, codes, canvas, reduction):
    """datashader's aggregate via GeoPandas, checked against the same rows via spatialpandas."""
    import geopandas
    import shapely
    import spatialpandas
    from spatialpandas.geometry import MultiPointArray, MultiPolygonArray

    xr, yr, w, h, _ = canvas
    cvs = ds.Canvas(w, h, xr, yr)
    agg = {"count": ds.count(), "count_v": ds.count("v"), "count_cat": ds.by("c", ds.count())}.get(reduction)
    if agg is None:
        agg = getattr(ds, reduction)("v")
    cols = dict(v=v, c=pd.Categorical.from_codes(codes, categories=list(range(GEOMETRY_NCAT))))
    if kind == "polygon":
        rows = _oriented(rows)
        geoms = [
            None if parts is None else shapely.MultiPolygon([shapely.Polygon(p[0], p[1:]) for p in parts])
            for parts in rows
        ]
        flat = [None if parts is None else [[ring.ravel() for ring in p] for p in parts] for parts in rows]
        sp = MultiPolygonArray(flat)
        draw = lambda df: cvs.polygons(df, "geometry", agg=agg)  # noqa: E731
    else:
        points = kind == "point"
        geoms = [
            None if pts is None else (shapely.Point(pts[0]) if points else shapely.MultiPoint(pts)) for pts in rows
        ]
        sp = MultiPointArray([None if pts is None else np.asarray(pts).ravel() for pts in rows])
        if points:
            from spatialpandas.geometry import PointArray

            sp = PointArray([None if pts is None else np.asarray(pts[0]) for pts in rows])
        draw = lambda df: cvs.points(df, geometry="geometry", agg=agg)  # noqa: E731
    want = draw(geopandas.GeoDataFrame(cols, geometry=geoms)).values
    other = draw(spatialpandas.GeoDataFrame(dict(cols, geometry=sp))).values
    assert np.array_equal(want, other, equal_nan=True), (kind, reduction, canvas[-1])
    return want


def _geometry_expected(kind, rows, v, codes):
    expected = {}
    for canvas in GEOMETRY_CANVASES:
        out = {}
        for reduction in GEOMETRY_REDUCTIONS:
            grid = _geometry_reference(kind, rows, v, codes, canvas, reduction)
            out[reduction] = np.where(np.isnan(grid), np.nan, grid).ravel().tolist()
        expected[canvas[-1]] = out
    return expected


def _recompute(kind, case):
    """A committed geometry case with datashader's grids recomputed from its stored rows:
    regenerating the rows can differ in the last bits across platforms, since the random
    polygons go through libm."""
    xy = np.array([np.nan if v is None else v for v in case["xy"]], dtype=np.float64).reshape(-1, 2)

    def split(items, offsets):
        return [items[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]

    if kind == "polygon":
        groups = split(split(split(xy, case["rings"]), case["polygons"]), case["multipolygons"])
    else:
        groups = [list(pts) for pts in split(xy, case["offsets"])]
    rows = [None if i in case["nulls"] else g for i, g in enumerate(groups)]
    v = np.array([np.nan if x is None else x for x in case["v"]], dtype=np.float64)
    out = dict(case, expected=_geometry_expected(kind, rows, v, np.array(case["codes"], dtype=np.int32)))
    if kind == "polygon":
        out["datashader_differs"] = _datashader_differs(case["names"], rows)
    return out


def _datashader_differs(names, rows):
    """Names of the rows where datashader, from GeoPandas and from an unoriented spatialpandas
    array, fills a hole wound like its shell that the expected grids leave empty."""
    import geopandas
    import shapely
    import spatialpandas
    from spatialpandas.geometry import MultiPolygonArray

    xr, yr, w, h, _ = GEOMETRY_CANVASES[0]
    cvs = ds.Canvas(w, h, xr, yr)
    differs = []
    for name, parts in zip(names, rows, strict=True):
        if not _wound_like_shell(parts):
            continue
        want = _geometry_reference("polygon", [parts], np.ones(1), np.zeros(1, np.int32), GEOMETRY_CANVASES[0], "count")
        geoms = [shapely.MultiPolygon([shapely.Polygon(p[0], p[1:]) for p in parts])]
        sp = MultiPolygonArray([[[ring.ravel() for ring in p] for p in parts]])
        got = [
            cvs.polygons(df, "geometry", agg=ds.count()).values
            for df in (geopandas.GeoDataFrame(geometry=geoms), spatialpandas.GeoDataFrame(dict(geometry=sp)))
        ]
        assert np.array_equal(*got), name
        if not np.array_equal(got[0], want):
            assert (got[0] >= want).all(), name
            differs.append(name)
    assert all(name in differs for name in names if "hole same winding" in name), differs
    return differs


# Polygons with edges exactly through pixel centres, kept apart from the tie-free cases: a
# float32 GPU kernel need not match them. datashader counts such a centre only for an edge
# pointing up, so its result depends on winding; datashader-rs gives the oriented result.
TIE_CASES = [
    ("clockwise triangle, hypotenuse through pixel centres", [[(0.0, 0.0), (0.0, 4.0), (4.0, 0.0), (0.0, 0.0)]]),
    ("counterclockwise triangle, hypotenuse through pixel centres", [[(0.0, 0.0), (4.0, 0.0), (0.0, 4.0), (0.0, 0.0)]]),
]


def _tie_cases():
    """datashader's count on each tie case as given and oriented (4x4 over [0, 4] by [0, 4])."""
    import geopandas
    import shapely
    import spatialpandas
    from spatialpandas.geometry import PolygonArray

    cvs = ds.Canvas(4, 4, (0.0, 4.0), (0.0, 4.0))

    def count(rings):
        frames = [
            geopandas.GeoDataFrame(geometry=[shapely.Polygon(rings[0], rings[1:])]),
            spatialpandas.GeoDataFrame(dict(geometry=PolygonArray([[r.ravel() for r in rings]]))),
        ]
        got = [cvs.polygons(df, "geometry", agg=ds.count()).values for df in frames]
        assert np.array_equal(*got), rings
        return got[0]

    out = []
    for name, rings in TIE_CASES:
        rings = [np.array(r, dtype=np.float64) for r in rings]
        given, oriented = count(rings), count(_oriented([[rings]])[0][0])
        out.append(
            dict(
                name=name,
                x_range=[0.0, 4.0],
                y_range=[0.0, 4.0],
                width=4,
                height=4,
                xy=np.concatenate(rings).ravel().tolist(),
                rings=np.cumsum([0] + [len(r) for r in rings]).tolist(),
                expected=oriented.tolist(),
                datashader=given.tolist(),
            )
        )
    return out


def polygon_cases(committed=False):
    if committed:
        return dict(
            _recompute("polygon", json.loads((HERE / "polygons.json").read_text())), pixel_centre_ties=_tie_cases()
        )
    rng = np.random.default_rng(10)
    named = polygon_rows(rng)
    names = [n for n, _ in named]
    rows = [parts for _, parts in named]
    v, codes = _values(rng, len(rows))
    xy, rings, polygons, multi = _ragged(rows)
    return dict(
        canvases=[[list(xr), list(yr), w, h, label] for xr, yr, w, h, label in GEOMETRY_CANVASES],
        names=names,
        rows=len(rows),
        nulls=[i for i, parts in enumerate(rows) if parts is None],
        xy=xy.ravel().tolist(),
        rings=rings,
        polygons=polygons,
        multipolygons=multi,
        v=v.tolist(),
        codes=codes.tolist(),
        expected=_geometry_expected("polygon", rows, v, codes),
        datashader_differs=_datashader_differs(names, rows),
        pixel_centre_ties=_tie_cases(),
    )


def _safe_vertex(rng, lo=(-3.0, -2.0), hi=(15.0, 13.0)):
    for _ in range(1000):
        p = rng.uniform(lo, hi)
        if not _vertex_ties(p[None]):
            return p
    raise RuntimeError("no tie-free vertex")


def multipoint_cases(committed=False):
    if committed:
        return [_recompute(c["kind"], c) for c in json.loads((HERE / "multipoints.json").read_text())]
    rng = np.random.default_rng(11)
    (x0, x1), (y0, y1), *_ = GEOMETRY_CANVASES[0]
    # The upper bounds take the previous pixel, the lower ones the first; just inside and
    # clearly outside each bound too.
    bounds = [(x0, 4.3), (x1, 4.3), (6.3, y0), (6.3, y1), (x1, y1), (x0, y0), (x1 + 0.25, 4.3), (6.3, y0 - 0.25)]
    multi = [[_safe_vertex(rng) for _ in range(int(rng.integers(1, 7)))] for _ in range(60)]
    # No partly NaN multipoint: datashader's GeoPandas path drops it whole (its spatial index
    # has no bounds for it) while the spatialpandas path draws the finite vertices.
    multi += [bounds[:4], bounds[4:], [], None]
    single = [[_safe_vertex(rng)] for _ in range(150)]
    single += [[b] for b in bounds] + [[(np.nan, np.nan)], None]
    cases = []
    for kind, rows in [("multipoint", multi), ("point", single)]:
        v, codes = _values(rng, len(rows))
        offsets = [0]
        for pts in rows:
            offsets.append(offsets[-1] + len(pts or []))
        xy = np.array([p for pts in rows for p in pts or []], dtype=np.float64).reshape(-1, 2)
        cases.append(
            dict(
                kind=kind,
                canvases=[[list(xr), list(yr), w, h, label] for xr, yr, w, h, label in GEOMETRY_CANVASES],
                rows=len(rows),
                nulls=[i for i, pts in enumerate(rows) if pts is None],
                xy=xy.ravel().tolist(),
                offsets=offsets,
                v=v.tolist(),
                codes=codes.tolist(),
                expected=_geometry_expected(kind, rows, v, codes),
            )
        )
    return cases


# ---------------------------------------------------------------- geo: longitude and latitude
#
# Datasets in degrees and views over slippy-map tiles (or boxes in degrees), with datashader
# on `datashader.utils.lnglat_to_meters` of the same points as the oracle. Every dataset
# spans the globe, so float32 offsets from one per-dataset origin cannot resolve the city
# and street views: the generator checks that such a float32 oracle differs there.

HALF_WORLD = np.pi * 6378137
MAX_LATITUDE = 85.0511287798066
GEO_REDUCTIONS = ["count", "sum", "mean"]
GEO_SIZE = (48, 40)


def lnglat_to_meters(lng, lat):
    from datashader.utils import lnglat_to_meters

    with np.errstate(divide="ignore", invalid="ignore"):
        return lnglat_to_meters(np.asarray(lng, dtype=np.float64), np.asarray(lat, dtype=np.float64))


def tile_ranges(zoom, lng, lat):
    """Metre ranges of the slippy tile at ``zoom`` holding (lng, lat); row 0 is the north."""
    size = 2 * HALF_WORLD / 2**zoom
    x, y = lnglat_to_meters(lng, lat)
    col, row = int((x + HALF_WORLD) // size), int((HALF_WORLD - y) // size)
    return (col * size - HALF_WORLD, (col + 1) * size - HALF_WORLD), (
        HALF_WORLD - (row + 1) * size,
        HALF_WORLD - row * size,
    )


def lnglat_ranges(xr, yr):
    """Metre ranges of ranges in degrees, latitudes clamped to the Web Mercator square."""
    lat = np.clip(np.asarray(yr, dtype=np.float64), -MAX_LATITUDE, MAX_LATITUDE)
    x, y = lnglat_to_meters(np.asarray(xr, dtype=np.float64), lat)
    return (float(x[0]), float(x[1])), (float(y[0]), float(y[1]))


# name: points as (share, centre lng, centre lat, sigma in degrees), then the views as
# ("tile", zoom) over the tile holding the centre, or ("lnglat", x_range, y_range).
GEO_DATASETS = {
    "global": {
        "seed": 10,
        "n": 5000,
        "centre": (10.0, 45.0),
        "clusters": [],
        "views": [("tile", 0), ("lnglat", (-180.0, 180.0), (-90.0, 90.0)), ("tile", 3)],
    },
    "city": {
        "seed": 11,
        "n": 5000,
        "centre": (13.405, 52.52),
        "clusters": [(0.8, 0.03, 0.02)],
        "views": [("tile", 11), ("tile", 13), ("lnglat", (13.38, 13.43), (52.51, 52.53))],
    },
    "street": {
        "seed": 12,
        "n": 5000,
        "centre": (-73.9857, 40.7484),
        "clusters": [(0.5, 4e-4, 3e-4), (0.3, 4e-5, 3e-5)],
        "views": [("tile", 18), ("tile", 20), ("lnglat", (-73.98585, -73.98555), (40.74835, 40.74855))],
    },
}


def geo_views(spec):
    """(label, x_range, y_range as given, range_coordinates, metre x_range, metre y_range)."""
    out = []
    for v in spec["views"]:
        if v[0] == "tile":
            xr, yr = tile_ranges(v[1], *spec["centre"])
            out.append((f"z{v[1]}", xr, yr, "mercator", xr, yr))
        else:
            mxr, myr = lnglat_ranges(v[1], v[2])
            out.append(("lnglat", v[1], v[2], "lnglat", mxr, myr))
    return out


def near_any_edge(v, lo, hi, n):
    """Within EDGE_MARGIN pixels of any pixel edge, the range bounds included."""
    f = (np.asarray(v, dtype=np.float64) - lo) * (n / (hi - lo))
    with np.errstate(invalid="ignore"):
        return (f > -1) & (f < n + 1) & (np.abs(f - np.round(f)) < EDGE_MARGIN)


def make_geo_dataset(spec):
    rng = np.random.default_rng(spec["seed"])
    n = spec["n"]
    lng = rng.uniform(-180.0, 180.0, n)
    # Past the Web Mercator square on both sides, so some points project outside every view.
    lat = rng.uniform(-89.0, 89.0, n)
    start = 0
    for share, sx, sy in spec["clusters"]:
        k = int(share * n)
        lng[start : start + k] = spec["centre"][0] + rng.normal(0, sx, k)
        lat[start : start + k] = spec["centre"][1] + rng.normal(0, sy, k)
        start += k
    lng[rng.random(n) < 0.01] = np.nan
    lat[rng.random(n) < 0.01] = np.nan
    # The poles: +90 projects far north of the square and -90 to -inf.
    lat[-2:] = [90.0, -90.0]
    x, y = lnglat_to_meters(lng, lat)
    bad = np.zeros(n, dtype=bool)
    w, h = GEO_SIZE
    for *_, mxr, myr in geo_views(spec):
        bad |= near_any_edge(x, *mxr, w) | near_any_edge(y, *myr, h)
    lng, lat = lng[~bad], lat[~bad]
    m = len(lng)
    v = rng.integers(-400, 800, m) / 8.0
    v[rng.random(m) < 0.02] = np.nan
    return {"x": lng, "y": lat, "v": v}


def geo_expected(data, mxr, myr, agg, view="float64"):
    x, y = lnglat_to_meters(data["x"], data["y"])
    v = data["v"]
    xr, yr = mxr, myr
    if view == "float32":
        # One origin for the whole dataset, as cartesian uploads store points.
        fx, fy = np.isfinite(x), np.isfinite(y)
        ox, oy = float(x[fx].min()), float(y[fy].min())
        x, y = (x - ox).astype(np.float32), (y - oy).astype(np.float32)
        xr = tuple(float(np.float32(b - ox)) for b in mxr)
        yr = tuple(float(np.float32(b - oy)) for b in myr)
    df = pd.DataFrame({"x": x, "y": y, "v": v})
    red = ds.count("v") if agg == "count" else getattr(ds, agg)("v")
    w, h = GEO_SIZE
    out = ds.Canvas(plot_width=w, plot_height=h, x_range=xr, y_range=yr).points(df, "x", "y", agg=red).values
    if agg == "count":
        return out.astype("<u4")
    return np.where(np.isnan(out), np.nan, out).astype("<f8")


def load_committed_geo(name):
    cols = json.loads((HERE / "geo" / "manifest.json").read_text())["datasets"][name]["columns"]
    return {k: np.fromfile(HERE / c["file"], dtype="<f8") for k, c in cols.items()}


def geo_files(committed=False):
    """``geo/manifest.json`` in the layout of ``manifest.json`` (file paths relative to this
    directory, ``x`` the longitude and ``y`` the latitude), with one ``float64`` expectation
    per case, and its files."""
    files = {}
    manifest = {
        "version": 1,
        "generator": "tests/fixtures/parity/generate.py",
        "datashader": ds.__version__,
        "edge_margin": EDGE_MARGIN,
        "coordinates": "lnglat",
        "datasets": {},
        "cases": [],
    }
    w, h = GEO_SIZE
    # Like the datasets, the metre ranges of views given in degrees go through the platform's
    # tan and log, which can round one ulp apart: --check uses the committed ones.
    before = {}
    if committed:
        for c in json.loads((HERE / "geo" / "manifest.json").read_text())["cases"]:
            before[c["id"].rsplit("-", 1)[0]] = c
    for name, spec in GEO_DATASETS.items():
        data = load_committed_geo(name) if committed else make_geo_dataset(spec)
        cols = {}
        for col, arr in data.items():
            fname = f"geo/data/{name}_{col}.f64"
            b = arr.astype("<f8").tobytes()
            files[fname] = b
            cols[col] = {"file": fname, "dtype": "float64", "sha256": sha256(b)}
        manifest["datasets"][name] = {"n": len(data["x"]), "ncat": 0, "origin": [0.0, 0.0], "columns": cols}
        for label, xr, yr, coords, mxr, myr in geo_views(spec):
            # The per-dataset float32 offsets that cartesian uploads use lose these views.
            lost = int(
                (geo_expected(data, mxr, myr, "count", "float32") != geo_expected(data, mxr, myr, "count")).sum()
            )
            if name != "global":
                assert lost > 0, (name, label)
            old = before.get(f"geo-{name}-{label}")
            if old is not None:
                cxr, cyr = tuple(old["mercator"]["x_range"]), tuple(old["mercator"]["y_range"])
                np.testing.assert_allclose(cxr + cyr, mxr + myr, rtol=1e-15, atol=0)
                mxr, myr, lost = cxr, cyr, old["float32_offset_cells_differ"]
            for agg in GEO_REDUCTIONS:
                cid = f"geo-{name}-{label}-{agg}"
                arr = geo_expected(data, mxr, myr, agg)
                assert arr.shape == (h, w), cid
                ext = "u32" if arr.dtype.kind == "u" else "f64"
                fname = f"geo/expected/{cid}.{ext}"
                b = arr.tobytes()
                files[fname] = b
                manifest["cases"].append(
                    {
                        "id": cid,
                        "dataset": name,
                        "agg": agg,
                        "width": w,
                        "height": h,
                        "x_range": list(xr),
                        "y_range": list(yr),
                        "range_coordinates": coords,
                        "mercator": {"x_range": list(mxr), "y_range": list(myr)},
                        "float32_offset_cells_differ": lost,
                        "expected": {
                            "float64": {
                                "file": fname,
                                "dtype": "uint32" if ext == "u32" else "float64",
                                "shape": [h, w],
                                "sha256": sha256(b),
                                "x_range": list(mxr),
                                "y_range": list(myr),
                            }
                        },
                    }
                )
    files["geo/manifest.json"] = (json.dumps(manifest, indent=1) + "\n").encode()
    return files


# Track fixtures: random walks on a canvas of one data unit per pixel, vertices on odd
# multiples of 1/32 so none lies on a pixel edge, values multiples of 1/8 so every sum is exact.
TRACK_CANVAS = ((0.0, 32.0), (0.0, 24.0), 32, 24)
TRACK_REDUCTIONS = ["count", "any", "sum", "max", "mean", "count_cat", "count_tracks"]
TRACK_NCAT = 3


def _track_points(seed=11, ntracks=18):
    rng = np.random.default_rng(seed)
    frames = []
    for k in range(ntracks):
        n = 1 if k == 4 else int(rng.integers(2, 40))
        start = rng.uniform((-2, -2), (34, 26))
        steps = rng.normal(0, 1.4, (n, 2))
        steps[0] = 0
        # Teleports that max_jump breaks, and pauses that max_gap breaks.
        steps[rng.random(n) < 0.06] += rng.choice([-9.0, 9.0], 2)
        xy = np.floor((start + steps.cumsum(0)) * 16) / 16 + 1 / 32
        dt = rng.integers(1, 20, n)
        dt[rng.random(n) < 0.08] += 400
        t = 1_700_000_000_000 + np.cumsum(dt) * 1000
        frames.append(
            pd.DataFrame(
                dict(
                    x=xy[:, 0],
                    y=xy[:, 1],
                    id=(k * 7919) % 1000 + 100_000,
                    t=t,
                    v=rng.integers(-16, 40, n) / 8,
                    c=rng.integers(0, TRACK_NCAT, n),
                )
            )
        )
    df = pd.concat(frames, ignore_index=True)
    df.loc[rng.choice(len(df), 3, replace=False), "x"] = np.nan
    return df


def _track_parts(df, max_gap, max_jump):
    """``[(id, [part, ...]), ...]`` in order of first appearance, each part a frame of the
    track's rows in time order (stable), split where consecutive rows are further apart."""
    out = []
    for key in pd.unique(df["id"].dropna()):
        g = df[df["id"] == key]
        if "t" in g:
            g = g.sort_values("t", kind="stable")
        cut = np.zeros(len(g), bool)
        if max_gap is not None and "t" in g:
            dt = np.diff(g["t"].to_numpy())
            cut[1:] |= dt > max_gap
        if max_jump is not None:
            d = np.hypot(np.diff(g["x"].to_numpy()), np.diff(g["y"].to_numpy()))
            cut[1:] |= d > max_jump
        starts = [0, *np.flatnonzero(cut), len(g)]
        out.append((key, [g.iloc[a:b] for a, b in zip(starts[:-1], starts[1:], strict=True)]))
    return out


def _separated(parts):
    gap = pd.DataFrame(dict(x=[np.nan], y=[np.nan], v=[np.nan], c=[0]))
    frames = [f for p in parts for f in (p[["x", "y", "v", "c"]], gap)]
    df = pd.concat(frames, ignore_index=True)
    df["c"] = pd.Categorical(df["c"].astype(int), categories=range(TRACK_NCAT))
    return df


def _track_geometry(parts):
    """Each part as shapely pieces: runs of finite vertices, a lone vertex as a point."""
    import shapely

    pieces = []
    for p in parts:
        xy = p[["x", "y"]].to_numpy()
        ok = np.isfinite(xy).all(1)
        run = []
        for v, fine in zip(xy, ok, strict=True):
            if fine:
                run.append(v)
                continue
            if run:
                pieces.append(shapely.LineString(run) if len(run) > 1 else shapely.Point(run[0]))
            run = []
        if run:
            pieces.append(shapely.LineString(run) if len(run) > 1 else shapely.Point(run[0]))
    return pieces


TRACK_REGIONS = [
    {"type": "box", "x_range": [9.3, 14.1], "y_range": [6.2, 9.7]},
    {"type": "box", "x_range": [24.1, 24.7], "y_range": [-3.0, 30.0]},
    {"type": "polygon", "polygon": [[3.1, 3.3], [15.2, 5.1], [8.4, 9.6], [16.3, 17.2], [2.2, 14.1]]},
    {"type": "circle", "x": 20.3, "y": 11.7, "r": 2.6},
    {"type": "circle", "x": 6.3, "y": 17.4, "r": 0.7},
]


def _plain(v):
    return v.item() if isinstance(v, np.generic) else v


def _track_case(name, df, *, max_gap=None, max_jump=None, coordinates="cartesian"):
    import shapely

    src = df
    if coordinates == "lnglat":
        from datashader.utils import lnglat_to_meters

        mx, my = lnglat_to_meters(df["x"].to_numpy(), df["y"].to_numpy())
        df = df.assign(x=mx, y=my)
        (x0, x1), (y0, y1), w, h = _lnglat_canvas()
        xr, yr = lnglat_to_meters(np.array([x0, x1]), np.array([y0, y1]))
        xr, yr = tuple(xr), tuple(yr)
    else:
        xr, yr, w, h = TRACK_CANVAS
    tracks = _track_parts(df, max_gap, max_jump)
    canvas = ds.Canvas(w, h, xr, yr)
    expected = {}
    everything = _separated([p for _, parts in tracks for p in parts])
    for reduction in TRACK_REDUCTIONS:
        if reduction == "count_tracks":
            grid = sum(
                canvas.line(_separated(parts), "x", "y", agg=ds.any()).values.astype(np.uint32) for _, parts in tracks
            )
        else:
            agg = {"count": ds.count(), "any": ds.any(), "count_cat": ds.count_cat("c")}.get(reduction)
            grid = canvas.line(everything, "x", "y", agg=agg or getattr(ds, reduction)("v")).values
        expected[reduction] = np.asarray(grid).ravel().tolist()
    selections = []
    geometry = [(key, shapely.GeometryCollection(_track_geometry(parts))) for key, parts in tracks]
    for region in [] if coordinates == "lnglat" else TRACK_REGIONS:
        if region["type"] == "box":
            shape = shapely.box(region["x_range"][0], region["y_range"][0], region["x_range"][1], region["y_range"][1])
            hit = [key for key, g in geometry if g.intersects(shape)]
        elif region["type"] == "polygon":
            shape = shapely.Polygon(region["polygon"])
            hit = [key for key, g in geometry if g.intersects(shape)]
        else:
            centre = shapely.Point(region["x"], region["y"])
            hit = [key for key, g in geometry if not g.is_empty and g.distance(centre) <= region["r"]]
        selections.append({**region, "ids": [_plain(k) for k in hit]})
    high = df["v"] > 4.5
    selections.append(
        {
            "type": "rows",
            "rows": np.flatnonzero(high).tolist(),
            "ids": [_plain(k) for k in pd.unique(df["id"][high].dropna())],
        }
    )
    index = pd.RangeIndex(len(src))
    return dict(
        name=name,
        coordinates=coordinates,
        x=src["x"].tolist(),
        y=src["y"].tolist(),
        id=[None if pd.isna(i) else _plain(i) for i in src["id"]],
        t=src["t"].tolist() if "t" in src else None,
        v=src["v"].tolist(),
        c=src["c"].astype(int).tolist(),
        max_gap=max_gap,
        max_jump=max_jump,
        x_range=list(xr),
        y_range=list(yr),
        width=w,
        height=h,
        ncat=TRACK_NCAT,
        ids=[_plain(key) for key, _ in tracks],
        rows=[[int(index.get_loc(r)) for p in parts for r in p.index] for _, parts in tracks],
        parts=[[len(p) for p in parts] for _, parts in tracks],
        expected=expected,
        selections=selections,
    )


def _lnglat_canvas():
    return (2.0, 7.0), (52.5, 56.0), 32, 24


def track_cases():
    base = _track_points()
    rng = np.random.default_rng(5)
    shuffled = base.iloc[rng.permutation(len(base))].reset_index(drop=True)
    # Grouped by track, out of time order within each.
    group = base.groupby("id", sort=False).ngroup().to_numpy()
    grouped = base.iloc[np.lexsort((rng.random(len(base)), group))].reset_index(drop=True)
    labels = shuffled.assign(
        id=[None if i % 41 == 0 else f"ship-{v}" for i, v in enumerate(shuffled["id"])],
        t=(shuffled["t"] - shuffled["t"].min()) / 1000.0,
    )
    geo = base.assign(x=2.0 + base["x"] * 5 / 32, y=52.5 + base["y"] * 3.5 / 24)
    return [
        _track_case("sorted", base),
        _track_case("sorted-no-time", base.drop(columns="t")),
        _track_case("shuffled", shuffled),
        _track_case("gaps", grouped, max_gap=200_000),
        _track_case("jumps", shuffled, max_jump=6.0),
        _track_case("labels-gaps-jumps", labels, max_gap=200.0, max_jump=6.0),
        _track_case("lnglat", geo, max_gap=200_000, max_jump=150_000.0, coordinates="lnglat"),
    ]


TIME_NS = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}
TIME_SIZES = [((-0.1, 1.1), (-0.1, 1.1), 32, 24), ((0.25, 0.6), (0.3, 0.55), 24, 18)]
TIME_REDUCTIONS = ["count", "sum", "mean", "count_cat"]
TIME_NCAT = 4
# Each dataset's times are `origin + uniform(0, span)` counts of its unit, with 1% NaT and, for
# every window bound, rows exactly on it and one unit either side. Windows are (start, end,
# unit) in counts of `unit` relative to the dataset origin converted to that unit (None: open).
TIME_DATASETS = {
    # Seconds from 1960 to 2100: exact to the second across decades.
    "decades": {
        "seed": 20,
        "n": 3000,
        "unit": "s",
        "origin": -315_619_200,  # 1960-01-01
        "span": 4_418_064_000,  # to 2100-01-01
        "windows": [
            (315_619_200, 946_684_800 + 315_619_200, "s"),  # 1970 to 2000
            (1_000_000_000, 1_000_000_001, "s"),  # one second
            (2_000_000_000_500, 3_000_000_000_250, "ms"),  # finer bounds round up
            (None, 1_500_000_000, "s"),
            (2_500_000_000, None, "s"),
            (7, 7, "s"),  # empty
            (None, None, "s"),  # every time but NaT
        ],
    },
    # Milliseconds over three days: exact to the millisecond within a window of days.
    "days_ms": {
        "seed": 21,
        "n": 3000,
        "unit": "ms",
        "origin": 1_714_521_600_000,  # 2024-05-01
        "span": 3 * 86_400_000,
        "windows": [
            (86_400_000, 2 * 86_400_000, "ms"),  # the second day
            (43_200_123, 43_200_124, "ms"),  # one millisecond
            (3_600, 7_200, "s"),  # coarser bounds
            (3_600_000_500, 7_200_000_001, "us"),  # finer bounds round up
            (None, 100_000_000, "ms"),
            (200_000_000, None, "ms"),
        ],
    },
    "hours_us": {
        "seed": 22,
        "n": 3000,
        "unit": "us",
        "origin": 1_714_521_600_000_000,
        "span": 6 * 3_600_000_000,
        "windows": [
            (3_600_000_000, 7_200_000_001, "us"),
            (1_000, 2_000, "s"),
            (1_234_567, 1_234_999, "ms"),
            (5_000_000_000_999, 9_000_000_000_001, "ns"),
        ],
    },
    # Nanoseconds past 2^53 (a float64 cannot hold them): the comparison is on integers.
    "nanos": {
        "seed": 23,
        "n": 3000,
        "unit": "ns",
        "origin": 1_714_521_600_000_000_000,
        "span": 2 * 3_600_000_000_000,
        "windows": [
            (1_000_000_000_001, 2_000_000_000_003, "ns"),
            (10, 11, "ns"),
            (1_500_000, 2_500_000, "ms"),
            (100, 2_000, "s"),
            (None, 3_000_000_000_000, "ns"),
        ],
    },
}


def time_windows(spec):
    """The windows of a dataset as absolute (start, end, unit), None for an open side."""
    out = []
    for a, b, unit in spec["windows"]:
        origin = spec["origin"] * TIME_NS[spec["unit"]] // TIME_NS[unit]
        out.append((None if a is None else origin + a, None if b is None else origin + b, unit))
    return out


def time_mask(t, unit, window):
    """Rows with start <= t < end as instants, in exact integer nanoseconds; NaT is outside."""
    nat = np.iinfo(np.int64).min
    start, end, wu = window
    ok = []
    for v in t.tolist():
        inst = v * TIME_NS[unit]
        ok.append(
            v != nat and (start is None or inst >= start * TIME_NS[wu]) and (end is None or inst < end * TIME_NS[wu])
        )
    return np.array(ok, dtype=bool)


def make_time_dataset(spec):
    rng = np.random.default_rng(spec["seed"])
    n = spec["n"]
    t = spec["origin"] + rng.integers(0, spec["span"], n, dtype=np.int64)
    # Rows on every window bound and one unit either side, in the column's unit.
    edges = []
    for a, b, wu in time_windows(spec):
        for bound in (a, b):
            if bound is None:
                continue
            c = -((-bound * TIME_NS[wu]) // TIME_NS[spec["unit"]])  # ceil to the column unit
            edges += [c - 1, c, c + 1]
    k = len(edges)
    t[:k] = edges
    t[rng.random(n) < 0.01] = np.iinfo(np.int64).min
    rng.shuffle(t)
    x = rng.uniform(-0.1, 1.1, n)
    y = rng.uniform(-0.1, 1.1, n)
    bad = np.zeros(n, dtype=bool)
    for xr, yr, w, h in TIME_SIZES:
        bad |= near_any_edge(x, *xr, w) | near_any_edge(y, *yr, h)
    x, y, t = x[~bad], y[~bad], t[~bad]
    m = len(x)
    v = rng.integers(-400, 800, m) / 8.0
    v[rng.random(m) < 0.02] = np.nan
    c = rng.integers(0, TIME_NCAT, m).astype(np.int32)
    c[rng.random(m) < 0.02] = -1
    return {"x": x, "y": y, "v": v, "c": c, "t": t}


def time_expected(data, spec, window, xr, yr, w, h, agg, view="float64"):
    """datashader on the rows inside the window."""
    keep = time_mask(data["t"], spec["unit"], window)
    sub = {k: data[k][keep] for k in ("x", "y", "v", "c")}
    x, y, v = sub["x"], sub["y"], sub["v"]
    if view == "float32":
        # Offsets from the dataset's finite minimum, as browser and GPU uploads store them.
        ox, oy = finite_min(data["x"]), finite_min(data["y"])
        x, y = (x - ox).astype(np.float32), (y - oy).astype(np.float32)
        xr = tuple(float(np.float32(b - ox)) for b in xr)
        yr = tuple(float(np.float32(b - oy)) for b in yr)
        v = v.astype(np.float32)
    df = pd.DataFrame({"x": x, "y": y, "v": v})
    if agg == "count_cat":
        ok = sub["c"] >= 0
        df = df[ok].copy()
        df["c"] = pd.Categorical.from_codes(sub["c"][ok], categories=list(range(TIME_NCAT)))
        red = ds.by("c", ds.count())
    elif agg == "count":
        red = ds.count("v")
    else:
        red = getattr(ds, agg)("v")
    out = ds.Canvas(plot_width=w, plot_height=h, x_range=xr, y_range=yr).points(df, "x", "y", agg=red).values
    if agg in ("count", "count_cat"):
        return out.astype("<u4"), int(keep.sum())
    return np.where(np.isnan(out), np.nan, out).astype("<f8"), int(keep.sum())


def load_committed_time(name):
    cols = json.loads((HERE / "time" / "manifest.json").read_text())["datasets"][name]["columns"]
    dtypes = {"float64": "<f8", "int32": "<i4", "int64": "<i8"}
    return {k: np.fromfile(HERE / c["file"], dtype=dtypes[c["dtype"]]) for k, c in cols.items()}


def time_files(committed=False):
    """``time/manifest.json``: point datasets with an int64 time column ``t`` in the unit the
    dataset records, and windowed aggregates. Window bounds are decimal strings (nanosecond
    counts do not fit a float64) or null for an open side. The one expectation, ``float64``,
    is datashader on the rows inside the window; float32 offsets give the same grids, which
    the generator checks."""
    files = {}
    manifest = {
        "version": 1,
        "generator": "tests/fixtures/parity/generate.py",
        "datashader": ds.__version__,
        "edge_margin": EDGE_MARGIN,
        "datasets": {},
        "cases": [],
    }
    ext = {"float64": ("f64", "<f8"), "int32": ("i32", "<i4"), "int64": ("i64", "<i8")}
    for name, spec in TIME_DATASETS.items():
        data = load_committed_time(name) if committed else make_time_dataset(spec)
        cols = {}
        for col, arr in data.items():
            dtype = {"t": "int64", "c": "int32"}.get(col, "float64")
            e, d = ext[dtype]
            fname = f"time/data/{name}_{col}.{e}"
            b = arr.astype(d).tobytes()
            files[fname] = b
            cols[col] = {"file": fname, "dtype": dtype, "sha256": sha256(b)}
        manifest["datasets"][name] = {
            "n": len(data["x"]),
            "ncat": TIME_NCAT,
            "time_unit": spec["unit"],
            "origin": [finite_min(data["x"]), finite_min(data["y"])],
            "columns": cols,
        }
        for wi, window in enumerate(time_windows(spec)):
            for si, (xr, yr, w, h) in enumerate(TIME_SIZES):
                for agg in TIME_REDUCTIONS:
                    cid = f"time-{name}-w{wi}-v{si}-{agg}"
                    arr, rows = time_expected(data, spec, window, xr, yr, w, h, agg)
                    f32, _ = time_expected(data, spec, window, xr, yr, w, h, agg, "float32")
                    if agg == "mean":
                        np.testing.assert_allclose(f32, arr, rtol=2e-7, err_msg=cid)
                    else:
                        np.testing.assert_array_equal(f32, arr, err_msg=cid)
                    shape = [h, w, TIME_NCAT] if agg == "count_cat" else [h, w]
                    assert list(arr.shape) == shape, cid
                    e = "u32" if arr.dtype.kind == "u" else "f64"
                    fname = f"time/expected/{cid}.{e}"
                    b = arr.tobytes()
                    files[fname] = b
                    start, end, unit = window
                    manifest["cases"].append(
                        {
                            "id": cid,
                            "dataset": name,
                            "agg": agg,
                            "width": w,
                            "height": h,
                            "x_range": list(xr),
                            "y_range": list(yr),
                            "window": {
                                "start": None if start is None else str(start),
                                "end": None if end is None else str(end),
                                "unit": unit,
                            },
                            "rows": rows,
                            "expected": {
                                "float64": {
                                    "file": fname,
                                    "dtype": "uint32" if e == "u32" else "float64",
                                    "shape": shape,
                                    "sha256": sha256(b),
                                    "x_range": list(xr),
                                    "y_range": list(yr),
                                }
                            },
                        }
                    )
    files["time/manifest.json"] = (json.dumps(manifest, indent=1) + "\n").encode()
    return files


def _json(obj):
    return (json.dumps(obj) + "\n").replace("NaN", "null").encode()


PARTS = {
    "points": "the point datasets, their aggregates and the line cases",
    "geometry": "the polygon and multipoint cases, which need GeoPandas, shapely and spatialpandas",
    "geo": "longitude and latitude datasets aggregated in Web Mercator (geo/)",
    "time": "point datasets with a timestamp column, aggregated inside time windows (time/)",
    "tracks": "tracks built from points, their aggregates and whole-track selections, which need shapely",
}


def build(committed=False, parts=tuple(PARTS)):
    files = {}
    if "geometry" in parts:
        files["polygons.json"] = _json(polygon_cases(committed))
        files["multipoints.json"] = _json(multipoint_cases(committed))
    if "geo" in parts:
        files.update(geo_files(committed))
    if "time" in parts:
        files.update(time_files(committed))
    if "tracks" in parts:
        files["tracks.json"] = (
            ("[\n" + ",\n".join(json.dumps(case) for case in track_cases()) + "\n]").replace("NaN", "null") + "\n"
        ).encode()
    if "points" not in parts:
        return files
    manifest = {
        "version": 1,
        "generator": "tests/fixtures/parity/generate.py",
        "datashader": ds.__version__,
        "edge_margin": EDGE_MARGIN,
        "datasets": {},
        "cases": [],
    }
    for name, spec in DATASETS.items():
        data = load_committed(name) if committed else make_dataset(name, spec)
        cols = {}
        for col, arr in data.items():
            dtype = "<i4" if col == "c" else "<f8"
            fname = f"data/{name}_{col}.{'i32' if col == 'c' else 'f64'}"
            b = arr.astype(dtype).tobytes()
            files[fname] = b
            cols[col] = {
                "file": fname,
                "dtype": "int32" if col == "c" else "float64",
                "sha256": sha256(b),
            }
        manifest["datasets"][name] = {
            "n": len(data["x"]),
            "ncat": spec["ncat"],
            "origin": [finite_min(data["x"]), finite_min(data["y"])],
            "columns": cols,
        }
        for xr, yr, w, h, label, aggs in cases_of(spec):
            for agg in aggs:
                cid = f"{name}-{label}-{agg}"
                case = {
                    "id": cid,
                    "dataset": name,
                    "agg": agg,
                    "width": w,
                    "height": h,
                    "x_range": list(xr),
                    "y_range": list(yr),
                    "expected": {},
                }
                for view in ["float64", "float32"]:
                    arr, (vxr, vyr) = expected(data, spec, view, xr, yr, w, h, agg)
                    shape = [h, w, spec["ncat"]] if agg == "count_cat" else [h, w]
                    assert list(arr.shape) == shape, (cid, arr.shape)
                    fname = f"expected/{cid}.{view}.{'u32' if arr.dtype.kind == 'u' else 'f64'}"
                    b = arr.tobytes()
                    files[fname] = b
                    case["expected"][view] = {
                        "file": fname,
                        "dtype": "uint32" if arr.dtype.kind == "u" else "float64",
                        "shape": shape,
                        "sha256": sha256(b),
                        # The ranges of this view's datashader call: for float32, shifted by
                        # the dataset origin and rounded to float32.
                        "x_range": list(vxr),
                        "y_range": list(vyr),
                    }
                manifest["cases"].append(case)
    files["manifest.json"] = (json.dumps(manifest, indent=1) + "\n").encode()
    # Keep line inputs and answers separate from the point-only backend suites.
    files["lines.json"] = (
        ("[\n" + ",\n".join(json.dumps(case) for case in line_cases()) + "\n]").replace("NaN", "null") + "\n"
    ).encode()
    return files


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--check",
        action="store_true",
        help="recompute the aggregates of the committed datasets and compare instead of writing",
    )
    p.add_argument(
        "--part",
        choices=["all", *PARTS],
        default="all",
        help="; ".join(f"{k}: {v}" for k, v in PARTS.items()),
    )
    args = p.parse_args()
    parts = tuple(PARTS) if args.part == "all" else (args.part,)
    files = build(committed=args.check, parts=parts)
    # This machine has flipped bits in RAM before: build twice and require identical bytes.
    again = build(committed=args.check, parts=parts)
    bad = [k for k in files if files[k] != again[k]]
    if bad:
        sys.exit(f"two builds differ in {bad[:5]}; rerun")
    if args.check:
        diff = [k for k, b in files.items() if not (HERE / k).exists() or (HERE / k).read_bytes() != b]
        if diff:
            sys.exit(f"{len(diff)} files differ from a fresh build, e.g. {diff[:5]}")
        print(f"{len(files)} files match")
        return
    subs = (
        (["data", "expected"] if "points" in parts else [])
        + (["geo/data", "geo/expected"] if "geo" in parts else [])
        + (["time/data", "time/expected"] if "time" in parts else [])
    )
    for sub in subs:
        d = HERE / sub
        d.mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            f.unlink()
    for k, b in files.items():
        (HERE / k).write_bytes(b)
    if "points" not in parts:
        print(f"{len(files)} files written")
        return
    m = json.loads(files["manifest.json"])
    print(f"{len(m['datasets'])} datasets, {len(m['cases'])} cases, {sum(map(len, files.values())) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
