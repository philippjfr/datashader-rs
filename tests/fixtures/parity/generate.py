"""Generates the shared parity fixtures: datasets and datashader's aggregates of them.

Run from the repository root with datashader from conda-forge:

    pixi run -e rust python tests/fixtures/parity/generate.py          # rewrite
    pixi run -e rust python tests/fixtures/parity/generate.py --check  # recompute the aggregates of the committed data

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


def build(committed=False):
    files = {}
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
    args = p.parse_args()
    files = build(committed=args.check)
    # This machine has flipped bits in RAM before: build twice and require identical bytes.
    again = build(committed=args.check)
    bad = [k for k in files if files[k] != again[k]]
    if bad:
        sys.exit(f"two builds differ in {bad[:5]}; rerun")
    if args.check:
        diff = [k for k, b in files.items() if not (HERE / k).exists() or (HERE / k).read_bytes() != b]
        if diff:
            sys.exit(f"{len(diff)} files differ from a fresh build, e.g. {diff[:5]}")
        print(f"{len(files)} files match")
        return
    for sub in ["data", "expected"]:
        d = HERE / sub
        d.mkdir(exist_ok=True)
        for f in d.iterdir():
            f.unlink()
    for k, b in files.items():
        (HERE / k).write_bytes(b)
    m = json.loads(files["manifest.json"])
    print(f"{len(m['datasets'])} datasets, {len(m['cases'])} cases, {sum(map(len, files.values())) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
