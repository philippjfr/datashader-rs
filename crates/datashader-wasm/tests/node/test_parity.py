"""Parity of the datashader-wasm package (run in Node) with datashader and datashader.js.

Needs a build in pkg/ (`pixi run -e wasm build-wasm`). Every case writes its inputs to a
temporary directory, one Node process aggregates them all, and the results are compared
here with datashader on the same data: float64 points as given, and float32 points as
float32 offsets from the data minimum with the ranges shifted by the same origin and
rounded to float32, which is how datashader.js stores and maps coordinates.
"""

import json
import shutil
import subprocess
from pathlib import Path

import datashader as ds
import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).parent
PKG = HERE.parent.parent / "pkg"
NODE = shutil.which("node")

pytestmark = [
    pytest.mark.skipif(NODE is None, reason="node not found"),
    pytest.mark.skipif(not (PKG / "datashader_wasm_bg.wasm").exists(), reason="pkg/ not built"),
]

X_RANGE = (-2.0, 2.5)
Y_RANGE = (-1.5, 2.0)
SIZES = [(37, 23), (200, 150), (1, 1)]
FLOAT_AGGS = ["sum", "mean", "min", "max"]


def random_points(n, seed, ncat=5, origin=0.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.2, 1.2, n)
    y = rng.normal(0.1, 1.0, n)
    v = rng.normal(3.0, 2.0, n)
    x[rng.random(n) < 0.02] = np.nan
    y[rng.random(n) < 0.02] = np.nan
    v[rng.random(n) < 0.02] = np.nan
    (x0, x1), (y0, y1) = X_RANGE, Y_RANGE
    # Corners, edges and just-outside points of the ranges.
    bx = np.array([x0, x1, x0, x1, x0, x1, 0.0, 0.0, np.nextafter(x1, 9), np.nextafter(x0, -9), 9.0])
    by = np.array([y0, y0, y1, y1, 0.0, 0.0, y0, y1, 0.0, 0.0, 0.0])
    x = np.concatenate([x, bx]) + origin
    y = np.concatenate([y, by])
    v = np.concatenate([v, np.arange(len(bx), dtype=float)])
    codes = rng.integers(0, ncat, len(x)).astype(np.int32)
    return dict(x=x, y=y, v=v, c=codes, ncat=ncat)


DATASETS = {
    "rand": random_points(20_000, 0),
    # Data far from zero: float32 offsets keep the resolution that raw float32 would lose.
    "far": random_points(5_000, 1, ncat=3, origin=1e6),
    "nocols": {**random_points(3_000, 2), "v": None, "c": None, "ncat": 0},
    "empty": dict(x=np.empty(0), y=np.empty(0), v=np.empty(0), c=np.empty(0, np.int32), ncat=2),
}


def ranges(name):
    shift = 1e6 if name == "far" else 0.0
    return (X_RANGE[0] + shift, X_RANGE[1] + shift), Y_RANGE


def make_cases():
    cases = []
    for name, d in DATASETS.items():
        aggs = ["count"] + (FLOAT_AGGS if d["v"] is not None else []) + (["count_cat"] if d["ncat"] else [])
        for dtype in ["float32", "float64"]:
            for w, h in SIZES:
                for agg in aggs:
                    for f64 in [False, True] if agg in FLOAT_AGGS and dtype == "float64" else [False]:
                        xr, yr = ranges(name)
                        cases.append(
                            dict(
                                id=f"{name}-{dtype}-{w}x{h}-{agg}{'-f64' if f64 else ''}",
                                dataset=name,
                                dtype=dtype,
                                agg=agg,
                                width=w,
                                height=h,
                                x_range=xr,
                                y_range=yr,
                                f64=f64,
                            )
                        )
    return cases


CASES = make_cases()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("wasm")
    datasets = {}
    for name, d in DATASETS.items():
        d["x"].astype("<f8").tofile(tmp / f"{name}_x.bin")
        d["y"].astype("<f8").tofile(tmp / f"{name}_y.bin")
        if d["v"] is not None:
            d["v"].astype("<f8").tofile(tmp / f"{name}_v.bin")
        if d["c"] is not None:
            d["c"].astype("<i4").tofile(tmp / f"{name}_c.bin")
        datasets[name] = dict(has_values=d["v"] is not None, ncat=d["ncat"])
    (tmp / "spec.json").write_text(json.dumps(dict(datasets=datasets, cases=CASES)))
    subprocess.run([NODE, str(HERE / "run_cases.mjs"), str(tmp)], check=True, timeout=300)
    meta = json.loads((tmp / "results.json").read_text())
    return tmp, meta


def finite_min(a):
    a = a[np.isfinite(a)]
    return float(a.min()) if len(a) else 0.0


def expected(case):
    """datashader on the data as the WASM package stores it."""
    d = DATASETS[case["dataset"]]
    (x0, x1), (y0, y1) = case["x_range"], case["y_range"]
    x, y, v = d["x"], d["y"], d["v"]
    if case["dtype"] == "float32":
        ox, oy = finite_min(x), finite_min(y)
        x, y = (x - ox).astype(np.float32), (y - oy).astype(np.float32)
        v = None if v is None else v.astype(np.float32)
        x0, x1, y0, y1 = (float(np.float32(b)) for b in (x0 - ox, x1 - ox, y0 - oy, y1 - oy))
    df = pd.DataFrame(dict(x=x, y=y))
    if v is not None:
        df["v"] = v
    if d["c"] is not None:
        df["cat"] = pd.Categorical.from_codes(d["c"], categories=list(range(d["ncat"])))
    agg = case["agg"]
    if agg == "count":
        red = ds.count("v") if v is not None else ds.count()
    elif agg == "count_cat":
        red = ds.by("cat", ds.count())
    else:
        red = getattr(ds, agg)("v")
    cvs = ds.Canvas(plot_width=case["width"], plot_height=case["height"], x_range=(x0, x1), y_range=(y0, y1))
    return cvs.points(df, "x", "y", agg=red).values


def load(path, type_name):
    dtype = {"Uint32Array": "<u4", "Float32Array": "<f4", "Float64Array": "<f8"}[type_name]
    return np.fromfile(path, dtype=dtype)


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_matches_datashader(run, case):
    tmp, meta = run
    kind = meta["results"][case["id"]]["wasm"]
    agg = case["agg"]
    want_type = "Uint32Array" if agg in ("count", "count_cat") else ("Float64Array" if case["f64"] else "Float32Array")
    assert kind == want_type
    got = load(tmp / f"{case['id']}.wasm.bin", kind)
    want = expected(case)
    assert got.size == want.size
    got = got.reshape(want.shape)
    if agg in ("count", "count_cat"):
        np.testing.assert_array_equal(got, want)
    elif agg in ("min", "max"):
        np.testing.assert_array_equal(got, want.astype(got.dtype))
    else:
        # Sums differ from datashader's only in summation order.
        rtol = 1e-12 if case["f64"] else 1e-6
        np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-12, equal_nan=True)


JS_CASES = [c for c in CASES if c["dtype"] == "float32"]


@pytest.mark.parametrize("case", JS_CASES, ids=[c["id"] for c in JS_CASES])
def test_matches_datashader_js_cpu(run, case):
    """Drop-in check: same array type, length and layout as datashader.js's CPU backend.

    datashader.js maps pixels in float32 and the WASM package in float64, so a point within
    float32 rounding of an interior pixel edge can land one pixel apart. Range bounds are
    rounded to float32 the same way in both, so inclusion agrees exactly; the data here has
    no points that close to an interior edge.
    """
    tmp, meta = run
    if not meta["datashader_js"]:
        pytest.skip("datashader.js not found")
    r = meta["results"][case["id"]]
    assert r["js"] == r["wasm"]
    got = load(tmp / f"{case['id']}.wasm.bin", r["wasm"])
    js = load(tmp / f"{case['id']}.js.bin", r["js"])
    assert got.shape == js.shape
    if case["agg"] in ("count", "count_cat", "min", "max"):
        np.testing.assert_array_equal(got, js)
    else:
        np.testing.assert_allclose(got, js, rtol=1e-6, equal_nan=True)
