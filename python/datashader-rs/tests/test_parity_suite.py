"""The shared parity suite (tests/fixtures/parity) on the Rust core and the wgpu host.

The fixtures hold datashader's aggregates; `test_fixtures_match_datashader` recomputes them
with the installed datashader, so a change in datashader or in the generator shows up here.
"""

import functools
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import datashader_rs
import numpy as np
import pytest

from conftest import gpu_skip_reason

ROOT = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "parity"
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
CASES = MANIFEST["cases"]
DTYPES = {"float64": "<f8", "int32": "<i4", "uint32": "<u4"}
# Reductions of the count_cat aggregate, checked within a tolerance: their logarithms and
# divisions round differently per backend.
MIXING = ("entropy", "purity")


def _load(entry):
    b = (ROOT / entry["file"]).read_bytes()
    assert hashlib.sha256(b).hexdigest() == entry["sha256"], entry["file"]
    return np.frombuffer(b, dtype=DTYPES[entry["dtype"]])


@functools.cache
def _dataset(name):
    d = MANIFEST["datasets"][name]
    cols = {k: _load(v) for k, v in d["columns"].items()}
    return dict(cols, ncat=d["ncat"], origin=d["origin"])


def _view(case, view):
    """Coordinates, values and ranges of `view`: float64 as stored, float32 as offsets."""
    d = _dataset(case["dataset"])
    e = case["expected"][view]
    x, y, v = d["x"], d["y"], d.get("v")
    if view == "float32":
        ox, oy = d["origin"]
        x, y = (x - ox).astype(np.float32), (y - oy).astype(np.float32)
        v = None if v is None else v.astype(np.float32)
    want = _load(e).reshape(e["shape"])
    return x, y, v, d.get("c"), d["ncat"], tuple(e["x_range"]), tuple(e["y_range"]), want


def _check(case, got, want, tol=1e-12):
    assert got.shape == want.shape, case["id"]
    if case["agg"] in MIXING:
        assert got.dtype == np.float64, case["id"]
        np.testing.assert_allclose(got, want, rtol=0, atol=tol, err_msg=case["id"])
    elif case["agg"] in ("count", "count_cat"):
        assert got.dtype == np.uint32, case["id"]
        np.testing.assert_array_equal(got, want, err_msg=case["id"])
    else:
        np.testing.assert_array_equal(got, want, err_msg=case["id"])
        if case["agg"] in ("min", "max"):
            zero = want == 0
            np.testing.assert_array_equal(np.signbit(got[zero]), np.signbit(want[zero]), err_msg=case["id"])


@pytest.mark.parametrize("case", json.loads((ROOT / "lines.json").read_text()), ids=lambda c: c["name"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("parallel", [False, True])
def test_lines(case, dtype, parallel):
    rows = case["rows"]
    kw = dict(axis=case["axis"], parallel=parallel)

    def coords(key):
        a = np.array(case[key], dtype=dtype)
        if case["offsets"] is not None:
            kw["offsets"] = np.array(case["offsets"], np.int32 if dtype == np.float32 else np.int64)
        elif case["axis"] == 1:
            if a.size == rows * 6:
                return a.reshape(rows, -1)
        elif a.size != rows:
            return a.reshape(-1, rows).T
        return a

    x, y = coords("x"), coords("y")
    if case["name"] == "LineAxis1Geometry":
        x, y = np.column_stack((x, y)), None
    canvas = ((0.0, 6.0), (0.0, 5.0), 6, 5)
    for name, expected in case["expected"].items():
        if name == "count_cat":
            got = datashader_rs.lines_count_cat(x, y, np.array(case["codes"], np.int32), 2, *canvas, **kw)
        else:
            v = None if name == "count" else np.array(case["v"], dtype=dtype)
            got = datashader_rs.lines_aggregate(x, y, *canvas, "count" if name == "count_v" else name, v, **kw)
        assert got.shape == ((5, 6, 2) if name == "count_cat" else (5, 6))
        np.testing.assert_array_equal(got.ravel(), np.array(expected, dtype=float), err_msg=name)


def test_lines_arrow_views():
    """List slices keep their original offset into the child array."""
    pa = pytest.importorskip("pyarrow")
    from datashader_rs.lines import _prepare

    x = pa.array([[0.0], [0.25, 2.25]], type=pa.list_(pa.float64())).slice(1)
    y = pa.array([[0.0], [0.25, 0.25]], type=pa.large_list(pa.float64())).slice(1)
    xy = pa.array([[[0.0, 0.0]], [[0.25, 0.25], [2.25, 0.25]]], type=pa.large_list(pa.list_(pa.float64(), 2))).slice(1)
    struct = pa.ListArray.from_arrays(
        [0, 1, 3], pa.StructArray.from_arrays([x.values, y.values], names=["x", "y"])
    ).slice(1)
    for a, b, child in [(x, y, x.values), (xy, None, xy.values.values), (struct, None, x.values)]:
        xs, _, _, _, offsets = _prepare(a, b, 1, None)
        assert np.shares_memory(xs, child.to_numpy())
        assert np.shares_memory(offsets, a.offsets.to_numpy())
        got = datashader_rs.lines_aggregate(a, b, (0.0, 3.0), (0.0, 1.0), 3, 1)
        np.testing.assert_array_equal(got, [[1, 1, 1]])


@pytest.mark.parametrize("layout", ["fixed", "struct-x", "struct-y"])
def test_lines_arrow_null_coordinates(layout):
    pa = pytest.importorskip("pyarrow")
    if layout == "fixed":
        vertices = pa.FixedSizeListArray.from_arrays([0.0, 0.0, 1.0, None], 2)
    else:
        x, y = pa.array([0.0, None]), pa.array([0.0, 1.0])
        fields = [x, y] if layout == "struct-x" else [y, x]
        vertices = pa.StructArray.from_arrays(fields, names=["x", "y"])
    lines = pa.ListArray.from_arrays([0, 2], vertices)
    with pytest.raises(ValueError, match="null vertices"):
        datashader_rs.lines_aggregate(lines, None, (0, 1), (0, 1), 2, 1)


@pytest.mark.parametrize("names", [["x", "z"], ["z", "y"], ["x", "y", "z"]])
def test_lines_arrow_invalid_fields(names):
    pa = pytest.importorskip("pyarrow")
    vertices = pa.StructArray.from_arrays([pa.array([0.0, 1.0])] * len(names), names=names)
    lines = pa.ListArray.from_arrays([0, 2], vertices)
    with pytest.raises(ValueError, match="xy pairs"):
        datashader_rs.lines_aggregate(lines, None, (0, 1), (0, 1), 2, 1)


def test_line_serial_value_order_and_selection():
    x = np.arange(5, dtype=float) % 2
    y = np.zeros_like(x)
    v = np.array([1.0e20, 1.0, -1.0e20, 1.0, 0.0])
    got = datashader_rs.lines_aggregate(x, y, (0, 1), (0, 1), 1, 1, "sum", v, parallel=False)
    np.testing.assert_array_equal(got, [[1.0]])
    selected = datashader_rs.Selection.from_bools(np.array([False, True, False]))
    got = datashader_rs.lines_aggregate(x[:3], y[:3], (0, 1), (0, 1), 2, 1, selection=selected)
    np.testing.assert_array_equal(got, [[1, 0]])


@pytest.mark.parametrize("offsets", [[], [-1, 1], [1, 0], [0, 3]])
def test_line_invalid_offsets(offsets):
    x = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="offsets"):
        datashader_rs.lines_aggregate(x, x, (0, 1), (0, 1), 2, 1, offsets=np.array(offsets, np.int64))


def _check_fixtures(part):
    r = subprocess.run(
        [sys.executable, str(ROOT / "generate.py"), "--check", "--part", part], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_fixtures_match_datashader():
    """The committed fixtures are what the generator gives with the installed datashader."""
    pytest.importorskip("datashader")
    _check_fixtures("points")


def test_geometry_fixtures_match_datashader():
    """The polygon and multipoint fixtures, which need the geometry libraries. CI installs
    them on Linux and sets DATASHADER_RS_TEST_GEOMETRY=1 so this cannot skip there."""
    pytest.importorskip("datashader")
    for module in ("geopandas", "shapely", "spatialpandas"):
        if os.environ.get("DATASHADER_RS_TEST_GEOMETRY") == "1":
            importlib.import_module(module)
        else:
            pytest.importorskip(module)
    _check_fixtures("geometry")


@pytest.mark.parametrize("view", ["float64", "float32"])
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_core(case, view, parallel):
    """The module takes float64 only; the float32 view's offsets convert exactly."""
    x, y, v, c, ncat, xr, yr, want = _view(case, view)
    x, y = x.astype(np.float64), y.astype(np.float64)
    v = None if v is None else v.astype(np.float64)
    w, h = case["width"], case["height"]
    if case["agg"] == "count_cat":
        got = datashader_rs.points_count_cat(x, y, c, ncat, xr, yr, w, h, parallel=parallel)
    elif case["agg"] in MIXING:
        got = datashader_rs.points_mixing(x, y, c, ncat, xr, yr, w, h, case["agg"], parallel=parallel)
    else:
        got = datashader_rs.points_aggregate(x, y, xr, yr, w, h, case["agg"], values=v, parallel=parallel)
    _check(case, got, want)


@pytest.mark.parametrize("case", [c for c in CASES if c["agg"] in MIXING], ids=lambda c: c["id"])
def test_mixing_of_counts(case):
    """`mixing` of a count_cat grid, here a non-contiguous view of one, is `points_mixing`."""
    x, y, _, c, ncat, xr, yr, want = _view(case, "float64")
    w, h = case["width"], case["height"]
    counts = datashader_rs.points_count_cat(x, y, c, ncat, xr, yr, w, h)
    padded = np.zeros((h, w, 2 * ncat), np.uint32)
    padded[..., ::2] = counts
    strided = padded[..., ::2]
    assert ncat == 1 or not strided.flags.c_contiguous
    _check(case, datashader_rs.mixing(strided, case["agg"]), want)


def test_mixing_rejects_unknown_measures():
    with pytest.raises(ValueError):
        datashader_rs.mixing(np.zeros((1, 1, 2), np.uint32), "count")


_GPU_SKIP = gpu_skip_reason()


@pytest.mark.skipif(_GPU_SKIP is not None, reason=_GPU_SKIP or "")
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_gpu(case, dtype):
    """The wgpu host stores float32 offsets from the data minimum and checks the range bounds
    in that frame, so float64 points match the float32 view too: a point one float64 ulp
    outside a bound is counted, as in the browser."""
    import datashader_rs.gpu as dg

    x, y, v, c, ncat, xr, yr, want = _view(case, "float32")
    if dtype == "float64":
        x, y, v, c, ncat, _, _, _ = _view(case, "float64")
        xr, yr = tuple(case["x_range"]), tuple(case["y_range"])
    w, h = case["width"], case["height"]
    if case["agg"] == "count_cat":
        got = dg.points_count_cat(x, y, c, ncat, xr, yr, w, h)
    elif case["agg"] in MIXING:
        # The kernel reduces the counts in float32.
        got = dg.points_mixing(x, y, c, ncat, xr, yr, w, h, case["agg"])
        _check(case, got, want, tol=2e-6)
        return
    else:
        got = dg.points_aggregate(x, y, xr, yr, w, h, case["agg"], values=v)
    _check(case, got, want)


def _cuda_skip_reason():
    try:
        import datashader_rs.cuda as dc
    except ImportError:
        return "datashader_rs.cuda not built"
    return None if dc.is_available() else "no CUDA device"


_CUDA_SKIP = _cuda_skip_reason()


@pytest.mark.skipif(_CUDA_SKIP is not None, reason=_CUDA_SKIP or "")
@pytest.mark.parametrize("view", ["float64", "float32"])
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_cuda(case, view):
    import datashader_rs.cuda as dc

    if case["agg"] in MIXING:
        pytest.skip("the CUDA prototype has no mixing reductions")
    x, y, v, c, ncat, xr, yr, want = _view(case, view)
    w, h = case["width"], case["height"]
    if case["agg"] == "count_cat":
        # count_cat takes float64 only; the float32 view's offsets convert exactly.
        got = dc.points_count_cat(x.astype(np.float64), y.astype(np.float64), c, ncat, xr, yr, w, h)
    else:
        got = dc.points_aggregate(x, y, xr, yr, w, h, case["agg"], values=v)
    _check(case, got, want)
