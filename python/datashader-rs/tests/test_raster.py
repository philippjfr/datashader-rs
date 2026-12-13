"""Parity and API tests for ``datashader_rs.raster`` against ``datashader.Canvas.raster``."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import datashader as ds
import datashader_rs
import numpy as np
import pytest
import xarray as xr

FIXTURE_ROOT = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "parity" / "raster"
MANIFEST = json.loads((FIXTURE_ROOT / "manifest.json").read_text())
DTYPES = {"float32": "<f4", "float64": "<f8"}


def _load_fixture_array(entry):
    raw = (FIXTURE_ROOT / entry["file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == entry["sha256"], entry["file"]
    return np.frombuffer(raw, dtype=DTYPES[entry["dtype"]]).reshape(entry["shape"])


def _make_da(arr: np.ndarray, src_x_range, src_y_range, **attrs) -> xr.DataArray:
    h, w = arr.shape
    dx = (src_x_range[1] - src_x_range[0]) / w
    dy = (src_y_range[1] - src_y_range[0]) / h
    xs = src_x_range[0] + (np.arange(w) + 0.5) * dx
    ys = src_y_range[0] + (np.arange(h) + 0.5) * dy
    return xr.DataArray(arr, dims=["y", "x"], coords={"y": ys, "x": xs}, attrs=attrs)


def _assert_matches(got: np.ndarray, want: np.ndarray, *, tol: float = 0.0, msg: str = ""):
    assert got.shape == want.shape, msg
    assert np.array_equal(np.isnan(got), np.isnan(want)), f"NaN mask mismatch: {msg}"
    valid = ~np.isnan(want)
    if not valid.any():
        return
    if tol == 0.0:
        np.testing.assert_array_equal(got[valid], want[valid], err_msg=msg)
    else:
        np.testing.assert_allclose(
            got[valid].astype(np.float64),
            want[valid].astype(np.float64),
            rtol=0.0,
            atol=tol,
            err_msg=msg,
        )


def test_raster_fixtures_match_datashader():
    r = subprocess.run(
        [sys.executable, str(FIXTURE_ROOT / "generate.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("case", MANIFEST["cases"], ids=[c["id"] for c in MANIFEST["cases"]])
def test_golden_fixtures(case, parallel):
    ds_entry = MANIFEST["datasets"][case["dataset"]]
    arr = _load_fixture_array(ds_entry)
    want = _load_fixture_array(case["expected"])
    sx = tuple(ds_entry["src_x_range"])
    sy = tuple(ds_entry["src_y_range"])
    xr_v = tuple(case["x_range"])
    yr_v = tuple(case["y_range"])

    # NumPy path
    got_np = datashader_rs.raster(
        arr,
        case["width"],
        case["height"],
        xr_v,
        yr_v,
        src_x_range=sx,
        src_y_range=sy,
        agg=case["agg"],
        interpolate=case["interpolate"],
        nodata=case["nodata"],
        parallel=parallel,
    )
    assert isinstance(got_np, np.ndarray)
    assert got_np.dtype == arr.dtype
    _assert_matches(got_np, want, tol=case["tol"], msg=f"{case['id']} numpy parallel={parallel}")

    # DataArray path
    da = _make_da(arr, sx, sy)
    got_da = datashader_rs.raster(
        da,
        case["width"],
        case["height"],
        xr_v,
        yr_v,
        agg=case["agg"],
        interpolate=case["interpolate"],
        nodata=case["nodata"],
        parallel=parallel,
    )
    assert isinstance(got_da, xr.DataArray)
    assert got_da.dtype == arr.dtype
    _assert_matches(got_da.values, want, tol=case["tol"], msg=f"{case['id']} xr parallel={parallel}")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "orient",
    [
        ((0.0, 24.0), (0.0, 32.0)),
        ((0.0, 24.0), (32.0, 0.0)),
        ((24.0, 0.0), (0.0, 32.0)),
        ((24.0, 0.0), (32.0, 0.0)),
    ],
    ids=["asc_asc", "asc_desc_y", "desc_x_asc", "desc_desc"],
)
@pytest.mark.parametrize(
    "view_name,w,h,xr_v,yr_v",
    [
        ("down_int", 12, 16, (0.0, 24.0), (0.0, 32.0)),
        ("down_frac", 11, 13, (0.0, 24.0), (0.0, 32.0)),
        ("up_int", 48, 64, (0.0, 24.0), (0.0, 32.0)),
        ("up_frac", 37, 51, (0.0, 24.0), (0.0, 32.0)),
        ("same", 24, 32, (0.0, 24.0), (0.0, 32.0)),
        ("mixed_dx_uy", 11, 51, (0.0, 24.0), (0.0, 32.0)),
        ("mixed_ux_dy", 37, 13, (0.0, 24.0), (0.0, 32.0)),
        ("zoom_in", 16, 20, (4.0, 18.0), (6.0, 26.0)),
        ("partial_left", 20, 20, (-8.0, 16.0), (0.0, 32.0)),
        ("partial_right_bottom", 20, 20, (8.0, 32.0), (-6.0, 26.0)),
        ("partial_all", 30, 30, (-6.0, 30.0), (-8.0, 40.0)),
    ],
)
def test_parity_matrix_against_datashader(dtype, orient, view_name, w, h, xr_v, yr_v):
    rng = np.random.default_rng(99)
    base = rng.normal(10.0, 5.0, size=(32, 24)).astype(dtype)
    base[0, 0] = np.nan
    base[5:8, 3:6] = np.nan
    base[20, 15] = np.nan

    sx, sy = orient
    arr = base.copy()
    if sy[0] > sy[1]:
        arr = arr[::-1]
    if sx[0] > sx[1]:
        arr = arr[:, ::-1]
    da = _make_da(arr, sx, sy)
    cvs = ds.Canvas(plot_width=w, plot_height=h, x_range=xr_v, y_range=yr_v)

    for agg in ("mean", "min", "max", "first", "last", "var", "std"):
        for interp in ("linear", "nearest") if agg == "mean" else ("linear",):
            # datashader's std on mixed-axis can produce NaN from sqrt(-1e-14) on single-sample
            # cells; datashader-core clamps variance at 0.0.
            if agg == "std" and view_name.startswith("mixed_"):
                continue
            want = cvs.raster(da, agg=agg, interpolate=interp)
            got = datashader_rs.raster(da, w, h, xr_v, yr_v, agg=agg, interpolate=interp)

            assert got.dims == want.dims
            assert got.dtype == dtype
            np.testing.assert_allclose(got.coords["x"].values, want.coords["x"].values, rtol=0, atol=1e-14)
            np.testing.assert_allclose(got.coords["y"].values, want.coords["y"].values, rtol=0, atol=1e-14)
            assert got.attrs["x_range"] == want.attrs["x_range"]
            assert got.attrs["y_range"] == want.attrs["y_range"]
            assert np.isclose(got.attrs["res"], want.attrs["res"])

            if agg in ("var", "std") and dtype == np.float64:
                # datashader downcasts var/std inputs with astype('f') (float32); core keeps f64.
                tol = 1e-4
            elif dtype == np.float32 and (interp == "linear" or agg == "std" or agg == "var"):
                # Up to 1-2 ULPs in f32: core does linear diffs and sqrt in f64 before rounding.
                tol = 4e-6
            else:
                tol = 0.0
            _assert_matches(
                got.values,
                want.values,
                tol=tol,
                msg=f"{dtype.__name__} {orient} {view_name} agg={agg} interp={interp}",
            )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mode_integer_parity_and_fractional_area_weights(dtype):
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 5, size=(24, 24)).astype(dtype)
    arr[4:6, 4:6] = np.nan
    da = _make_da(arr, (0.0, 24.0), (0.0, 24.0))

    # Integer scale factors: bit-for-bit identical to datashader.
    for factor in (2, 3, 4):
        w = 24 // factor
        cvs = ds.Canvas(w, w, x_range=(0.0, 24.0), y_range=(0.0, 24.0))
        want = cvs.raster(da, agg="mode").values
        got = datashader_rs.raster(da, w, w, (0.0, 24.0), (0.0, 24.0), agg="mode").values
        _assert_matches(got, want, tol=0.0, msg=f"mode int factor={factor} {dtype}")

    # Fractional scale (5x5 -> 4x4, scale=1.25): cell (1,1) overlaps (1,1) with w=0.5625
    # and (1,2),(2,1),(2,2) with w=0.375+0.375+0.25=1.0. Area-weighted mode must pick 7.0.
    frac = np.zeros((5, 5), dtype=dtype)
    frac[1, 1] = 9.0
    frac[1, 2] = 7.0
    frac[2, 1] = 7.0
    frac[2, 2] = 7.0
    got_frac = datashader_rs.raster(frac, 4, 4, (0.0, 5.0), (0.0, 5.0), agg="mode")
    assert got_frac[1, 1] == 7.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nodata_and_nan_parity(dtype):
    rng = np.random.default_rng(11)
    arr = rng.uniform(1.0, 20.0, size=(16, 16)).astype(dtype)
    arr[0:4, 0:4] = -999.0
    arr[10, 10] = -999.0
    arr[12, 5] = np.nan
    da = _make_da(arr, (0.0, 16.0), (0.0, 16.0), nodata=-999.0)

    for w, h, xr_v, yr_v in [
        (8, 8, (0.0, 16.0), (0.0, 16.0)),
        (7, 9, (-4.0, 16.0), (0.0, 20.0)),
        (24, 24, (0.0, 16.0), (0.0, 16.0)),
    ]:
        cvs = ds.Canvas(w, h, x_range=xr_v, y_range=yr_v)
        for agg in ("mean", "min", "max", "first", "last"):
            want = cvs.raster(da, agg=agg, nan_value=-999.0)
            got = datashader_rs.raster(da, w, h, xr_v, yr_v, agg=agg, nodata=-999.0)
            assert got.attrs.get("nodata") == -999.0
            want_vals = np.where(want.values == dtype(-999.0), np.nan, want.values)
            tol = 2e-6 if dtype == np.float32 and w > 16 else 0.0
            _assert_matches(got.values, want_vals, tol=tol, msg=f"nodata {(w, h)} {agg} {dtype}")

    # Mixed-axis with nodata: datashader-core normalizes nodata to NaN after pass 1 so pass 2
    # never interpolates the sentinel value (-999.0) with real data.
    mixed = datashader_rs.raster(da, 8, 24, (0.0, 16.0), (0.0, 16.0), agg="mean", nodata=-999.0)
    finite = mixed.values[np.isfinite(mixed.values)]
    assert np.all(finite >= 1.0) and np.all(finite <= 20.0)


def test_disjoint_view_returns_all_nan():
    arr = np.ones((8, 8), dtype=np.float32)
    out = datashader_rs.raster(
        arr,
        6,
        5,
        x_range=(20.0, 30.0),
        y_range=(0.0, 8.0),
        src_x_range=(0.0, 8.0),
        src_y_range=(0.0, 8.0),
    )
    assert out.shape == (5, 6)
    assert out.dtype == np.float32
    assert np.isnan(out).all()


def test_std_var_constant_grid_no_nan():
    arr = np.full((12, 12), 1.3, dtype=np.float64)
    for agg in ("var", "std"):
        out = datashader_rs.raster(arr, 7, 7, agg=agg)
        assert np.isfinite(out).all()
        np.testing.assert_allclose(out, 0.0, atol=1e-7)


def test_numpy_defaults_noncontiguous_and_reduction_objects():
    arr = np.arange(16, dtype=np.float64).reshape(4, 4)
    # Default ranges (0..w, 0..h)
    got = datashader_rs.raster(arr, 2, 2)
    np.testing.assert_array_equal(got, [[2.5, 4.5], [10.5, 12.5]])

    # Non-contiguous view (reversed rows)
    rev = arr[::-1]
    assert not rev.flags.c_contiguous
    got_rev = datashader_rs.raster(rev, 2, 2, src_y_range=(4.0, 0.0))
    np.testing.assert_array_equal(got_rev, [[10.5, 12.5], [2.5, 4.5]])

    # Datashader Reduction object
    got_max = datashader_rs.raster(arr, 2, 2, agg=ds.max())
    np.testing.assert_array_equal(got_max, [[5.0, 7.0], [13.0, 15.0]])

    # DataArray with default x_range/y_range
    da = _make_da(arr, (0.0, 4.0), (0.0, 4.0))
    got_da = datashader_rs.raster(da, 2, 2)
    want_da = ds.Canvas(2, 2).raster(da)
    _assert_matches(got_da.values, want_da.values)
    np.testing.assert_allclose(got_da.coords["x"].values, want_da.coords["x"].values)
    np.testing.assert_allclose(got_da.coords["y"].values, want_da.coords["y"].values)


def test_validation_errors():
    arr = np.ones((4, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        datashader_rs.raster(np.ones((4,), dtype=np.float32), 2, 2)
    with pytest.raises(ValueError):
        datashader_rs.raster(np.ones((2, 4, 4), dtype=np.float32), 2, 2)
    with pytest.raises(TypeError):
        datashader_rs.raster(np.ones((4, 4), dtype=np.int32), 2, 2)
    with pytest.raises(ValueError):
        datashader_rs.raster(arr, 2, 2, agg="unknown")
    with pytest.raises(ValueError):
        datashader_rs.raster(arr, 2, 2, interpolate="cubic")
    with pytest.raises(ValueError):
        datashader_rs.raster(arr, 0, 2)
    with pytest.raises(ValueError):
        datashader_rs.raster(arr, 2, 2, x_range=(5.0, 2.0))
    with pytest.raises(ValueError):
        datashader_rs.raster(arr, 2, 2, src_x_range=(2.0, 2.0))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_wire_format_roundtrip(dtype):
    """A resampled raster encodes and decodes bit-identically with the existing float wire path."""
    rng = np.random.default_rng(42)
    src = rng.normal(5.0, 2.0, size=(64, 64)).astype(dtype)
    src[10:20, 10:20] = np.nan

    x_range = (-10.0, 74.0)
    y_range = (-5.0, 69.0)
    grid = datashader_rs.raster(
        src,
        32,
        24,
        x_range=x_range,
        y_range=y_range,
        src_x_range=(0.0, 64.0),
        src_y_range=(0.0, 64.0),
        agg="mean",
    )
    frame = datashader_rs.encode_aggregate(
        grid,
        "mean",
        x_range=x_range,
        y_range=y_range,
        id=7,
    )
    decoded, header = datashader_rs.decode_aggregate(frame)
    assert header["reduction"] == "mean"
    assert header["dtype"] == np.dtype(dtype).name
    assert header["width"] == 32
    assert header["height"] == 24
    assert header["id"] == 7
    assert header["x_range"] == x_range
    assert header["y_range"] == y_range
    finite = grid[np.isfinite(grid)]
    assert header["span"] == (float(finite.min()), float(finite.max()))
    assert decoded.dtype == dtype
    np.testing.assert_array_equal(np.isnan(decoded), np.isnan(grid))
    np.testing.assert_array_equal(decoded[~np.isnan(grid)], grid[~np.isnan(grid)])
