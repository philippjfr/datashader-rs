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


def _mask_variance_clamp(agg: str, got: np.ndarray, want: np.ndarray):
    """Zero the cells where datashader-rs clamps a tiny negative variance (NaN for std) to 0."""
    if agg not in ("var", "std"):
        return got, want
    got, want = got.copy(), want.copy()
    clamped = (got == 0) & (np.isnan(want) | (want < 0))
    got[clamped] = want[clamped] = 0
    return got, want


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
    assert got_np.dtype == want.dtype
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
    assert got_da.dtype == want.dtype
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
            # datashader's variance can round to a tiny negative value (NaN after sqrt) on
            # single-sample cells, which mixed-axis interpolation spreads to neighbours;
            # datashader-rs clamps variance at 0.
            if agg in ("var", "std") and view_name.startswith("mixed_"):
                continue
            want = cvs.raster(da, agg=agg, interpolate=interp)
            got = datashader_rs.raster(da, w, h, xr_v, yr_v, agg=agg, interpolate=interp)

            assert got.dims == want.dims
            assert got.dtype == want.dtype
            np.testing.assert_allclose(got.coords["x"].values, want.coords["x"].values, rtol=0, atol=1e-14)
            np.testing.assert_allclose(got.coords["y"].values, want.coords["y"].values, rtol=0, atol=1e-14)
            assert got.attrs["x_range"] == want.attrs["x_range"]
            assert got.attrs["y_range"] == want.attrs["y_range"]
            assert np.isclose(got.attrs["res"], want.attrs["res"])
            g, wv = _mask_variance_clamp(agg, got.values, want.values)
            _assert_matches(
                g,
                wv,
                msg=f"{dtype.__name__} {orient} {view_name} agg={agg} interp={interp}",
            )


def _starts_in_last_cell(view_lo: float, src_range) -> bool:
    lo, hi, n = min(src_range[:2]), max(src_range[:2]), src_range[2]
    return max(view_lo, lo) >= hi - (hi - lo) / n * 1.001


def _random_case(rng):
    dtype = rng.choice([np.float32, np.float64])
    agg = str(rng.choice(["mean", "min", "max", "first", "last", "mode", "var", "std"]))
    interp = str(rng.choice(["linear", "nearest"]))
    if agg == "mode":
        # Fractional-scale mode deliberately differs (exact area weights), so integer scales only.
        pw, ph = (int(v) for v in rng.integers(1, 15, size=2))
        w, h = pw * int(rng.integers(1, 4)), ph * int(rng.integers(1, 4))
        arr = rng.integers(1, 5, size=(h, w)).astype(dtype)
    else:
        h, w = (int(v) for v in rng.integers(2, 40, size=2))
        loc = float(rng.choice([10.0, 1.0e4]))
        arr = rng.normal(loc, loc / 2, size=(h, w)).astype(dtype)
    arr[rng.random((h, w)) < 0.05] = np.nan

    x0, y0 = (float(v) for v in rng.uniform(-50, 50, size=2))
    xw = float(rng.choice([float(w), rng.uniform(1, 100)]))
    yw = float(rng.choice([float(h), rng.uniform(1, 100)]))
    sx, sy = (x0, x0 + xw), (y0, y0 + yw)
    if rng.random() < 0.3:
        sx, arr = sx[::-1], arr[:, ::-1].copy()
    if rng.random() < 0.3:
        sy, arr = sy[::-1], arr[::-1].copy()
    left, right, bottom, top = min(sx), max(sx), min(sy), max(sy)

    if agg in ("mode", "var", "std"):
        # Full extent only: mode needs an exact integer scale, and the variance clamp spreads
        # through mixed-axis interpolation, so var/std are kept to pure up or down sampling.
        xr_v, yr_v = (left, right), (bottom, top)
        if agg != "mode":
            pw, ph = (int(rng.integers(1, w)), int(rng.integers(1, h)))
            if rng.random() < 0.3:
                pw, ph = int(rng.integers(w, 2 * w + 1)), int(rng.integers(h, 2 * h + 1))
    else:
        pw, ph = (int(v) for v in rng.integers(1, 100, size=2))
        kind = rng.integers(0, 3)
        if kind == 0:
            xr_v, yr_v = (left, right), (bottom, top)
        elif kind == 1:
            a, b = sorted(rng.uniform(left, right, 2))
            c, d = sorted(rng.uniform(bottom, top, 2))
            xr_v, yr_v = (float(a), float(b)), (float(c), float(d))
        else:
            xr_v = (left - rng.uniform(0, xw), right + rng.uniform(-xw / 2, xw))
            yr_v = (bottom - rng.uniform(0, yw), top + rng.uniform(-yw / 2, yw))
    return dict(arr=arr, sx=sx, sy=sy, xr_v=xr_v, yr_v=yr_v, pw=pw, ph=ph, agg=agg, interp=interp)


@pytest.mark.parametrize("seed", range(4))
def test_random_parity_against_datashader(seed):
    """Bit-for-bit parity on random grids, views, orientations and methods.

    Excluded, as documented in docs/notes/raster.md: fractional-scale mode, views starting inside
    the last source cell (datashader returns zeros there) and cells where the variance clamp
    returns 0 for datashader's NaN or tiny negative variance.
    """
    rng = np.random.default_rng(seed)
    checked = 0
    for _ in range(100):
        c = _random_case(rng)
        arr, xr_v, yr_v = c["arr"], tuple(map(float, c["xr_v"])), tuple(map(float, c["yr_v"]))
        if xr_v[1] <= xr_v[0] or yr_v[1] <= yr_v[0]:
            continue
        h, w = arr.shape
        if _starts_in_last_cell(xr_v[0], (*c["sx"], w)) or _starts_in_last_cell(yr_v[0], (*c["sy"], h)):
            continue
        da = _make_da(arr, c["sx"], c["sy"])
        try:
            want = ds.Canvas(c["pw"], c["ph"], x_range=xr_v, y_range=yr_v).raster(
                da, agg=c["agg"], interpolate=c["interp"]
            )
        except ValueError:
            continue
        got = datashader_rs.raster(da, c["pw"], c["ph"], xr_v, yr_v, agg=c["agg"], interpolate=c["interp"])
        msg = repr({k: v for k, v in c.items() if k != "arr"} | {"dtype": arr.dtype.name, "shape": arr.shape})
        assert got.dtype == want.dtype, msg
        np.testing.assert_array_equal(got.coords["x"].values, want.coords["x"].values, err_msg=msg)
        np.testing.assert_array_equal(got.coords["y"].values, want.coords["y"].values, err_msg=msg)
        _assert_matches(*_mask_variance_clamp(c["agg"], got.values, want.values), msg=msg)
        checked += 1
    assert checked > 60


def test_view_starting_inside_last_cell():
    # datashader slices an empty source window here and returns zeros; datashader-rs resamples
    # the last cell.
    arr = np.arange(16, dtype=np.float64).reshape(4, 4)
    da = _make_da(arr, (0.0, 4.0), (0.0, 4.0))
    got = datashader_rs.raster(da, 2, 2, (3.2, 3.8), (3.2, 3.8))
    np.testing.assert_array_equal(got.values, np.full((2, 2), 15.0))
    want = ds.Canvas(2, 2, x_range=(3.2, 3.8), y_range=(3.2, 3.8)).raster(da)
    np.testing.assert_array_equal(want.values, np.zeros((2, 2)))


def test_nodata_copy_keeps_infinity():
    arr = np.array([[1.0, np.inf], [-999.0, np.nan]], dtype=np.float32)
    da = _make_da(arr, (0.0, 2.0), (0.0, 2.0))
    got = datashader_rs.raster(da, 2, 2, (0.0, 2.0), (0.0, 2.0), nodata=-999.0).values
    want = ds.Canvas(2, 2, x_range=(0.0, 2.0), y_range=(0.0, 2.0)).raster(da, nan_value=-999.0).values
    assert got[0, 1] == want[0, 1] == np.inf
    assert got[0, 0] == 1.0 and np.isnan(got[1]).all()


def test_float64_var_std_return_float32():
    rng = np.random.default_rng(3)
    arr = rng.normal(1.0e3, 10.0, size=(30, 20))
    arr[0:3, 0:3] = -1.0
    da = _make_da(arr, (0.0, 20.0), (0.0, 30.0))
    for agg in ("var", "std"):
        for w, h in ((7, 9), (20, 30), (31, 47)):
            got = datashader_rs.raster(da, w, h, agg=agg, nodata=-1.0)
            want = ds.Canvas(w, h).raster(da, agg=agg, nan_value=-1.0)
            assert got.dtype == want.dtype == np.float32
            want_vals = np.where(want.values == np.float32(-1.0), np.nan, want.values)
            _assert_matches(got.values, want_vals, msg=f"{agg} {(w, h)}")
        assert datashader_rs.raster(arr, 7, 9, agg=agg).dtype == np.float32
    assert datashader_rs.raster(arr, 7, 9, agg="mean").dtype == np.float64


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
            _assert_matches(got.values, want_vals, msg=f"nodata {(w, h)} {agg} {dtype}")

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
