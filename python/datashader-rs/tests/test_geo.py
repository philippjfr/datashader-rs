"""Longitude and latitude in the Rust kernels: the geo part of the shared parity suite
(tests/fixtures/parity/geo) on every Python entry point, and the projection itself."""

import functools
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import datashader_rs
import numpy as np
import pytest
from datashader_rs import server

from conftest import gpu_skip_reason

ROOT = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "parity"
MANIFEST = json.loads((ROOT / "geo" / "manifest.json").read_text())
CASES = MANIFEST["cases"]
IDS = [c["id"] for c in CASES]
DTYPES = {"float64": "<f8", "uint32": "<u4"}
HALF_WORLD = np.pi * 6378137


def _load(entry):
    b = (ROOT / entry["file"]).read_bytes()
    assert hashlib.sha256(b).hexdigest() == entry["sha256"], entry["file"]
    return np.frombuffer(b, dtype=DTYPES[entry["dtype"]])


@functools.cache
def _dataset(name):
    return {k: _load(v) for k, v in MANIFEST["datasets"][name]["columns"].items()}


def _case(case):
    """lng, lat, values, the ranges as given, their units, and the expected grid."""
    d = _dataset(case["dataset"])
    e = case["expected"]["float64"]
    want = _load(e).reshape(e["shape"])
    return d["x"], d["y"], d["v"], tuple(case["x_range"]), tuple(case["y_range"]), case["range_coordinates"], want


def _check(case, got, want):
    assert got.shape == want.shape, case["id"]
    if case["agg"] == "count":
        assert got.dtype == np.uint32, case["id"]
    np.testing.assert_array_equal(got, want, err_msg=case["id"])


def _metres(xr, yr, units):
    return datashader_rs.server._project_ranges(xr, yr, units)


def test_geo_fixtures_match_datashader():
    pytest.importorskip("datashader")
    r = subprocess.run(
        [sys.executable, str(ROOT / "generate.py"), "--check", "--part", "geo"], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_lnglat_to_meters_is_datashaders():
    from datashader.utils import lnglat_to_meters

    rng = np.random.default_rng(0)
    lng = np.r_[rng.uniform(-180, 180, 10_000), 0.0, 180.0, -180.0, np.nan, np.inf, 1.0]
    lat = np.r_[rng.uniform(-89.9, 89.9, 10_000), 90.0, -90.0, 85.06, 1.0, 1.0, np.nan]
    with np.errstate(divide="ignore", invalid="ignore"):
        want = lnglat_to_meters(lng, lat)
    for dtype in (np.float64, np.float32):
        got = datashader_rs.lnglat_to_meters(lng.astype(dtype), lat.astype(dtype))
        with np.errstate(divide="ignore", invalid="ignore"):
            ref = lnglat_to_meters(lng.astype(dtype).astype(np.float64), lat.astype(dtype).astype(np.float64))
        for g, w in zip(got, ref, strict=True):
            assert g.dtype == np.float64
            # numpy and the platform libm may round tan and log differently: a few nanometres
            # (2e-9 m on Linux x86-64), which only matters within that distance of a pixel edge.
            np.testing.assert_allclose(g, w, rtol=1e-15, atol=1e-8)
    x, y = datashader_rs.lnglat_to_meters(lng, lat)
    assert y[-5] == -np.inf and y[-6] > 10 * HALF_WORLD and y[-4] > HALF_WORLD
    assert np.isnan(x[-3]) and np.isnan(y[-1]) and np.isinf(x[-2])
    np.testing.assert_array_equal(np.isnan(y), np.isnan(want[1]))
    with pytest.raises(ValueError, match="same length"):
        datashader_rs.lnglat_to_meters(lng, lat[:-1])


def test_ranges_in_degrees_clamp_to_the_square():
    (x0, x1), (y0, y1) = _metres((-180, 180), (-90, 90), "lnglat")
    assert (x0, x1) == (-HALF_WORLD, HALF_WORLD)
    assert y0 == pytest.approx(-HALF_WORLD, rel=1e-14) and y1 == pytest.approx(HALF_WORLD, rel=1e-14)
    assert _metres((0, 1), (2, 3), "mercator") == ((0, 1), (2, 3))
    with pytest.raises(ValueError, match="coordinates"):
        _metres((0, 1), (2, 3), "wgs84")


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_points_aggregate(case, parallel):
    lng, lat, v, xr, yr, units, want = _case(case)
    w, h = case["width"], case["height"]
    got = datashader_rs.points_aggregate(
        lng, lat, xr, yr, w, h, case["agg"], values=v, parallel=parallel, coordinates="lnglat", range_coordinates=units
    )
    _check(case, got, want)


@pytest.mark.parametrize("case", [c for c in CASES if c["agg"] == "count"], ids=lambda c: c["id"])
def test_projected_once_and_count_cat(case):
    """Metres from `lnglat_to_meters` with ``coordinates="mercator"``, and count_cat over one
    category, give the same grid."""
    lng, lat, v, xr, yr, units, want = _case(case)
    w, h = case["width"], case["height"]
    x, y = datashader_rs.lnglat_to_meters(lng, lat)
    mxr, myr = _metres(xr, yr, units)
    got = server.aggregate(x, y, x_range=mxr, y_range=myr, width=w, height=h, values=v, coordinates="mercator")
    _check(case, got, want)
    keep = ~np.isnan(v)
    codes = np.where(keep, 0, -1).astype(np.int32)
    cats = datashader_rs.points_count_cat(
        lng, lat, codes, 1, xr, yr, w, h, coordinates="lnglat", range_coordinates=units
    )
    np.testing.assert_array_equal(cats[..., 0], want)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_service(case):
    lng, lat, v, xr, yr, units, want = _case(case)
    svc = _service(case["dataset"])
    req = {
        "id": 1,
        "x_range": list(xr),
        "y_range": list(yr),
        "range_coordinates": units,
        "width": case["width"],
        "height": case["height"],
        "reduction": case["agg"],
        "column": "v",
        "codec": "none",
    }
    agg, header = datashader_rs.decode_aggregate(svc.handle(req))
    _check(case, agg, want.astype(agg.dtype))
    # The wire header carries the ranges in metres.
    assert tuple(header["x_range"]) == _metres(xr, yr, units)[0]


@functools.cache
def _service(name):
    d = _dataset(name)
    return server.AggregationService(d["x"], d["y"], {"v": d["v"]}, coordinates="lnglat")


def test_projected_points_take_no_origin():
    x = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="origin"):
        server.AggregationService(x, x, coordinates="lnglat", origin="min")
    with pytest.raises(ValueError, match="origin"):
        server.aggregate(x, x, x_range=(0, 1), y_range=(0, 1), width=1, height=1, coordinates="mercator", origin=(0, 0))
    with pytest.raises(ValueError, match="coordinates"):
        server.AggregationService(x, x, coordinates="degrees")


@pytest.mark.parametrize("case", [c for c in CASES if c["agg"] != "mean"], ids=lambda c: c["id"])
def test_parquet_service(case, tmp_path_factory):
    lng, lat, v, xr, yr, units, want = _case(case)
    path = tmp_path_factory.getbasetemp() / f"geo-{case['dataset']}.parquet"
    if not path.exists():
        datashader_rs.write_parquet(path, lng, lat, {"v": v}, row_group_rows=512)
    from datashader_rs.parquet import ParquetAggregationService

    svc = ParquetAggregationService(path, coordinates="lnglat")
    agg, _ = datashader_rs.decode_aggregate(
        svc.handle(
            {
                "id": 1,
                "x_range": list(xr),
                "y_range": list(yr),
                "range_coordinates": units,
                "width": case["width"],
                "height": case["height"],
                "reduction": case["agg"],
                "column": "v",
                "codec": "none",
            }
        )
    )
    _check(case, agg, want.astype(agg.dtype))


def test_register_projects_a_named_pair():
    pd = pytest.importorskip("pandas")
    ds = pytest.importorskip("datashader")
    from datashader_rs.datashader import register, unregister

    case = next(c for c in CASES if c["id"] == "geo-street-z20-sum")
    lng, lat, v, xr, yr, units, want = _case(case)
    mxr, myr = _metres(xr, yr, units)
    df = pd.DataFrame({"lon": lng, "lat": lat, "v": v})
    cvs = ds.Canvas(plot_width=case["width"], plot_height=case["height"], x_range=mxr, y_range=myr)
    register(lnglat=("lon", "lat"))
    try:
        got = cvs.points(df, "lon", "lat", ds.sum("v"))
        # Other column pairs are not projected.
        other = cvs.points(df.rename(columns={"lon": "a", "lat": "b"}), "a", "b", ds.sum("v"))
    finally:
        unregister()
    np.testing.assert_array_equal(got.values, want)
    assert np.isnan(other.values).all()
    with pytest.raises(ValueError, match="lnglat"):
        register(lnglat="lon")
    from datashader_rs.datashader import accelerated, is_registered

    register(lnglat=["lon", "lat"])
    try:
        with accelerated():
            np.testing.assert_array_equal(cvs.points(df, "lon", "lat", ds.sum("v")).values, want)
        register()
        assert is_registered()
        assert np.isnan(cvs.points(df, "lon", "lat", ds.sum("v")).values).all()
    finally:
        unregister()


def test_quantize_mercator_tiles():
    """Each occupied slippy tile has its own origin and step, so a zoom-14 packing holds the
    street points to centimetres where one packing of the globe would step 600 m."""
    lng, lat = _dataset("street")["x"], _dataset("street")["y"]
    x, y = datashader_rs.lnglat_to_meters(lng, lat)
    tiles = datashader_rs.quantize_mercator(x, y, 14)
    size = 2 * HALF_WORLD / 2**14
    seen = np.concatenate([rows for _, _, rows, _ in tiles])
    inside = np.isfinite(x) & np.isfinite(y) & (np.abs(x) <= HALF_WORLD) & (np.abs(y) <= HALF_WORLD)
    np.testing.assert_array_equal(np.sort(seen), np.flatnonzero(inside))
    for col, row, rows, q in tiles:
        ox, oy = q.origin
        assert ox == col * size - HALF_WORLD and oy == HALF_WORLD - (row + 1) * size
        assert max(q.step) < 0.04
        dx, dy = q.dequantize()
        np.testing.assert_array_less(np.abs(x[rows] - ox - dx), q.step[0] / 2 + 1e-9)
        np.testing.assert_array_less(np.abs(y[rows] - oy - dy), q.step[1] / 2 + 1e-9)
    assert datashader_rs.quantize(x, y).step[0] > 500
    with pytest.raises(ValueError, match="zoom"):
        datashader_rs.quantize_mercator(x, y, 31)


_GPU_SKIP = gpu_skip_reason()


@pytest.mark.skipif(_GPU_SKIP is not None, reason=_GPU_SKIP or "")
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_gpu(case):
    """The wgpu host projects in float64 and keeps the residuals of the float32 offsets, so
    the zoom 18 and 20 views of a dataset spanning the globe bin like float64."""
    import datashader_rs.gpu as dg

    lng, lat, v, xr, yr, units, want = _case(case)
    w, h = case["width"], case["height"]
    got = dg.points_aggregate(
        lng, lat, xr, yr, w, h, case["agg"], values=v, coordinates="lnglat", range_coordinates=units
    )
    _check(case, got, want)
    pts = _gpu_points(case["dataset"])
    _check(case, pts.aggregate(xr, yr, w, h, case["agg"], range_coordinates=units), want)


@functools.cache
def _gpu_points(name):
    import datashader_rs.gpu as dg

    d = _dataset(name)
    return dg.Points(d["x"], d["y"], d["v"], coordinates="lnglat")


def _exact_float32_mercator():
    """Metres whose float32 offsets from their minimum are exact, and a zoom-20 view starting
    0.5 m past the second point: float32 bounds would round it back inside."""
    ox = -20037508.0
    x1 = ox + np.float64(np.float32(36814724.0))
    x = np.array([ox, x1])
    y = np.array([0.0, 0.0])
    size = 2 * HALF_WORLD / 2**20
    return x, y, (x1 + 0.5, x1 + 0.5 + size), (-size / 2, size / 2)


@pytest.mark.skipif(_GPU_SKIP is not None, reason=_GPU_SKIP or "")
def test_gpu_mercator_keeps_residuals():
    import datashader_rs.gpu as dg

    x, y, xr, yr = _exact_float32_mercator()
    want = datashader_rs.points_aggregate(x, y, xr, yr, 4, 4, "count", coordinates="mercator")
    assert want.sum() == 0
    got = dg.points_aggregate(x, y, xr, yr, 4, 4, "count", coordinates="mercator")
    np.testing.assert_array_equal(got, want)
    pts = dg.Points(x, y, coordinates="mercator")
    assert pts.origin == (0.0, 0.0)
    np.testing.assert_array_equal(pts.aggregate(xr, yr, 4, 4, "count"), want)
    codes = np.zeros(2, np.int32)
    assert dg.points_count_cat(x, y, codes, 1, xr, yr, 4, 4, coordinates="mercator").sum() == 0
    svc = server.AggregationService(x, y, coordinates="mercator", backend="gpu")
    req = {"x_range": list(xr), "y_range": list(yr), "width": 4, "height": 4}
    np.testing.assert_array_equal(svc.aggregate(req), want)
    # The same columns uploaded as cartesian are a different resident entry.
    cart = server.AggregationService(svc.x, svc.y, backend="gpu")
    assert cart.aggregate(req).sum() == 1


@pytest.mark.skipif(_GPU_SKIP is not None, reason=_GPU_SKIP or "")
def test_gpu_categories_take_coordinates():
    import datashader_rs.gpu as dg

    case = next(c for c in CASES if c["id"] == "geo-street-z20-count")
    lng, lat, v, xr, yr, units, _ = _case(case)
    w, h = case["width"], case["height"]
    codes = (np.arange(len(lng)) % 3).astype(np.int32)
    geo = dict(coordinates="lnglat", range_coordinates=units)
    want = datashader_rs.points_count_cat(lng, lat, codes, 3, xr, yr, w, h, **geo)
    assert want.sum() > 0
    np.testing.assert_array_equal(dg.points_count_cat(lng, lat, codes, 3, xr, yr, w, h, **geo), want)
    mix = dg.points_mixing(lng, lat, codes, 3, xr, yr, w, h, "purity", **geo)
    np.testing.assert_allclose(mix, datashader_rs.mixing(want, "purity"), atol=1e-6)

    pts = dg.Points(lng, lat, codes=codes, coordinates="lnglat")
    mxr, myr = _metres(xr, yr, units)
    np.testing.assert_array_equal(pts.count_cat(3, xr, yr, w, h, range_coordinates=units), want)
    np.testing.assert_array_equal(pts.summary(3, xr, yr, w, h, range_coordinates=units), pts.summary(3, mxr, myr, w, h))
    np.testing.assert_array_equal(
        pts.mixing(3, xr, yr, w, h, "entropy", range_coordinates=units), pts.mixing(3, mxr, myr, w, h, "entropy")
    )
    sel = datashader_rs.Selection.from_bools(codes == 1)
    split = pts.count_split(sel, xr, yr, w, h, range_coordinates=units)
    np.testing.assert_array_equal(split, pts.count_split(sel, mxr, myr, w, h))
    np.testing.assert_array_equal(split[..., 1], want[..., 1])


def test_null_range_coordinates_mean_metres():
    d = _dataset("city")
    svc = server.AggregationService(d["x"], d["y"], coordinates="lnglat")
    req = {"x_range": [1.4e6, 1.6e6], "y_range": [6.8e6, 7.0e6], "width": 4, "height": 4}
    np.testing.assert_array_equal(svc.aggregate({**req, "range_coordinates": None}), svc.aggregate(req))


def test_parquet_projected_origin_rejected_before_scan(tmp_path, monkeypatch):
    from datashader_rs import parquet

    path = tmp_path / "p.parquet"
    datashader_rs.write_parquet(path, np.array([1.0, 2.0]), np.array([3.0, 4.0]), {})

    def scan(*args):
        raise AssertionError("scanned the file")

    monkeypatch.setattr(parquet, "_finite_min", scan)
    with pytest.raises(ValueError, match="origin"):
        parquet.ParquetAggregationService(path, coordinates="lnglat", origin="min")


def test_register_keeps_the_frame():
    """Projection replaces the pair in a shallow copy: any column name works, NaN stays NaN
    and the caller's frame keeps its degrees."""
    pd = pytest.importorskip("pandas")
    ds = pytest.importorskip("datashader")
    from datashader_rs.datashader import register, unregister

    df = pd.DataFrame({"lon": [13.4, np.nan, 13.5], "lat": [52.5, 52.5, np.nan], "self": [1.0, 2.0, 3.0]})
    (x0, x1), (y0, y1) = _metres((13.0, 14.0), (52.0, 53.0), "lnglat")
    cvs = ds.Canvas(plot_width=2, plot_height=2, x_range=(x0, x1), y_range=(y0, y1))
    register(lnglat=("lon", "lat"))
    try:
        got = cvs.points(df, "lon", "lat", ds.sum("self"))
    finally:
        unregister()
    assert np.nansum(got.values) == 1.0
    assert df["lon"].iloc[0] == 13.4 and df["lat"].iloc[0] == 52.5
