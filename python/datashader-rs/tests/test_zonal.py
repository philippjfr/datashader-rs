"""Points in polygons against the shapely oracle in tests/fixtures/zonal/zonal.json."""

import json
from pathlib import Path

import datashader_rs as rs
import numpy as np
import pandas as pd
import pytest

FIXTURE = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "zonal" / "zonal.json"
CASES = json.loads(FIXTURE.read_text())


def _zones(case, **kwargs):
    z = case["zones"]
    coords = np.array(z["coords"], dtype=np.float64).reshape(-1, 2)
    offsets = [np.array(z[k], dtype=np.int32) for k in ("rings", "polygons", "multipolygons")]
    return rs.Zones((coords, offsets), coordinates=case["zone_coordinates"], **kwargs)


def _zone_buffers(case, i):
    """The GeoArrow buffers of zone ``i`` alone."""
    z = case["zones"]
    coords = np.array(z["coords"], dtype=np.float64).reshape(-1, 2)
    rings, polys, multi = (np.array(z[k], dtype=np.int32) for k in ("rings", "polygons", "multipolygons"))
    p0, p1 = multi[i], multi[i + 1]
    r0, r1 = polys[p0], polys[p1]
    v0, v1 = rings[r0], rings[r1]
    offsets = [rings[r0 : r1 + 1] - v0, polys[p0 : p1 + 1] - r0, np.array([0, p1 - p0], np.int32)]
    return coords[v0:v1], offsets


def _points(case):
    x, y, v = (_floats(case[k]) for k in ("x", "y", "values"))
    return x, y, v, np.array(case["codes"], dtype=np.int32)


def _floats(values):
    return np.array([np.nan if v is None else v for v in values], dtype=np.float64)


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("max_cells", [1, 50, None])
@pytest.mark.parametrize("parallel", [False, True])
def test_fixture(name, max_cells, parallel):
    case = CASES[name]
    zones = _zones(case, max_cells=max_cells)
    x, y, v, codes = _points(case)
    exp = case["expected"]
    kw = dict(coordinates=case["point_coordinates"], parallel=parallel)
    count = zones.aggregate(x, y, **kw)
    assert count.dtype == np.uint64
    np.testing.assert_array_equal(count, exp["count"])
    np.testing.assert_array_equal(zones.aggregate(x, y, "count", v, **kw), exp["count_values"])
    for red in ("sum", "min", "max", "mean"):
        np.testing.assert_array_equal(zones.aggregate(x, y, red, v, **kw), _floats(exp[red]), err_msg=red)
    cats = zones.aggregate(x, y, "count_cat", codes, **kw)
    np.testing.assert_array_equal(cats.ravel(), exp["count_cat"])
    assert cats.shape == (len(zones), case["ncat"])
    np.testing.assert_array_equal(zones.locate(x, y, coordinates=case["point_coordinates"]), exp["locate"])


def test_float32_points():
    case = CASES["planar"]
    zones = _zones(case)
    x, y, v, _ = _points(case)
    # Quarters and sixteenths are exact in float32.
    x32, y32, v32 = (a.astype(np.float32) for a in (x, y, v))
    np.testing.assert_array_equal(zones.aggregate(x32, y32), case["expected"]["count"])
    np.testing.assert_array_equal(zones.aggregate(x32, y32, "sum", v32), _floats(case["expected"]["sum"]))


def _shapely():
    return pytest.importorskip("shapely", minversion="2")


def _geoms(case):
    shapely = _shapely()
    z = case["zones"]
    coords = np.array(z["coords"]).reshape(-1, 2)
    offsets = [np.array(z[k], dtype=np.int64) for k in ("rings", "polygons", "multipolygons")]
    return shapely.from_ragged_array(shapely.GeometryType.MULTIPOLYGON, coords, offsets)


def test_shapely_geometries():
    case = CASES["planar"]
    geoms = _geoms(case)
    x, y, v, _ = _points(case)
    zones = rs.Zones(geoms)
    np.testing.assert_array_equal(zones.aggregate(x, y), case["expected"]["count"])
    # Single polygons rather than multipolygons, with a missing geometry.
    single = np.array([g.geoms[0] if len(g.geoms) == 1 else g for g in geoms] + [None], dtype=object)
    counts = rs.Zones(single).aggregate(x, y)
    np.testing.assert_array_equal(counts, [*case["expected"]["count"], 0])


def test_geopandas_frame_and_crs():
    gpd = pytest.importorskip("geopandas")
    case = CASES["geo"]
    frame = gpd.GeoDataFrame({"name": [f"z{i}" for i in range(24)]}, geometry=_geoms(case), crs="EPSG:4326")
    x, y, v, codes = _points(case)
    points = pd.DataFrame({"x": x, "y": y, "v": v, "c": pd.Categorical.from_codes(codes, ["a", "b"])})
    out = rs.zonal_frame(points, frame, "mean", "v", coordinates="mercator")
    assert list(out.columns) == ["name", "geometry", "mean_v"]
    np.testing.assert_array_equal(out["mean_v"], _floats(case["expected"]["mean"]))
    cats = rs.zonal_frame(points, frame, "count_cat", "c", coordinates="mercator")
    np.testing.assert_array_equal(cats[["a", "b"]].to_numpy().ravel(), case["expected"]["count_cat"])
    # The zones read EPSG:4326 as degrees; in EPSG:3857 they are metres like the points.
    assert rs.Zones(frame).coordinates == "lnglat"
    metres = frame.to_crs("EPSG:3857")
    assert rs.Zones(metres).coordinates == "mercator"
    # Degree points against zones in metres are projected.
    r = 6378137.0
    lon = np.degrees(x / r)
    lat = np.degrees(2 * np.arctan(np.exp(y / r)) - np.pi / 2)
    counts = rs.Zones(metres).aggregate(lon, lat, coordinates="lnglat")
    np.testing.assert_array_equal(counts, case["expected"]["count"])


def test_arrow_points_and_geoarrow_polygons():
    pa = pytest.importorskip("pyarrow")
    case = CASES["planar"]
    z = case["zones"]
    coords = pa.array(z["coords"], pa.float64())
    arr = pa.ListArray.from_arrays(
        pa.array(z["multipolygons"], pa.int32()),
        pa.ListArray.from_arrays(
            pa.array(z["polygons"], pa.int32()),
            pa.ListArray.from_arrays(pa.array(z["rings"], pa.int32()), pa.FixedSizeListArray.from_arrays(coords, 2)),
        ),
    )
    x, y, v, _ = _points(case)
    table = pa.table({"x": x, "y": y, "v": v})
    np.testing.assert_array_equal(rs.zonal(table, arr, "max", "v"), _floats(case["expected"]["max"]))


def test_spatialpandas_polygons():
    sp = pytest.importorskip("spatialpandas")
    case = CASES["planar"]
    arr = sp.geometry.MultiPolygonArray.from_geopandas(pytest.importorskip("geopandas").GeoSeries(_geoms(case)))
    x, y, _, _ = _points(case)
    np.testing.assert_array_equal(rs.Zones(arr).aggregate(x, y), case["expected"]["count"])


def test_null_rows_are_empty_zones(monkeypatch):
    # spatialpandas keeps the buffers of a null row: here zone 1, a triangle.
    import sys

    zonal = sys.modules["datashader_rs.zonal"]

    box = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [5.0, 5.0], [9.0, 5.0], [9.0, 9.0]])
    offsets = [np.array([0, 4, 7], np.int32), np.array([0, 1, 2], np.int32)]
    buffers = box, offsets
    prepare = zonal._prepare

    def with_null(polygons, *args):
        x, y, offs, values, _ = prepare(polygons, *args)
        return x, y, offs, values, rs.Selection.from_bools(np.array([True, False]))

    monkeypatch.setattr(zonal, "_prepare", with_null)
    zones = rs.Zones(buffers)
    assert zones.extent == (0.0, 0.0, 2.0, 2.0)
    assert zones.zones_at(1, 1) == [0] and zones.zones_at(7, 6) == []
    x, y = np.array([1.0, 7.0, 8.0]), np.array([1.0, 6.0, 8.5])
    np.testing.assert_array_equal(zones.aggregate(x, y), [1, 0])
    np.testing.assert_array_equal(zones.aggregate(x, y, "sum", np.ones(3)), [1, np.nan])
    np.testing.assert_array_equal(zones.locate(x, y), [0, -1, -1])


def test_time_window_selection_and_rows():
    case = CASES["planar"]
    zones = _zones(case)
    x, y, v, _ = _points(case)
    n = len(x)
    times = np.datetime64("2026-01-01", "s") + np.arange(n).astype("timedelta64[s]")
    member = np.zeros((len(zones), n), bool)
    for k in range(n):
        for z in zones.zones_at(x[k], y[k]) if np.isfinite(x[k]) and np.isfinite(y[k]) else []:
            member[z, k] = True
    lo, hi = 1000, 4000
    got = zones.aggregate(x, y, time=times, time_window=(times[lo], times[hi]))
    np.testing.assert_array_equal(got, member[:, lo:hi].sum(axis=1))
    keep = np.zeros(n, bool)
    keep[::3] = True
    np.testing.assert_array_equal(zones.aggregate(x, y, selection=keep), member[:, keep].sum(axis=1))
    both = zones.aggregate(x, y, selection=rs.Selection.from_bools(keep), time=times, time_window=(times[lo], None))
    window = keep.copy()
    window[:lo] = False
    np.testing.assert_array_equal(both, member[:, window].sum(axis=1))
    ranges = np.array([[0, 10], [500, 900]], dtype=np.uint64)
    rows = np.r_[0:10, 500:900]
    np.testing.assert_array_equal(zones.aggregate(x, y, rows=ranges), member[:, rows].sum(axis=1))
    idx = np.array([5, 7, 4000, 11], dtype=np.uint32)
    np.testing.assert_array_equal(zones.aggregate(x, y, rows=idx), member[:, idx].sum(axis=1))


def test_random_polygons_against_shapely():
    shapely = _shapely()
    rng = np.random.default_rng(11)
    polys = []
    for _ in range(60):
        cx, cy, r = rng.uniform(0, 100, 2).tolist() + [rng.uniform(2, 12)]
        k = int(rng.integers(3, 40))
        a = np.sort(rng.uniform(0, 2 * np.pi, k))
        rr = r * rng.uniform(0.3, 1, k)
        shell = np.c_[cx + rr * np.cos(a), cy + rr * np.sin(a)]
        p = shapely.Polygon(shell)
        if not p.is_valid:
            p = shapely.make_valid(p)
            if p.geom_type not in ("Polygon", "MultiPolygon"):
                continue
        polys.append(p)
    polys = np.array(polys, dtype=object)
    x, y = rng.uniform(-5, 105, 50_000), rng.uniform(-5, 105, 50_000)
    pts = shapely.points(x, y)
    expect = np.array([shapely.contains(p, pts).sum() for p in polys])
    np.testing.assert_array_equal(rs.Zones(polys).aggregate(x, y), expect)


def test_errors_and_metadata():
    case = CASES["planar"]
    zones = _zones(case)
    assert len(zones) == 17
    assert zones.extent == (0.0, 0.0, 16.0, 15.0)
    w, h = zones.grid_shape
    assert zones.raster().shape == (h, w)
    assert 0 < zones.mixed_cells < w * h
    assert zones.nbytes >= 4 * w * h
    assert "17 zones" in repr(zones)
    x, y, v, _ = _points(case)
    with pytest.raises(ValueError, match="needs values"):
        zones.aggregate(x, y, "sum")
    with pytest.raises(ValueError, match="reduction"):
        zones.aggregate(x, y, "median", v)
    with pytest.raises(ValueError, match="time column"):
        zones.aggregate(x, y, time_window=(0, 1))
    with pytest.raises(ValueError, match="coordinates"):
        zones.aggregate(x, y, coordinates="wgs84")
    with pytest.raises(ValueError, match="non-finite"):
        rs.Zones((np.array([[0, 0], [1, np.nan], [1, 1.0]]), [np.array([0, 3]), np.array([0, 1])]))


def _service_case():
    case = CASES["geo"]
    x, y, v, codes = _points(case)
    t = np.arange(len(x), dtype=np.int64) * 1000
    cats = pd.Categorical.from_codes(codes, ["a", "b"])
    return case, x, y, v, cats, t


@pytest.mark.parametrize("spatial_index", ["grid", "hilbert"])
def test_service_zonal(spatial_index):
    case, x, y, v, cats, t = _service_case()
    if spatial_index == "hilbert":
        order = rs.RowOrder.hilbert(x, y)
        x, y, v, t = (order.apply(a) for a in (x, y, v, t))
        cats = pd.Categorical.from_codes(order.apply(cats.codes.astype(np.int32)), ["a", "b"])
    svc = rs.AggregationService(
        x, y, {"v": v, "c": cats}, coordinates="mercator", time=t, time_unit="ms", spatial_index=spatial_index
    )
    zones = svc.add_zones("boxes", _zones(case))
    assert svc.zones("boxes") is zones
    np.testing.assert_array_equal(svc.zonal({"zones": "boxes"}), case["expected"]["count"])
    mean = svc.zonal({"zones": "boxes", "reduction": "mean", "column": "v"})
    np.testing.assert_array_equal(mean, _floats(case["expected"]["mean"]))
    cat = svc.zonal({"zones": "boxes", "reduction": "count_cat", "column": "c"})
    np.testing.assert_array_equal(cat.ravel(), case["expected"]["count_cat"])

    window = {"zones": "boxes", "time_window": [1_000_000, 2_500_000], "time_unit": "ms"}
    keep = (t >= 1_000_000) & (t < 2_500_000)
    expect = zones.aggregate(x, y, selection=keep, coordinates="mercator")
    np.testing.assert_array_equal(svc.zonal(window), expect)

    pred = [{"field": "v", "op": "range", "values": [0, 2]}]
    keep2 = keep & (v >= 0) & (v <= 2)
    np.testing.assert_array_equal(
        svc.zonal({**window, "predicates": pred}), zones.aggregate(x, y, selection=keep2, coordinates="mercator")
    )

    # Once the index is built, polygons over a small share of the rows read only those rows.
    svc.index  # noqa: B018
    small = svc.add_zones("one", _zone_buffers(case, 8), coordinates="lnglat")
    got = svc.zonal({"zones": "one", "reduction": "sum", "column": "v"})
    np.testing.assert_array_equal(got, _floats(case["expected"]["sum"])[[8]])
    assert svc._zone_rows(small, "mercator") is not None
    np.testing.assert_array_equal(svc.zonal({"zones": "boxes"}), case["expected"]["count"])


@pytest.mark.parametrize("spatial_index", ["grid", "hilbert"])
def test_service_index_keeps_edge_and_polar_points(spatial_index):
    # A point one ulp west of the zone's Mercator edge maps back onto the edge in degrees, so
    # it is inside by the half-open rule; a point above 89.9 degrees is inside a polar zone.
    west = float(rs.lnglat_to_meters(np.array([-178.0]), np.array([0.0]))[0][0])
    edge = np.nextafter(west, -np.inf)
    px, py = rs.lnglat_to_meters(np.array([0.0]), np.array([89.92]))
    rng = np.random.default_rng(3)
    fx, fy = rs.lnglat_to_meters(rng.uniform(-170, 170, 5000), rng.uniform(-60, 60, 5000))
    x = np.concatenate([[edge, float(px[0])], fx])
    y = np.concatenate([[0.5 * 111_000, float(py[0])], fy])
    if spatial_index == "hilbert":
        order = rs.RowOrder.hilbert(x, y)
        x, y = order.apply(x), order.apply(y)
    svc = rs.AggregationService(x, y, coordinates="mercator", spatial_index=spatial_index)
    box = np.array([[-178.0, 0.0], [-177.0, 0.0], [-177.0, 1.0], [-178.0, 1.0], [-178.0, 0.0]])
    polar = np.array([[-1.0, 89.0], [1.0, 89.0], [1.0, 89.95], [-1.0, 89.95], [-1.0, 89.0]])
    offsets = [np.array([0, 5], np.int32), np.array([0, 1], np.int32)]
    svc.add_zones("edge", (box, offsets), coordinates="lnglat")
    svc.add_zones("polar", (polar, offsets), coordinates="lnglat")
    before = svc.zonal({"zones": "edge"}), svc.zonal({"zones": "polar"})
    assert before[0][0] >= 1 and before[1][0] == 1
    svc.index  # noqa: B018
    np.testing.assert_array_equal(svc.zonal({"zones": "edge"}), before[0])
    np.testing.assert_array_equal(svc.zonal({"zones": "polar"}), before[1])


def test_service_handle_zonal_frame():
    case, x, y, v, cats, t = _service_case()
    svc = rs.AggregationService(x, y, {"v": v, "c": cats}, coordinates="mercator", time=t, time_unit="ms")
    svc.add_zones("boxes", _zones(case))
    counts, header = rs.decode_aggregate(svc.handle_zonal({"zones": "boxes", "id": 7}))
    assert counts.dtype == np.uint32 and counts.shape == (1, 24)
    assert header["id"] == 7 and header["x_range"] == (0.0, 24.0)
    np.testing.assert_array_equal(counts[0], case["expected"]["count"])
    mean, _ = rs.decode_aggregate(svc.handle_zonal({"zones": "boxes", "reduction": "mean", "column": "v"}))
    np.testing.assert_array_equal(mean[0], _floats(case["expected"]["mean"]))
    cat, header = rs.decode_aggregate(svc.handle_zonal({"zones": "boxes", "reduction": "count_cat", "column": "c"}))
    assert cat.shape == (1, 24, 2) and header["ncat"] == 2
    np.testing.assert_array_equal(cat.ravel(), case["expected"]["count_cat"])
    # A category without rows still has its column.
    svc.add_columns({"c3": pd.Categorical.from_codes(np.asarray(cats.codes), ["a", "b", "never"])})
    three = svc.zonal({"zones": "boxes", "reduction": "count_cat", "column": "c3"})
    assert three.shape == (24, 3) and not three[:, 2].any()
    np.testing.assert_array_equal(
        rs.Zones((np.zeros((0, 2)), [np.zeros(1, np.int32)] * 2))
        .aggregate([0.0], [0.0], "count_cat", np.array([1], np.int32), ncat=4)
        .shape,
        (0, 4),
    )
    with pytest.raises(KeyError, match="add_zones"):
        svc.zonal({"zones": "nope"})


def test_parquet_service_refuses_zonal(tmp_path):
    from datashader_rs.parquet import ParquetAggregationService

    x = np.linspace(0, 1, 100)
    rs.write_parquet(tmp_path / "p.parquet", x, x, {"v": x})
    svc = ParquetAggregationService(tmp_path / "p.parquet")
    svc.add_zones("boxes", _zones(CASES["planar"]))
    with pytest.raises(NotImplementedError, match="in memory"):
        svc.zonal({"zones": "boxes"})
