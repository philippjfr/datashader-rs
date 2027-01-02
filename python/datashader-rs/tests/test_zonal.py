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


shapely = pytest.importorskip("shapely", minversion="2")


def _geoms(case):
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
