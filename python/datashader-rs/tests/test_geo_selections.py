"""Selections on points given as longitude and latitude and stored as Web Mercator metres
(``coordinates="lnglat"``) hit the rows the same shapes hit on the unprojected points."""

import numpy as np
import pytest
from datashader_rs import AggregationService, SpatialIndex, lnglat_to_meters, query, read_parquet, write_parquet
from datashader_rs.parquet import ParquetAggregationService

shapely = pytest.importorskip("shapely", minversion="2")

N = 50_000
FEATURE = {
    "type": "Feature",
    "properties": {"name": "ring"},
    "geometry": {
        "type": "MultiPolygon",
        "coordinates": [
            [[[0, 10], [50, 5], [40, 70], [-10, 60], [0, 10]], [[10, 20], [30, 25], [20, 50], [10, 20]]],
            [[[170, -20], [180, -20], [180, -5], [170, -5], [170, -20]]],
        ],
    },
}
CIRCLES = [(20.0, 40.0, 1e6), (0.0, 84.0, 8e5), (-179.5, -12.0, 3e5), (175.0, 89.0, 2e5)]


@pytest.fixture(scope="module")
def lnglat():
    rng = np.random.default_rng(42)
    lon = rng.uniform(-180, 180, N)
    lat = np.degrees(np.arcsin(rng.uniform(-0.999, 0.999, N)))
    lon[:3000] = rng.uniform(-15, 55, 3000)
    lat[:3000] = rng.uniform(0, 75, 3000)
    return lon, lat


def polygon_rows(lon, lat):
    return np.flatnonzero(shapely.contains_xy(shapely.geometry.shape(FEATURE["geometry"]), lon, lat))


def circle_rows(lon, lat, a, b, meters):
    p1, p2 = np.radians(lat), np.radians(b)
    h = np.sin((p1 - p2) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon - a) / 2) ** 2
    d = 6371008.8 * 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    return np.flatnonzero(d <= meters), np.abs(d - meters) > 1e-3


def check_circle(rows, lon, lat, a, b, meters):
    expected, sure = circle_rows(lon, lat, a, b, meters)
    got = np.zeros(len(lon), bool)
    got[rows] = True
    want = np.zeros(len(lon), bool)
    want[expected] = True
    assert want.any()
    np.testing.assert_array_equal(got[sure], want[sure])


def test_spatial_index_on_projected_points(lnglat):
    lon, lat = lnglat
    x, y = lnglat_to_meters(lon, lat)
    idx = SpatialIndex(x, y)
    expected = polygon_rows(lon, lat)
    assert len(expected) > 1000
    bits = idx.select_polygon(FEATURE, range_coordinates="lnglat")
    got = np.flatnonzero(np.unpackbits(bits.view(np.uint8), bitorder="little")[:N])
    np.testing.assert_array_equal(got, expected)
    q = query({"geometry": FEATURE, "range_coordinates": "lnglat"}, index=idx)
    np.testing.assert_array_equal(q.to_indices(), expected)
    for a, b, m in CIRCLES:
        bits = idx.select_radius_meters(a, b, m, coordinates="mercator")
        check_circle(np.flatnonzero(np.unpackbits(bits.view(np.uint8), bitorder="little")[:N]), lon, lat, a, b, m)


def services(lon, lat, tmp_path):
    write_parquet(tmp_path / "geo.parquet", lon, lat, {"v": np.arange(N, dtype=np.float64)}, row_group_rows=2048)
    parquet = read_parquet(tmp_path / "geo.parquet", coordinates="lnglat")
    return {
        "memory": AggregationService(lon, lat, {"v": np.arange(N, dtype=np.float64)}, coordinates="lnglat"),
        "parquet": ParquetAggregationService(parquet),
    }


def test_services_on_projected_points(lnglat, tmp_path):
    lon, lat = lnglat
    expected = polygon_rows(lon, lat)
    for name, svc in services(lon, lat, tmp_path).items():
        degrees = {**FEATURE, "range_coordinates": "lnglat"}
        np.testing.assert_array_equal(svc.select(degrees).to_indices(), expected, err_msg=name)
        geometry = {**FEATURE["geometry"], "range_coordinates": "lnglat"}
        np.testing.assert_array_equal(svc.select(geometry).to_indices(), expected, err_msg=name)
        within = [{"field": "x", "y": "y", "op": "within", "values": [geometry]}]
        if name != "parquet":
            np.testing.assert_array_equal(svc.select_predicates(within).to_indices(), expected, err_msg=name)
        box = {"type": "box", "x_range": [0, 10], "y_range": [20, 30], "range_coordinates": "lnglat"}
        inside = np.flatnonzero((lon >= 0) & (lon <= 10) & (lat >= 20) & (lat <= 30))
        np.testing.assert_array_equal(svc.select(box).to_indices(), inside, err_msg=name)
        # Without range_coordinates, shapes are in the stored metres, like aggregate ranges.
        (x0, x1), (y0, y1) = lnglat_to_meters(np.array([0.0, 10.0]), np.array([20.0, 30.0]))
        metres = {"type": "box", "x_range": [x0, x1], "y_range": [y0, y1]}
        np.testing.assert_array_equal(svc.select(metres).to_indices(), inside, err_msg=name)
        for a, b, m in CIRCLES:
            for projection in ("lnglat", "mercator", None):
                circle = {"type": "Circle", "coordinates": [a, b], "radius": m, "units": "meters"}
                circle["projection"] = projection
                check_circle(svc.select(circle).to_indices(), lon, lat, a, b, m)


def test_range_coordinates_and_shape_errors(lnglat):
    lon, lat = lnglat
    svc = AggregationService(lon[:100], lat[:100], {}, coordinates="lnglat")
    with pytest.raises(ValueError, match="range_coordinates"):
        svc.select({**FEATURE, "range_coordinates": "wgs84"})
    with pytest.raises(ValueError, match="units='meters'"):
        svc.select({"type": "Circle", "coordinates": [0, 0], "radius": 1, "range_coordinates": "lnglat"})
    with pytest.raises(ValueError, match="projection"):
        svc.select({"type": "Circle", "coordinates": [0, 0], "radius": 1, "units": "meters", "projection": "utm"})
    for shape in (
        {"type": "box"},
        {"type": "box", "x_range": [0, 1]},
        {"type": "Box"},
        {"type": "polygon"},
        {"type": "Polygon"},
        {"type": "MultiPolygon"},
        {"type": "Circle", "coordinates": [0, 0]},
    ):
        with pytest.raises(ValueError):
            svc.select(shape)
    empty = {"type": "MultiPolygon", "coordinates": [], "range_coordinates": "lnglat"}
    assert svc.select(empty).count() == 0
    # A null center falls back to the GeoJSON-style coordinates.
    a, b, m = CIRCLES[0]
    rows = svc.select({"type": "Circle", "center": None, "coordinates": [a, b], "radius": m, "units": "meters"})
    check_circle(rows.to_indices(), lon[:100], lat[:100], a, b, m)
