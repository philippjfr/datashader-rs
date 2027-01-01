import struct

import numpy as np
import pytest
from datashader_rs import HilbertIndex, SpatialIndex, query


def mask(words, n):
    return np.unpackbits(words.view(np.uint8), bitorder="little")[:n].astype(bool)


def even_odd(x, y, rings):
    """Even-odd point-in-polygon with the same half-open crossing rule as the index."""
    inside = np.zeros(len(x), dtype=bool)
    for ring in rings:
        ring = np.asarray(ring, dtype=np.float64)
        for a, b in zip(ring, np.roll(ring, -1, axis=0), strict=True):
            if a[1] > b[1]:
                a, b = b, a
            (ax, ay), (bx, by) = a, b
            span = (ay <= y) & (y < by)
            cross = (bx - ax) * (y - ay) - (x - ax) * (by - ay)
            inside ^= span & (cross > 0)
    return inside


def lasso(rng, cx, cy, r, n):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = r * (1 + 0.3 * np.sin(5 * t) + 0.05 * rng.standard_normal(n))
    return np.column_stack([cx + rr * np.cos(t), cy + rr * np.sin(t)])


@pytest.fixture(params=["float64", "float32"])
def points(request):
    rng = np.random.default_rng(1)
    n = 50_000
    centers = rng.uniform(-10, 10, (8, 2))
    k = rng.integers(0, 8, n)
    x = (centers[k, 0] + rng.standard_normal(n)).astype(request.param)
    y = (centers[k, 1] + rng.standard_normal(n)).astype(request.param)
    x[::97] = np.nan
    return x, y


def test_box_and_radius(points):
    x, y = points
    idx = SpatialIndex(x, y)
    assert len(idx) == len(x)
    assert idx.nbytes > 0
    xf, yf = x.astype(np.float64), y.astype(np.float64)
    got = mask(idx.select_box((-3.0, 4.0), (-2.0, 6.5)), len(x))
    np.testing.assert_array_equal(got, (xf >= -3) & (xf <= 4) & (yf >= -2) & (yf <= 6.5))
    got = mask(idx.select_radius(1.0, 2.0, 4.0), len(x))
    np.testing.assert_array_equal(got, (xf - 1) ** 2 + (yf - 2) ** 2 <= 16)


def test_count_box(points):
    x, y = points
    idx = SpatialIndex(x, y)
    boxes = [
        ((-3.0, 4.0), (-2.0, 6.5)),
        ((-100.0, 100.0), (-100.0, 100.0)),
        ((50.0, 60.0), (0.0, 1.0)),
    ]
    for xr, yr in boxes:
        n = int(mask(idx.select_box(xr, yr), len(x)).sum())
        assert idx.count_box(xr, yr) == n
        assert idx.count_box(xr, yr, limit=n) == n
        if n:
            assert n // 2 < idx.count_box(xr, yr, limit=n // 2) <= n
        rows = idx.rows_box(xr, yr)
        assert rows.dtype == np.uint32
        np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(mask(idx.select_box(xr, yr), len(x))))


def test_polygon_and_multipolygon(points):
    x, y = points
    idx = SpatialIndex(x, y)
    xf, yf = x.astype(np.float64), y.astype(np.float64)
    rng = np.random.default_rng(2)
    ring = lasso(rng, 0, 0, 6, 150)
    got = mask(idx.select_polygon(ring), len(x))
    np.testing.assert_array_equal(got, even_odd(xf, yf, [ring]))
    assert got.sum() > 1000

    # GeoJSON MultiPolygon coordinates: polygons of rings, with holes.
    outer = lasso(rng, 0, 0, 8, 2000)
    holes = [lasso(rng, cx, cy, 1.0, 100) for cx, cy in [(-3, 0), (3, 1)]]
    island = lasso(rng, 12, 12, 2, 300)
    multi = [[outer.tolist(), *(h.tolist() for h in holes)], [island.tolist()]]
    got = mask(idx.select_polygon(multi), len(x))
    np.testing.assert_array_equal(got, even_odd(xf, yf, [outer, *holes, island]))


def test_out_accumulates():
    rng = np.random.default_rng(3)
    x, y = rng.uniform(0, 1, (2, 1000))
    idx = SpatialIndex(x, y)
    words = idx.select_box((0, 0.5), (0, 1))
    same = idx.select_box((0.5, 1), (0, 1), out=words)
    assert same is words
    assert mask(words, 1000).all()
    with pytest.raises(ValueError, match="words"):
        idx.select_box((0, 1), (0, 1), out=np.zeros(3, dtype=np.uint64))


def test_nearest(points):
    x, y = points
    idx = SpatialIndex(x, y)
    xf, yf = x.astype(np.float64), y.astype(np.float64)
    d2 = (xf - 1.5) ** 2 + (yf + 0.5) ** 2
    d2[np.isnan(d2)] = np.inf
    expected = np.lexsort((np.arange(len(x)), d2))[:25]
    got = idx.nearest(1.5, -0.5, 25)
    assert got.dtype == np.uint32
    np.testing.assert_array_equal(got, expected)
    near = idx.nearest(1.5, -0.5, 1000, max_dist=0.1)
    np.testing.assert_array_equal(np.sort(near), np.flatnonzero(d2 <= 0.01))
    assert len(idx.nearest(1.5, -0.5, 2**60)) == np.isfinite(d2).sum()


@pytest.mark.parametrize("multi", [False, True])
def test_polygon_encodings_match_shapely(multi):
    shapely = pytest.importorskip("shapely", minversion="2")
    shell = shapely.box(0, 0, 6, 6)
    polygon = shapely.Polygon(shell.exterior, [shapely.box(2, 2, 4, 4).exterior])
    if multi:
        polygon = shapely.MultiPolygon([polygon, shapely.Polygon([(8, 0), (10, 0), (8, 2)])])
    geo = polygon.__geo_interface__
    feature = {"type": "Feature", "geometry": geo, "properties": {"region": 3}}
    encodings = [
        polygon,
        polygon.wkt,
        polygon.wkb,
        shapely.to_wkb(polygon, byte_order=0),
        shapely.to_wkb(shapely.set_srid(shapely.force_3d(polygon), 4326), include_srid=True),
        shapely.to_wkb(shapely.force_3d(polygon), flavor="iso"),
        shapely.force_3d(polygon).wkt,
        geo,
        shapely.force_3d(polygon).__geo_interface__,
        shapely.to_geojson(polygon),
        feature,
        {"type": "FeatureCollection", "features": [feature]},
    ]
    rng = np.random.default_rng(42)
    x, y = rng.uniform(-1, 11, (2, 4096))
    expected = shapely.contains_xy(polygon, x, y)
    idx = SpatialIndex(x, y)
    for value in encodings:
        np.testing.assert_array_equal(mask(idx.select_polygon(value), len(x)), expected)
        np.testing.assert_array_equal(query({"polygon": value}, index=idx).to_bools(), expected)
    # Shell and hole edges alternate under half-open fill. Strict excludes all four.
    edges = SpatialIndex(np.array([0.0, 2.0, 4.0, 6.0]), np.full(4, 3.0))
    assert mask(edges.select_polygon(geo), 4).tolist() == [True, False, True, False]
    assert not edges.select_polygon(polygon, strict=True).any()
    for bad in (polygon.wkb[:-1], polygon.wkb + b"!", shapely.Point(2, 3), {"type": "Feature", "geometry": None}):
        with pytest.raises(ValueError):
            idx.select_polygon(bad)
    np.testing.assert_array_equal(mask(idx.select_polygon(bytearray(polygon.wkb)), len(x)), expected)
    np.testing.assert_array_equal(query({"polygon": bytearray(polygon.wkb)}, index=idx).to_bools(), expected)


@pytest.mark.parametrize("as_string", [False, True])
def test_geojson_dicts_and_strings_reject_the_same_rings(as_string):
    import json

    idx = SpatialIndex(np.array([0.5]), np.array([0.5]))
    square = [[False, False], [True, False], [True, True], [False, True]]
    bad = [
        {"type": "Polygon", "coordinates": coords}
        for coords in (
            [[[0, 0], [1, 1]]],
            [[[0, 0], [1, 0], [float("nan"), 1]]],
            [[[0, 0], [1, 0], [0]]],
            "",
            {},
            ["abc"],
            [[[0, 0], [1, 0], "ab"]],
            [square],
            [[[0, 0], [1, 0], [1, None]]],
        )
    ]
    bad += [
        {"type": "MultiPolygon", "coordinates": ""},
        {"type": "MultiPolygon", "coordinates": {}},
        {"type": "FeatureCollection", "features": ""},
        {"type": "FeatureCollection", "features": {}},
    ]
    for geo in bad:
        with pytest.raises(ValueError):
            idx.select_polygon(json.dumps(geo) if as_string else geo)
    unit = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1]]]}
    assert mask(idx.select_polygon(json.dumps(unit) if as_string else unit), 1).tolist() == [True]


def test_wkb_attribute_may_be_a_bytearray():
    class Geometry:
        wkb = bytearray(struct.pack("<BIII", 1, 3, 1, 4) + struct.pack("<8d", 0, 0, 1, 0, 1, 1, 0, 1))

    idx = SpatialIndex(np.array([0.5, 2.0]), np.array([0.5, 2.0]))
    assert mask(idx.select_polygon(Geometry()), 2).tolist() == [True, False]


@pytest.mark.parametrize("coordinates", ["lonlat", "mercator"])
def test_radius_meters(coordinates):
    lon = np.array([179.9, -179.9, 0, 1, 1, 1, 170, -10, -45, np.nan])
    lat = np.array([0.0, 0.0, 0.0, 0.0, 60.0, 80.0, 89.95, 89.95, -89.0, 10.0])
    x, y = lon, lat
    if coordinates == "mercator":
        x = np.radians(lon) * 6378137
        y = np.arcsinh(np.tan(np.radians(lat))) * 6378137
    idx = SpatialIndex(x, y)
    for a, b in [(180.0, 0.0), (0.0, 0.0), (0.0, 60.0), (0.0, 80.0), (170.0, 89.9), (-45.0, -89.0)]:
        h = (
            np.sin(np.radians(lat - b) / 2) ** 2
            + np.cos(np.radians(lat)) * np.cos(np.radians(b)) * np.sin(np.radians(lon - a) / 2) ** 2
        )
        expected = 6371008.8 * 2 * np.arcsin(np.sqrt(h)) <= 60000
        got = idx.select_radius_meters(a, b, 60000, coordinates=coordinates)
        np.testing.assert_array_equal(mask(got, len(x)), expected)
        expr = {"radiusMeters": [a, b, 60000], "coordinates": coordinates}
        np.testing.assert_array_equal(query(expr, index=idx).to_bools(), expected)
    assert query(
        {"radiusMeters": [0, 0, 60000], "coordinates": None}, index=SpatialIndex(lon, lat)
    ).to_indices().tolist() == [2]
    for args in [(0, 91, 1), (181, 0, 1), (0, 0, -1), (0, 0, np.inf)]:
        with pytest.raises(ValueError):
            idx.select_radius_meters(*args)
    with pytest.raises(ValueError, match="radiusMeters"):
        query({"radiusMeters": [0, 60, 60000, "mercator"]}, index=idx)
    with pytest.raises(ValueError, match="coordinates"):
        idx.select_radius_meters(0, 0, 1, coordinates="unknown")


@pytest.mark.parametrize("coordinates", ["lonlat", "mercator"])
def test_radius_meters_random_global_points(coordinates):
    rng = np.random.default_rng(7)
    lon = rng.uniform(-180, 180, 20_000)
    lat = np.degrees(np.arcsin(rng.uniform(-1, 1, 20_000)))
    x, y = lon, lat
    if coordinates == "mercator":
        x = np.radians(lon) * 6378137
        y = np.arcsinh(np.tan(np.radians(lat))) * 6378137
    idx = SpatialIndex(x, y)
    p1 = np.radians(lat)
    for a, b, meters in [
        (0, 0, 2e6),
        (180, 60, 1.5e6),
        (-179, -80, 3e6),
        (30, 89.8, 1e6),
        (0, -90, 2.5e6),
        (90, 10, 1.9e7),
    ]:
        # Spherical law of cosines, clipped before arccos; points within a metre of the
        # boundary are left out, where its rounding differs from the index's haversine.
        p2 = np.radians(b)
        c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(np.radians(lon - a))
        d = 6371008.8 * np.arccos(np.clip(c, -1, 1))
        got = mask(idx.select_radius_meters(a, b, meters, coordinates=coordinates), len(x))
        sure = np.abs(d - meters) > 1
        assert sure.sum() > 19_000
        np.testing.assert_array_equal(got[sure], (d <= meters)[sure])
        assert got.any()


def test_hilbert_geometry():
    idx = HilbertIndex(np.array([1.0]), np.array([60.0]))
    assert idx.select_radius_meters(0, 60, 60000).tolist() == [1]
    assert idx.select_polygon("POLYGON ((0 59,2 59,2 61,0 61,0 59))").tolist() == [1]


def test_errors_and_empty():
    with pytest.raises(ValueError):
        SpatialIndex(np.zeros(3), np.zeros(4))
    with pytest.raises(ValueError, match="float32 or both float64"):
        SpatialIndex(np.zeros(3, dtype=np.float32), np.zeros(3))
    with pytest.raises(ValueError, match="contiguous"):
        SpatialIndex(np.zeros(6)[::2], np.zeros(3))
    idx = SpatialIndex(np.array([]), np.array([]))
    assert idx.select_box((0, 1), (0, 1)).shape == (0,)
    assert idx.nearest(0, 0, 3).shape == (0,)
    idx = SpatialIndex(np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError):
        idx.select_radius(0, 0, -1)
    with pytest.raises(ValueError, match="finite"):
        idx.select_polygon([[0, 0], [1, np.nan], [1, 1]])
    with pytest.raises(ValueError):
        idx.select_polygon("nope")
