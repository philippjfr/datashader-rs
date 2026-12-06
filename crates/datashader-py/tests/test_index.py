import numpy as np
import pytest
from datashader_rs import SpatialIndex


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
        np.testing.assert_array_equal(
            np.sort(rows), np.flatnonzero(mask(idx.select_box(xr, yr), len(x)))
        )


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
