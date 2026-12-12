import numpy as np
import pytest
from datashader_rs import HilbertIndex, RowOrder, SpatialIndex, partitions


@pytest.fixture(params=["float64", "float32"])
def sorted_points(request):
    rng = np.random.default_rng(11)
    n = 300_000
    x = (rng.standard_normal(n) * 3e6).astype(request.param)
    y = (rng.uniform(0, 1, n) ** 3 * 4e6 + 3e6).astype(request.param)
    x[::97] = np.nan
    order = RowOrder.hilbert(x, y)
    return order.apply(x), order.apply(y), (x, y, order)


BOXES = [
    ((-1e6, 1e6), (3.2e6, 4e6)),
    ((-2e7, 2e7), (0, 1e7)),
    ((5e6, 6e6), (6e6, 7e6)),
    ((1e8, 2e8), (0, 1)),
]


def test_order_is_a_permutation_with_nan_last(sorted_points):
    xs, ys, (x, _, order) = sorted_points
    perm = order.order
    assert np.array_equal(np.sort(perm), np.arange(len(x)))
    nan = np.isnan(x).sum()
    assert np.isnan(xs[-nan:]).all() and not np.isnan(xs[:-nan]).any()


def test_queries_match_spatial_index(sorted_points):
    xs, ys, _ = sorted_points
    index = HilbertIndex(xs, ys)
    grid = SpatialIndex(xs, ys)
    assert len(index) == len(xs)
    assert index.nbytes < xs.nbytes
    for xr, yr in BOXES:
        np.testing.assert_array_equal(index.select_box(xr, yr), grid.select_box(xr, yr))
        expect = np.sort(grid.rows_box(xr, yr))
        np.testing.assert_array_equal(index.rows_box(xr, yr), expect)
        assert index.count_box(xr, yr) == len(expect)
        cover = index.cover_box(xr, yr)
        assert cover.shape[1] == 2 and cover.dtype == np.uint64
        inside_cover = np.zeros(len(xs), bool)
        for a, b in cover:
            inside_cover[a:b] = True
        assert inside_cover[expect].all()
        ranges, inside = index.ranges_box(xr, yr)
        assert len(ranges) == len(inside) >= len(cover)
        for (a, b), full in zip(ranges, inside, strict=True):
            if full:
                assert np.isin(np.arange(a, b), expect).all()
    poly = [[-2e6, 3.1e6], [2e6, 3.3e6], [0, 6e6]]
    np.testing.assert_array_equal(index.select_polygon(poly), grid.select_polygon(poly))
    np.testing.assert_array_equal(index.select_radius(0, 4e6, 1e6), grid.select_radius(0, 4e6, 1e6))
    np.testing.assert_array_equal(index.nearest(1e5, 3.5e6, 20), grid.nearest(1e5, 3.5e6, 20))


def test_box_rows_are_few_ranges(sorted_points):
    xs, ys, (x, y, _) = sorted_points
    index = HilbertIndex(xs, ys)
    xr, yr = BOXES[0]
    rows = index.rows_box(xr, yr)
    runs = 1 + np.count_nonzero(np.diff(rows.astype(np.int64)) != 1)
    assert len(index.cover_box(xr, yr)) < len(rows) / 100
    assert runs < len(rows) / 20
    original = np.sort(SpatialIndex(x, y).rows_box(xr, yr))
    assert len(original) == len(rows)


def test_unsorted_columns_raise(sorted_points):
    _, _, (x, y, _) = sorted_points
    with pytest.raises(ValueError, match="Hilbert order"):
        HilbertIndex(x, y)


def test_partitions(sorted_points):
    xs, ys, _ = sorted_points
    ranges, bounds = partitions(xs, ys, 10_000)
    assert ranges.shape == (30, 2) and bounds.shape == (30, 4)
    assert ranges[0, 0] == 0 and ranges[-1, 1] == len(xs)
    for (a, b), (x0, x1, y0, y1) in zip(ranges, bounds, strict=True):
        px, py = xs[a:b], ys[a:b]
        ok = np.isfinite(px)
        assert x0 <= np.nanmin(px[ok]) and np.nanmax(px[ok]) <= x1
        assert y0 <= np.nanmin(py[ok]) and np.nanmax(py[ok]) <= y1
    with pytest.raises(ValueError):
        partitions(xs, ys, 0)
