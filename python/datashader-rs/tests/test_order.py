import numpy as np
import pytest
from datashader_rs import RowOrder, Selection, SpatialIndex


def lasso(cx, cy, r, n=48):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = r * (1 + 0.3 * np.sin(5 * t))
    return np.column_stack([cx + rr * np.cos(t), cy + rr * np.sin(t)])


@pytest.fixture(params=["float64", "float32"])
def points(request):
    rng = np.random.default_rng(7)
    n = 200_000
    x = rng.uniform(-5, 5, n).astype(request.param)
    y = rng.standard_normal(n).astype(request.param)
    x[::101] = np.nan
    return x, y


def test_permutation_and_columns(points):
    x, y = points
    order = RowOrder.morton(x, y)
    perm = order.order
    assert len(order) == len(x)
    assert perm.dtype == np.uint32
    assert np.array_equal(np.sort(perm), np.arange(len(x)))
    assert np.array_equal(order.inverse()[perm], np.arange(len(x)))
    xs = order.apply(x)
    assert xs.dtype == x.dtype
    np.testing.assert_array_equal(xs, x[perm])
    nan = np.isnan(x).sum()
    assert np.isnan(xs[-nan:]).all() and not np.isnan(xs[:-nan]).any()
    labels = np.array([f"r{i}" for i in range(len(x))])
    assert np.array_equal(order.apply(labels), labels[perm])
    assert np.array_equal(order.apply(np.arange(len(x))[::-1]), np.arange(len(x))[::-1][perm])


def test_selections_round_trip_and_shrink(points):
    x, y = points
    order = RowOrder.morton(x, y)
    xs, ys = order.apply(x), order.apply(y)
    n = len(x)
    poly = lasso(0.5, 0.0, 2.0)
    orig = Selection.from_words(n, SpatialIndex(x, y).select_polygon(poly))
    sorted_ = Selection.from_words(n, SpatialIndex(xs, ys).select_polygon(poly))
    assert sorted_.count() == orig.count() > 10_000
    assert order.to_original(sorted_) == orig
    assert order.to_sorted(orig) == sorted_
    assert len(sorted_.encode()) * 5 < len(orig.encode())


def test_validation():
    with pytest.raises(ValueError):
        RowOrder(np.array([0, 0], dtype=np.uint32))
    order = RowOrder(np.array([2, 0, 1], dtype=np.uint32))
    assert RowOrder(np.argsort([3.0, 1.0, 2.0])).order.tolist() == [1, 2, 0]
    assert RowOrder([2, 0, 1]).order.tolist() == [2, 0, 1]
    assert RowOrder(np.array([2, 9, 0, 9, 1], dtype=np.int64)[::2]).order.tolist() == [2, 0, 1]
    with pytest.raises(ValueError):
        RowOrder(np.array([-1, 0]))
    with pytest.raises(TypeError):
        RowOrder(np.array([0.0, 1.0]))
    assert order.apply(np.array([10.0, 11.0, 12.0])).tolist() == [12.0, 10.0, 11.0]
    with pytest.raises(ValueError):
        order.apply(np.zeros(4))
    with pytest.raises(ValueError):
        order.to_original(Selection(4))
    with pytest.raises(ValueError):
        RowOrder.morton(np.zeros(4), np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError):
        RowOrder.morton(np.zeros(8)[::2], np.zeros(4))
    assert RowOrder.morton(np.zeros(4), np.zeros(4), cells=16).order.tolist() == [0, 1, 2, 3]
