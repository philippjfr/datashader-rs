import numpy as np
import pytest
from datashader_rs import (
    Selection,
    category_counts,
    column_stats,
    histogram,
    points_aggregate,
    points_count_cat,
    select,
)

N = 300_007


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    x = rng.random(N) * 1.2 - 0.1
    y = rng.random(N)
    v = rng.normal(size=N)
    v[::13] = np.nan
    codes = rng.integers(-1, 6, N).astype(np.int32)
    return x, y, v, codes


def masks():
    rng = np.random.default_rng(2)
    runs = np.zeros(N, bool)
    runs[1000:50_000] = runs[200_000:200_100] = True
    return {
        "none": np.zeros(N, bool),
        "all": np.ones(N, bool),
        "sparse": rng.random(N) < 0.01,
        "dense": rng.random(N) < 0.3,
        "runs": runs,
    }


@pytest.mark.parametrize("name,mask", masks().items())
@pytest.mark.parametrize("parallel", [False, True])
def test_column_stats_match_numpy(data, name, mask, parallel):
    v = data[2]
    s = column_stats(v, Selection.from_bools(mask), parallel=parallel)
    sel = v[mask]
    finite = sel[~np.isnan(sel)]
    assert s["count"] == finite.size
    assert s["nan_count"] == sel.size - finite.size
    if finite.size:
        assert s["sum"] == pytest.approx(finite.sum(), rel=1e-9, abs=1e-9)
        assert s["mean"] == pytest.approx(finite.mean(), rel=1e-9, abs=1e-9)
        assert (s["min"], s["max"]) == (finite.min(), finite.max())
    else:
        assert s["sum"] == 0
        assert np.isnan(s["mean"]) and np.isnan(s["min"]) and np.isnan(s["max"])


@pytest.mark.parametrize("dtype", [np.float32, np.int8, np.int64, np.uint16])
def test_column_stats_dtypes(dtype):
    v = np.array([3, 1, 4, 1, 5, 9, 2, 6], dtype=dtype)
    mask = np.array([1, 0, 1, 1, 0, 1, 0, 0], bool)
    s = column_stats(v, Selection.from_bools(mask))
    assert s["count"] == 4 and s["nan_count"] == 0
    assert (s["sum"], s["min"], s["max"]) == (17, 1, 9)
    assert s["mean"] == 17 / 4


@pytest.mark.parametrize("name,mask", masks().items())
def test_category_counts_match_bincount(data, name, mask):
    codes = data[3]
    sel = codes[mask]
    want = np.bincount(sel[sel >= 0], minlength=6)
    for parallel in (False, True):
        got = category_counts(codes, 6, Selection.from_bools(mask), parallel=parallel)
        assert got.dtype == np.uint64
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(category_counts(codes.astype(np.int8), 3, Selection.from_bools(mask)), want[:3])


@pytest.mark.parametrize("name,mask", masks().items())
@pytest.mark.parametrize("bins,rng", [(10, (-1.0, 1.0)), (64, (-3.0, 2.5)), (7, (0.0, 0.3))])
def test_histogram_matches_numpy(data, name, mask, bins, rng):
    v = data[2]
    want = np.histogram(v[mask], bins, range=rng)[0]
    got = histogram(v, Selection.from_bools(mask), bins, rng)
    np.testing.assert_array_equal(got, want)


def test_histogram_edges_match_numpy():
    # Values on and next to every edge, where numpy corrects the computed bin.
    edges = np.linspace(0, 1, 11)
    v = np.concatenate([edges, np.nextafter(edges, -1), np.nextafter(edges, 2), [np.nan, 1.5]])
    got = histogram(v, Selection.full(len(v)), 10, (0.0, 1.0))
    np.testing.assert_array_equal(got, np.histogram(v, 10, range=(0, 1))[0])
    with pytest.raises(ValueError):
        histogram(v, Selection.full(len(v)), 0, (0.0, 1.0))
    with pytest.raises(ValueError):
        histogram(v, Selection.full(len(v)), 3, (1.0, 1.0))


@pytest.mark.parametrize("reduction", ["count", "sum", "mean", "min", "max"])
@pytest.mark.parametrize("parallel", [False, True])
def test_selected_aggregate_matches_masked_columns(data, reduction, parallel):
    x, y, v, _ = data
    args = ((0.0, 1.0), (0.0, 1.0), 40, 30, reduction)
    for mask in masks().values():
        got = points_aggregate(x, y, *args, values=v, parallel=parallel, selection=Selection.from_bools(mask))
        want = points_aggregate(x[mask], y[mask], *args, values=v[mask])
        np.testing.assert_allclose(got, want, rtol=1e-12, equal_nan=True)
        assert got.dtype == want.dtype


@pytest.mark.parametrize("parallel", [False, True])
def test_selected_count_cat_matches_masked_columns(data, parallel):
    x, y, _, codes = data
    args = (6, (0.0, 1.0), (0.0, 1.0), 40, 30)
    for mask in masks().values():
        s = Selection.from_bools(mask)
        got = points_count_cat(x, y, codes, *args, parallel=parallel, selection=s)
        want = points_count_cat(x[mask], y[mask], codes[mask], *args)
        np.testing.assert_array_equal(got, want)


def test_predicate_selection_feeds_stats(data):
    x, y, v, codes = data
    s = select(v, "gt", 1.0) & select(codes, "in", 2, 3)
    mask = (v > 1.0) & np.isin(codes, [2, 3])
    assert column_stats(v, s)["count"] == mask.sum()
    np.testing.assert_array_equal(category_counts(codes, 6, s), np.bincount(codes[mask], minlength=6))


def test_errors():
    s = Selection(3)
    with pytest.raises(ValueError, match="length"):
        column_stats(np.zeros(4), s)
    with pytest.raises(TypeError):
        column_stats(np.zeros(3, dtype=np.complex64), s)
    with pytest.raises(TypeError):
        category_counts([0, 1, 2], 3, s)
    with pytest.raises(ValueError, match="length"):
        points_aggregate(np.zeros(4), np.zeros(4), (0, 1), (0, 1), 2, 2, "count", selection=s)


def test_huge_bins_and_ncat_raise_value_error():
    s = Selection.full(1)
    with pytest.raises(ValueError, match="could not allocate"):
        histogram(np.zeros(1), s, 2**47, (0.0, 1.0))
    with pytest.raises(ValueError, match="could not allocate"):
        category_counts(np.zeros(1, dtype=np.int32), 2**47, s)
