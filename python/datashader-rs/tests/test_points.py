from functools import cache

import datashader as ds
import datashader_rs
import numpy as np
import pandas as pd
import pytest

WIDTH, HEIGHT = 37, 23
X_RANGE = (-3.3, 7.1)
Y_RANGE = (10.0, 12.5)
REDUCTIONS = {
    "count": ds.count,
    "sum": ds.sum,
    "min": ds.min,
    "max": ds.max,
    "mean": ds.mean,
}


def make_random(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(X_RANGE[0] - 1, X_RANGE[1] + 1, n)
    y = rng.uniform(Y_RANGE[0] - 1, Y_RANGE[1] + 1, n)
    v = rng.normal(size=n)
    # NaNs in every column: NaN coordinates are dropped, NaN values are skipped.
    for arr in (x, y, v):
        arr[rng.choice(n, n // 20, replace=False)] = np.nan
    return x, y, v


def make_boundary(n=5_000, seed=1):
    rng = np.random.default_rng(seed)
    x_edges = np.linspace(*X_RANGE, WIDTH + 1)
    y_edges = np.linspace(*Y_RANGE, HEIGHT + 1)
    # Bin edges are where float rounding in the pixel mapping matters most.
    x = np.concatenate([rng.choice(x_edges, n), [X_RANGE[1], X_RANGE[1], X_RANGE[0]]])
    y = np.concatenate([rng.choice(y_edges, n), [Y_RANGE[1], Y_RANGE[0], Y_RANGE[1]]])
    # Just outside the range must be dropped.
    x = np.append(x, [np.nextafter(X_RANGE[1], np.inf), np.nextafter(X_RANGE[0], -np.inf)])
    y = np.append(y, [Y_RANGE[0], Y_RANGE[1]])
    v = rng.integers(-5, 6, len(x)).astype("float64")
    return x, y, v


def make_outside(n=100, seed=2):
    rng = np.random.default_rng(seed)
    return rng.uniform(100, 200, n), rng.uniform(100, 200, n), rng.normal(size=n)


def make_empty():
    e = np.empty(0)
    return e, e.copy(), e.copy()


CASES = {
    "random": make_random,
    "boundary": make_boundary,
    "outside": make_outside,
    "empty": make_empty,
}


STRATEGIES = [
    "auto",
    "grid",
    "grid_interleaved",
    "grid_packed",
    "grid_u16",
    "grid_u8",
    "tiled",
    "tiled_packed",
    "tiled_u8",
    # Tiny rounds and one-row stripes exercise many rounds and every stripe boundary.
    "tiled:stripes=1000,round=1000",
    # A stripe height that does not divide the canvas leaves a short last stripe.
    "tiled_u16:stripes=7,round=777",
]


def datashader_agg(x, y, v, reduction):
    df = pd.DataFrame({"x": x, "y": y, "v": v})
    cvs = ds.Canvas(WIDTH, HEIGHT, x_range=X_RANGE, y_range=Y_RANGE)
    agg = REDUCTIONS[reduction]() if reduction == "count" else REDUCTIONS[reduction]("v")
    return cvs.points(df, "x", "y", agg=agg).values


@cache
def expected_for(case, reduction):
    return datashader_agg(*CASES[case](), reduction)


def check(got, expected, reduction, parallel):
    assert got.shape == expected.shape
    assert got.dtype == expected.dtype
    # Parallel summation order differs from the serial order datashader uses.
    if parallel and reduction in ("sum", "mean"):
        np.testing.assert_allclose(got, expected, rtol=1e-12, equal_nan=True)
    else:
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
@pytest.mark.parametrize("reduction", list(REDUCTIONS))
@pytest.mark.parametrize("case", list(CASES))
def test_matches_datashader(case, reduction, parallel, strategy):
    x, y, v = CASES[case]()
    expected = expected_for(case, reduction)
    values = None if reduction == "count" else v
    got = datashader_rs.points_aggregate(
        x, y, X_RANGE, Y_RANGE, WIDTH, HEIGHT, reduction, values, parallel=parallel,
        strategy=strategy,
    )  # fmt: skip

    assert got.shape == (HEIGHT, WIDTH)
    check(got, expected, reduction, parallel)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
@pytest.mark.parametrize("reduction", ["count", "min", "mean"])
def test_tile_boundaries(strategy, parallel, reduction):
    # Points at the centre of every pixel in the first, last, and each stripe-edge row and
    # column, whatever the stripe height: rows 0..8 cover every power-of-two boundary.
    rows = np.unique(np.r_[np.arange(0, 9), np.arange(HEIGHT - 9, HEIGHT), [15, 16, 17]])
    cols = np.unique(np.r_[0, 1, WIDTH - 2, WIDTH - 1, 15, 16, 17])
    gx, gy = np.meshgrid(cols, rows)
    x = X_RANGE[0] + (gx.ravel() + 0.5) * (X_RANGE[1] - X_RANGE[0]) / WIDTH
    y = Y_RANGE[0] + (gy.ravel() + 0.5) * (Y_RANGE[1] - Y_RANGE[0]) / HEIGHT
    # Repeat so each pixel gets several points, with distinct values.
    x, y = np.tile(x, 3), np.tile(y, 3)
    v = np.arange(len(x), dtype="float64")
    expected = datashader_agg(x, y, v, reduction)
    got = datashader_rs.points_aggregate(
        x, y, X_RANGE, Y_RANGE, WIDTH, HEIGHT, reduction,
        None if reduction == "count" else v, parallel=parallel, strategy=strategy,
    )  # fmt: skip
    check(got, expected, reduction, parallel)


@pytest.mark.parametrize("strategy", ["grid_u8", "grid_u16", "tiled_u8", "tiled_u16", "auto"])
@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
@pytest.mark.parametrize("reduction", ["count", "mean"])
def test_narrow_counters_overflow(strategy, parallel, reduction):
    # More points in one pixel than a u16 holds (and than a u8 by far), so counters wrap many
    # times, plus a second pixel that wraps exactly once and a few single points.
    x_hot, y_hot = 0.5, 0.5
    n_hot, n_edge = 300_000, 65_536
    x = np.r_[np.full(n_hot, x_hot), np.full(n_edge, 0.25), [0.1, 0.9, 1.0]]
    y = np.r_[np.full(n_hot, y_hot), np.full(n_edge, 0.75), [0.1, 0.9, 1.0]]
    v = (np.arange(len(x)) % 7).astype("float64")
    cvs = ds.Canvas(40, 30, x_range=(0, 1), y_range=(0, 1))
    df = pd.DataFrame({"x": x, "y": y, "v": v})
    agg = ds.count() if reduction == "count" else ds.mean("v")
    expected = cvs.points(df, "x", "y", agg=agg).values
    got = datashader_rs.points_aggregate(
        x, y, (0, 1), (0, 1), 40, 30, reduction, None if reduction == "count" else v,
        parallel=parallel, strategy=strategy,
    )  # fmt: skip
    if reduction == "count":
        assert got.max() == n_hot
    check(got, expected, reduction, parallel)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("order", ["x", "y"])
def test_sorted_clustered_input(strategy, order):
    # Sorted and clustered input is the worst case for load balance across stripes and rounds.
    rng = np.random.default_rng(5)
    n = 200_000
    centers = rng.uniform(*X_RANGE, 3)
    x = rng.normal(centers[rng.integers(0, 3, n)], 0.3)
    y = rng.normal(11.0, 0.3, n)
    v = rng.normal(size=n)
    key = x if order == "x" else y
    idx = np.argsort(key)
    x, y, v = x[idx], y[idx], v[idx]
    for reduction in REDUCTIONS:
        expected = datashader_agg(x, y, v, reduction)
        got = datashader_rs.points_aggregate(
            x, y, X_RANGE, Y_RANGE, WIDTH, HEIGHT, reduction,
            None if reduction == "count" else v, parallel=True, strategy=strategy,
        )  # fmt: skip
        check(got, expected, reduction, True)


@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
def test_parallel_chunks_match_datashader(parallel):
    # Large enough to be split across several threads.
    x, y, v = make_random(n=1_000_000, seed=3)
    for reduction in REDUCTIONS:
        expected = datashader_agg(x, y, v, reduction)
        values = None if reduction == "count" else v
        got = datashader_rs.points_aggregate(
            x, y, X_RANGE, Y_RANGE, WIDTH, HEIGHT, reduction, values, parallel=parallel
        )
        check(got, expected, reduction, parallel)


@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
def test_count_of_values_skips_nan_values(parallel):
    x, y, v = make_random()
    df = pd.DataFrame({"x": x, "y": y, "v": v})
    cvs = ds.Canvas(WIDTH, HEIGHT, x_range=X_RANGE, y_range=Y_RANGE)
    expected = cvs.points(df, "x", "y", agg=ds.count("v")).values
    got = datashader_rs.points_aggregate(x, y, X_RANGE, Y_RANGE, WIDTH, HEIGHT, "count", v, parallel=parallel)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
@pytest.mark.parametrize("n", [20_000, 0])
def test_count_cat_matches_datashader(parallel, n):
    x, y, _ = make_random(n=n) if n else make_empty()
    rng = np.random.default_rng(4)
    labels = rng.choice(["a", "b", "c", None], len(x), p=[0.3, 0.3, 0.3, 0.1])
    cat = pd.Categorical(labels, categories=["a", "b", "c"])
    df = pd.DataFrame({"x": x, "y": y, "cat": cat})
    cvs = ds.Canvas(WIDTH, HEIGHT, x_range=X_RANGE, y_range=Y_RANGE)
    # Datashader counts missing categories (code -1) in the last category through
    # negative indexing, so compare against the rows that have a category.
    expected = cvs.points(df[cat.notna()], "x", "y", agg=ds.by("cat", ds.count())).values

    codes = np.asarray(cat.codes, dtype="int32")
    got = datashader_rs.points_count_cat(x, y, codes, 3, X_RANGE, Y_RANGE, WIDTH, HEIGHT, parallel=parallel)
    assert got.shape == (HEIGHT, WIDTH, 3)
    np.testing.assert_array_equal(got, expected)


def test_errors():
    x, y, v = make_random(n=10)
    args = (X_RANGE, Y_RANGE, WIDTH, HEIGHT)
    with pytest.raises(ValueError, match="requires values"):
        datashader_rs.points_aggregate(x, y, *args, "sum")
    with pytest.raises(ValueError, match="unknown reduction"):
        datashader_rs.points_aggregate(x, y, *args, "median", v)
    with pytest.raises(ValueError, match="length"):
        datashader_rs.points_aggregate(x, y[:5], *args, "count")
    with pytest.raises(ValueError, match="invalid range"):
        datashader_rs.points_aggregate(x, y, (1.0, 1.0), Y_RANGE, WIDTH, HEIGHT, "count")
    with pytest.raises(ValueError, match="bins"):
        datashader_rs.points_aggregate(x, y, X_RANGE, Y_RANGE, 0, HEIGHT, "count")
    for bad in ["fast", "grid_wide", "tiled:stripes", "tiled:foo=1", "tiled:round=x"]:
        with pytest.raises(ValueError, match="strategy"):
            datashader_rs.points_aggregate(x, y, *args, "count", strategy=bad)
    with pytest.raises(ValueError, match="limit"):
        datashader_rs.points_aggregate(
            x, y, *args, "count", parallel=True, strategy="tiled:round=100000,max_buffer_bytes=10"
        )
    with pytest.raises(TypeError, match="arrays must be contiguous"):
        datashader_rs.points_aggregate(np.arange(20, dtype="f4")[::2], y, *args, "count")


@pytest.mark.parametrize("y_dtype,v_dtype", [("f4", "f8"), ("f8", "f4")])
def test_mixed_columns_reject_strided_values(y_dtype, v_dtype):
    x = np.arange(10, dtype="f4")
    y = x.astype(y_dtype)
    values = np.arange(20, dtype=v_dtype)[::2]
    with pytest.raises(TypeError, match="arrays must be contiguous"):
        datashader_rs.points_aggregate(x, y, X_RANGE, Y_RANGE, WIDTH, HEIGHT, "sum", values)


def test_auto_strategy_follows_working_set():
    rng = np.random.default_rng(6)
    n = 4_000_000
    uniform = rng.random(n), rng.random(n)
    hot = rng.normal(0.5, 0.001, n).clip(0, 1), rng.normal(0.5, 0.001, n).clip(0, 1)
    pick = datashader_rs.auto_strategy
    unit = ((0, 1), (0, 1))
    # Small canvases keep per-thread grids; narrow counters need a canvas big enough to pay.
    assert pick(*uniform, *unit, 100, 100, "mean") == "grid_packed"
    assert pick(*uniform, *unit, 600, 600, "count") == "grid_u8"
    # Clustered input touches few cache lines, so grids stay cheap on a mid-size canvas.
    assert pick(*hot, *unit, 1000, 1000, "count") == "grid_u8"
    # A large canvas with spread-out points does not fit L2 per thread.
    assert pick(*uniform, *unit, 2000, 2000, "mean") == "tiled_packed"
    assert pick(*uniform, *unit, 3000, 3000, "count") == "tiled_separate"
    # Few points never tile: one grid per thread is cheap next to the binning pass. Counts
    # keep u32 counters, which a sparse grid needs no pass to widen.
    few = uniform[0][:1000], uniform[1][:1000]
    assert pick(*few, *unit, 2000, 2000, "mean") == "grid_u8"
    assert pick(*few, *unit, 2000, 2000, "count") == "grid_separate"
    # About a point per pixel: a single grid gets all the points, which beats tiling's fixed
    # cost, and a sparse count keeps u32 counters.
    mid = uniform[0][:1_000_000], uniform[1][:1_000_000]
    assert pick(*mid, *unit, 2000, 1500, "count") == "grid_separate"
    assert pick(*mid, *unit, 800, 600, "mean") == "grid_u8"
    # Serial calls keep grids while they fit the larger single-thread cache budget.
    assert pick(*uniform, *unit, 600, 600, "mean", parallel=False) == "grid_u8"


def test_mixing_and_summary_fortran_order():
    rng = np.random.default_rng(0)
    c = rng.integers(0, 9, (3, 4, 3), dtype=np.uint32)
    f = np.asfortranarray(c)
    for measure in ("purity", "entropy"):
        np.testing.assert_array_equal(
            datashader_rs.mixing(f, measure),
            datashader_rs.mixing(c, measure),
        )
    for kind in ("predominance", "entropy"):
        np.testing.assert_array_equal(
            datashader_rs.summary(f, kind),
            datashader_rs.summary(c, kind),
        )


def test_summary_scales_overflowing_totals():
    m = np.uint32(0xFFFFFFFF)
    counts = np.array([[[m, 3, 0, 0], [m, m, 1, 1], [0, m - 1, 1, 0]]], dtype=np.uint32)
    scaled = np.array([[[m >> 1, 1, 0, 0], [m >> 2, m >> 2, 1, 1], [0, m - 1, 1, 0]]], dtype=np.uint32)
    for kind in ("predominance", "entropy"):
        np.testing.assert_array_equal(
            datashader_rs.summary(counts, kind),
            datashader_rs.summary(scaled, kind),
        )
