"""Compare the CUDA prototype against datashader and the Rust core."""

import datashader as ds
import datashader_rs
import numpy as np
import pandas as pd
import pytest

dc = pytest.importorskip("datashader_rs.cuda", exc_type=ImportError)

pytestmark = pytest.mark.skipif(not dc.is_available(), reason="no CUDA device")

RANGE = ((0.0, 1.0), (0.0, 1.0))


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    n = 200_000
    x = rng.uniform(-0.1, 1.1, n)
    y = rng.normal(0.5, 0.2, n)
    x[::97] = np.nan
    x[1::101] = 1.0
    v = rng.uniform(-5, 100, n)
    v[::31] = np.nan
    codes = rng.integers(-1, 6, n).astype(np.int32)
    return x, y, v, codes


@pytest.mark.parametrize("reduction", ["count", "sum", "min", "max", "mean"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_matches_datashader(data, reduction, dtype):
    x, y, v, _ = (a.astype(dtype) if a.dtype.kind == "f" else a for a in data)
    df = pd.DataFrame({"x": x, "y": y, "v": v})
    cvs = ds.Canvas(plot_width=300, plot_height=200, x_range=RANGE[0], y_range=RANGE[1])
    agg = ds.count() if reduction == "count" else getattr(ds, reduction)("v")
    want = cvs.points(df, "x", "y", agg).values
    got = dc.points_aggregate(
        x, y, *RANGE, 300, 200, reduction, values=None if reduction == "count" else v
    )
    assert got.shape == want.shape
    if reduction == "count":
        np.testing.assert_array_equal(got, want)
    elif reduction in ("min", "max"):
        np.testing.assert_array_equal(got, want.astype(np.float64))
    else:
        np.testing.assert_allclose(got, want, rtol=1e-6, equal_nan=True)


def test_count_cat_matches_core(data):
    x, y, _, codes = data
    want = datashader_rs.points_count_cat(x, y, codes, 6, *RANGE, 120, 80)
    got = dc.points_count_cat(x, y, codes, 6, *RANGE, 120, 80)
    np.testing.assert_array_equal(got, want)


def test_timings_and_limits(data):
    x, y, v, _ = data
    grid, t = dc.points_aggregate(x, y, *RANGE, 64, 64, "mean", values=v, timings=True)
    assert grid.shape == (64, 64)
    assert set(t) == {"upload", "aggregate", "readback"}
    old = dc.memory_limit()
    try:
        dc.memory_limit(1 << 10)
        with pytest.raises(ValueError, match="limit"):
            dc.points_aggregate(x, y, *RANGE, 64, 64, "count")
    finally:
        dc.memory_limit(old)
    with pytest.raises(ValueError):
        dc.points_aggregate(x, y, *RANGE, 64, 64, "mean")
