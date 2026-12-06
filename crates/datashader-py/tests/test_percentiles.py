"""Exact quantiles and percentile colour spans against numpy and datashader."""

import datashader.transfer_functions as dtf
import numpy as np
import pytest
import xarray as xr
from datashader_rs import Selection, column_percentile_span, quantiles, tf

N = 400_003
QS = [0.0, 0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999, 1.0]


def columns():
    rng = np.random.default_rng(5)
    normal = rng.normal(size=N)
    normal[::17] = np.nan
    heavy = rng.pareto(0.7, N)  # values over many orders of magnitude
    heavy[::5] *= -1
    ties = rng.integers(0, 4, N).astype(np.int32)
    outliers = rng.random(N).astype(np.float32)
    outliers[::50_000] = 1e30
    inf = rng.random(N)
    inf[:3] = [np.inf, -np.inf, np.nan]
    return {
        "normal": normal,
        "heavy": heavy,
        "ties": ties,
        "outliers": outliers,
        "uint8": rng.integers(0, 255, N).astype(np.uint8),
        "inf": inf,
    }


def masks():
    rng = np.random.default_rng(6)
    runs = np.zeros(N, bool)
    runs[1000:90_000] = True
    one = np.zeros(N, bool)
    one[12345] = True
    return {
        "all": np.ones(N, bool),
        "random": rng.random(N) < 0.3,
        "runs": runs,
        "one": one,
        "none": np.zeros(N, bool),
    }


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("mask_name", list(masks()))
@pytest.mark.parametrize("col", list(columns()))
def test_quantiles_match_numpy(col, mask_name, parallel):
    values = columns()[col]
    mask = masks()[mask_name]
    got = quantiles(values, Selection.from_bools(mask), QS, parallel=parallel)
    picked = values[mask].astype(np.float64)
    if np.isnan(picked).all():
        assert np.isnan(got).all()
        return
    expected = np.nanquantile(picked, QS)
    np.testing.assert_array_equal(got, expected)


def test_column_percentile_span():
    values = columns()["outliers"]
    mask = masks()["random"]
    sel = Selection.from_bools(mask)
    lo, hi = column_percentile_span(values, sel, (2, 98))
    assert (lo, hi) == tuple(np.nanpercentile(values[mask].astype(np.float64), [2, 98]))
    assert hi < 1  # the 1e30 outliers don't stretch the span
    assert column_percentile_span(values, Selection.from_bools(masks()["none"])) is None
    with pytest.raises(ValueError):
        column_percentile_span(values, sel, (60, 40))
    with pytest.raises(ValueError):
        quantiles(values, sel, [1.5])
    with pytest.raises(ValueError):
        quantiles(values[:10], sel, [0.5])


def aggs():
    rng = np.random.default_rng(7)
    counts = rng.poisson(3, (120, 160)).astype(np.uint32)
    counts[5, 5] = 100_000
    means = rng.normal(size=(120, 160))
    means[rng.random(means.shape) < 0.4] = np.nan
    means[0, 0] = 1e9
    return {"count": counts, "mean64": means, "mean32": means.astype(np.float32)}


@pytest.mark.parametrize("name", list(aggs()))
def test_percentile_span_of_cells(name):
    agg = aggs()[name]
    filled = agg.astype(np.float64)
    if agg.dtype == np.uint32:
        filled[agg == 0] = np.nan
    expected = tuple(np.nanpercentile(filled, [1, 99]))
    assert tf.percentile_span(agg) == expected
    assert tf.percentile_span(agg, (5, 95), parallel=True) == tuple(
        np.nanpercentile(filled, [5, 95])
    )
    empty = np.zeros_like(agg) if agg.dtype == np.uint32 else np.full_like(agg, np.nan)
    assert tf.percentile_span(empty) is None


@pytest.mark.parametrize("how", ["linear", "log", "cbrt"])
@pytest.mark.parametrize("name", list(aggs()))
def test_shade_with_percentiles_matches_datashader_span(name, how):
    agg = aggs()[name]
    span = tf.percentile_span(agg, (1, 99))
    got = tf.shade(agg, how=how, percentiles=(1, 99))
    np.testing.assert_array_equal(got, tf.shade(agg, how=how, span=span))
    da = xr.DataArray(agg, dims=["y", "x"])
    expected = dtf.shade(da, how=how, span=list(span)).data
    np.testing.assert_array_equal(got, expected)


def test_shade_percentiles_errors():
    agg = aggs()["count"]
    with pytest.raises(ValueError):
        tf.shade(agg, how="linear", span=(0, 1), percentiles=(1, 99))
    with pytest.raises(ValueError):
        tf.shade(np.zeros((2, 2, 3), np.uint32), percentiles=(1, 99))
    with pytest.raises(ValueError):
        tf.shade(agg, how="eq_hist", percentiles=(1, 99))
