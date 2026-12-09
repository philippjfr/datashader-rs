"""HoloViews and hvPlot aggregate through `datashader_rs.datashader.register()` unchanged."""

import datashader as ds
import datashader_rs.datashader as dsr
import numpy as np
import pandas as pd
import pytest
import xarray as xr

hv = pytest.importorskip("holoviews")
from holoviews.operation.datashader import datashade, rasterize  # noqa: E402


@pytest.fixture(autouse=True)
def _accelerate_small_frames(always_accelerate):
    pass


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(0)
    n = 50_000
    x = rng.normal(size=n)
    x[::97] = np.nan
    return pd.DataFrame(
        {
            "x": x,
            "y": rng.normal(size=n),
            "v": rng.uniform(size=n),
            "c": pd.Categorical(rng.choice(["a", "b", "c"], n)),
        }
    )


def _both(calls, fn):
    want = fn()
    assert calls["rust"] == 0
    before = calls["original"]
    with dsr.accelerated():
        got = fn()
    assert calls["rust"] >= 1, "not accelerated"
    assert calls["original"] == before
    return got, want


@pytest.mark.parametrize(
    "aggregator",
    [ds.count(), ds.mean("v"), ds.max("v"), ds.by("c", ds.count())],
    ids=["count", "mean", "max", "by"],
)
def test_rasterize(calls, df, aggregator):
    points = hv.Points(df, ["x", "y"], ["v", "c"])

    def run():
        return rasterize(points, aggregator=aggregator, width=300, height=200, dynamic=False)

    got, want = _both(calls, run)
    if isinstance(aggregator, ds.mean):
        xr.testing.assert_allclose(got.data, want.data, rtol=1e-12)
    else:
        xr.testing.assert_identical(got.data, want.data)


def test_datashade(calls, df):
    points = hv.Points(df, ["x", "y"], ["c"])

    def run():
        return datashade(points, aggregator=ds.count_cat("c"), width=300, height=200, dynamic=False)

    got, want = _both(calls, run)
    xr.testing.assert_identical(got.data, want.data)


def test_hvplot_rasterize(calls, df):
    pytest.importorskip("hvplot.pandas")

    def run():
        return df.hvplot.points("x", "y", rasterize=True, dynamic=False, width=300, height=200)

    got, want = _both(calls, run)
    assert type(got) is type(want)
    xr.testing.assert_identical(got.data, want.data)
