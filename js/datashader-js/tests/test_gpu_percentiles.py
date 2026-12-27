"""Percentile colour spans: the GPU's on-device span and the CPU percentileSpan against numpy,
and shading with `percentiles` against datashader with the same span."""

import datashader.transfer_functions as tf
import numpy as np
import pytest
import xarray as xr

from conftest import MK_AGG_JS, decode_rgba, nan_to_null

pytestmark = pytest.mark.usefixtures("require_webgpu")

PCT_JS = (
    "async ({vals, kind, w, h, how, percentiles, images}) => {"
    + MK_AGG_JS
    + """
  const {ctx, data, agg} = await mkAgg(vals, kind, w, h);
  const opts = {cmap: [[0, 0, 0], [255, 255, 255]], how, percentiles};
  const g = await ds.shadeGpuToImageData(agg, opts);
  const gpuSpan = await ctx.shader.readPercentileSpan();
  const cpuAgg = new ds.Aggregate({width: w, height: h, data});
  const c = ds.shade(cpuAgg, opts);
  agg.destroy();
  if (!images) return {gpuSpan, cpuSpan: ds.percentileSpan(cpuAgg, percentiles)};
  return {gpu: Array.from(g.data), cpu: Array.from(c.data), gpuSpan,
          cpuSpan: ds.percentileSpan(cpuAgg, percentiles)};
}"""
)


def run(page, a, kind, how="linear", percentiles=(1, 99), images=True):
    h, w = a.shape
    vals = nan_to_null(a.ravel().astype(np.float64))
    res = page.evaluate(
        PCT_JS,
        dict(vals=vals, kind=kind, w=w, h=h, how=how, percentiles=list(percentiles), images=images),
    )
    if not images:
        return res, None, None
    return res, decode_rgba(res["gpu"], h, w), decode_rgba(res["cpu"], h, w)


def numpy_span(a, percentiles):
    f = a.astype(np.float64)
    if a.dtype == np.uint32:
        f[a == 0] = np.nan
    if np.isnan(f).all():
        return None
    return np.nanpercentile(f, percentiles)


def make(kind, shape, seed=3):
    rng = np.random.default_rng(seed)
    if kind == "count":
        a = rng.poisson(4.0, shape).astype(np.uint32)
        a[rng.random(shape) < 0.3] = 0
        a.flat[::997] = 90_000  # outliers that would compress a min/max span
        return a
    a = rng.lognormal(0, 2, shape).astype(np.float32)
    a[rng.random(shape) < 0.3] = np.nan
    a.flat[::1009] = -3e7
    return a


# The GPU span is numpy's linear interpolation of the same two ranks, with the quantile in
# 32-bit fixed point and the lerp in float32: the ranks are exact, the value within a float32
# ulp or two of numpy's float64 result. The CPU span is numpy's to the last bit.
@pytest.mark.parametrize("percentiles", [(1, 99), (0, 100), (2.5, 50), (50, 50)])
@pytest.mark.parametrize(
    "kind,shape",
    [("count", (40, 50)), ("float", (40, 50)), ("count", (300, 400)), ("float", (300, 400))],
)
def test_spans_match_numpy(ds_page, kind, shape, percentiles):
    a = make(kind, shape)
    res, _, _ = run(ds_page, a, kind, percentiles=percentiles, images=False)
    expected = numpy_span(a, percentiles)
    np.testing.assert_array_equal(res["cpuSpan"], expected)
    np.testing.assert_allclose(res["gpuSpan"], expected, rtol=3e-7, atol=0)


@pytest.mark.parametrize("how", ["linear", "log", "cbrt"])
@pytest.mark.parametrize("kind", ["count", "float"])
def test_shading_with_percentiles_matches_datashader(ds_page, kind, how):
    a = make(kind, (60, 80))
    if how != "linear" and kind == "float":
        a = np.abs(a)
    res, gpu, cpu = run(ds_page, a, kind, how=how)
    span = numpy_span(a, (1, 99))
    img = tf.shade(xr.DataArray(a), cmap=["#000000", "#ffffff"], how=how, span=list(span))
    ref = img.values.view(np.uint8).reshape(*a.shape, 4).astype(np.int32)
    assert (cpu[..., 3] == ref[..., 3]).all() and (gpu[..., 3] == ref[..., 3]).all()
    # float32 on the GPU, as in test_gpu_shade: within one level of 255.
    assert np.abs(cpu[..., 0] - ref[..., 0]).max() <= 1
    assert np.abs(gpu[..., 0] - ref[..., 0]).max() <= 1


def test_empty_and_single_cell(ds_page):
    empty = np.full((8, 8), np.nan, np.float32)
    res, gpu, _ = run(ds_page, empty, "float")
    assert res["gpuSpan"] is None and res["cpuSpan"] is None
    assert (gpu[..., 3] == 0).all()
    one = np.zeros((8, 8), np.uint32)
    one[3, 4] = 7
    res, gpu, _ = run(ds_page, one, "count")
    assert res["gpuSpan"] == [7, 7] and res["cpuSpan"] == [7, 7]


def test_percentiles_errors(ds_page):
    err = ds_page.evaluate(
        """() => {
      const agg = new ds.Aggregate({width: 1, height: 1, data: new Uint32Array([1])});
      const msgs = [];
      for (const opts of [{how: 'eq_hist', percentiles: [1, 99]},
                          {how: 'linear', span: [0, 1], percentiles: [1, 99]},
                          {how: 'linear', percentiles: [99, 1]}]) {
        try { ds.shade(agg, opts); msgs.push(null); } catch (e) { msgs.push(e.message); }
      }
      return msgs;
    }"""
    )
    assert "eq_hist" in err[0], err
    assert "span" in err[1], err
    assert "between 0 and 100" in err[2], err
