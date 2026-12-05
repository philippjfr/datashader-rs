"""WebGPU pixel mapping at deep zoom, far from the data minimum, against datashader.

Coordinates are float32 offsets from the float64 data minimum. Without the float32 residuals,
a view whose bins are narrower than the float32 spacing at its offset collapses onto a few bins
(800 bins over x 500000..500001 filled 33).
"""

import datashader as ds
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.gpu

RUN = """async ({agg, w, h, xr, yr, write}) => {
  const get = async (k) => new Float64Array(await (await fetch(`/_cols/${k}`)).arrayBuffer());
  const [x, y] = [await get('x'), await get('y')];
  let pts;
  if (write) {
    // Stream the points in after an upload of the first one, through Points.write.
    pts = await ds.upload(x.subarray(0, 1), y.subarray(0, 1), null,
                          {backend: 'webgpu', capacity: x.length});
    pts.write(0, x, y);
  } else {
    pts = await ds.upload(x, y, null, {backend: 'webgpu'});
  }
  const cv = new ds.Canvas({width: w, height: h, xRange: xr, yRange: yr});
  const a = await cv.points(pts, null, {agg});
  pts.destroy();
  return {data: Array.from(a.data), backend: a.backend};
}"""


def run_gpu(page, x, y, w, h, xr, yr, write=False):
    cols = {
        k: np.ascontiguousarray(a, dtype=np.float64).tobytes()
        for k, a in zip("xy", (x, y), strict=True)
    }
    page.route("**/_cols/*", lambda route: route.fulfill(body=cols[route.request.url[-1]]))
    try:
        res = page.evaluate(RUN, dict(agg="count", w=w, h=h, xr=list(xr), yr=list(yr), write=write))
    finally:
        page.unroute("**/_cols/*")
    assert res["backend"] == "webgpu"
    return np.array(res["data"], dtype=np.int64).reshape(h, w)


def reference(x, y, w, h, xr, yr):
    df = pd.DataFrame({"x": x, "y": y})
    agg = ds.Canvas(w, h, x_range=xr, y_range=yr).points(df, "x", "y", agg=ds.count())
    return agg.values.astype(np.int64)


def near_edges(x, y, w, h, xr, yr):
    """Points within float32 rounding of a bin edge, in bin units, which may land one bin away.

    The in-view distance dx = x - xlo is float32 on the GPU, so its error is about
    2^-24 * dx; at most 1e-4 of a bin for these views."""
    fx = (x - xr[0]) * w / (xr[1] - xr[0])
    fy = (y - yr[0]) * h / (yr[1] - yr[0])
    tol = 4 * 2.0**-24 * max(w, h)
    return int(((np.abs(fx - np.round(fx)) < tol) | (np.abs(fy - np.round(fy)) < tol)).sum())


def assert_matches(js, ref, x, y, w, h, xr, yr):
    assert js.sum() == ref.sum()
    # Each point that lands one bin away changes two cells by one.
    assert np.abs(js - ref).sum() <= 2 * near_edges(x, y, w, h, xr, yr)


def probe(n=200_000, seed=0):
    """n points over x 500000..500001 plus one point at x = 0, which sets the origin."""
    rng = np.random.default_rng(seed)
    x = np.r_[500_000 + rng.random(n), 0.0]
    y = np.r_[rng.random(n), 0.5]
    return x, y


@pytest.mark.parametrize("write", [False, True])
def test_deep_zoom_far_from_origin(ds_page, require_webgpu, write):
    x, y = probe()
    xr, yr = (500_000, 500_001), (0, 1)
    js = run_gpu(ds_page, x, y, 800, 4, xr, yr, write=write)
    ref = reference(x, y, 800, 4, xr, yr)
    assert (ref.sum(axis=0) > 0).sum() == 800
    assert (js.sum(axis=0) > 0).sum() == 800
    assert_matches(js, ref, x, y, 800, 4, xr, yr)


@pytest.mark.parametrize("write", [False, True])
def test_residuals_start_after_exact_rows(ds_page, require_webgpu, write):
    """The residual buffer is created at the first inexact row: the exact and NaN rows before
    it keep zero residuals and the later rows land at their own index."""
    x, y = probe()
    # Multiples of 1/32 near 500000 are exact float32 offsets from the origin at 0.
    exact = 500_000 + np.arange(32) / 32
    x = np.r_[0.0, exact, np.nan, x]
    y = np.r_[0.5, np.linspace(0.1, 0.9, 32), np.nan, y]
    xr, yr = (500_000, 500_001), (0, 1)
    js = run_gpu(ds_page, x, y, 800, 4, xr, yr, write=write)
    ref = reference(x, y, 800, 4, xr, yr)
    assert (js.sum(axis=0) > 0).sum() == 800
    assert_matches(js, ref, x, y, 800, 4, xr, yr)


def test_full_view_unchanged(ds_page, require_webgpu):
    """The full extent needs no residuals and still matches datashader."""
    x, y = probe(50_000, seed=1)
    xr, yr = (0, 500_001), (0, 1)
    js = run_gpu(ds_page, x, y, 64, 4, xr, yr)
    assert_matches(js, reference(x, y, 64, 4, xr, yr), x, y, 64, 4, xr, yr)
