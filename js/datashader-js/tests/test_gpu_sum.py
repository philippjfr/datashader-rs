"""WebGPU sum and mean under contention, and NaN and infinity handling, against datashader.

The WebGPU backend accumulates sum and mean in 96-bit fixed point (sum_fixed in
crates/datashader-wgsl/src/aggregate.wgsl), so dense cells must match datashader to float32
rounding, with no update lost.
"""

import datashader as ds
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.gpu

RUN = """async ({agg, w, h, xr, yr}) => {
  const get = async (k) => new Float64Array(await (await fetch(`/_cols/${k}`)).arrayBuffer());
  const cv = new ds.Canvas({width: w, height: h, xRange: xr, yRange: yr, backend: 'webgpu'});
  const a = await cv.points(await get('x'), await get('y'), {agg, values: await get('v')});
  return {data: Array.from(a.data, (t) => (t === t ? t : null)), backend: a.backend,
          dropped: a.dropped};
}"""


def run_gpu(page, x, y, v, agg, w, h, xr, yr):
    # Columns go over a routed fetch: large evaluate() arguments break the Playwright driver.
    cols = {
        k: np.ascontiguousarray(a, dtype=np.float64).tobytes()
        for k, a in zip("xyv", (x, y, v), strict=True)
    }
    page.route("**/_cols/*", lambda route: route.fulfill(body=cols[route.request.url[-1]]))
    try:
        res = page.evaluate(RUN, dict(agg=agg, w=w, h=h, xr=list(xr), yr=list(yr)))
    finally:
        page.unroute("**/_cols/*")
    assert res["backend"] == "webgpu" and res["dropped"] == 0
    return np.array([np.nan if t is None else t for t in res["data"]], dtype=np.float64).reshape(
        h, w
    )


def reference(x, y, v, agg, w, h, xr, yr):
    df = pd.DataFrame({"x": x, "y": y, "v": v})
    red = {
        "count": ds.count("v"),
        "sum": ds.sum("v"),
        "mean": ds.mean("v"),
        "min": ds.min("v"),
        "max": ds.max("v"),
    }[agg]
    return (
        ds.Canvas(w, h, x_range=xr, y_range=yr)
        .points(df, "x", "y", agg=red)
        .values.astype(np.float64)
    )


def one_cell(n, rng):
    """n points inside one cell of a 8x8 canvas over [0, 1]^2 (cell (4, 4))."""
    return 0.55 + 0.01 * rng.random(n), 0.55 + 0.01 * rng.random(n)


@pytest.mark.parametrize("agg", ["sum", "mean"])
def test_all_points_in_one_cell(ds_page, require_webgpu, agg):
    """2e5 updates to one cell: the float CAS loop dropped almost all of them on NVIDIA."""
    rng = np.random.default_rng(1)
    n = 200_000
    x, y = one_cell(n, rng)
    v = rng.uniform(1, 2, n)
    js = run_gpu(ds_page, x, y, v, agg, 8, 8, (0, 1), (0, 1))
    ref = reference(x, y, v, agg, 8, 8, (0, 1), (0, 1))
    np.testing.assert_array_equal(np.isnan(js), np.isnan(ref))
    np.testing.assert_allclose(js[4, 4], ref[4, 4], rtol=1e-6)


@pytest.mark.parametrize("agg", ["sum", "mean"])
def test_heavy_blob(ds_page, require_webgpu, agg):
    """3e5 points in a tight Gaussian blob, mixed signs, every cell within float32 rounding."""
    rng = np.random.default_rng(2)
    # Larger columns trip the Playwright driver; bench_sum.py covers 1e6 and 5e6 in the page.
    n = 300_000
    x = rng.normal(0.5, 0.05, n)
    y = rng.normal(0.5, 0.05, n)
    v = rng.normal(0.5, 2.0, n)
    w, h, r = 60, 40, (0, 1)
    js = run_gpu(ds_page, x, y, v, agg, w, h, r, r)
    ref = reference(x, y, v, agg, w, h, r, r)
    # A point within float32 rounding of a pixel edge can land one pixel away.
    assert (np.isnan(js) != np.isnan(ref)).sum() <= 2
    both = ~np.isnan(js) & ~np.isnan(ref)
    # Values are float32 on the device (up to max|v| * 2^-24 each), quantized to max|v| / 2^31,
    # and the result is rounded to float32.
    cnt = reference(x, y, v, "count", w, h, r, r)
    vmax = np.abs(v).max()
    per_cell = vmax * 2.0**-23 * (cnt if agg == "sum" else 1)
    bad = np.abs(js - ref) > per_cell + 1e-6 * np.abs(ref)
    # One misplaced edge point changes two cells by up to max|v|.
    assert (bad & both).sum() <= 4, (
        np.argwhere(bad & both)[:10],
        js[bad & both][:10],
        ref[bad & both][:10],
    )


def test_exact_cancellation(ds_page, require_webgpu):
    """Large values of both signs cancel exactly; float32 accumulation would leave noise."""
    rng = np.random.default_rng(3)
    n = 100_000
    x, y = one_cell(n, rng)
    big = rng.uniform(1e3, 2e3, n // 2)
    v = np.concatenate([big, -big])
    v[:4] = [1e3 + 0.5, 1e3 - 0.25, -1e3, -1e3]  # net +0.25 over the first four
    v[n // 2 : n // 2 + 4] = [-1e3 - 0.5, -1e3 + 0.25, 1e3, 1e3]  # net -0.25
    perm = rng.permutation(n)
    js = run_gpu(ds_page, x, y, v[perm], "sum", 8, 8, (0, 1), (0, 1))
    assert abs(js[4, 4] - v.sum()) <= n * 2e3 / 2**31


def test_small_negative_sum(ds_page, require_webgpu):
    """A small negative total is not lost to cancellation between the two 32-bit words."""
    x = np.array([0.1, 0.1, 0.6, 0.6, 0.6])
    y = np.array([0.1, 0.1, 0.6, 0.6, 0.6])
    v = np.array([-1.0, -2.0, 100.0, -0.5, -99.75])
    js = run_gpu(ds_page, x, y, v, "sum", 8, 8, (0, 1), (0, 1))
    assert js[0, 0] == -3.0
    assert js[4, 4] == -0.25


@pytest.mark.parametrize("agg", ["count", "sum", "mean", "min", "max"])
def test_nan_values_and_coordinates_skipped(ds_page, require_webgpu, agg):
    """NaN values and NaN coordinates are skipped; a cell with only NaN values stays empty."""
    rng = np.random.default_rng(4)
    n = 20_000
    x = rng.uniform(0.2, 0.8, n)
    y = rng.uniform(0.2, 0.8, n)
    v = rng.normal(0, 1, n)
    v[::7] = np.nan
    x[1::11] = np.nan
    y[2::13] = np.nan
    # Cell (0, 0) holds only NaN values, cell (7, 7) one finite value among NaNs.
    x[:50], y[:50], v[:50] = 0.01, 0.01, np.nan
    x[50:60], y[50:60], v[50:60] = 0.99, 0.99, np.nan
    v[55] = 3.5
    js = run_gpu(ds_page, x, y, v, agg, 8, 8, (0, 1), (0, 1))
    ref = reference(x, y, v, agg, 8, 8, (0, 1), (0, 1))
    assert (js[0, 0] == 0) if agg == "count" else np.isnan(js[0, 0])
    np.testing.assert_array_equal(np.isnan(js), np.isnan(ref))
    np.testing.assert_allclose(js, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("agg", ["sum", "mean"])
def test_infinite_values(ds_page, require_webgpu, agg):
    """+-inf give +-inf, both in one cell give NaN, and finite cells keep their precision."""
    x = np.array([0.1, 0.1, 0.35, 0.35, 0.6, 0.6, 0.6, 0.85, 0.85])
    y = np.array([0.1, 0.1, 0.35, 0.35, 0.6, 0.6, 0.6, 0.85, 0.85])
    v = np.array([1.0, np.inf, -np.inf, 2.0, np.inf, -np.inf, 1.0, 0.25, 0.5])
    js = run_gpu(ds_page, x, y, v, agg, 4, 4, (0, 1), (0, 1))
    ref = reference(x, y, v, agg, 4, 4, (0, 1), (0, 1))
    assert js[0, 0] == np.inf and js[1, 1] == -np.inf
    # datashader's result for +inf and -inf in one cell depends on point order (a NaN
    # accumulator is replaced by the next value); datashader.js returns NaN like np.nansum.
    assert np.isnan(js[2, 2])
    assert js[3, 3] == ref[3, 3] == (0.75 if agg == "sum" else 0.375)
    assert np.isnan(js[[0, 1, 2, 3], [1, 2, 3, 0]]).all()


def test_write_raises_fixed_point_scale(ds_page, require_webgpu):
    """Rows written after upload with larger values than any uploaded are summed exactly."""
    res = ds_page.evaluate(
        """async () => {
          const pts = await ds.upload(new Float64Array([0.1, 0.6]), new Float64Array([0.1, 0.6]),
                                      new Float64Array([1e-3, 2e-3]), {backend: 'webgpu', capacity: 4});
          pts.write(2, new Float64Array([0.6, 0.6]), new Float64Array([0.6, 0.6]), new Float64Array([1e6, -2.5e5]));
          const cv = new ds.Canvas({width: 2, height: 2, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'});
          const a = await cv.points(pts, null, {agg: 'sum'});
          pts.destroy();
          return Array.from(a.data);
        }"""
    )
    assert res[0] == pytest.approx(1e-3, abs=1e6 / 2**30)
    assert res[3] == np.float32(1e6 - 2.5e5 + 2e-3)


@pytest.mark.parametrize("layout", ["one_cell", "blob"])
def test_dense_1e6_matches_cpu_backend(ds_page, require_webgpu, layout):
    """1e6 points generated in the page: WebGPU sum and mean against the float64 CPU backend."""
    res = ds_page.evaluate(
        """async (layout) => {
          const n = 1000000, x = new Float64Array(n), y = new Float64Array(n), v = new Float64Array(n);
          let s = 7;
          const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
          for (let i = 0; i < n; i++) {
            if (layout === 'one_cell') { x[i] = 0.3 + 0.01 * rnd(); y[i] = 0.3 + 0.01 * rnd(); }
            else {
              const u = Math.sqrt(-2 * Math.log(rnd() + 1e-12)), t = 2 * Math.PI * rnd();
              x[i] = 0.5 + 0.05 * u * Math.cos(t); y[i] = 0.5 + 0.05 * u * Math.sin(t);
            }
            v[i] = 4 * rnd() - 1.5;
          }
          const out = {};
          for (const agg of ['sum', 'mean', 'count']) {
            const run = (backend) => new ds.Canvas({width: 60, height: 40, xRange: [0, 1], yRange: [0, 1], backend})
              .points(x, y, {agg, values: v});
            const [g, c] = [await run('webgpu'), await run('cpu')];
            let worst = 0, moved = 0, cells = 0;
            for (let i = 0; i < c.data.length; i++) {
              const a = g.data[i], b = c.data[i];
              if ((a !== a) !== (b !== b)) { moved++; continue; }
              if (b !== b) continue;
              cells++;
              const err = Math.abs(a - b) / Math.max(Math.abs(b), 1);
              if (agg === 'count') { if (a !== b) moved++; } else worst = Math.max(worst, err);
            }
            out[agg] = {worst, moved, cells, dropped: g.dropped};
          }
          return out;
        }""",
        layout,
    )
    # Edge points can move a pixel between backends only through fused multiply-add on the
    # device; the count shows how many cells that touched.
    assert res["count"]["moved"] <= 4, res
    for agg in ("sum", "mean"):
        r = res[agg]
        assert r["dropped"] == 0 and r["cells"] > 0, res
        # Relative to max(|value|, 1): float32 rounding of the exact result (observed 1.1e-7).
        # A moved point changes two cells by a whole value, so only check when none moved.
        if res["count"]["moved"] == 0:
            assert r["worst"] < 1e-6, res


def test_mean_near_float32_max(ds_page, require_webgpu):
    """A mean of values near the float32 maximum does not overflow through the sum."""
    x = np.array([0.1, 0.1, 0.1])
    y = np.array([0.1, 0.1, 0.1])
    v = np.array([3e38, 3e38, 3e38])
    js = run_gpu(ds_page, x, y, v, "mean", 2, 2, (0, 1), (0, 1))
    assert js[0, 0] == pytest.approx(3e38, rel=1e-6)


@pytest.mark.parametrize("agg", ["sum", "mean"])
def test_outlier_keeps_small_values_exact(ds_page, require_webgpu, agg):
    """1000 x 0.3 in one cell and one 1e9 in another: the fixed-point scale follows the outlier,
    and with 64-bit quantization the small cell kept 30 bits (sum 500 instead of 300)."""
    x = np.r_[np.full(1000, 0.1), 0.9]
    y = np.r_[np.full(1000, 0.1), 0.9]
    v = np.r_[np.full(1000, 0.3), 1e9]
    js = run_gpu(ds_page, x, y, v, agg, 2, 2, (0, 1), (0, 1))
    ref = reference(x, y, v, agg, 2, 2, (0, 1), (0, 1))
    np.testing.assert_array_equal(np.isnan(js), np.isnan(ref))
    np.testing.assert_allclose(js[0, 0], ref[0, 0], rtol=1e-6)
    np.testing.assert_allclose(js[1, 1], ref[1, 1], rtol=1e-6)
