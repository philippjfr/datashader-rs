"""datashader.js against datashader: aggregation (CPU, WASM and WebGPU) and shade normalization."""

import datashader as ds
import datashader.transfer_functions as tf
import numpy as np
import pandas as pd
import pytest

from conftest import enable_wasm

W = H = 40
AGGS = ["count", "sum", "mean", "min", "max"]


def dataset(n=20_000, seed=3, origin=0.0):
    """Points with NaNs, out-of-range points, and points exactly on both range bounds."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.2, 1.2, n) + origin
    y = rng.uniform(-0.2, 1.2, n) + origin
    v = rng.normal(0, 3, n)
    x[:5], y[:5] = origin + np.array([0, 1, 0, 1, 0.5]), origin + np.array([0, 1, 1, 0, 1])
    x[10:15] = np.nan
    y[20:25] = np.nan
    v[30:40] = np.nan
    return x, y, v


def reference(x, y, v, agg, xr, yr, w=W, h=H):
    df = pd.DataFrame({"x": x, "y": y, "v": v})
    cvs = ds.Canvas(w, h, x_range=xr, y_range=yr)
    red = {
        "count": ds.count("v"),
        "sum": ds.sum("v"),
        "mean": ds.mean("v"),
        "min": ds.min("v"),
        "max": ds.max("v"),
    }[agg]
    return cvs.points(df, "x", "y", agg=red).values


RUN = """async ({backend, x, y, v, agg, xr, yr, w, h}) => {
  const c = new ds.Canvas({width: w, height: h, xRange: xr, yRange: yr, backend});
  const a = await c.points(new Float64Array(x), new Float64Array(y),
                           {agg, values: new Float64Array(v)});
  return {data: Array.from(a.data), backend: a.backend, dropped: a.dropped};
}"""


def run_js(page, backend, x, y, v, agg, xr, yr, w=W, h=H):
    # NaN does not survive JSON, so ship it as null and restore it in JS.
    def enc(a):
        return [None if np.isnan(t) else float(t) for t in a]

    page.evaluate("() => { window.__dec = (a) => a.map(t => t === null ? NaN : t); }")
    res = page.evaluate(
        RUN.replace("new Float64Array(x)", "new Float64Array(__dec(x))")
        .replace("new Float64Array(y)", "new Float64Array(__dec(y))")
        .replace("new Float64Array(v)", "new Float64Array(__dec(v))"),
        dict(
            backend=backend,
            x=enc(x),
            y=enc(y),
            v=enc(v),
            agg=agg,
            xr=list(xr),
            yr=list(yr),
            w=w,
            h=h,
        ),
    )
    data = np.array([np.nan if t is None else t for t in res["data"]], dtype=np.float64)
    return data.reshape(h, w), res


def assert_matches(js, ref, agg, mismatch_budget):
    """Count, min and max must match exactly up to a few float32 edge moves; sum/mean use rtol."""
    if agg == "count":
        diff = np.abs(js - ref.astype(np.float64))
        assert diff.sum() <= mismatch_budget, f"{int(diff.sum())} count units differ"
        return
    both = ~np.isnan(js) & ~np.isnan(ref)
    nan_diff = (np.isnan(js) != np.isnan(ref)).sum()
    assert nan_diff <= mismatch_budget
    tol = dict(rtol=1e-5, atol=1e-4) if agg in ("sum", "mean") else dict(rtol=1e-6, atol=1e-6)
    bad = ~np.isclose(js[both], ref[both].astype(np.float64), **tol)
    # A point moved to a neighbouring pixel changes both cells it touches.
    assert bad.sum() <= 2 * mismatch_budget, f"{bad.sum()} cells differ for {agg}"


@pytest.mark.parametrize("agg", AGGS)
@pytest.mark.parametrize("backend", ["cpu", "webgpu", "wasm"])
def test_aggregate_matches_datashader(ds_page, webgpu_available, backend, agg):
    """Every backend reproduces ds.Canvas.points, including NaN, bounds and out-of-range points."""
    if backend == "webgpu" and not webgpu_available:
        pytest.skip("no WebGPU adapter in this browser")
    if backend == "wasm":
        enable_wasm(ds_page)
    x, y, v = dataset()
    xr = yr = (0.0, 1.0)
    js, res = run_js(ds_page, backend, x, y, v, agg, xr, yr)
    assert res["backend"] == backend
    ref = reference(x, y, v, agg, xr, yr)
    # Float32 coordinates can move a point sitting within rounding of a pixel edge.
    assert_matches(js, ref, agg, mismatch_budget=6)
    if backend == "webgpu":
        assert res["dropped"] in (0, None)


@pytest.mark.parametrize("agg", AGGS)
@pytest.mark.parametrize("backend", ["cpu", "wasm"])
def test_data_far_from_origin(ds_page, backend, agg):
    """Offset subtraction in float64 keeps pixel assignment correct at origin 1e6."""
    if backend == "wasm":
        enable_wasm(ds_page)
    x, y, v = dataset(origin=1e6)
    xr = yr = (1e6, 1e6 + 1.0)
    js, _ = run_js(ds_page, backend, x, y, v, agg, xr, yr)
    assert_matches(js, reference(x, y, v, agg, xr, yr), agg, mismatch_budget=6)


@pytest.mark.parametrize("agg", AGGS)
def test_webgpu_matches_cpu(ds_page, require_webgpu, agg):
    """WebGPU and CPU agree except for float32 pixel-edge points (documented in the README).

    The GPU may fuse (x - lo) * scale, so a point within one float32 ulp of a pixel edge can
    land one pixel away. That moves the point between two cells; sum/mean also differ by
    float32 vs float64 accumulation.
    """
    n = 50_000
    x, y, v = dataset(n=n, seed=9)
    xr, yr = (0.1, 0.9), (0.2, 0.8)
    cpu, _ = run_js(ds_page, "cpu", x, y, v, agg, xr, yr)
    gpu, _ = run_js(ds_page, "webgpu", x, y, v, agg, xr, yr)
    budget = 8  # cells; observed 2 to 5 per 5e4 points
    assert (np.isnan(cpu) != np.isnan(gpu)).sum() <= budget
    ok = ~np.isnan(cpu) & ~np.isnan(gpu)
    if agg == "count":
        assert np.abs(gpu - cpu).sum() <= budget
    else:
        rtol = 1e-4 if agg in ("sum", "mean") else 0
        bad = ~np.isclose(gpu[ok], cpu[ok], rtol=rtol, atol=1e-4 if rtol else 0)
        assert bad.sum() <= budget


@pytest.mark.parametrize("agg", ["count", "mean", "count_cat"])
def test_webgpu_read_rect_matches_read(ds_page, require_webgpu, agg):
    """readRect on a GPU-resident aggregate equals the same window of the full readback,
    and readCell the same cell, for windows inside, across and outside the edges."""
    res = ds_page.evaluate(
        """async (agg) => {
          const n = 20000, x = new Float64Array(n), y = new Float64Array(n), v = new Float64Array(n);
          const c = new Uint8Array(n);
          let s = 5; const r = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
          for (let i = 0; i < n; i++) { x[i] = r(); y[i] = r() * r(); v[i] = r(); c[i] = Math.floor(r() * 3); }
          const pts = await ds.upload(x, y, v, {backend: 'webgpu', categories: c, ncat: 3});
          const cv = new ds.Canvas({width: 37, height: 23, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'});
          const a = await cv.points(pts, null, {agg, keepOnGpu: true});
          const out = [];
          for (const [col, row, w, h] of [[3, 4, 5, 6], [-3, -2, 7, 5], [34, 20, 9, 9], [0, 0, 37, 23], [40, 0, 3, 3]]) {
            const rect = await a.readRect(col, row, w, h);
            const cell = rect.width ? await a.readCell(rect.col, rect.row) : null;
            out.push({...rect, data: Array.from(rect.data), type: rect.data.constructor.name,
                      cell: cell == null ? null : Array.from(typeof cell == 'number' ? [cell] : cell)});
          }
          const full = Array.from(await a.read());
          a.destroy();
          pts.destroy();
          return {out, full, ncat: a.ncat};
        }""",
        agg,
    )
    k = max(res["ncat"], 1)
    full = np.array(res["full"], dtype=float).reshape(23, 37, k)
    for rect in res["out"]:
        c, r, w, h = rect["col"], rect["row"], rect["width"], rect["height"]
        assert rect["type"] == ("Float32Array" if agg == "mean" else "Uint32Array")
        expected = full[r : r + h, c : c + w].ravel()
        np.testing.assert_array_equal(np.array(rect["data"], dtype=float), expected)
        if w:
            np.testing.assert_array_equal(np.array(rect["cell"], dtype=float), full[r, c])
    assert [(o["col"], o["row"], o["width"], o["height"]) for o in res["out"]] == [
        (3, 4, 5, 6),
        (0, 0, 4, 3),
        (34, 20, 3, 3),
        (0, 0, 37, 23),
        (40, 0, 0, 0),
    ]


@pytest.mark.parametrize("agg", AGGS)
def test_wasm_matches_cpu(ds_page, agg):
    """WASM and the JS CPU loop agree except for float32 pixel-edge points.

    Both keep the same float32 offsets and round the range bounds alike, so the same points
    are inside; WASM bins in float64 and the JS loop in float32, so a point within one
    float32 ulp of an interior pixel edge can land one pixel away.
    """
    enable_wasm(ds_page)
    x, y, v = dataset(n=50_000, seed=9)
    xr, yr = (0.1, 0.9), (0.2, 0.8)
    cpu, _ = run_js(ds_page, "cpu", x, y, v, agg, xr, yr)
    wasm, res = run_js(ds_page, "wasm", x, y, v, agg, xr, yr)
    assert res["backend"] == "wasm" and res["dropped"] == 0
    budget = 8
    assert (np.isnan(cpu) != np.isnan(wasm)).sum() <= budget
    ok = ~np.isnan(cpu) & ~np.isnan(wasm)
    if agg == "count":
        assert np.nansum(cpu) == np.nansum(wasm)
        assert np.abs(wasm - cpu).sum() <= budget
    else:
        rtol = 1e-6 if agg in ("sum", "mean") else 0
        assert (~np.isclose(wasm[ok], cpu[ok], rtol=rtol, atol=0)).sum() <= budget


def test_resident_points_reaggregate(ds_page, webgpu_available):
    """One upload serves several views and canvas sizes, each matching datashader."""
    backend = "webgpu" if webgpu_available else "cpu"
    x, y, v = dataset(n=30_000, seed=5)
    views = [
        ((0, 1), (0, 1), 40, 40),
        ((0.2, 0.6), (0.3, 0.9), 64, 32),
        ((0.5, 0.55), (0.5, 0.55), 20, 20),
    ]
    ds_page.evaluate(
        """async ({backend, x, y, v}) => {
          const dec = (a) => new Float64Array(a.map(t => t === null ? NaN : t));
          window.__pts = await ds.upload(dec(x), dec(y), dec(v), {backend});
        }""",
        dict(
            backend=backend,
            x=[None if np.isnan(t) else t for t in x],
            y=[None if np.isnan(t) else t for t in y],
            v=[None if np.isnan(t) else t for t in v],
        ),
    )
    for xr, yr, w, h in views:
        res = ds_page.evaluate(
            """async ({xr, yr, w, h}) => {
              const a = await new ds.Canvas({width: w, height: h, xRange: xr, yRange: yr}).points(window.__pts, null, {agg: 'mean'});
              return {data: Array.from(a.data), backend: a.backend};
            }""",
            dict(xr=list(xr), yr=list(yr), w=w, h=h),
        )
        assert res["backend"] == backend
        js = np.array([np.nan if t is None else t for t in res["data"]]).reshape(h, w)
        ref = reference(x, y, v, "mean", xr, yr, w, h)
        assert_matches(js, ref, "mean", mismatch_budget=8)


def test_invalid_inputs(ds_page):
    """Bad ranges and missing values raise clear errors instead of producing garbage."""
    msgs = ds_page.evaluate(
        """async () => {
          const out = [];
          const x = new Float64Array([0.5]);
          for (const f of [
            () => new ds.Canvas({width: 5, height: 5, xRange: [1, 1], yRange: [0, 1], backend: 'cpu'}).points(x, x),
            () => new ds.Canvas({width: 5, height: 5, xRange: [0, 1], yRange: [0, 1], backend: 'cpu'}).points(x, x, {agg: 'sum'}),
            () => new ds.Canvas({width: 5, height: 5, xRange: [0, 1], yRange: [0, 1], backend: 'cpu'}).points(x, x, {agg: 'bogus'}),
          ]) {
            try { await f(); out.push('no error'); } catch (e) { out.push(e.message); }
          }
          return out;
        }"""
    )
    assert "invalid x range" in msgs[0]
    assert "needs values" in msgs[1]
    assert "unknown agg" in msgs[2]


def test_empty_input(ds_page):
    """Zero points give an all-empty aggregate and a fully transparent image."""
    res = ds_page.evaluate(
        """async () => {
          const c = new ds.Canvas({width: 4, height: 4, xRange: [0, 1], yRange: [0, 1], backend: 'cpu'});
          const a = await c.points(new Float64Array(0), new Float64Array(0), {agg: 'count'});
          const img = ds.shade(a, {how: 'eq_hist'});
          return {sum: a.data.reduce((s, t) => s + t, 0), alpha: Array.from(img.data).filter((_, i) => i % 4 === 3).reduce((s, t) => s + t, 0)};
        }"""
    )
    assert res == {"sum": 0, "alpha": 0}


# --- shade -----------------------------------------------------------------

HOWS = ["linear", "log", "cbrt", "eq_hist"]


def datashader_normalized(agg_values, how):
    """The scalar mapping datashader applies before the colormap, scaled to its span."""
    img = tf.shade(
        _to_xarray(agg_values),
        cmap=["#000000", "#ffffff"],
        how=how,
        alpha=255,
    )
    rgba = img.values.view(np.uint8).reshape(*agg_values.shape, 4)
    return rgba[..., 0].astype(np.float64) / 255.0, rgba[..., 3]


def _to_xarray(a):
    import xarray as xr

    return xr.DataArray(a, dims=["y", "x"])


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("kind", ["count", "float"])
def test_shade_matches_datashader(ds_page, how, kind):
    """A black-to-white cmap makes the red channel the normalized value, comparable to tf.shade.

    Tolerance: one 8-bit level (1/255) for the two-stop colormap, plus datashader's own
    uint8 truncation; eq_hist on floats allows 2/255 because the bin centers are summed in a
    different order.
    """
    rng = np.random.default_rng(1)
    if kind == "count":
        a = rng.poisson(3.0, (30, 30)).astype(np.uint32)
        a[rng.random(a.shape) < 0.3] = 0
        a[0, 0] = 5000
    else:
        a = rng.gamma(2.0, 3.0, (30, 30)).astype(np.float32)
        a[rng.random(a.shape) < 0.3] = np.nan
    ref, ref_alpha = datashader_normalized(a, how)
    res = ds_page.evaluate(
        """({vals, kind, how}) => {
          const data = kind === 'count' ? Uint32Array.from(vals.map(t => t ?? 0)) : Float32Array.from(vals.map(t => t ?? NaN));
          const agg = {data, width: 30, height: 30};
          const img = ds.shade(agg, {cmap: [[0, 0, 0], [255, 255, 255]], how});
          return Array.from(img.data);
        }""",
        dict(
            vals=[None if np.isnan(t) else float(t) for t in a.ravel().astype(np.float64)],
            kind=kind,
            how=how,
        ),
    )
    rgba = np.array(res, dtype=np.uint8).reshape(30, 30, 4)
    # datashader row 0 is y_min; the JS image has it at the bottom.
    rgba = rgba[::-1]
    np.testing.assert_array_equal(rgba[..., 3] == 0, ref_alpha == 0)
    ok = ref_alpha != 0
    tol = 2 / 255 if (kind == "float" and how == "eq_hist") else 1.5 / 255
    err = np.abs(rgba[..., 0].astype(np.float64)[ok] / 255 - ref[ok])
    assert err.max() <= tol, f"max error {err.max() * 255:.2f} levels"


# --- named colormaps ---------------------------------------------------------


def _named_cmap(name):
    """The list a name stands for in datashader and colorcet."""
    import colorcet
    import datashader.colors as dscolors

    if name in ("viridis", "inferno", "Greys9", "Hot", "Elevation"):
        return getattr(dscolors, name)
    return getattr(colorcet, name)


NAMED = ["viridis", "inferno", "Greys9", "Hot", "fire", "bmy", "kbc", "blues"]


def test_named_cmaps_are_the_datashader_lists(ds_page):
    """CMAPS holds each list at its native length, as datashader.colors.rgb resolves it."""
    from datashader.colors import rgb

    cmaps = ds_page.evaluate("() => ds.CMAPS")
    for name in NAMED:
        assert cmaps[name] == [list(rgb(c)) for c in _named_cmap(name)], name
    assert {"magma", "mpl_viridis", "mpl_inferno", "mpl_magma", "mpl_blues"} <= set(cmaps)
    assert cmaps["mpl_viridis"] != cmaps["viridis"]


@pytest.mark.parametrize("name", NAMED)
def test_named_cmap_shades_like_datashader(ds_page, name):
    """Shading with a named cmap matches tf.shade with the same datashader/colorcet list.

    Within one level per channel: datashader truncates the interpolated colour, datashader-js
    rounds it.
    """
    rng = np.random.default_rng(2)
    a = rng.poisson(4.0, (30, 30)).astype(np.uint32)
    a[rng.random(a.shape) < 0.2] = 0
    img = tf.shade(_to_xarray(a), cmap=_named_cmap(name), how="linear")
    ref = img.values.view(np.uint8).reshape(30, 30, 4)
    res = ds_page.evaluate(
        """({vals, name}) => {
          const agg = {data: Uint32Array.from(vals), width: 30, height: 30};
          return Array.from(ds.shade(agg, {cmap: name, how: 'linear'}).data);
        }""",
        dict(vals=[int(t) for t in a.ravel()], name=name),
    )
    rgba = np.array(res, dtype=np.uint8).reshape(30, 30, 4)[::-1]
    ok = ref[..., 3] != 0
    np.testing.assert_array_equal(rgba[..., 3] != 0, ok)
    err = np.abs(rgba[..., :3].astype(int) - ref[..., :3].astype(int))[ok]
    assert err.max() <= 1, f"{name}: max error {err.max()} levels"
