"""count_cat aggregation and categorical shading against datashader."""

import datashader as ds
import datashader.transfer_functions as tf
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from conftest import enable_wasm

W, H = 40, 30
COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#ffff33", "#a65628", "#f781bf"]
HOWS = ["linear", "log", "cbrt", "eq_hist"]


def dataset(n=30_000, ncat=4, seed=2):
    """Points with NaNs, out-of-range points and points on both range bounds."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.2, 1.2, n)
    y = rng.uniform(-0.2, 1.2, n)
    c = rng.integers(0, ncat, n)
    x[:5], y[:5] = [0, 1, 0, 1, 0.5], [0, 1, 1, 0, 1]
    x[10:14] = np.nan
    return x, y, c.astype(np.uint8)


def reference(x, y, c, ncat, w=W, h=H, xr=(0.0, 1.0), yr=(0.0, 1.0)):
    cats = pd.Categorical.from_codes(c, [str(i) for i in range(ncat)])
    df = pd.DataFrame({"x": x, "y": y, "cat": cats})
    return ds.Canvas(w, h, x_range=xr, y_range=yr).points(df, "x", "y", ds.by("cat", ds.count()))


ENC = "(a) => a.map(t => t === null ? NaN : t)"
AGG_JS = """async ({backend, x, y, c, ncat, w, h, xr, yr, memoryLimit}) => {
  const dec = (a) => new Float64Array(a.map(t => t === null ? NaN : t));
  const opts = {width: w, height: h, xRange: xr, yRange: yr, backend};
  if (memoryLimit) opts.memoryLimit = memoryLimit;
  const cv = new ds.Canvas(opts);
  const a = await cv.points(dec(x), dec(y), {agg: 'count_cat', categories: Uint8Array.from(c), ncat});
  return {data: Array.from(a.data), ncat: a.ncat, backend: a.backend};
}"""


def run_agg(page, backend, x, y, c, ncat, w=W, h=H, xr=(0, 1), yr=(0, 1), memory_limit=None):
    res = page.evaluate(
        AGG_JS,
        dict(
            backend=backend,
            x=[None if np.isnan(t) else float(t) for t in x],
            y=[None if np.isnan(t) else float(t) for t in y],
            c=c.tolist(),
            ncat=ncat,
            w=w,
            h=h,
            xr=list(xr),
            yr=list(yr),
            memoryLimit=memory_limit,
        ),
    )
    return np.array(res["data"], dtype=np.int64).reshape(h, w, ncat), res


@pytest.mark.parametrize("ncat", [1, 2, 4, 8])
@pytest.mark.parametrize("backend", ["cpu", "webgpu", "wasm"])
def test_count_cat_matches_datashader(ds_page, webgpu_available, backend, ncat):
    """count_cat equals ds.by(cat, count()) except float32 pixel-edge moves."""
    if backend == "webgpu" and not webgpu_available:
        pytest.skip("no WebGPU adapter")
    if backend == "wasm":
        enable_wasm(ds_page)
    x, y, c = dataset(ncat=ncat)
    got, res = run_agg(ds_page, backend, x, y, c, ncat)
    assert res["backend"] == backend and res["ncat"] == ncat
    ref = reference(x, y, c, ncat).values.astype(np.int64)
    assert got.shape == ref.shape
    # A point within float32 rounding of a pixel edge moves one cell: 2 units of difference.
    assert np.abs(got - ref).sum() <= 12


def test_cpu_and_gpu_agree(ds_page, webgpu_available):
    """Both backends place points identically (same float32 arithmetic)."""
    if not webgpu_available:
        pytest.skip("no WebGPU adapter")
    x, y, c = dataset(n=60_000, ncat=5, seed=8)
    cpu, _ = run_agg(ds_page, "cpu", x, y, c, 5, xr=(0.1, 0.9), yr=(0.2, 0.8))
    gpu, _ = run_agg(ds_page, "webgpu", x, y, c, 5, xr=(0.1, 0.9), yr=(0.2, 0.8))
    assert np.abs(cpu - gpu).sum() <= 8


def test_categories_absent_from_data(ds_page):
    """A category with no points yields an all-zero plane, not an error."""
    x, y, _ = dataset(n=5000, ncat=2)
    c = np.zeros(len(x), np.uint8)
    got, _ = run_agg(ds_page, "cpu", x, y, c, 3)
    assert got[..., 1:].sum() == 0 and got[..., 0].sum() > 0


@pytest.mark.parametrize("backend", ["cpu", "webgpu", "wasm"])
def test_missing_categories_are_skipped(ds_page, webgpu_available, backend):
    """Out-of-range and negative codes are skipped.

    Datashader wraps negative codes into the last category through negative indexing; this
    implementation skips them instead (documented in the README).
    """
    if backend == "webgpu" and not webgpu_available:
        pytest.skip("no WebGPU adapter")
    if backend == "wasm":
        enable_wasm(ds_page)
    n = 1000
    rng = np.random.default_rng(0)
    x, y = rng.random(n), rng.random(n)
    codes = np.zeros(n, np.int32)
    codes[:100] = -1
    codes[100:200] = 7  # out of range for ncat=3
    res = ds_page.evaluate(
        """async ({backend, x, y, c}) => {
          const cv = new ds.Canvas({width: 5, height: 5, xRange: [0, 1], yRange: [0, 1], backend});
          const a = await cv.points(Float64Array.from(x), Float64Array.from(y),
            {agg: 'count_cat', categories: Int32Array.from(c), ncat: 3});
          return Array.from(a.data);
        }""",
        dict(backend=backend, x=x.tolist(), y=y.tolist(), c=codes.tolist()),
    )
    assert sum(res) == n - 200


def test_memory_limit_error(ds_page):
    """An aggregate over the memory limit raises a clear error before allocating."""
    msg = ds_page.evaluate(
        """async () => {
          const x = Float64Array.from([0.5]);
          const cv = new ds.Canvas({width: 1000, height: 1000, xRange: [0, 1], yRange: [0, 1],
                                    backend: 'cpu', memoryLimit: 64 * 2 ** 20});
          try {
            await cv.points(x, x, {agg: 'count_cat', categories: Uint8Array.from([0]), ncat: 32});
            return 'no error';
          } catch (e) { return e.message; }
        }"""
    )
    assert "memory limit" in msg and "32" in msg


def test_ncat_validation(ds_page):
    """ncat must be between 1 and 256."""
    msg = ds_page.evaluate(
        """async () => {
          const x = Float64Array.from([0.5]);
          try { await new ds.Canvas({width: 2, height: 2, xRange: [0, 1], yRange: [0, 1], backend: 'cpu'})
                  .points(x, x, {agg: 'count_cat', categories: Uint8Array.from([0]), ncat: 0});
                return 'no error'; }
          catch (e) { return e.message; }
        }"""
    )
    assert "ncat" in msg


# --- shading ----------------------------------------------------------------

SHADE_JS = """async ({vals, h, w, ncat, how, colors, opts, mode}) => {
  const ctx = await ds.gpuContextForTests();
  const data = Uint32Array.from(vals);
  const buf = ctx.buffer({size: Math.max(16, data.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST});
  ctx.device.queue.writeBuffer(buf, 0, data);
  const o = {how, colorKey: colors, ...opts};
  const agg = new ds.Aggregate({width: w, height: h, ncat, data: null,
    gpu: {buffer: buf, ctx, type: 'u32', ncat, destroy: () => buf.destroy()}});
  const out = {};
  if (mode !== 'cpu') out.gpu = Array.from((await ds.shadeGpuToImageData(agg, o)).data);
  out.cpu = Array.from(ds.shade(new ds.Aggregate({width: w, height: h, ncat, data}), o).data);
  agg.destroy();
  return out;
}"""


def js_shade(page, a, how, colors=COLORS, **opts):
    h, w, ncat = a.shape
    res = page.evaluate(
        SHADE_JS,
        dict(
            vals=a.ravel().tolist(),
            h=h,
            w=w,
            ncat=ncat,
            how=how,
            colors=colors[:ncat],
            opts=opts,
            mode="both",
        ),
    )

    def decode(flat):
        return np.array(flat, np.uint8).reshape(h, w, 4)[::-1].astype(int)

    return decode(res["gpu"]), decode(res["cpu"])


def ds_shade(a, how, colors=COLORS, **kw):
    h, w, ncat = a.shape
    da = xr.DataArray(
        a,
        dims=["y", "x", "cat"],
        coords={"y": np.arange(h), "x": np.arange(w), "cat": [str(i) for i in range(ncat)]},
    )
    key = {str(i): colors[i] for i in range(ncat)}
    img = tf.shade(da, color_key=key, how=how, **kw)
    return img.values.view(np.uint8).reshape(h, w, 4).astype(int)


def make_counts(ncat, seed=3, shape=(H, W)):
    rng = np.random.default_rng(seed)
    a = rng.poisson(1.2, (*shape, ncat)).astype(np.uint32)
    a[rng.random(shape) < 0.3] = 0
    a[0, 0] = [500] + [0] * (ncat - 1)  # one pure, very dense cell
    return a


# Measured tolerances (levels of 255, GPU vs datashader): colour channels exact to 1 (float32
# division and truncation can differ by one level), alpha within 1 for linear/log/cbrt and
# within 2 for eq_hist on totals (the CDF is built from float32 bins on the device).
@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("ncat", [2, 4, 8])
def test_shade_matches_datashader(ds_page, require_webgpu, how, ncat):
    """GPU and CPU categorical shading agree with tf.shade on RGBA within measured levels."""
    a = make_counts(ncat)
    gpu, cpu = js_shade(ds_page, a, how)
    ref = ds_shade(a, how)
    on = ref[..., 3] > 0
    assert ((gpu[..., 3] == 0) == ~on).all(), "empty cells must be transparent"
    for name, img in (("gpu", gpu), ("cpu", cpu)):
        err = np.abs(img - ref)[on]
        p = np.percentile(err, [50, 99, 99.9])
        tol_rgb, tol_a = 1, (2 if how == "eq_hist" else 1)
        assert err[:, :3].max() <= tol_rgb, f"{name} {how} rgb max {err[:, :3].max()} p={p}"
        assert err[:, 3].max() <= tol_a, f"{name} {how} alpha max {err[:, 3].max()} p={p}"


def test_pure_colour_and_ncat1(ds_page, require_webgpu):
    """A cell with one category takes exactly that colour; ncat=1 shades like its colour."""
    a = np.zeros((4, 4, 1), np.uint32)
    a[1, 1, 0] = 9
    a[2, 2, 0] = 3
    gpu, cpu = js_shade(ds_page, a, "linear", colors=["#336699"])
    ref = ds_shade(a, "linear", colors=["#336699"])
    for img in (gpu, cpu):
        assert (img[..., :3][a[..., 0] > 0] == [0x33, 0x66, 0x99]).all()
        assert np.abs(img - ref)[a[..., 0] > 0].max() <= 1
    a2 = make_counts(4)
    a2[3, 3] = [0, 7, 0, 0]
    gpu, _ = js_shade(ds_page, a2, "log")
    assert (gpu[3, 3, :3] == [0x37, 0x7E, 0xB8]).all()


def test_all_empty_is_transparent(ds_page, require_webgpu):
    """No counts anywhere: fully transparent on both paths."""
    a = np.zeros((6, 7, 3), np.uint32)
    gpu, cpu = js_shade(ds_page, a, "eq_hist")
    assert (gpu == 0).all() and (cpu == 0).all()


def test_background_and_alpha_options(ds_page, require_webgpu):
    """alpha and minAlpha bound the alpha; background composites like tf.set_background.

    With a background the whole image is opaque: empty cells are the background colour and
    translucent cells are blended with it (datashader's set_background), on both paths.
    """
    a = make_counts(3)
    empty = a.sum(-1) == 0
    on = ~empty
    gpu, cpu = js_shade(ds_page, a, "linear", alpha=200, minAlpha=60)
    ref = ds_shade(a, "linear", alpha=200, min_alpha=60)
    for img in (gpu, cpu):
        assert np.abs(img[..., 3][on] - ref[..., 3][on]).max() <= 1
        assert img[..., 3][on].min() >= 60 and img[..., 3][on].max() <= 200
    bg = "#102030"
    gpu, cpu = js_shade(ds_page, a, "linear", background=bg, alpha=200, minAlpha=60)
    for img in (gpu, cpu):
        assert (img[..., :3][empty] == [0x10, 0x20, 0x30]).all()
        assert (img[..., 3] == 255).all()
        a_f = ref[..., 3:4] / 255
        expect = ref[..., :3] * a_f + np.array([0x10, 0x20, 0x30]) * (1 - a_f)
        assert np.abs(img[..., :3][on] - expect[on]).max() <= 2


def test_span_and_color_baseline(ds_page, require_webgpu):
    """span and color_baseline follow datashader's _colorize."""
    a = make_counts(3, seed=5)
    gpu, cpu = js_shade(ds_page, a, "linear", span=[2, 9])
    ref = ds_shade(a, "linear", span=(2, 9))
    on = ref[..., 3] > 0
    assert np.abs(gpu - ref)[on].max() <= 1 and np.abs(cpu - ref)[on].max() <= 1
    # Datashader wraps counts below an explicit baseline modulo 2**32 for unsigned data (the
    # clip to zero only applies to signed dtypes), giving those categories a huge weight.
    # This implementation clips to zero instead, so compare where every count >= baseline.
    b = np.maximum(a, 1)
    gpu, cpu = js_shade(ds_page, b, "linear", colorBaseline=1)
    ref = ds_shade(b, "linear", color_baseline=1)
    assert np.abs(gpu - ref).max() <= 1 and np.abs(cpu - ref).max() <= 1


def test_insufficient_colours_error(ds_page, require_webgpu):
    """Fewer colours than categories raises datashader's error on both paths."""
    msg = ds_page.evaluate(
        """async () => {
          const ctx = await ds.gpuContextForTests();
          const buf = ctx.buffer({size: 64, usage: GPUBufferUsage.STORAGE});
          const agg = new ds.Aggregate({width: 2, height: 2, ncat: 4, data: new Uint32Array(16),
            gpu: {buffer: buf, ctx, type: 'u32', ncat: 4, destroy: () => buf.destroy()}});
          const out = [];
          try { ds.shade(agg, {colorKey: ['#ff0000']}); out.push('no error'); } catch (e) { out.push(e.message); }
          try { await ds.shadeGpuToImageData(agg, {colorKey: ['#ff0000']}); out.push('no error'); }
          catch (e) { out.push(e.message); }
          agg.destroy();
          return out;
        }"""
    )
    assert all("Insufficient colors" in m for m in msg), msg


# --- end to end, readback and leaks -------------------------------------------


def test_end_to_end_gpu_shade_matches_cpu(ds_page, require_webgpu):
    """count_cat on the GPU shaded on the GPU equals CPU shade of the read-back counts."""
    res = ds_page.evaluate(
        """async () => {
          const n = 300000, x = new Float64Array(n), y = new Float64Array(n), c = new Uint8Array(n);
          let s = 11; const r = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
          for (let i = 0; i < n; i++) { c[i] = Math.floor(r() * 4); x[i] = r() * 0.6 + c[i] * 0.1; y[i] = r(); }
          const pts = await ds.upload(x, y, null, {backend: 'webgpu', categories: c, ncat: 4});
          const cv = new ds.Canvas({width: 100, height: 80, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'});
          const out = {};
          for (const how of ['linear', 'log', 'cbrt', 'eq_hist']) {
            const a = await cv.points(pts, null, {agg: 'count_cat', keepOnGpu: true});
            const g = await ds.shadeGpuToImageData(a, {how});
            await a.read();
            const cp = ds.shade(a, {how});
            let md = 0; for (let i = 0; i < g.data.length; i++) md = Math.max(md, Math.abs(g.data[i] - cp.data[i]));
            out[how] = md;
            a.destroy();
          }
          pts.destroy();
          return out;
        }"""
    )
    for how, md in res.items():
        assert md <= 2, f"{how}: max diff {md}"


def test_interactive_path_no_readback_no_leak(ds_page, require_webgpu):
    """Categorical aggregate + GPU shade maps no buffers and leaks none across frames."""
    res = ds_page.evaluate(
        """async () => {
          const n = 100000, x = new Float64Array(n), y = new Float64Array(n), c = new Uint8Array(n);
          for (let i = 0; i < n; i++) { x[i] = Math.random(); y[i] = Math.random(); c[i] = i % 5; }
          const pts = await ds.upload(x, y, null, {backend: 'webgpu', categories: c, ncat: 5});
          const canvas = document.createElement('canvas'); document.body.appendChild(canvas);
          const cv = new ds.Canvas({width: 64, height: 64, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'});
          const frame = async (how) => {
            const a = await cv.points(pts, null, {agg: 'count_cat', keepOnGpu: true});
            await ds.shadeToCanvas(a, canvas, {how});
            a.destroy();
          };
          for (const how of ['linear', 'eq_hist']) await frame(how);   // warm-up
          const before = await ds.gpuStats();
          for (let i = 0; i < 20; i++) { cv.xRange = [0.02 * (i % 5), 1]; await frame(i % 2 ? 'eq_hist' : 'log'); }
          const after = await ds.gpuStats();
          return {maps: after.mapCalls - before.mapCalls, live: after.liveBuffers - before.liveBuffers,
                  timestamps: (await ds.gpuContextForTests()).device.features.has('timestamp-query')};
        }"""
    )
    # Only the 16-byte timestamp buffer may be mapped (one per frame) when the device has it.
    assert res["maps"] == (20 if res["timestamps"] else 0), res
    assert res["live"] == 0, res
