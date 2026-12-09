"""GPU shading against the CPU shade() and datashader.transfer_functions.shade."""

import datashader.transfer_functions as tf
import numpy as np
import pytest
import xarray as xr

pytestmark = pytest.mark.usefixtures("require_webgpu")

HOWS = ["linear", "log", "cbrt", "eq_hist"]
BW = [[0, 0, 0], [255, 255, 255]]

# Uploads a prebuilt aggregate into a GPU buffer so shading is tested independently of
# aggregation; kind selects u32 (count) or f32 (NaN = empty).
SHADE_JS = """async ({vals, kind, w, h, how, span, background}) => {
  const ctx = await ds.gpuContextForTests();
  const data = kind === 'count' ? Uint32Array.from(vals.map(t => t ?? 0))
                                : Float32Array.from(vals.map(t => t ?? NaN));
  const buf = ctx.buffer({size: Math.max(16, data.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST});
  ctx.device.queue.writeBuffer(buf, 0, data);
  const agg = new ds.Aggregate({width: w, height: h, data: null,
    gpu: {buffer: buf, ctx, type: kind === 'count' ? 'u32' : 'f32', destroy: () => buf.destroy()}});
  const opts = {cmap: [[0, 0, 0], [255, 255, 255]], how, span, background};
  const g = await ds.shadeGpuToImageData(agg, opts);
  const cpuAgg = new ds.Aggregate({width: w, height: h, data});
  const c = ds.shade(cpuAgg, opts);
  agg.destroy();
  return {gpu: Array.from(g.data), cpu: Array.from(c.data)};
}"""


def shade_ref(a, how, span=None):
    """datashader's red channel and alpha with a black-to-white cmap (row 0 = y_min)."""
    img = tf.shade(xr.DataArray(a), cmap=["#000000", "#ffffff"], how=how, alpha=255, span=span)
    rgba = img.values.view(np.uint8).reshape(*a.shape, 4)
    return rgba[..., 0].astype(np.int32), rgba[..., 3].astype(np.int32)


def js_shade(page, a, kind, how, span=None, background=None):
    h, w = a.shape
    vals = [None if np.isnan(t) else float(t) for t in a.ravel().astype(np.float64)]
    res = page.evaluate(
        SHADE_JS,
        dict(vals=vals, kind=kind, w=w, h=h, how=how, span=span, background=background),
    )

    def decode(flat):
        rgba = np.array(flat, dtype=np.uint8).reshape(h, w, 4)
        return rgba[::-1].astype(np.int32)  # JS image has y_min at the bottom

    return decode(res["gpu"]), decode(res["cpu"])


def make(kind, seed=1, shape=(40, 50)):
    rng = np.random.default_rng(seed)
    if kind == "count":
        a = rng.poisson(3.0, shape).astype(np.uint32)
        a[rng.random(shape) < 0.3] = 0
        a[0, 0] = 5000  # wide range: still exact bins below 65536 levels
        return a
    a = rng.gamma(2.0, 3.0, shape).astype(np.float32)
    a[rng.random(shape) < 0.3] = np.nan
    return a


# Measured tolerances (levels of 255, red channel with a black-to-white cmap):
#   linear/log/cbrt: GPU vs datashader <= 1 (GPU computes in float32, datashader in float64)
#   eq_hist counts:  exact bins, GPU vs datashader <= 1
#   eq_hist floats:  binned CDF; the GPU builds bins in float32, so a value near a bin edge can
#                    fall in the neighbouring bin. Allow 3 levels at the 99.9th percentile.
@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("kind", ["count", "float"])
def test_gpu_shade_matches_cpu_and_datashader(ds_page, how, kind):
    """GPU shading agrees with the CPU shade() and with datashader within documented levels."""
    a = make(kind)
    gpu, cpu = js_shade(ds_page, a, kind, how)
    ref, ref_alpha = shade_ref(a, how)
    empty = ref_alpha == 0
    assert (gpu[..., 3] == 0)[empty].all() and (gpu[..., 3] == 255)[~empty].all()
    tol = 3 if (kind == "float" and how == "eq_hist") else 1
    err = np.abs(gpu[..., 0][~empty] - ref[~empty])
    assert np.percentile(err, 99.9) <= tol, f"{how}/{kind}: p99.9 {np.percentile(err, 99.9)}"
    assert err.max() <= tol + 1, f"{how}/{kind}: max {err.max()}"
    # GPU and CPU JS share the algorithm; they differ only by float32 vs float64 arithmetic.
    cpu_err = np.abs(gpu[..., 0][~empty] - cpu[..., 0][~empty])
    assert cpu_err.max() <= tol + 1


@pytest.mark.parametrize("how", ["linear", "log", "cbrt"])
@pytest.mark.parametrize("kind", ["count", "float"])
def test_gpu_shade_span(ds_page, how, kind):
    """An explicit span clips the data and sets the offset like datashader's span argument."""
    a = make(kind, seed=4)
    span = [3.0, 12.0]
    gpu, _ = js_shade(ds_page, a, kind, how, span=span)
    ref, ref_alpha = shade_ref(a, how, span=tuple(span))
    empty = ref_alpha == 0
    err = np.abs(gpu[..., 0][~empty] - ref[~empty])
    assert err.max() <= 2, f"{how}/{kind}: max {err.max()}"
    assert (gpu[..., 3] == 0)[empty].all()


def test_eq_hist_span_rejected(ds_page):
    """datashader refuses span with eq_hist; the GPU path raises the same error."""
    msg = ds_page.evaluate(
        """async () => {
          const ctx = await ds.gpuContextForTests();
          const buf = ctx.buffer({size: 64, usage: GPUBufferUsage.STORAGE});
          const agg = new ds.Aggregate({width: 4, height: 4, data: null,
            gpu: {buffer: buf, ctx, type: 'u32', destroy: () => buf.destroy()}});
          try { await ds.shadeGpuToImageData(agg, {how: 'eq_hist', span: [0, 5]}); return 'no error'; }
          catch (e) { return e.message; }
        }"""
    )
    assert "span" in msg


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("kind", ["count", "float"])
def test_all_empty_is_transparent(ds_page, how, kind):
    """A fully masked aggregate gives an all-transparent image, as in datashader."""
    a = np.zeros((8, 9), np.uint32) if kind == "count" else np.full((8, 9), np.nan, np.float32)
    gpu, cpu = js_shade(ds_page, a, kind, how)
    assert (gpu == 0).all() and (cpu == 0).all()


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("kind", ["count", "float"])
def test_constant_aggregate(ds_page, how, kind):
    """A single level has zero span; datashader gives the last colormap entry, opaque."""
    a = np.zeros((8, 9), np.uint32) if kind == "count" else np.full((8, 9), np.nan, np.float32)
    a[2:5, 3:7] = 7
    gpu, _ = js_shade(ds_page, a, kind, how)
    ref, ref_alpha = shade_ref(a, how)
    on = ref_alpha != 0
    assert (gpu[..., 3] == 255)[on].all() and (gpu[..., 3] == 0)[~on].all()
    assert np.abs(gpu[..., 0][on] - ref[on]).max() <= 1


def test_background_fills_empty_cells(ds_page):
    """Empty cells take the background color, opaque, on the GPU path."""
    a = make("count")
    gpu, _ = js_shade(ds_page, a, "count", "linear", background="#336699")
    empty = a == 0  # js_shade already flips the image back to datashader orientation
    assert (gpu[..., :3][empty] == [0x33, 0x66, 0x99]).all()
    assert (gpu[..., 3][empty] == 255).all()


def test_gpu_shade_matches_cpu_after_gpu_aggregation(ds_page):
    """End to end: keepOnGpu aggregation then GPU shade equals CPU shade of the readback."""
    res = ds_page.evaluate(
        """async () => {
          const n = 200000, x = new Float64Array(n), y = new Float64Array(n), v = new Float64Array(n);
          let s = 7; const r = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
          for (let i = 0; i < n; i++) { x[i] = r() * r(); y[i] = r(); v[i] = x[i] - y[i]; }
          const pts = await ds.upload(x, y, v, {backend: 'webgpu'});
          const cv = new ds.Canvas({width: 120, height: 90, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'});
          const out = {};
          for (const [agg, how] of [['count', 'eq_hist'], ['mean', 'log'], ['max', 'linear']]) {
            const a = await cv.points(pts, null, {agg, keepOnGpu: true});
            const g = await ds.shadeGpuToImageData(a, {how, cmap: 'viridis'});
            await a.read();
            const c = ds.shade(a, {how, cmap: 'viridis'});
            let md = 0; for (let i = 0; i < g.data.length; i++) md = Math.max(md, Math.abs(g.data[i] - c.data[i]));
            out[agg + '/' + how] = md;
            a.destroy();
          }
          pts.destroy();
          return out;
        }"""
    )
    for key, md in res.items():
        assert md <= 3, f"{key}: max diff {md}"


def test_uploaded_aggregate_shades_like_one_made_on_the_gpu(ds_page):
    """A CPU aggregate (a server frame) copied to the device with uploadAggregate shades to
    the same pixels as the aggregate WebGPU made, for counts, floats and count_cat."""
    res = ds_page.evaluate(
        """async () => {
          const n = 200000, x = new Float64Array(n), y = new Float64Array(n), v = new Float64Array(n);
          const c = new Uint8Array(n);
          let s = 11; const r = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
          for (let i = 0; i < n; i++) { x[i] = r() * r(); y[i] = r(); v[i] = x[i] - y[i]; c[i] = (r() * 5) | 0; }
          const pts = await ds.upload(x, y, v, {backend: 'webgpu', categories: c, ncat: 5});
          const cv = new ds.Canvas({width: 120, height: 90, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'});
          const colorKey = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00'];
          const out = {};
          for (const [agg, how] of [['count', 'eq_hist'], ['mean', 'eq_hist'], ['max', 'linear'],
                                    ['count_cat', 'eq_hist'], ['count_cat', 'log']]) {
            const a = await cv.points(pts, null, {agg, keepOnGpu: true});
            const opts = {how, cmap: 'viridis', colorKey};
            const g = await ds.shadeGpuToImageData(a, opts);
            const data = (await a.read()).slice();
            const {width, height, xRange, yRange, ncat} = a;
            const cpu = new ds.Aggregate({data, width, height, xRange, yRange, ncat, agg: a.agg, backend: 'server'});
            const up = await ds.uploadAggregate(cpu);
            const u = await ds.shadeGpuToImageData(up, opts);
            let diff = 0, on = 0;
            for (let i = 0; i < g.data.length; i++) { diff += g.data[i] !== u.data[i]; on += g.data[i] !== 0; }
            out[agg + '/' + how] = {diff, on, type: up.gpu.type, isGpu: up.isGpu};
            a.destroy();
            up.destroy();
          }
          pts.destroy();
          return out;
        }"""
    )
    for key, r in res.items():
        assert r["isGpu"] and r["on"] > 0, (key, r)
        assert r["type"] == ("f32" if key.split("/")[0] in ("mean", "max") else "u32"), (key, r)
        assert r["diff"] == 0, (key, r)


def test_uploaded_color_sums_shade_like_ones_made_on_the_gpu(ds_page):
    """Colour sums from a server (a CPU aggregate with the colours they were summed with) shade
    on the device to the same pixels as colour sums WebGPU made."""
    res = ds_page.evaluate(
        """async () => {
          const n = 200000, x = new Float64Array(n), y = new Float64Array(n);
          const c = new Uint8Array(n);
          let s = 5; const r = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
          for (let i = 0; i < n; i++) { x[i] = r() * r(); y[i] = r(); c[i] = (r() * 12) | 0; }
          const pts = await ds.upload(x, y, null, {backend: 'webgpu', categories: c, ncat: 12});
          const cv = new ds.Canvas({width: 160, height: 120, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'});
          const out = {};
          for (const how of ['eq_hist', 'log', 'linear']) {
            const a = await cv.points(pts, null, {agg: 'color_sum', keepOnGpu: true});
            const g = await ds.shadeGpuToImageData(a, {how});
            const data = (await a.read()).slice();
            const {width, height, xRange, yRange, ncat, colors} = a;
            const cpu = new ds.Aggregate({data, width, height, xRange, yRange, ncat, colors, agg: 'color_sum', backend: 'server'});
            const up = await ds.uploadAggregate(cpu);
            const u = await ds.shadeGpuToImageData(up, {how});
            let diff = 0, on = 0;
            for (let i = 0; i < g.data.length; i++) { diff += g.data[i] !== u.data[i]; on += g.data[i] !== 0; }
            out[how] = {diff, on};
            a.destroy();
            up.destroy();
          }
          pts.destroy();
          return out;
        }"""
    )
    for how, r in res.items():
        assert r["on"] > 0 and r["diff"] == 0, (how, r)


def test_upload_aggregate_rejects_frames_larger_than_a_texture(ds_page):
    """The device has the adapter's largest texture size, and a frame wider than that is refused
    with a RangeError, which the renderer takes as one frame to shade on the CPU."""
    res = ds_page.evaluate(
        """async () => {
          const ctx = await ds.gpuContextForTests();
          const max = ctx.device.limits.maxTextureDimension2D;
          const make = (width) => new ds.Aggregate({data: new Uint32Array(width), width, height: 1, agg: 'count',
                                                    xRange: [0, 1], yRange: [0, 1], backend: 'server'});
          let error = null;
          try { await ds.uploadAggregate(make(max + 1)); } catch (e) { error = [e.name, e.message]; }
          const ok = await ds.uploadAggregate(make(max));
          ok.destroy();
          return {max, adapter: ctx.adapter.limits.maxTextureDimension2D, error};
        }"""
    )
    assert res["max"] == res["adapter"], res
    assert res["error"][0] == "RangeError" and "maxTextureDimension2D" in res["error"][1], res


def test_upload_aggregate_rejects_categorical_floats(ds_page):
    msg = ds_page.evaluate(
        """async () => {
          const agg = new ds.Aggregate({data: new Float32Array(8), width: 2, height: 2, ncat: 2,
                                        agg: 'count_cat', xRange: [0, 1], yRange: [0, 1], backend: 'server'});
          try { await ds.uploadAggregate(agg); return 'no error'; } catch (e) { return e.message; }
        }"""
    )
    assert "uploadAggregate takes" in msg


# --- readback and leak checks -------------------------------------------------


def test_interactive_path_has_no_readback(ds_page):
    """Aggregating with keepOnGpu and shading to a canvas maps no buffers.

    Only tiny timing and counter buffers are mapped; the aggregate and the eq_hist histogram never are.
    """
    res = ds_page.evaluate(
        """async () => {
          const n = 100000, x = new Float64Array(n), y = new Float64Array(n), v = new Float64Array(n);
          for (let i = 0; i < n; i++) { x[i] = Math.random(); y[i] = Math.random(); v[i] = Math.random(); }
          const pts = await ds.upload(x, y, v, {backend: 'webgpu'});
          const canvas = document.createElement('canvas'); document.body.appendChild(canvas);
          const cv = new ds.Canvas({width: 64, height: 64, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'});
          const out = {};
          for (const [agg, how] of [['count', 'eq_hist'], ['count', 'log'], ['mean', 'linear'], ['min', 'cbrt']]) {
            const before = (await ds.gpuStats()).mapCalls;
            for (let f = 0; f < 5; f++) {
              cv.xRange = [0.05 * f, 1 - 0.05 * f];
              const a = await cv.points(pts, null, {agg, keepOnGpu: true});
              await ds.shadeToCanvas(a, canvas, {how, cmap: 'fire'});
              a.destroy();
            }
            out[agg + '/' + how] = (await ds.gpuStats()).mapCalls - before;
          }
          pts.destroy();
          out.timestamps = (await ds.gpuContextForTests()).device.features.has('timestamp-query');
          return out;
        }"""
    )
    # Each shade frame maps one 16-byte timestamp buffer when the device has timestamp-query;
    # that is timing data, not the aggregate.
    ts = 5 if res["timestamps"] else 0
    assert res["count/eq_hist"] == ts, res
    assert res["count/log"] == ts, res
    assert res["min/cbrt"] == ts, res
    assert res["mean/linear"] == ts, res


def test_no_buffer_leak_across_frames(ds_page):
    """Repeated aggregate + shade frames leave the live buffer count unchanged."""
    res = ds_page.evaluate(
        """async () => {
          const n = 50000, x = new Float64Array(n), y = new Float64Array(n), v = new Float64Array(n);
          for (let i = 0; i < n; i++) { x[i] = Math.random(); y[i] = Math.random(); v[i] = Math.random(); }
          const pts = await ds.upload(x, y, v, {backend: 'webgpu'});
          const canvas = document.createElement('canvas'); document.body.appendChild(canvas);
          const cv = new ds.Canvas({width: 64, height: 64, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'});
          const frame = async (agg, how) => {
            const a = await cv.points(pts, null, {agg, keepOnGpu: true});
            await ds.shadeToCanvas(a, canvas, {how, cmap: 'viridis'});
            a.destroy();
          };
          // Warm up so lazily created shared resources (pipelines, LUTs) exist.
          for (const agg of ['count', 'mean']) for (const how of ['linear', 'eq_hist']) await frame(agg, how);
          const base = (await ds.gpuStats()).liveBuffers;
          for (let i = 0; i < 25; i++) {
            await frame(i % 2 ? 'count' : 'mean', i % 3 ? 'eq_hist' : 'log');
          }
          // Non-resident path: aggregate read back and released inside points().
          for (let i = 0; i < 5; i++) await cv.points(pts, null, {agg: 'mean'});
          return {base, after: (await ds.gpuStats()).liveBuffers};
        }"""
    )
    assert res["after"] == res["base"], res


@pytest.mark.parametrize(
    "spread", [None, {"mode": "spread", "px": 1}, {"mode": "dynspread", "maxPx": 3}]
)
def test_unusable_canvas_texture_rejects(ds_page, spread):
    """A canvas texture WebGPU cannot use rejects shadeToCanvas with GpuValidationError.

    Headless Chromium on macOS without ANGLE on Metal hands out invalid swapchain textures in
    every format; an invalid texture from getCurrentTexture stands in for that. The error is
    caught in the frame's error scopes, not left uncaptured, the scopes are all popped and the
    next frame on a working canvas draws.
    """
    res = ds_page.evaluate(
        """async (spread) => {
          const ctx = await ds.gpuContextForTests();
          const w = 32, h = 24, ncat = 3, data = new Uint32Array(w * h * ncat);
          for (let i = 0; i < data.length; i += 7) data[i] = 1 + (i % 5);
          const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
          const buf = ctx.buffer({size: data.byteLength, usage});
          ctx.device.queue.writeBuffer(buf, 0, data);
          const agg = new ds.Aggregate({width: w, height: h, ncat, data: null,
            gpu: {buffer: buf, ctx, type: 'u32', ncat, destroy: () => buf.destroy()}});
          const uncaught = ctx.uncaptured.length;
          const proto = GPUCanvasContext.prototype, real = proto.getCurrentTexture;
          proto.getCurrentTexture = function () {
            return this.getConfiguration().device.createTexture({size: [1, 1], format: ctx.canvasFormat, usage: 0});
          };
          const out = {};
          try {
            await ds.shadeToCanvas(agg, document.createElement('canvas'), {spread});
          } catch (e) {
            out.name = e.name;
            out.isClass = e instanceof ds.GpuValidationError;
          } finally {
            proto.getCurrentTexture = real;
          }
          await new Promise((r) => setTimeout(r, 100));
          out.uncaptured = ctx.uncaptured.length - uncaught;
          const canvas = document.createElement('canvas');
          await ds.shadeToCanvas(agg, canvas, {spread});
          const c2 = new OffscreenCanvas(w, h).getContext('2d');
          c2.drawImage(canvas, 0, 0);
          const px = c2.getImageData(0, 0, w, h).data;
          out.painted = 0;
          for (let i = 3; i < px.length; i += 4) out.painted += px[i] > 0;
          // Popping an empty error scope stack rejects.
          out.leaked = await ctx.device.popErrorScope().then(() => true, () => false);
          agg.destroy();
          return out;
        }""",
        spread,
    )
    assert res["name"] == "GpuValidationError" and res["isClass"], res
    assert res["uncaptured"] == 0, res
    assert res["painted"] > 0, res
    assert not res["leaked"], res
