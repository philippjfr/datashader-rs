"""spread and dynspread (image and aggregate space; CPU and GPU) against datashader."""

import datashader.transfer_functions as tf
import numpy as np
import pytest
import xarray as xr
from datashader.transfer_functions import Image

HOWS_IMG = ["over", "add", "saturate", "source"]
HOWS_ARR = ["add", "max", "min", "source"]


def da(a):
    h, w = a.shape[:2]
    dims = ["y", "x"] if a.ndim == 2 else ["y", "x", "cat"]
    coords = {"y": np.arange(h), "x": np.arange(w)}
    if a.ndim == 3:
        coords["cat"] = [str(i) for i in range(a.shape[2])]
    return xr.DataArray(a, dims=dims, coords=coords)


def sparse_counts(shape=(40, 50), p=0.03, seed=4):
    rng = np.random.default_rng(seed)
    return np.where(rng.random(shape) < p, rng.poisson(3, shape) + 1, 0).astype(np.uint32)


def sparse_floats(shape=(40, 50), p=0.05, seed=6):
    rng = np.random.default_rng(seed)
    return np.where(rng.random(shape) < p, rng.normal(0, 3, shape), np.nan).astype(np.float32)


# --- helpers that run JS and decode ------------------------------------------------------

PREAMBLE = """
const mkAgg = async (vals, kind, w, h, ncat) => {
  const ctx = await ds.gpuContextForTests();
  const data = kind === 'count' ? Uint32Array.from(vals.map(t => t ?? 0)) : Float32Array.from(vals.map(t => t ?? NaN));
  const buf = ctx.buffer({size: Math.max(16, data.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST});
  ctx.device.queue.writeBuffer(buf, 0, data);
  return {ctx, data, agg: new ds.Aggregate({width: w, height: h, ncat, data: null,
    gpu: {buffer: buf, ctx, type: kind === 'count' ? 'u32' : 'f32', ncat, destroy: () => buf.destroy()}})};
};
"""

SHADE_JS = (
    "async ({vals, kind, w, h, ncat, opts}) => {"
    + PREAMBLE
    + """
  const {ctx, data, agg} = await mkAgg(vals, kind, w, h, ncat);
  const g = await ds.shadeGpuToImageData(agg, opts);
  const px = opts.spread && opts.spread.mode === 'dynspread' ? await ds.readSpreadPx(ctx) : null;
  const cpu = ds.shadeWithInfo(new ds.Aggregate({width: w, height: h, ncat, data}), opts);
  agg.destroy();
  return {gpu: Array.from(g.data), cpu: Array.from(cpu.image.data), gpuPx: px, cpuPx: cpu.px};
}"""
)


def run_shade(page, a, opts, ncat=0):
    h, w = a.shape[:2]
    kind = "count" if a.dtype == np.uint32 else "float"
    vals = [None if (isinstance(t, float) and np.isnan(t)) else float(t) for t in a.ravel()]
    res = page.evaluate(SHADE_JS, dict(vals=vals, kind=kind, w=w, h=h, ncat=ncat, opts=opts))
    dec = lambda f: np.array(f, np.uint8).reshape(h, w, 4).astype(int)  # noqa: E731
    return dec(res["gpu"]), dec(res["cpu"]), res["gpuPx"], res["cpuPx"]


def ds_image(page, a, opts, ncat=0):
    """Datashader Image of the same (unspread) JS render, in datashader orientation."""
    plain = {k: v for k, v in opts.items() if k not in ("spread", "background")}
    # The CPU render is the reference image: the GPU colormap lookup interpolates in float32
    # and can differ from it by one level in rare ties, independent of spread.
    _, cpu, _, _ = run_shade(page, a, plain, ncat)
    flipped = np.ascontiguousarray(cpu.astype(np.uint8)[::-1])
    return Image(
        flipped.view(np.uint32).reshape(a.shape[0], a.shape[1]),
        dims=["y", "x"],
        coords={"y": np.arange(a.shape[0]), "x": np.arange(a.shape[1])},
    )


def to_screen(img):
    h, w = img.shape[:2]
    return img.data.view(np.uint8).reshape(h, w, 4)[::-1].astype(int)


def assert_levels(got, ref, tol, label):
    """Compare RGBA: transparent pixels must agree exactly; others within `tol` levels."""
    assert ((got[..., 3] == 0) == (ref[..., 3] == 0)).all(), f"{label}: coverage differs"
    err = np.abs(got - ref)
    on = ref[..., 3] > 0
    assert err[on].max(initial=0) <= tol, f"{label}: max {err[on].max()} (tol {tol})"


# Tolerance: the CPU path equals datashader exactly. The GPU path is exact for the spread step
# itself but starts from its own shade, whose float32 LUT interpolation can differ from the
# CPU render by one level in rare ties, so GPU comparisons allow one level.
@pytest.mark.parametrize("how", HOWS_IMG)
@pytest.mark.parametrize("shape", ["circle", "square"])
@pytest.mark.parametrize("px", [1, 2, 3])
def test_image_spread_matches_datashader(ds_page, require_webgpu, how, shape, px):
    """GPU and CPU spread of a shaded count image equal tf.spread exactly."""
    a = sparse_counts()
    opts = {"how": "linear", "cmap": [[255, 0, 0], [0, 0, 255]]}
    ref = to_screen(tf.spread(ds_image(ds_page, a, opts), px=px, shape=shape, how=how))
    spread = {"mode": "spread", "px": px, "shape": shape, "how": how}
    gpu, cpu, _, _ = run_shade(ds_page, a, {**opts, "spread": spread})
    assert_levels(gpu, ref, 1, f"gpu {how}/{shape}/{px}")
    assert_levels(cpu, ref, 0, f"cpu {how}/{shape}/{px}")


@pytest.mark.parametrize("how", HOWS_IMG)
def test_image_spread_categorical_translucent(ds_page, require_webgpu, how):
    """Translucent categorical pixels: over/add/saturate/source within 1 level of datashader."""
    rng = np.random.default_rng(9)
    a = np.where(rng.random((30, 40, 1)) < 0.06, rng.poisson(2, (30, 40, 3)), 0).astype(np.uint32)
    opts = {"how": "eq_hist", "colorKey": ["#e41a1c", "#377eb8", "#4daf4a"]}
    ref = to_screen(tf.spread(ds_image(ds_page, a, opts, ncat=3), px=2, how=how))
    gpu, cpu, _, _ = run_shade(ds_page, a, {**opts, "spread": {"mode": "spread", "px": 2, "how": how}}, 3)
    assert_levels(gpu, ref, 1, f"gpu cat {how}")
    assert_levels(cpu, ref, 0, f"cpu cat {how}")


@pytest.mark.parametrize("how", HOWS_ARR)
@pytest.mark.parametrize("kind", ["count", "float"])
def test_aggregate_spread_matches_datashader(ds_page, how, kind):
    """spreadAggregate equals tf.spread on count (0 = empty) and float (NaN = empty) arrays."""
    a = sparse_counts() if kind == "count" else sparse_floats()
    ref = tf.spread(da(a), px=2, how=how).data
    h, w = a.shape
    res = ds_page.evaluate(
        """({vals, kind, w, h, how}) => {
          const d = kind === 'count' ? Uint32Array.from(vals.map(t => t ?? 0)) : Float32Array.from(vals.map(t => t ?? NaN));
          return Array.from(ds.spreadAggregate(d, w, h, {px: 2, how}));
        }""",
        dict(
            vals=[None if np.isnan(t) else float(t) for t in a.ravel().astype(float)],
            kind=kind,
            w=w,
            h=h,
            how=how,
        ),
    )
    got = np.array([np.nan if t is None else t for t in res], dtype=float).reshape(h, w)
    np.testing.assert_array_equal(np.nan_to_num(got, nan=-1e9), np.nan_to_num(ref.astype(float), nan=-1e9))


def test_aggregate_spread_categorical_layers(ds_page):
    """A categorical aggregate is spread per category layer."""
    rng = np.random.default_rng(3)
    a = np.where(rng.random((20, 25, 1)) < 0.1, rng.poisson(2, (20, 25, 3)), 0).astype(np.uint32)
    ref = tf.spread(da(a), px=1).data
    res = ds_page.evaluate(
        """({vals, w, h}) => Array.from(ds.spreadAggregate(Uint32Array.from(vals), w, h, {px: 1, ncat: 3}))""",
        dict(vals=a.ravel().astype(float).tolist(), w=25, h=20),
    )
    np.testing.assert_array_equal(np.array(res).reshape(20, 25, 3), ref)


# --- dynspread -----------------------------------------------------------------------------

DATASETS = {
    "very_sparse": lambda: sparse_counts((40, 40), 0.002, 11),
    "sparse": lambda: sparse_counts((40, 40), 0.02, 12),
    "medium": lambda: sparse_counts((40, 40), 0.08, 13),
    "dense": lambda: sparse_counts((40, 40), 0.6, 14),
    "few": lambda: np.pad(np.ones((1, 1), np.uint32), ((20, 19), (20, 19))),
    "empty": lambda: np.zeros((40, 40), np.uint32),
    "full": lambda: np.ones((40, 40), np.uint32),
}


@pytest.mark.parametrize("name", list(DATASETS))
@pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("max_px", [1, 3])
def test_dynspread_matches_datashader(ds_page, require_webgpu, name, threshold, max_px):
    """GPU and CPU dynspread choose datashader's px and produce identical images."""
    a = DATASETS[name]()
    opts = {"how": "linear", "cmap": [[255, 0, 0], [0, 0, 255]]}
    base = ds_image(ds_page, a, opts)
    ref_img = tf.dynspread(base, threshold=threshold, max_px=max_px)
    ref_px = next(
        p for p in range(0, max_px + 1) if np.array_equal(ref_img.data, tf.spread(base, px=p).data if p else base.data)
    )
    spread = {"mode": "dynspread", "threshold": threshold, "maxPx": max_px}
    gpu, cpu, gpu_px, cpu_px = run_shade(ds_page, a, {**opts, "spread": spread})
    ref = to_screen(ref_img)
    assert_levels(gpu, ref, 1, f"gpu {name}")
    assert_levels(cpu, ref, 0, f"cpu {name}")
    # px can be ambiguous when spreading changes nothing (empty image); compare outputs, and
    # the px when the images differ from the unspread one.
    if not np.array_equal(ref_img.data, base.data):
        assert gpu_px == ref_px == cpu_px, (name, gpu_px, cpu_px, ref_px)


# --- edges -------------------------------------------------------------------------------


def test_border_points_and_large_px(ds_page, require_webgpu):
    """Points on every border and a px larger than the image spread without wrapping."""
    a = np.zeros((9, 11), np.uint32)
    a[0, 0] = a[0, -1] = a[-1, 0] = a[-1, -1] = 3
    a[4, 0] = 5
    opts = {"how": "linear", "cmap": [[255, 0, 0], [0, 0, 255]]}
    base = ds_image(ds_page, a, opts)
    for px in (1, 4, 16):
        ref = to_screen(tf.spread(base, px=px))
        gpu, cpu, _, _ = run_shade(ds_page, a, {**opts, "spread": {"mode": "spread", "px": px}})
        assert_levels(gpu, ref, 1, f"gpu px {px}")
        assert_levels(cpu, ref, 0, f"cpu px {px}")


def test_background_applies_after_spread(ds_page, require_webgpu):
    """set_background composites the spread image, so spread never reads the background."""
    a = sparse_counts()
    opts = {"how": "linear", "cmap": [[255, 0, 0], [0, 0, 255]]}
    base = ds_image(ds_page, a, opts)
    ref = to_screen(tf.set_background(tf.spread(base, px=2), "#203040"))
    spread = {"mode": "spread", "px": 2}
    gpu, cpu, _, _ = run_shade(ds_page, a, {**opts, "spread": spread, "background": "#203040"})
    for img in (gpu, cpu):
        assert (img[..., 3] == 255).all()
        assert np.abs(img[..., :3] - ref[..., :3]).max() <= 1


def test_spread_px_zero_and_validation(ds_page):
    """px 0 is the identity; bad arguments raise datashader's errors."""
    res = ds_page.evaluate(
        """() => {
          const a = Uint32Array.from([0, 1, 0, 0, 0, 0, 0, 0, 0]);
          const out = [ds.spreadAggregate(a, 3, 3, {px: 0}) === a];
          for (const f of [() => ds.spreadAggregate(a, 3, 3, {px: -1}),
                           () => ds.spreadAggregate(a, 3, 3, {px: 1, how: 'over'}),
                           () => ds.spreadImage(new Uint32Array(9), 3, 3, {px: 1, how: 'max'}),
                           () => ds.dynspreadImage(new Uint32Array(9), 3, 3, {threshold: 2})]) {
            try { f(); out.push('no error'); } catch (e) { out.push(e.message); }
          }
          return out;
        }"""
    )
    assert res[0] is True
    assert "px must be" in res[1] and "not one of the supported array operators" in res[2]
    assert "unknown spread how" in res[3] and "threshold" in res[4]


# --- readback and leaks --------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["spread", "dynspread"])
def test_spread_frames_no_readback_no_leak(ds_page, require_webgpu, mode):
    """Spread frames map only the timestamp buffer and leave no buffers behind."""
    res = ds_page.evaluate(
        """async (mode) => {
          const n = 50000, x = new Float64Array(n), y = new Float64Array(n);
          for (let i = 0; i < n; i++) { x[i] = Math.random(); y[i] = Math.random(); }
          const pts = await ds.upload(x, y, null, {backend: 'webgpu'});
          const canvas = document.createElement('canvas'); document.body.appendChild(canvas);
          const cv = new ds.Canvas({width: 64, height: 64, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'});
          const spread = mode === 'spread' ? {mode, px: 2} : {mode, maxPx: 3};
          const frame = async () => {
            const a = await cv.points(pts, null, {agg: 'count', keepOnGpu: true});
            await ds.shadeToCanvas(a, canvas, {how: 'eq_hist', spread});
            a.destroy();
          };
          await frame(); await frame();
          const before = await ds.gpuStats();
          for (let i = 0; i < 15; i++) { cv.xRange = [0.02 * (i % 4), 1]; await frame(); }
          const after = await ds.gpuStats();
          return {maps: after.mapCalls - before.mapCalls, live: after.liveBuffers - before.liveBuffers,
                  ts: (await ds.gpuContextForTests()).device.features.has('timestamp-query')};
        }""",
        mode,
    )
    assert res["maps"] == (15 if res["ts"] else 0), res
    assert res["live"] == 0, res


def test_overlapping_frames_on_one_context(ds_page, require_webgpu):
    """Frames shaded concurrently on one GPU context each map their own timestamp buffer."""
    res = ds_page.evaluate(
        """async () => {
          const n = 50000, x = new Float64Array(n), y = new Float64Array(n);
          for (let i = 0; i < n; i++) { x[i] = Math.random(); y[i] = Math.random(); }
          const pts = await ds.upload(x, y, null, {backend: 'webgpu'});
          const cv = new ds.Canvas({width: 128, height: 128, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'});
          const canvases = [0, 1, 2].map(() => document.body.appendChild(document.createElement('canvas')));
          const round = () => Promise.all(canvases.map(async (canvas) => {
            const a = await cv.points(pts, null, {agg: 'count', keepOnGpu: true});
            try { return await ds.shadeToCanvas(a, canvas, {how: 'eq_hist', spread: {mode: 'dynspread', maxPx: 3}}); }
            finally { a.destroy(); }
          }));
          await round();
          const before = await ds.gpuStats();
          const frames = await round();
          const after = await ds.gpuStats();
          const ts = (await ds.gpuContextForTests()).device.features.has('timestamp-query');
          return {ts, gpu_ms: frames.map((f) => f.gpu_ms), live: after.liveBuffers - before.liveBuffers};
        }"""
    )
    assert res["live"] == 0, res
    if res["ts"]:
        assert all(ms is not None and ms >= 0 for ms in res["gpu_ms"]), res


@pytest.mark.parametrize("sizes", [((48, 64), (48, 64)), ((48, 64), (80, 96))])
def test_overlapping_spread_frames_draw_their_own_pixels(ds_page, require_webgpu, sizes):
    """Frames on one context share the shader's and spreader's scratch buffers (and
    shadeGpuToImageData its target texture): shaded concurrently, each must still draw its own
    aggregate. shadeToCanvas takes the same path; reading a WebGPU canvas back is unreliable
    in headless Chromium, so this reads the image instead."""
    aggs = []
    for i, (h, w) in enumerate(sizes):
        a = sparse_counts((h, w), seed=10 + i)
        # The first in the left half, the second in the right half.
        if i == 0:
            a[:, w // 2 :] = 0
        else:
            a[:, : w // 2] = 0
        aggs.append(dict(vals=[float(t) for t in a.ravel()], w=w, h=h))
    res = ds_page.evaluate(
        "async (aggs) => {"
        + PREAMBLE
        + """
          const opts = {how: 'eq_hist', spread: {mode: 'dynspread', maxPx: 3}};
          const made = await Promise.all(aggs.map(({vals, w, h}) => mkAgg(vals, 'count', w, h, 0)));
          const image = async ({agg}) => Array.from((await ds.shadeGpuToImageData(agg, opts)).data);
          const alone = [];
          for (const m of made) alone.push(await image(m));
          const together = await Promise.all(made.map(image));
          for (const m of made) m.agg.destroy();
          return {alone, together};
        }""",
        aggs,
    )
    for i in range(2):
        assert any(res["alone"][i]), i
        assert res["together"][i] == res["alone"][i], i


@pytest.mark.parametrize("target", ["canvas", "image"])
def test_destroying_the_aggregate_of_a_queued_frame(ds_page, require_webgpu, target):
    """A newer frame can replace (destroy) an aggregate whose shade still waits for an earlier
    frame on the context, as the Bokeh renderer does: the shade still draws it and frees its
    buffer afterwards."""
    aggs = [dict(vals=[float(t) for t in sparse_counts((48, 64), seed=20 + i).ravel()], w=64, h=48) for i in range(2)]
    res = ds_page.evaluate(
        "async ({aggs, target}) => {"
        + PREAMBLE
        + """
          const opts = {how: 'eq_hist', spread: {mode: 'dynspread', maxPx: 3}};
          const make = ({vals, w, h}) => mkAgg(vals, 'count', w, h, 0);
          const image = async (agg) => Array.from((await ds.shadeGpuToImageData(agg, opts)).data);
          const shade = target === 'canvas'
            ? (agg) => ds.shadeToCanvas(agg, document.body.appendChild(document.createElement('canvas')), opts).then(() => null)
            : image;
          const copy = await make(aggs[1]);
          const alone = await image(copy.agg);
          await shade(copy.agg);
          copy.agg.destroy();
          const before = await ds.gpuStats();
          const [a, b] = await Promise.all(aggs.map(make));
          const frames = [shade(a.agg), shade(b.agg)];
          b.agg.destroy();
          const settled = await Promise.allSettled(frames);
          a.agg.destroy();
          const after = await ds.gpuStats();
          let again = null;
          try { await image(b.agg); } catch (e) { again = e.message; }
          return {settled: settled.map((s) => s.status === 'fulfilled' ? s.value : 'rejected: ' + s.reason),
                  alone, live: after.liveBuffers - before.liveBuffers, again};
        }""",
        dict(aggs=aggs, target=target),
    )
    assert not any(isinstance(s, str) for s in res["settled"]), res["settled"]
    if target == "image":
        assert res["settled"][1] == res["alone"]
    assert res["live"] == 0, res["live"]
    assert "keepOnGpu" in res["again"]
