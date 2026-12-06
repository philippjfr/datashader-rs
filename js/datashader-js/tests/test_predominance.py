"""OKLab predominance and entropy shading of count_cat aggregates, and entropy and purity
aggregates, on every backend against the numpy reference in tests/fixtures/oklab."""

import sys

import numpy as np
import pytest

from conftest import FIXTURES, enable_wasm

sys.path.insert(0, str(FIXTURES / "oklab"))
import oklab_reference as ref  # noqa: E402

W, H = 48, 36
KEY = [[0, 255, 255], [0, 255, 0], [255, 0, 0], [255, 0, 255], [255, 255, 0]]
RAMP = [[59, 15, 112], [140, 41, 129], [222, 73, 104], [254, 159, 109], [252, 253, 191]]
LIGHTNESS = [0.3, 0.85]


def dataset(ncat, n=40_000, seed=5):
    """Clusters dominated by one category each over a uniform mix, so pixels range from pure
    to evenly mixed, with sparse and empty ones."""
    rng = np.random.default_rng(seed)
    k = rng.integers(0, ncat, n)
    centres = rng.uniform(0.15, 0.85, (ncat, 2))
    clustered = rng.random(n) < 0.7
    x = np.where(clustered, centres[k, 0] + rng.normal(0, 0.08, n), rng.uniform(-0.1, 1.1, n))
    y = np.where(clustered, centres[k, 1] + rng.normal(0, 0.08, n), rng.uniform(-0.1, 1.1, n))
    return x.astype(np.float32), y.astype(np.float32), k.astype(np.uint8)


RUN_JS = """async ({backend, x, y, c, ncat, w, h, opts}) => {
  const cv = new ds.Canvas({width: w, height: h, xRange: [0, 1], yRange: [0, 1], backend});
  const gpu = backend === 'webgpu';
  const agg = await cv.points(Float32Array.from(x), Float32Array.from(y),
                              {agg: 'count_cat', categories: Uint8Array.from(c), ncat, keepOnGpu: gpu});
  const counts = gpu ? await agg.read() : agg.data;
  const totals = new Uint32Array(w * h);
  for (let i = 0; i < w * h; i++) for (let k = 0; k < ncat; k++) totals[i] += counts[i * ncat + k];
  const {values, lo, hi} = ds.normalize({data: totals}, opts.how);
  const t = Array.from(values, (v) => (hi > lo ? Math.min(Math.max((v - lo) / (hi - lo), 0), 1) : 1));
  const out = {counts: Array.from(counts), t: t.map((v) => (v === v ? v : 0)), cpu: Array.from(ds.shade(agg, opts).data)};
  if (gpu) out.gpu = Array.from((await ds.shadeGpuToImageData(agg, opts)).data);
  agg.destroy?.();
  return out;
}"""


def run(page, backend, ncat, opts):
    x, y, c = dataset(ncat)
    res = page.evaluate(
        RUN_JS,
        dict(
            backend=backend,
            x=x.tolist(),
            y=y.tolist(),
            c=c.tolist(),
            ncat=ncat,
            w=W,
            h=H,
            opts=opts,
        ),
    )
    counts = np.array(res["counts"], np.uint32).reshape(H, W, ncat)
    t = np.array(res["t"]).reshape(H, W)
    # ImageData rows are top first; the reference has row 0 at the bottom.
    imgs = {
        k: np.flipud(np.array(res[k], np.uint8).reshape(H, W, 4))
        for k in ("cpu", "gpu")
        if k in res
    }
    return counts, t, imgs


def check(got, want, tol):
    assert (got[..., 3] == want[..., 3]).all(), "alpha or empty pixels differ"
    diff = np.abs(got.astype(int) - want.astype(int))
    assert diff.max() <= tol, (
        f"max channel difference {diff.max()} at {np.argwhere(diff == diff.max())[:3]}"
    )


@pytest.mark.parametrize("how", ["linear", "log", "eq_hist"])
@pytest.mark.parametrize("shading", ["predominance", "entropy"])
@pytest.mark.parametrize("ncat", [2, 5])
@pytest.mark.parametrize("backend", ["cpu", "wasm", "webgpu"])
def test_shading_matches_reference(ds_page, webgpu_available, backend, ncat, shading, how):
    if backend == "webgpu" and not webgpu_available:
        pytest.skip("no WebGPU adapter")
    if backend == "wasm":
        enable_wasm(ds_page)
    opts = dict(
        shading=shading, how=how, lightness=LIGHTNESS, alpha=230, colorKey=KEY[:ncat], cmap=RAMP
    )
    counts, t, imgs = run(ds_page, backend, ncat, opts)
    assert counts.sum() > 0
    want = ref.shade(counts, t, shading, KEY if shading == "predominance" else RAMP, LIGHTNESS, 230)
    check(imgs["cpu"], want, 1)
    if "gpu" in imgs:
        # The device runs in f32 and resamples the colormap to 256 entries; eq_hist's CDF is
        # interpolated in f32 too, which moves the lightness slightly.
        check(imgs["gpu"], want, 2 if how != "eq_hist" and shading == "predominance" else 3)


def test_shading_options_are_checked(ds_page):
    msgs = ds_page.evaluate(
        """async () => {
          const agg = {width: 1, height: 1, ncat: 2, data: new Uint32Array([1, 2])};
          const out = [];
          for (const opts of [{shading: 'bogus'}, {shading: 'predominance', lightness: [0, 2]}]) {
            try { ds.shade(agg, opts); out.push('no error'); } catch (e) { out.push(e.message); }
          }
          try { ds.shade({width: 1, height: 1, ncat: 0, data: new Uint32Array([1])}, {shading: 'entropy'}); out.push('no error'); }
          catch (e) { out.push(e.message); }
          return out;
        }"""
    )
    assert "unknown shading" in msgs[0]
    assert "lightness" in msgs[1]
    assert "count_cat" in msgs[2]


MIX_JS = """async ({backend, x, y, c, ncat, w, h}) => {
  const cv = new ds.Canvas({width: w, height: h, xRange: [0, 1], yRange: [0, 1], backend});
  const out = {};
  for (const agg of ['count_cat', 'entropy', 'purity']) {
    const a = await cv.points(Float32Array.from(x), Float32Array.from(y), {agg, categories: Uint8Array.from(c), ncat});
    out[agg] = Array.from(a.data, (v) => (v === v ? v : null));
    out[agg + '_type'] = a.data.constructor.name;
  }
  return out;
}"""


@pytest.mark.parametrize("backend", ["cpu", "wasm", "webgpu"])
def test_entropy_and_purity_on_every_backend(ds_page, webgpu_available, backend):
    if backend == "webgpu" and not webgpu_available:
        pytest.skip("no WebGPU adapter")
    if backend == "wasm":
        enable_wasm(ds_page)
    x, y, c = dataset(5)
    res = ds_page.evaluate(
        MIX_JS, dict(backend=backend, x=x.tolist(), y=y.tolist(), c=c.tolist(), ncat=5, w=W, h=H)
    )
    counts = np.array(res["count_cat"], float).reshape(H * W, 5)
    total = counts.sum(1)
    full = total > 0
    p = counts[full] / total[full, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0).sum(1) / np.log(5)
    for name, want in [("entropy", ent), ("purity", p.max(1))]:
        got = np.array([np.nan if v is None else v for v in res[name]])
        assert res[name + "_type"] == "Float32Array"
        assert np.isnan(got[~full]).all()
        np.testing.assert_allclose(got[full], want, atol=2e-6)


def summarize(counts, kind):
    """numpy version of datashader-core's mixing::summary: plane-major (planes, H, W)."""
    total = counts.sum(-1, dtype=np.uint32)
    if kind == "predominance":
        top = counts.max(-1)
        planes = [total, total - top, np.where(total > 0, counts.argmax(-1), 0)]
    else:
        ncat = counts.shape[-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            p = counts / np.maximum(total, 1)[..., None]
            h = -np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0).sum(-1) / np.log(ncat)
        planes = [total, np.where(total > 0, np.floor(np.clip(h, 0, 1) * 4095 + 0.5), 0)]
    return np.stack(planes).astype(np.uint32)


SUMMARY_JS = """async ({data, agg, ncat, w, h, opts}) => {
  const cpu = new ds.Aggregate({data: Uint32Array.from(data), width: w, height: h, agg, ncat,
                                xRange: [0, 1], yRange: [0, 1], backend: 'server'});
  const gpu = await ds.uploadAggregate(cpu);
  const out = {cpu: Array.from(ds.shade(cpu, opts).data), gpu: Array.from((await ds.shadeGpuToImageData(gpu, opts)).data)};
  gpu.destroy();
  return out;
}"""


@pytest.mark.parametrize("how", ["linear", "eq_hist"])
@pytest.mark.parametrize("shading", ["predominance", "entropy"])
@pytest.mark.parametrize("ncat", [2, 5])
def test_summary_shades_on_the_gpu(ds_page, webgpu_available, ncat, shading, how):
    """A server summary uploaded to the device shades like the counts it summarises."""
    if not webgpu_available:
        pytest.skip("no WebGPU adapter")
    opts = dict(
        shading=shading, how=how, lightness=LIGHTNESS, alpha=230, colorKey=KEY[:ncat], cmap=RAMP
    )
    counts, t, imgs = run(ds_page, "cpu", ncat, opts)
    agg = "predominance" if shading == "predominance" else "entropy_count"
    # The reference flips rows; the aggregate holds row 0 at the bottom, as counts does here.
    planes = summarize(counts, shading)
    res = ds_page.evaluate(
        SUMMARY_JS,
        dict(data=planes.ravel().tolist(), agg=agg, ncat=ncat, w=W, h=H, opts=opts),
    )
    want = ref.shade(counts, t, shading, KEY if shading == "predominance" else RAMP, LIGHTNESS, 230)
    got = {k: np.flipud(np.array(res[k], np.uint8).reshape(H, W, 4)) for k in ("cpu", "gpu")}
    # Entropy comes in 12 bits, a few 8-bit steps at most through the ramp.
    check(got["cpu"], want, 1 if shading == "predominance" else 6)
    check(got["gpu"], want, 3 if shading == "predominance" else 6)
