"""WebGPU uploads and writes longer than one conversion chunk (UPLOAD_CHUNK rows).

The other GPU tests fit in a single chunk; these cover rows converted in a later chunk, the
residual buffer created mid-column, residuals cleared by an exact overwrite, writes at a
non-zero start and per-chunk conversion of non-float32 values and non-u32 codes.
"""

import numpy as np
import pytest

from conftest import enable_wasm
from test_gpu_precision import assert_matches, reference

pytestmark = pytest.mark.gpu

UPLOAD_CHUNK = 1 << 22
N = UPLOAD_CHUNK + 150_000
XR, YR = (500_000, 500_001), (0, 1)

RUN = """async ({mode, w, h, xr, yr}) => {
  const get = async (k) => new Float64Array(await (await fetch(`/_cols/${k}`)).arrayBuffer());
  const [x, y] = [await get('x'), await get('y')];
  let pts;
  if (mode === 'upload') {
    pts = await ds.upload(x, y, null, {backend: 'webgpu'});
  } else if (mode === 'write') {
    // Rows 7.. are written past the end of the first chunk of the write.
    pts = await ds.upload(x.subarray(0, 7), y.subarray(0, 7), null,
                          {backend: 'webgpu', capacity: x.length});
    pts.write(7, x.subarray(7), y.subarray(7));
  } else {
    const [x2, y2] = [await get('X'), await get('Y')];
    pts = await ds.upload(x, y, null, {backend: 'webgpu'});
    pts.write(0, x2, y2);
  }
  const cv = new ds.Canvas({width: w, height: h, xRange: xr, yRange: yr});
  const a = await cv.points(pts, null, {agg: 'count'});
  pts.destroy();
  return {data: Array.from(a.data), backend: a.backend};
}"""


def run_gpu(page, cols, mode, w, h, xr, yr):
    body = {k: np.ascontiguousarray(a, dtype=np.float64).tobytes() for k, a in cols.items()}
    page.route("**/_cols/*", lambda route: route.fulfill(body=body[route.request.url[-1]]))
    try:
        res = page.evaluate(RUN, dict(mode=mode, w=w, h=h, xr=list(xr), yr=list(yr)))
    finally:
        page.unroute("**/_cols/*")
    assert res["backend"] == "webgpu"
    return np.array(res["data"], dtype=np.int64).reshape(h, w)


def columns(seed, exact_rows=0):
    """N points over x 500000..500001 and y 0..1 with the origin at (0, 0); the first
    exact_rows x are multiples of 1/32, exact float32 offsets."""
    rng = np.random.default_rng(seed)
    x = 500_000 + rng.random(N)
    y = rng.random(N)
    x[:exact_rows] = 500_000 + (np.arange(exact_rows) % 32) / 32
    x[0], y[0], y[1] = 0.0, 0.5, 0.0
    return x, y


@pytest.mark.parametrize("mode", ["upload", "write"])
def test_residuals_start_in_second_chunk(ds_page, require_webgpu, mode):
    x, y = columns(0, exact_rows=UPLOAD_CHUNK + 10)
    js = run_gpu(ds_page, dict(x=x, y=y), mode, 800, 4, XR, YR)
    ref = reference(x, y, 800, 4, XR, YR)
    assert (js.sum(axis=0) > 0).sum() == 800
    assert_matches(js, ref, x, y, 800, 4, XR, YR)


def test_exact_overwrite_clears_residuals(ds_page, require_webgpu):
    x, y = columns(1)
    X, _ = columns(2, exact_rows=N)
    Y = (np.arange(N) % 997) / 1024
    # Half a bin off the 1/32 steps, so every exact x sits at a bin centre and any stale
    # residual moves points.
    xr = (500_000 + 1 / 64, 500_001 + 1 / 64)
    js = run_gpu(ds_page, dict(x=x, y=y, X=X, Y=Y), "overwrite", 800, 1, xr, YR)
    ref = reference(X, Y, 800, 1, xr, YR)
    np.testing.assert_array_equal(js, ref)


TYPES = """async (n) => {
  const x = new Float64Array(n), y = new Float64Array(n), v = new Float64Array(n);
  const c = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = (i * 7919 % 1000) / 1000;
    y[i] = (i * 104729 % 997) / 997;
    v[i] = (i % 13) - 6 + 0.25;
    c[i] = (i % 5) - 1;  // -1 and 3 are missing with ncat 3
  }
  const cv = new ds.Canvas({width: 50, height: 40, xRange: [0, 1], yRange: [0, 1]});
  const aggs = async (pts) => ({
    sum: Array.from((await cv.points(pts, null, {agg: 'sum'})).data),
    cat: Array.from((await cv.points(pts, null, {agg: 'count_cat'})).data),
  });
  const opts = (backend, cats, extra = {}) => ({backend, categories: cats, ncat: 3, ...extra});
  const out = {};
  for (const backend of ['cpu', 'webgpu']) {
    const pts = await ds.upload(x, y, v, opts(backend, c));
    out[backend] = {...(await aggs(pts)), backend: pts.backend};
    pts.destroy();
  }
  // Plain Arrays through write, against the same rows uploaded to the CPU.
  const m = 1000;
  const head = (a) => a.subarray(0, m);
  const w = await ds.upload(x.subarray(0, 1), y.subarray(0, 1), v.subarray(0, 1),
                            opts('webgpu', c.subarray(0, 1), {capacity: m}));
  w.write(0, Array.from(head(x)), Array.from(head(y)), Array.from(head(v)), Array.from(head(c)));
  out.webgpu_write = await aggs(w);
  out.cpu_write = await aggs(await ds.upload(head(x), head(y), head(v), opts('cpu', head(c))));
  w.destroy();
  return out;
}"""


def test_value_and_code_conversion(ds_page, require_webgpu):
    """Float64 values and Int32 codes with negatives convert chunk by chunk like the CPU path."""
    out = ds_page.evaluate(TYPES, N)
    assert out["webgpu"]["backend"] == "webgpu"
    for cpu, gpu in (("cpu", "webgpu"), ("cpu_write", "webgpu_write")):
        assert out[gpu]["cat"] == out[cpu]["cat"]
        np.testing.assert_allclose(out[gpu]["sum"], out[cpu]["sum"], rtol=1e-6, atol=1e-6)
    assert sum(out["webgpu"]["cat"]) == sum(1 for i in range(N) if 0 <= i % 5 - 1 < 3)


NDARRAY = """async ({n, backends}) => {
  // Mimics BokehJS's NDArray columns: typed array subclasses whose constructor takes
  // (init, shape), so subarray() through the species returns the whole buffer.
  const nd = (Typed) => class extends Typed {
    constructor(init, shape) { super(init); this.shape = shape ?? [this.length]; }
  };
  const [F32, F64, I32] = [nd(Float32Array), nd(Float64Array), nd(Int32Array)];
  const x = new F64(n), y = new F64(n), v = new F32(n), c = new I32(n);
  // A third of a step off the grid keeps points off bin edges, where WASM's float32 offsets and
  // the float64 CPU reference may bin differently.
  for (let i = 0; i < n; i++) {
    x[i] = (i * 7919 % 1000 + 1 / 3) / 1000;
    y[i] = (i * 104729 % 997 + 1 / 3) / 997;
    v[i] = (i % 13) - 6 + 0.25;
    c[i] = i % 3;
  }
  const plain = (a) => new (Object.getPrototypeOf(a.constructor))(a);
  const cv = new ds.Canvas({width: 50, height: 40, xRange: [0, 1], yRange: [0, 1]});
  const aggs = async (pts) => ({
    sum: Array.from((await cv.points(pts, null, {agg: 'sum'})).data),
    cat: Array.from((await cv.points(pts, null, {agg: 'count_cat'})).data),
    backend: pts.backend,
  });
  const out = {};
  const ref = await ds.upload(plain(x), plain(y), plain(v), {backend: 'cpu', categories: plain(c), ncat: 3});
  out.ref = await aggs(ref);
  for (const backend of backends) {
    const pts = await ds.upload(x, y, v, {backend, categories: c, ncat: 3});
    out[backend] = await aggs(pts);
    pts.destroy();
  }
  // Values without categories, as the Bokeh renderer uploads x, y and a value column.
  const pv = await ds.upload(x, y, v, {backend: 'webgpu'});
  out.webgpu_values = Array.from((await cv.points(pv, null, {agg: 'sum'})).data);
  pv.destroy();
  return out;
}"""


def test_typed_array_subclasses(ds_page, require_webgpu):
    """Columns that subclass the typed arrays (BokehJS NDArrays) upload across chunks."""
    errors = []
    ds_page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    backends = ["webgpu", "cpu"]
    try:
        enable_wasm(ds_page)
        backends.append("wasm")
    except pytest.skip.Exception:
        pass
    out = ds_page.evaluate(NDARRAY, dict(n=N, backends=backends))
    assert sum(out["ref"]["cat"]) == N
    for backend in backends:
        assert out[backend]["backend"] == backend
        assert out[backend]["cat"] == out["ref"]["cat"], backend
        np.testing.assert_allclose(out[backend]["sum"], out["ref"]["sum"], rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(out["webgpu_values"], out["ref"]["sum"], rtol=1e-5, atol=1e-4)
    assert not errors
