"""The 'predominance' and 'entropy_count' summaries built in category-ordered passes, held to
the summary of the count_cat aggregate on every backend, and shaded like it."""

import numpy as np
import pytest

from conftest import enable_wasm, enable_worker

W, H = 48, 32
SHADINGS = {"predominance": "predominance", "entropy_count": "entropy"}


def dataset(ncat, n=40_000, seed=5):
    """Overlapping clusters, so pixels range from pure to well mixed, with a few NaN
    coordinates, points on the bounds and codes outside 0..ncat."""
    rng = np.random.default_rng(seed)
    c = rng.integers(0, ncat, n).astype(np.int32)
    centres = rng.uniform(0.2, 0.8, (ncat, 2))
    scale = rng.uniform(0.05, 0.3, ncat)
    x = centres[c, 0] + rng.normal(0, 1, n) * scale[c]
    y = centres[c, 1] + rng.normal(0, 1, n) * scale[c]
    x[:3], y[:3] = [0, 1, 0.5], [0, 1, 1]
    x[10:12] = np.nan
    c[20:25] = [-1, ncat, ncat + 3, -7, 255]
    return x, y, c


def summary_of(cube, kind):
    """datashader-core's mixing::summary of (H, W, ncat) counts, as (planes, H, W)."""
    cube = cube.astype(np.int64)
    total = cube.sum(-1)
    if kind == "predominance":
        return np.stack([total, total - cube.max(-1), cube.argmax(-1) * (total > 0)])
    ncat = cube.shape[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        p = cube / total[..., None]
        h = -np.where(cube > 0, p * np.log(np.where(cube > 0, p, 1)), 0).sum(-1)
        e = np.clip(h / np.log(ncat), 0, 1) if ncat > 1 else np.zeros_like(h)
    q = np.floor(np.nan_to_num(e) * 4095 + 0.5).astype(np.int64)
    return np.stack([total, np.where(total > 0, q, 0)])


# Uploads once; per selection mode aggregates count_cat and both summaries with the same view,
# then reads cells of the summaries (counted from the points) and shades summary and cube with
# the matching shading, on the CPU and, for WebGPU, on the device as well.
RUN_JS = """async ({backend, x, y, c, ncat, w, h, cells, gpu}) => {
  const dec = (a) => new Float64Array(a.map(t => t === null ? NaN : t));
  const pts = await ds.upload(dec(x), dec(y), null, {backend, categories: Int32Array.from(c), ncat});
  const cv = new ds.Canvas({width: w, height: h, xRange: [0, 1], yRange: [0, 1], backend});
  const sel = new ds.Selection(pts.n);
  for (let i = 0; i < pts.n; i += 3) sel.words[i >> 5] |= 1 << (i & 31);
  const out = {backend: pts.backend, aggs: {}, cells: {}, shades: {}, gpuShades: {}};
  const run = async (agg, extra = {}) => Array.from(await (await cv.points(pts, null, {agg, ...extra})).read());
  for (const mode of [null, 'selected', 'unselected']) {
    if (mode && !pts.selectable) continue;
    const extra = mode ? {selection: sel, selectionMode: mode} : {};
    out.aggs[mode ?? 'all'] = {
      cube: await run('count_cat', extra),
      predominance: await run('predominance', extra),
      entropy_count: await run('entropy_count', extra),
    };
  }
  out.stages = [];
  const mark = async (w) => gpu && out.stages.push([w, (await ds.gpuStats()).liveBuffers]);
  await mark('aggs');
  const cube = await cv.points(pts, null, {agg: 'count_cat'});
  const opts = {how: 'eq_hist', cmap: 'fire'};
  for (const [agg, shading] of [['predominance', 'predominance'], ['entropy_count', 'entropy']]) {
    const s = await cv.points(pts, null, {agg});
    out.cells[agg] = [];
    for (const [col, row] of cells) out.cells[agg].push(Array.from(await s.readCell(col, row)));
    out.shades[agg] = [Array.from(ds.shade(cube, {...opts, shading}).data), Array.from(ds.shade(s, {...opts, shading}).data)];
    if (gpu) {
      const gcube = await cv.points(pts, null, {agg: 'count_cat', keepOnGpu: true});
      const gs = await cv.points(pts, null, {agg, keepOnGpu: true});
      out.gpuShades[agg] = [
        Array.from((await ds.shadeGpuToImageData(gcube, {...opts, shading})).data),
        Array.from((await ds.shadeGpuToImageData(gs, {...opts, shading})).data),
      ];
      gcube.destroy();
      gs.destroy();
    }
  }
  await mark('shades');
  // Writing new codes regroups the rows, also while a summary is being aggregated.
  if (pts.writable) {
    const k = Math.min(500, pts.n);
    const inflight = cv.points(pts, null, {agg: 'predominance'});
    pts.write(0, dec(x).subarray(0, k), dec(y).subarray(0, k), null, new Int32Array(k).fill(ncat - 1));
    await inflight;
    out.written = {cube: await run('count_cat'), predominance: await run('predominance'), entropy_count: await run('entropy_count')};
  }
  await mark('written');
  pts.destroy();
  await mark('destroyed');
  if (gpu) out.uncaptured = (await ds.gpuStats()).uncaptured;
  return out;
}"""


def run(page, backend, ncat, cells):
    x, y, c = dataset(ncat)
    enc = lambda a: [None if np.isnan(t) else float(t) for t in a]  # noqa: E731
    args = dict(
        backend=backend,
        x=enc(x),
        y=enc(y),
        c=c.tolist(),
        ncat=ncat,
        w=W,
        h=H,
        cells=cells,
        gpu=backend == "webgpu",
    )
    return page.evaluate(RUN_JS, args)


def check_summaries(a, ncat, what):
    cube = np.array(a["cube"], np.int64).reshape(H, W, ncat)
    for kind in SHADINGS:
        got = np.array(a[kind], np.int64).reshape(-1, H, W)
        want = summary_of(cube, kind)
        np.testing.assert_array_equal(got[0], want[0], err_msg=f"{what} {kind} totals")
        if kind == "predominance":
            np.testing.assert_array_equal(got, want, err_msg=f"{what} {kind}")
        else:
            # float32 on WebGPU, and numpy's log against Rust's and V8's.
            assert np.abs(got[1] - want[1]).max() <= 1, f"{what} {kind}"


@pytest.mark.parametrize("ncat", [1, 3, 77])
@pytest.mark.parametrize("backend", ["cpu", "webgpu", "wasm", "worker"])
def test_summaries_match_count_cat(ds_page, webgpu_available, backend, ncat):
    if backend == "webgpu" and not webgpu_available:
        pytest.skip("no WebGPU adapter")
    if backend == "wasm":
        enable_wasm(ds_page)
    if backend == "worker":
        enable_worker(ds_page, workers=2, minShardRows=4096)
    cells = [[0, 0], [W // 2, H // 2], [W - 1, H - 1], [7, 21]]
    res = run(ds_page, backend, ncat, cells)
    assert res["backend"] == backend
    if backend != "cpu":
        assert set(res["aggs"]) == {"all", "selected", "unselected"}
    for mode, a in res["aggs"].items():
        check_summaries(a, ncat, mode)
    if "written" in res:
        check_summaries(res["written"], ncat, "after write")
    if backend == "webgpu":
        # The write replaces the order buffer and destroy() frees the points' buffers, the
        # order included; the shader's own buffers stay with the device.
        live = dict(res["stages"])
        assert res["uncaptured"] == 0
        assert live["written"] == live["shades"], live
        assert live["destroyed"] == live["shades"] - live["aggs"], live
    cube = np.array(res["aggs"]["all"]["cube"]).reshape(H, W, ncat)
    for kind in SHADINGS:
        for (col, row), counts in zip(cells, res["cells"][kind], strict=True):
            assert counts == cube[row, col].tolist()
    for kind, shading in SHADINGS.items():
        # As for a server's summary (test_predominance.py): entropy comes in 12 bits, a few
        # 8-bit steps at most through the ramp, and the GPU's purity is float32.
        for shades, tol in ((res["shades"], 0), (res["gpuShades"], 3)):
            if kind not in shades:
                continue
            a, b = (np.array(v, np.int64) for v in shades[kind])
            assert np.abs(a - b).max() <= (tol if shading == "predominance" else 6), shading
