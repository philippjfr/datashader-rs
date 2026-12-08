"""color_sum: colour sums of count_cat, held to the cube path and to datashader."""

import numpy as np
import pytest

from conftest import enable_wasm, enable_worker
from test_categorical import ds_shade, reference

W, H = 48, 32
HOWS = ["linear", "log", "cbrt", "eq_hist"]


def palette(ncat):
    rng = np.random.default_rng(ncat)
    return ["#" + "".join(f"{v:02x}" for v in rng.integers(0, 256, 3)) for _ in range(ncat)]


def dataset(ncat, n=40_000, seed=5):
    """Clusters per category, so pixels hold a few categories each and densities vary."""
    rng = np.random.default_rng(seed)
    c = rng.integers(0, ncat, n)
    centres = rng.uniform(0.1, 0.9, (ncat, 2))
    scale = rng.uniform(0.02, 0.2, ncat)
    x = centres[c, 0] + rng.normal(0, 1, n) * scale[c]
    y = centres[c, 1] + rng.normal(0, 1, n) * scale[c]
    x[:3], y[:3] = [0, 1, 0.5], [0, 1, 1]
    x[10:12] = np.nan
    return x, y, c.astype(np.uint8)


# Uploads once and aggregates count_cat and color_sum with the same view, with and without a
# selection, reads cells of the colour sums (counted from the points) and shades both with
# every option set, on the CPU and, for WebGPU, on the device as well.
RUN_JS = """async ({backend, x, y, c, ncat, w, h, colors, cells, shades, gpu}) => {
  const dec = (a) => new Float64Array(a.map(t => t === null ? NaN : t));
  const pts = await ds.upload(dec(x), dec(y), null, {backend, categories: Uint8Array.from(c), ncat});
  const cv = new ds.Canvas({width: w, height: h, xRange: [0, 1], yRange: [0, 1], backend});
  const sel = new ds.Selection(pts.n);
  for (let i = 0; i < pts.n; i += 3) sel.words[i >> 5] |= 1 << (i & 31);
  const out = {backend: pts.backend, aggs: {}, cells: [], shades: [], gpuShades: []};
  const run = async (agg, extra = {}) => (await cv.points(pts, null, {agg, colorKey: colors, ...extra})).read();
  for (const mode of [null, 'selected', 'unselected']) {
    const extra = mode && pts.selectable ? {selection: sel, selectionMode: mode} : {};
    if (mode && !pts.selectable) continue;
    out.aggs[mode ?? 'all'] = {cube: Array.from(await run('count_cat', extra)), sums: Array.from(await run('color_sum', extra))};
  }
  const cube = await cv.points(pts, null, {agg: 'count_cat'});
  const sums = await cv.points(pts, null, {agg: 'color_sum', colorKey: colors});
  for (const [col, row] of cells) out.cells.push(Array.from(await sums.readCell(col, row)));
  for (const o of shades) {
    const opts = {colorKey: colors, ...o};
    out.shades.push([Array.from(ds.shade(cube, opts).data), Array.from(ds.shade(sums, opts).data)]);
  }
  if (gpu) {
    const gcube = await cv.points(pts, null, {agg: 'count_cat', keepOnGpu: true});
    const gsums = await cv.points(pts, null, {agg: 'color_sum', colorKey: colors, keepOnGpu: true});
    for (const o of shades) {
      const opts = {colorKey: colors, ...o};
      out.gpuShades.push([
        Array.from((await ds.shadeGpuToImageData(gcube, opts)).data),
        Array.from((await ds.shadeGpuToImageData(gsums, opts)).data),
      ]);
    }
    gcube.destroy();
    gsums.destroy();
  }
  pts.destroy();
  return out;
}"""

SHADES = (
    [{"how": how} for how in HOWS]
    + [{"how": "linear", "alpha": 200, "minAlpha": 0}, {"how": "log", "span": [1, 30]}]
    + [{"how": "eq_hist", "colorBaseline": 0}, {"how": "cbrt", "colorBaseline": -2}]
    + [{"how": "eq_hist", "background": "#203040"}]
    + [{"how": "eq_hist", "spread": {"mode": "spread", "px": 1}}]
    + [{"how": "eq_hist", "spread": {"mode": "dynspread", "threshold": 0.5, "maxPx": 3}}]
)


def run(page, backend, ncat, cells):
    x, y, c = dataset(ncat)
    enc = lambda a: [None if np.isnan(t) else float(t) for t in a]  # noqa: E731
    res = page.evaluate(
        RUN_JS,
        dict(
            backend=backend,
            x=enc(x),
            y=enc(y),
            c=c.tolist(),
            ncat=ncat,
            w=W,
            h=H,
            colors=palette(ncat),
            cells=cells,
            shades=SHADES,
            gpu=backend == "webgpu",
        ),
    )
    return (x, y, c), res


def sums_of(cube, colors):
    rgb = np.array([[int(h[i : i + 2], 16) for i in (1, 3, 5)] for h in colors], np.int64)
    cube = cube.astype(np.int64)
    return np.stack([cube.sum(-1), *(cube @ rgb[:, k] for k in range(3))])


@pytest.mark.parametrize("ncat", [1, 3, 77])
@pytest.mark.parametrize("backend", ["cpu", "webgpu", "wasm", "worker"])
def test_color_sum_matches_count_cat(ds_page, webgpu_available, backend, ncat):
    """The sums equal the cube's sums cell for cell, readCell gives the cube's counts, and
    every shading option draws the same pixels from either aggregate."""
    if backend == "webgpu" and not webgpu_available:
        pytest.skip("no WebGPU adapter")
    if backend == "wasm":
        enable_wasm(ds_page)
    if backend == "worker":
        enable_worker(ds_page, workers=2, minShardRows=4096)
    cells = [[0, 0], [W // 2, H // 2], [W - 1, H - 1], [7, 21]]
    _, res = run(ds_page, backend, ncat, cells)
    assert res["backend"] == backend
    colors = palette(ncat)
    for mode, a in res["aggs"].items():
        cube = np.array(a["cube"], np.int64).reshape(H, W, ncat)
        got = np.array(a["sums"], np.int64).reshape(4, H, W)
        np.testing.assert_array_equal(got, sums_of(cube, colors), err_msg=mode)
    cube = np.array(res["aggs"]["all"]["cube"]).reshape(H, W, ncat)
    for (col, row), counts in zip(cells, res["cells"], strict=True):
        assert counts == cube[row, col].tolist()
    shaded = res["shades"] + res["gpuShades"]
    assert len(shaded) == len(SHADES) * (2 if backend == "webgpu" else 1)
    for o, (a, b) in zip(SHADES * 2, shaded, strict=False):
        assert a == b, o


@pytest.mark.parametrize("how", HOWS)
def test_color_sum_matches_datashader(ds_page, how):
    """Shaded colour sums match tf.shade of ds.by(cat, count()) as closely as count_cat does."""
    ncat = 77
    x, y, c = dataset(ncat)
    colors = palette(ncat)
    ref_agg = reference(x, y, c, ncat, w=W, h=H).values.astype(np.uint32)
    ref = ds_shade(ref_agg, how, colors=colors)
    img = ds_page.evaluate(
        """async ({x, y, c, ncat, w, h, colors, how}) => {
          const dec = (a) => new Float64Array(a.map(t => t === null ? NaN : t));
          const cv = new ds.Canvas({width: w, height: h, xRange: [0, 1], yRange: [0, 1], backend: 'cpu'});
          const a = await cv.points(dec(x), dec(y), {agg: 'color_sum', categories: Uint8Array.from(c), ncat, colorKey: colors});
          return Array.from(ds.shade(a, {how}).data);
        }""",
        dict(
            x=[None if np.isnan(t) else float(t) for t in x],
            y=[None if np.isnan(t) else float(t) for t in y],
            c=c.tolist(),
            ncat=ncat,
            w=W,
            h=H,
            colors=colors,
            how=how,
        ),
    )
    got = np.array(img, np.uint8).reshape(H, W, 4)[::-1].astype(int)
    on = ref[..., 3] > 0
    assert (got[..., 3] > 0).tolist() == on.tolist()
    # count_cat's own tolerance against datashader: float32 pixel edges move a few points.
    assert np.mean(np.abs(got - ref)[on] > 1) < 0.02


def test_color_sum_refuses_what_needs_counts(ds_page):
    """A positive colorBaseline, a different colorKey and the predominance shading need the
    counts; colorSumNeedsCounts says when, and readCell without the points gives the total."""
    res = ds_page.evaluate(
        """async () => {
          const cv = new ds.Canvas({width: 2, height: 1, xRange: [0, 2], yRange: [0, 1], backend: 'cpu'});
          const x = [0.1, 0.2, 1.1, 1.2], y = [0.5, 0.5, 0.5, 0.5];
          const a = await cv.points(x, y, {agg: 'color_sum', categories: [0, 1, 0, 1], ncat: 2});
          const err = (f) => { try { f(); return null; } catch (e) { return e.message; } };
          return {
            dense: ds.colorSumNeedsCounts(a),
            zero: ds.colorSumNeedsCounts(a, 0),
            positive: err(() => ds.shade(a, {colorBaseline: 1})),
            defaultBaseline: err(() => ds.shade(a)),
            key: err(() => ds.shade(a, {colorKey: ['#000000', '#ffffff'], colorBaseline: 0})),
            shading: err(() => ds.shade(a, {shading: 'predominance'})),
            total: await a.readCell(0, 0),
          };
        }"""
    )
    assert res["dense"] and res["zero"] is None
    assert "positive" in res["positive"] and "unknown" in res["defaultBaseline"]
    assert "aggregate again" in res["key"] and "'mix'" in res["shading"]
    assert res["total"] == 2
