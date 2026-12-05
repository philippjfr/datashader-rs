"""Selection-aware WebGPU aggregation (the mask binding of aggregate.wgsl) against WASM.

The WASM backend aggregates selections with datashader-core, so every reduction under every
selection mode must match it. Points stay at least 0.05 bins from a pixel edge, where the
float32 and float64 pixel rules agree.
"""

import numpy as np
import pytest

from conftest import enable_wasm

pytestmark = pytest.mark.gpu

W, H = 64, 48
AGGS = ["count", "sum", "mean", "min", "max", "count_cat"]

RUN = """async ({W, H, aggs}) => {
  const get = async (k, T) => new T(await (await fetch(`/_cols/${k}`)).arrayBuffer());
  const [x, y, v] = [await get('x', Float64Array), await get('y', Float64Array), await get('v', Float64Array)];
  const c = await get('c', Int32Array);
  const n = x.length;
  const opts = {categories: c, ncat: 5};
  const gp = await ds.upload(x, y, v, {backend: 'webgpu', ...opts});
  const wp = await ds.upload(x, y, v, {backend: 'wasm', ...opts});
  const cv = new ds.Canvas({width: W, height: H, xRange: [0, 1], yRange: [0, 1]});
  const sels = {
    empty: new ds.Selection(n),
    full: ds.Selection.full(n),
    hashed: ds.Selection.fromBools(Array.from({length: n}, (_, i) => (i * 2654435761) % 7 < 3)),
    // Selected on the GPU and aggregated without reading the points back.
    box: await gp.selectBox(0.2, 0.7, 0.1, 0.5),
  };
  const out = [];
  try {
    for (const [name, sel] of Object.entries(sels)) {
      for (const mode of ['selected', 'unselected', 'split']) {
        for (const agg of mode === 'split' ? ['count'] : aggs) {
          const o = {agg, selection: sel, selectionMode: mode};
          const a = await cv.points(gp, null, o);
          const b = await cv.points(wp, null, o);
          out.push({name, mode, agg, backend: a.backend, ncat: a.ncat, aggOut: a.agg,
                    gpu: Array.from(a.data), wasm: Array.from(b.data)});
        }
      }
    }
    // Overlapping calls with different selections each read their own mask.
    const [p, q] = await Promise.all([
      cv.points(gp, null, {selection: sels.hashed}),
      cv.points(gp, null, {selection: sels.box}),
    ]);
    const [p0, q0] = [await cv.points(wp, null, {selection: sels.hashed}),
                      await cv.points(wp, null, {selection: sels.box})];
    out.push({name: 'concurrent', mode: 'selected', agg: 'count', backend: p.backend,
              gpu: [...p.data, ...q.data], wasm: [...p0.data, ...q0.data]});
    const live = ds.gpuStats ? (await ds.gpuStats()).liveBuffers : null;
    return {out, live, n};
  } finally {
    gp.destroy();
    wp.destroy();
  }
}"""


def columns(n, seed):
    rng = np.random.default_rng(seed)

    def coord(bins):
        cell = rng.integers(-bins // 10, bins + bins // 10, n)
        return (cell + rng.uniform(0.05, 0.95, n)) / bins

    x, y = coord(W), coord(H)
    x[::101] = np.nan
    v = rng.uniform(-20, 50, n).astype(np.float32).astype(np.float64)
    v[::37] = np.nan
    c = rng.integers(-1, 6, n).astype(np.int32)
    return {"x": x, "y": y, "v": v, "c": c}


def test_masked_aggregates_match_wasm(ds_page, require_webgpu):
    enable_wasm(ds_page)
    cols = {k: np.ascontiguousarray(a).tobytes() for k, a in columns(200_003, 4).items()}
    ds_page.route("**/_cols/*", lambda route: route.fulfill(body=cols[route.request.url[-1]]))
    try:
        res = ds_page.evaluate(RUN, dict(W=W, H=H, aggs=AGGS))
    finally:
        ds_page.unroute("**/_cols/*")
    assert ds_page.errors == []
    assert len(res["out"]) == 4 * (2 * len(AGGS) + 1) + 1
    for r in res["out"]:
        what = f"{r['name']} {r['mode']} {r['agg']}"
        assert r["backend"] == "webgpu", what
        got = np.array(r["gpu"], np.float64)
        want = np.array(r["wasm"], np.float64)
        if r["mode"] == "split":
            assert (r["aggOut"], r["ncat"]) == ("count_cat", 2), what
        if r["agg"] in ("sum", "mean"):
            np.testing.assert_allclose(
                got, want, rtol=1e-5, atol=1e-4, equal_nan=True, err_msg=what
            )
        else:
            np.testing.assert_array_equal(got, want, err_msg=what)
    by = {(r["name"], r["mode"], r["agg"]): np.array(r["gpu"]) for r in res["out"]}
    # Sanity: the sides partition the rows and the split holds both.
    # count skips NaN values while the split counts rows, so compare through count_cat.
    for name in ("hashed", "box"):
        on = by[(name, "selected", "count_cat")].reshape(-1, 5).sum(axis=1)
        off = by[(name, "unselected", "count_cat")].reshape(-1, 5).sum(axis=1)
        split = by[(name, "split", "count")].reshape(-1, 2)
        assert (split[:, 0] >= off).all() and (split[:, 1] >= on).all()
        assert on.sum() > 0 and off.sum() > 0
        assert split.sum() == by[("full", "split", "count")].sum()
    assert by[("empty", "selected", "count")].sum() == 0


def test_selection_errors(ds_page, require_webgpu):
    res = ds_page.evaluate(
        """async () => {
          const pts = await ds.upload(new Float64Array([0, 1, 2]), new Float64Array([0, 1, 2]),
                                      new Float64Array([1, 2, 3]), {backend: 'webgpu'});
          const cv = new ds.Canvas({width: 4, height: 4, xRange: [0, 2], yRange: [0, 2]});
          const msg = async (o) => { try { await cv.points(pts, null, o); return null; }
                                     catch (e) { return `${e.name}: ${e.message}`; } };
          const out = {
            length: await msg({selection: new ds.Selection(4)}),
            type: await msg({selection: [1, 0, 1]}),
            mode: await msg({selection: new ds.Selection(3), selectionMode: 'all'}),
            splitSum: await msg({agg: 'sum', selection: new ds.Selection(3), selectionMode: 'split'}),
          };
          const sel = ds.Selection.fromIndices(3, [1]);
          out.sum = Array.from((await cv.points(pts, null, {agg: 'sum', selection: sel})).data);
          pts.destroy();
          return out;
        }"""
    )
    assert "3" in res["length"] and "4" in res["length"]
    assert res["type"].startswith("TypeError")
    assert "selectionMode" in res["mode"]
    assert "split" in res["splitSum"]
    assert np.nansum(res["sum"]) == 2.0
