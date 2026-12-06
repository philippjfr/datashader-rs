"""Live labeling (assignLabel) on WebGPU against the WASM backend, which runs
datashader-core's assign_label on the same codes."""

import numpy as np
import pytest

from conftest import enable_wasm

pytestmark = pytest.mark.gpu

W, H = 32, 24

RUN = """async ({W, H}) => {
  const get = async (k, T) => new T(await (await fetch(`/_cols/${k}`)).arrayBuffer());
  const [x, y] = [await get('x', Float64Array), await get('y', Float64Array)];
  const c = await get('c', Int32Array);
  const n = x.length;
  const opts = {categories: c, ncat: 6};
  const gp = await ds.upload(x, y, null, {backend: 'webgpu', ...opts});
  // Spare capacity: the WASM selection is padded past n.
  const wp = await ds.upload(x, y, null, {backend: 'wasm', capacity: n + 77, ...opts});
  const cv = new ds.Canvas({width: W, height: H, xRange: [0, 1], yRange: [0, 1]});
  const edits = [
    [ds.Selection.fromBools(Array.from({length: n}, (_, i) => (i * 2654435761) % 7 < 3)), 5],
    [await gp.selectBox(0.2, 0.7, 0.1, 0.5), 4],
    [ds.Selection.full(n), 0],
    [await gp.selectRadius(0.5, 0.5, 0.3), -1],
    [new ds.Selection(n), 3],
  ];
  const out = [];
  try {
    for (const [sel, label] of edits) {
      const before = ds.gpuStats ? (await ds.gpuStats()).liveBuffers : null;
      await gp.assignLabel(sel, label);
      const after = ds.gpuStats ? (await ds.gpuStats()).liveBuffers : null;
      await wp.assignLabel(sel, label);
      const a = await cv.points(gp, null, {agg: 'count_cat'});
      const b = await cv.points(wp, null, {agg: 'count_cat'});
      out.push({label, selected: sel.count(), before, after,
                gpuCodes: Array.from(await gp.readCategories()),
                wasmCodes: Array.from(await wp.readCategories()),
                gpu: Array.from(a.data), wasm: Array.from(b.data), backend: a.backend});
    }
    return out;
  } finally {
    gp.destroy();
    wp.destroy();
  }
}"""


def columns(n, seed):
    rng = np.random.default_rng(seed)

    def coord(bins):
        cell = rng.integers(0, bins, n)
        return (cell + rng.uniform(0.05, 0.95, n)) / bins

    x, y = coord(W), coord(H)
    x[::101] = np.nan
    c = rng.integers(-1, 6, n).astype(np.int32)
    return {"x": x, "y": y, "c": c}


def reference(codes, edits):
    for sel, label in edits:
        codes[sel] = label
    return codes


def test_assign_label_matches_wasm(ds_page, require_webgpu):
    enable_wasm(ds_page)
    cols = {k: np.ascontiguousarray(a).tobytes() for k, a in columns(100_003, 5).items()}
    ds_page.route("**/_cols/*", lambda route: route.fulfill(body=cols[route.request.url[-1]]))
    try:
        res = ds_page.evaluate(RUN, dict(W=W, H=H))
    finally:
        ds_page.unroute("**/_cols/*")
    assert ds_page.errors == []
    assert len(res) == 5
    for r in res:
        what = f"label {r['label']}"
        assert r["backend"] == "webgpu", what
        assert r["gpuCodes"] == r["wasmCodes"], what
        np.testing.assert_array_equal(r["gpu"], r["wasm"], err_msg=what)
        if r["before"] is not None:
            assert r["after"] == r["before"], what
    codes = np.array(res[-1]["gpuCodes"])
    # After labeling every row 0, then a circle -1, only those two labels are left.
    assert set(np.unique(codes)) == {-1, 0}
    assert res[2]["gpuCodes"] == [0] * len(codes)
    assert 0 < res[1]["selected"] < len(codes)


def test_assign_label_errors(ds_page, require_webgpu):
    res = ds_page.evaluate(
        """async () => {
          const x = new Float64Array([0, 1, 2]);
          const msg = async (f) => { try { await f(); return null; } catch (e) { return e.name + ': ' + e.message; } };
          const plain = await ds.upload(x, x, null, {backend: 'webgpu'});
          const pts = await ds.upload(x, x, null, {backend: 'webgpu', categories: new Int32Array([0, 1, 2]), ncat: 3});
          const cpu = await ds.upload(x, x, null, {backend: 'cpu', categories: new Int32Array([0, 1, 2]), ncat: 3});
          const all = ds.Selection.full(3);
          const out = {
            noCats: await msg(() => plain.assignLabel(all, 1)),
            length: await msg(() => pts.assignLabel(ds.Selection.full(4), 1)),
            label: await msg(() => pts.assignLabel(all, 1.5)),
            big: await msg(() => pts.assignLabel(all, 2 ** 31)),
            cpu: await msg(() => cpu.assignLabel(all, 1)),
          };
          out.codes = Array.from(await pts.readCategories());
          return out;
        }"""
    )
    assert "categories" in res["noCats"]
    assert "4 rows" in res["length"]
    assert "int32" in res["label"] and "int32" in res["big"]
    assert res["cpu"].startswith("NotSupportedError")
    assert res["codes"] == [0, 1, 2]
