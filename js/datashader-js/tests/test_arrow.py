"""uploadArrow on every backend: columns read from the shared Arrow IPC fixtures aggregate
like the same columns passed to upload as plain Float64Array/Int32Array copies."""

import pytest

from conftest import enable_wasm

RUN_JS = """async ([backend, file]) => {
  const buf = await (await fetch(`/_fixtures/arrow/${file}`)).arrayBuffer();
  const table = ds.readArrow(buf);
  const pts = await ds.uploadArrow(buf, {x: 'x', y: 'y', values: 'v', categories: 'cat', backend});
  const ref = await ds.upload(Float64Array.from(table.column('x')), Float64Array.from(table.column('y')),
                              Float64Array.from(table.column('v')),
                              {backend, categories: Int32Array.from(table.codes('cat')), ncat: pts.ncat});
  const cv = new ds.Canvas({width: 7, height: 5, xRange: [-3, 10], yRange: [-10, 10], backend});
  const out = {backend: pts.backend, names: pts.categoryNames, ncat: pts.ncat, aggs: {}};
  for (const agg of ['count', 'sum', 'mean', 'max', 'count_cat']) {
    const a = await cv.points(pts, null, {agg});
    const b = await cv.points(ref, null, {agg});
    const nan = (v) => Number.isNaN(v) ? null : v;
    out.aggs[agg] = [Array.from(a.data, nan), Array.from(b.data, nan)];
  }
  pts.destroy();
  ref.destroy();
  return out;
}"""


@pytest.mark.parametrize("file", ["single.arrows", "chunked.arrows", "chunked.arrow"])
@pytest.mark.parametrize("backend", ["cpu", "wasm", "webgpu"])
def test_upload_arrow(ds_page, webgpu_available, backend, file):
    if backend == "webgpu" and not webgpu_available:
        pytest.skip("no WebGPU adapter in this browser")
    if backend == "wasm":
        enable_wasm(ds_page)
    res = ds_page.evaluate(RUN_JS, [backend, file])
    assert res["backend"] == backend
    assert res["names"][:4] == ["alpha", "beta", "gamma", "delta"]
    assert res["ncat"] == len(res["names"])
    for agg, (got, want) in res["aggs"].items():
        assert got == want, agg
    assert sum(res["aggs"]["count"][0]) > 0
    assert ds_page.errors == []
