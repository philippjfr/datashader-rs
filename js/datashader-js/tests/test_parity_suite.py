"""The shared parity suite (tests/fixtures/parity) in the browser, on every backend.

Every backend stores float32 offsets from the data minimum, so all are held to the suite's
float32 view, cell for cell. tests/node/parity_suite.test.mjs runs the CPU backend in Node.
"""

import pytest

from conftest import enable_wasm, enable_worker

RUN_JS = """async (backend) => {
  const { loadSuite, compare } = await import('/_fixtures/parity/parity.mjs');
  const suite = await loadSuite(async (f) => {
    const r = await fetch(`/_fixtures/parity/${f}`);
    if (!r.ok) throw new Error(`${f}: ${r.status}`);
    return r.arrayBuffer();
  });
  const resident = {};
  const failures = [];
  const backends = new Set();
  for (const c of suite.cases) {
    const d = suite.datasets[c.dataset];
    resident[c.dataset] ??= await ds.upload(d.x, d.y, d.values, {
      backend, categories: d.categories, ncat: d.ncat,
    });
    const canvas = new ds.Canvas({width: c.width, height: c.height, xRange: c.x_range,
                                  yRange: c.y_range, backend});
    const agg = await canvas.points(resident[c.dataset], null, {agg: c.agg});
    backends.add(agg.backend);
    const err = compare(c, 'float32', agg.data, await suite.expected(c, 'float32'));
    if (err) failures.push(err);
  }
  return {cases: suite.cases.length, failures, backends: [...backends]};
}"""


@pytest.mark.parametrize("backend", ["cpu", "wasm", "webgpu", "worker"])
def test_parity_suite(ds_page, webgpu_available, backend):
    if backend == "webgpu" and not webgpu_available:
        pytest.skip("no WebGPU adapter in this browser")
    if backend == "wasm":
        enable_wasm(ds_page)
    if backend == "worker":
        # Shards of 64 rows split and merge every dataset but the 20-row edge_values one;
        # tests/node/worker.test.mjs splits those edge cases across shards.
        enable_worker(ds_page, workers=4, minShardRows=64)
    res = ds_page.evaluate(RUN_JS, backend)
    assert res["cases"] > 100
    assert res["backends"] == [backend]
    assert res["failures"] == []
    assert ds_page.errors == []


GEO_JS = """async (backend) => {
  const { loadSuite, compare } = await import('/_fixtures/parity/parity.mjs');
  const suite = await loadSuite(async (f) => {
    const r = await fetch(`/_fixtures/parity/${f}`);
    if (!r.ok) throw new Error(`${f}: ${r.status}`);
    return r.arrayBuffer();
  }, 'geo/manifest.json');
  const resident = {};
  const failures = [];
  const backends = new Set();
  for (const c of suite.cases) {
    const d = suite.datasets[c.dataset];
    resident[c.dataset] ??= await ds.upload(d.x, d.y, d.values, {backend, coordinates: 'lnglat'});
    const canvas = new ds.Canvas({width: c.width, height: c.height, xRange: c.x_range,
                                  yRange: c.y_range, rangeCoordinates: c.range_coordinates, backend});
    const agg = await canvas.points(resident[c.dataset], null, {agg: c.agg});
    backends.add(agg.backend);
    const err = compare(c, 'float64', agg.data, await suite.expected(c, 'float64'));
    if (err) failures.push(err);
  }
  return {cases: suite.cases.length, failures, backends: [...backends]};
}"""


@pytest.mark.parametrize("backend", ["cpu", "wasm", "webgpu", "worker"])
def test_geo_parity_suite(ds_page, webgpu_available, backend):
    """Longitude and latitude uploaded with coordinates 'lnglat': float64 metres on the CPU,
    WASM and worker backends, float32 offsets with their residuals on WebGPU, so the zoom 18
    and 20 views of datasets spanning the globe match datashader on lnglat_to_meters."""
    if backend == "webgpu" and not webgpu_available:
        pytest.skip("no WebGPU adapter in this browser")
    if backend == "wasm":
        enable_wasm(ds_page)
    if backend == "worker":
        enable_worker(ds_page, workers=4, minShardRows=64)
    res = ds_page.evaluate(GEO_JS, backend)
    assert res["cases"] == 27
    assert res["backends"] == [backend]
    assert res["failures"] == []
    assert ds_page.errors == []
