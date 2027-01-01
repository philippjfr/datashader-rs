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


TIME_JS = """async (backend) => {
  const { loadSuite, compare, windowOf } = await import('/_fixtures/parity/parity.mjs');
  const suite = await loadSuite(async (f) => {
    const r = await fetch(`/_fixtures/parity/${f}`);
    if (!r.ok) throw new Error(`${f}: ${r.status}`);
    return r.arrayBuffer();
  }, 'time/manifest.json');
  const resident = {};
  const failures = [];
  const backends = new Set();
  for (const c of suite.cases) {
    const d = suite.datasets[c.dataset];
    resident[c.dataset] ??= await ds.upload(d.x, d.y, d.values, {
      backend, categories: d.categories, ncat: d.ncat, origin: d.origin, times: d.times, timeUnit: d.timeUnit,
    });
    const pts = resident[c.dataset];
    const window = windowOf(c);
    const rows = await pts.selectTime(window);
    if (rows.count() !== c.rows) failures.push(`${c.id}: ${rows.count()} rows, want ${c.rows}`);
    const canvas = new ds.Canvas({width: c.width, height: c.height, xRange: c.x_range,
                                  yRange: c.y_range, backend});
    const agg = await canvas.points(pts, null, {agg: c.agg, timeWindow: window});
    backends.add(agg.backend);
    const err = compare(c, 'float64', agg.data, await suite.expected(c, 'float64'));
    if (err) failures.push(err);
    // Within a selection: the window and the selection (or its complement) together.
    if (c.agg === 'count' || c.agg === 'sum') {
      const sel = ds.Selection.fromBools(Array.from({length: pts.n}, (_, i) => (i * 7) % 5 < 3));
      for (const mode of ['selected', 'unselected']) {
        const side = mode === 'selected' ? sel.clone() : sel.clone().invert();
        const want = await canvas.points(pts, null, {agg: c.agg, selection: rows.clone().and(side)});
        const got = await canvas.points(pts, null, {agg: c.agg, selection: sel, selectionMode: mode, timeWindow: window});
        if (String(got.data) !== String(want.data)) failures.push(`${c.id}: ${mode} differs`);
      }
    }
  }
  for (const p of Object.values(resident)) p.destroy();
  return {cases: suite.cases.length, failures, backends: [...backends]};
}"""


@pytest.mark.parametrize("backend", ["wasm", "webgpu", "worker"])
def test_time_parity_suite(ds_page, webgpu_available, backend):
    """Time windows over int64 times in every unit, held to datashader on the rows inside
    the window, alone and within a selection."""
    if backend == "webgpu" and not webgpu_available:
        pytest.skip("no WebGPU adapter in this browser")
    if backend == "wasm":
        enable_wasm(ds_page)
    if backend == "worker":
        enable_worker(ds_page, workers=4, minShardRows=64)
    res = ds_page.evaluate(TIME_JS, backend)
    assert res["cases"] > 100
    assert res["backends"] == [backend]
    assert res["failures"] == []
    assert ds_page.errors == []


EDGES_JS = """async () => {
  const NS = {s: 1000000000n, ms: 1000000n, us: 1000n, ns: 1n};
  const NAT = -(2n ** 63n);
  const MAX = 2n ** 63n - 1n;
  const failures = [];
  // Values on and next to every edge that the two u32 words can get wrong: the sign, 2^31 and
  // 2^32 in the low word, 2^53, the ends of int64 and NaT.
  const edges = [NAT, NAT + 1n, NAT + 2n, -(2n ** 53n) - 1n, -(2n ** 32n) - 1n, -(2n ** 32n), -(2n ** 31n),
    -1001n, -1000n, -1n, 0n, 1n, 999n, 1000n, 2n ** 31n - 1n, 2n ** 31n, 2n ** 32n - 1n, 2n ** 32n, 2n ** 32n + 1n,
    2n ** 53n + 1n, 4102444800n * NS.s, MAX - 1n, MAX];
  const times = BigInt64Array.from(edges);
  const n = times.length;
  const x = Float64Array.from({length: n}, (_, i) => i + 0.5);
  const y = new Float64Array(n).fill(0.5);
  const bounds = [null, ...edges.filter((v) => v !== NAT)];
  for (const unit of ['s', 'ms', 'us', 'ns']) {
    const pts = await ds.upload(x, y, null, {backend: 'webgpu', times, timeUnit: unit, origin: [0, 0]});
    const canvas = new ds.Canvas({width: n, height: 1, xRange: [0, n], yRange: [0, 1], backend: 'webgpu'});
    for (const wunit of ['s', 'ns']) {
      for (let a = 0; a < bounds.length; a += 2) {
        for (let b = 0; b < bounds.length; b += 3) {
          const window = {start: bounds[a], end: bounds[b], unit: wunit};
          const want = edges.map((v) => {
            if (v === NAT) return 0;
            const t = v * NS[unit];
            const lo = bounds[a] === null ? null : bounds[a] * NS[wunit];
            const hi = bounds[b] === null ? null : bounds[b] * NS[wunit];
            return (lo === null || t >= lo) && (hi === null || t < hi) ? 1 : 0;
          });
          const rows = await pts.selectTime(window);
          const got = edges.map((_, i) => (rows.get(i) ? 1 : 0));
          const agg = await canvas.points(pts, null, {timeWindow: window});
          if (String(got) !== String(want) || String(Array.from(agg.data)) !== String(want)) {
            failures.push(`${unit} [${bounds[a]}, ${bounds[b]}) ${wunit}: ${got} / ${Array.from(agg.data)}, want ${want}`);
          }
        }
      }
    }
    pts.destroy();
  }
  return failures.slice(0, 5);
}"""


def test_webgpu_time_windows_are_exact_at_the_edges(ds_page, webgpu_available):
    """The two u32 planes on the GPU select exactly the rows of the int64 rule at every edge
    of the encoding, in every column unit, for selectTime and for aggregation."""
    if not webgpu_available:
        pytest.skip("no WebGPU adapter in this browser")
    assert ds_page.evaluate(EDGES_JS) == []
    assert ds_page.errors == []
