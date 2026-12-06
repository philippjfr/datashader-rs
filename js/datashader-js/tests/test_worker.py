"""The 'worker' backend in the browser: parity with 'wasm', a free main thread, isolation.

The parity suite (test_parity_suite.py) also runs on it, sharded into 64-row shards.
"""

import http.server
import threading

import pytest

from conftest import ROOT, WASM_PKG, enable_wasm, enable_worker, open_ds_page

DATA = """
  window.mk = (n, seed = 5) => {
    let s = seed;
    const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
    const x = new Float64Array(n), y = new Float64Array(n), v = new Float64Array(n);
    const c = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      x[i] = -3 + rnd() * 6; y[i] = 100 + rnd() * 2;
      v[i] = i % 31 ? rnd() * 4 - 2 : NaN; c[i] = i % 7;
    }
    return {x, y, v, c};
  };
"""

PARITY = """async () => {
  const {x, y, v, c} = mk(50_003);
  const opts = {categories: c, ncat: 7};
  const pw = await ds.upload(x, y, v, {backend: 'worker', ...opts});
  const pa = await ds.upload(x, y, v, {backend: 'wasm', ...opts});
  const same = (a, b) => a.length === b.length && a.every((t, i) => Object.is(t, b[i]));
  const close = (a, b) => a.length === b.length &&
    a.every((t, i) => Object.is(t, b[i]) || Math.abs(t - b[i]) <= 2 ** -22 * Math.abs(b[i]));
  const out = {shards: pw.shards.length, info: pw.info, bad: []};
  const sel = await pw.selectPolygon([-2, 100.2, 2, 100.1, 0, 101.8]);
  out.selSame = same(sel.words, (await pa.selectPolygon([-2, 100.2, 2, 100.1, 0, 101.8])).words);
  out.selCount = sel.count();
  const cv = new ds.Canvas({width: 120, height: 80});
  for (const agg of ds.REDUCTIONS) {
    for (const mode of [null, 'selected', 'unselected']) {
      const o = mode ? {agg, selection: sel, selectionMode: mode} : {agg};
      const a = await cv.points(pw, null, o), b = await cv.points(pa, null, o);
      const ok = (agg === 'sum' || agg === 'mean' ? close : same)(a.data, b.data);
      if (!ok || a.backend !== 'worker') out.bad.push(`${agg}/${mode}`);
    }
  }
  const sa = await cv.points(pw, null, {selection: sel, selectionMode: 'split'});
  const sb = await cv.points(pa, null, {selection: sel, selectionMode: 'split'});
  if (!same(sa.data, sb.data) || sa.ncat !== 2) out.bad.push('split');
  pw.destroy(); pa.destroy();
  return out;
}"""


def test_matches_wasm_sharded(ds_page):
    enable_wasm(ds_page)
    enable_worker(ds_page, workers=4, minShardRows=4096)
    ds_page.evaluate(f"() => {{ {DATA} }}")
    res = ds_page.evaluate(PARITY)
    assert res["shards"] == 4
    assert res["info"]["mode"] == "sharded" and res["info"]["workers"] == 4
    assert res["info"]["cross_origin_isolated"] is False
    assert res["selSame"] and res["selCount"] > 1000
    assert res["bad"] == []
    assert ds_page.errors == []


# The longest gap between timer ticks on the main thread while 2e6 points are uploaded and
# aggregated: the 'wasm' backend blocks it for the whole upload, the 'worker' backend only for
# copying the columns.
BLOCKING = """async (backend) => {
  const {x, y} = mk(2_000_000);
  let last = performance.now(), gap = 0, ticking = true;
  const tick = () => { const t = performance.now(); gap = Math.max(gap, t - last); last = t;
                       if (ticking) setTimeout(tick, 0); };
  setTimeout(tick, 0);
  await new Promise((r) => setTimeout(r, 20));
  const t0 = performance.now();
  const pts = await ds.upload(x, y, null, {backend});
  const cv = new ds.Canvas({width: 800, height: 600, xRange: [-3, 3], yRange: [100, 102]});
  for (let i = 0; i < 5; i++) await cv.points(pts);
  const total = performance.now() - t0;
  // Let the tick that follows a blocking stretch record it.
  await new Promise((r) => setTimeout(r, 20));
  ticking = false;
  pts.destroy();
  return {gap, total};
}"""


def test_main_thread_stays_free(ds_page):
    enable_wasm(ds_page)
    enable_worker(ds_page, workers=4)
    ds_page.evaluate(f"() => {{ {DATA} }}")
    ds_page.evaluate("() => ds.upload([0, 1], [0, 1], null, {backend: 'worker'})")
    wasm = ds_page.evaluate(BLOCKING, "wasm")
    worker = ds_page.evaluate(BLOCKING, "worker")
    # Loose bounds for shared CI machines; the measured gaps are in the PR.
    assert worker["gap"] < wasm["gap"], (worker, wasm)
    assert worker["gap"] < 100, (worker, wasm)


class _Isolated(http.server.SimpleHTTPRequestHandler):
    """Serves the package and the datashader-wasm pkg with COOP/COEP headers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def translate_path(self, path):
        if path.startswith("/_wasm/"):
            return str(WASM_PKG / path.split("?")[0].removeprefix("/_wasm/"))
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def do_GET(self):
        if self.path.split("?")[0] == "/blank.html":
            from conftest import PAGE

            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(PAGE)
        else:
            super().do_GET()

    def log_message(self, *args):
        pass


@pytest.fixture
def isolated_server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Isolated)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_cross_origin_isolated_page(browser_gpu, isolated_server):
    page = open_ds_page(browser_gpu, isolated_server)
    try:
        enable_worker(page, workers=2, minShardRows=64)
        res = page.evaluate(
            """async () => {
              const pts = await ds.upload([0, 1, 2, 3], [0, 1, 2, 3], null, {backend: 'worker'});
              const agg = await new ds.Canvas({width: 2, height: 2}).points(pts);
              return {coi: crossOriginIsolated, info: await dsw.workerInfo(),
                      data: Array.from(agg.data)};
            }"""
        )
        assert res["coi"] is True
        assert res["info"]["cross_origin_isolated"] is True
        assert res["info"]["capability"].endswith("2 workers, sharded")
        assert res["data"] == [2, 0, 0, 2]
        assert page.errors == []
    finally:
        page.close()


def test_failed_start_falls_back(ds_page):
    enable_worker(ds_page, workers=2, module="/_wasm/missing.js")
    res = ds_page.evaluate(
        """async () => {
          let explicit = null;
          try { await ds.upload([0, 1], [0, 1], null, {backend: 'worker'}); }
          catch (e) { explicit = e.message; }
          const auto = (await ds.upload([0, 1], [0, 1], null, {backend: 'auto'})).backend;
          return {explicit, auto, info: await dsw.workerInfo()};
        }"""
    )
    assert "backend 'worker' failed to load" in res["explicit"]
    assert res["auto"] != "worker"
    assert res["info"] is None
