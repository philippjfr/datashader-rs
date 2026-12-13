"""The WASM backend in the browser: selection, laziness, downstream parity, bundle, loss fallback.

Comparisons with datashader run in test_datashader_js.py and test_categorical.py, which are
parametrised over 'wasm' too.
"""

import functools
import http.server
import threading

import pytest

from conftest import FIXTURES, ROOT, enable_wasm, open_ds_page

BUNDLE = "dist/datashader-wasm.mjs"


@pytest.fixture
def wasm_requests(ds_page):
    """URLs of .wasm files the page fetches."""
    seen = []
    ds_page.on("request", lambda r: r.url.endswith(".wasm") and seen.append(r.url))
    return seen


def test_auto_order_without_and_with_wasm(ds_page, webgpu_available, wasm_requests):
    """Without the entry nothing changes; with it 'auto' goes webgpu, wasm, cpu, lazily."""
    before = ds_page.evaluate(
        "async () => ({names: ds.backends(), fallback: await ds.fallbackBackend(),"
        " auto: (await ds.upload([0, 1], [0, 1])).backend})"
    )
    assert before["names"] == ["webgpu", "cpu"]
    assert before["fallback"] == "cpu"
    assert before["auto"] == ("webgpu" if webgpu_available else "cpu")
    enable_wasm(ds_page)
    assert wasm_requests == [], "importing the entry must not fetch the .wasm"
    after = ds_page.evaluate(
        """async () => {
          const names = ds.backends();
          const auto = (await ds.upload([0, 1], [0, 1])).backend;
          const explicit = await ds.upload([0, 1], [0, 1], null, {backend: 'wasm'});
          const cpu = await ds.upload([0, 1], [0, 1], null, {backend: 'cpu'});
          // Without WebGPU, auto lands on wasm; simulate that by taking webgpu out of auto.
          ds.registerBackend('webgpu', () => null, {auto: true, gpu: true});
          const noGpu = (await ds.upload([0, 1], [0, 1])).backend;
          return {names, auto, explicit: explicit.backend, cpu: cpu.backend, noGpu,
                  fallback: await ds.fallbackBackend()};
        }"""
    )
    assert after["names"] == ["webgpu", "cpu", "wasm"]
    assert after["auto"] == ("webgpu" if webgpu_available else "wasm")
    assert after["explicit"] == "wasm" and after["cpu"] == "cpu"
    assert after["noGpu"] == "wasm" and after["fallback"] == "wasm"
    assert len(wasm_requests) == 1 and wasm_requests[0].endswith("/_wasm/datashader_wasm_bg.wasm")
    assert ds_page.errors == []


# Points at pixel centres (jittered by less than a quarter pixel), so no point is near a
# pixel edge and the WASM and JS CPU aggregates are identical cell for cell.
DOWNSTREAM = """async () => {
  let seed = 11;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const W = 60, H = 40, n = 30000;
  const x = new Float64Array(n), y = new Float64Array(n), v = new Float64Array(n);
  const c = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const px = Math.floor(Math.pow(rnd(), 2) * W), py = Math.floor(rnd() * H);
    x[i] = (px + 0.5 + (rnd() - 0.5) * 0.4) / W;
    y[i] = (py + 0.5 + (rnd() - 0.5) * 0.4) / H;
    v[i] = i % 97 === 0 ? NaN : rnd() * 10 - 3;
    c[i] = Math.floor(rnd() * 4);
  }
  const out = {};
  for (const backend of ['cpu', 'wasm']) {
    const pts = await ds.upload(x, y, v, {backend, categories: c, ncat: 4});
    const cv = new ds.Canvas({width: W, height: H, xRange: [0, 1], yRange: [0, 1]});
    const r = [];
    for (const agg of ds.CPU_REDUCTIONS) {
      const a = await cv.points(pts, null, {agg});
      r.push({agg, backend: a.backend, type: a.data.constructor.name, ncat: a.ncat,
               dropped: a.dropped, hasTiming: a.timings.aggregate_ms >= 0,
               data: Array.from(a.data).map(String).join(',')});
      // The summaries of count_cat shade with their own shading.
      const shading = {predominance: 'predominance', entropy_count: 'entropy'}[agg];
      for (const how of ['eq_hist', 'linear', 'log']) {
        const opts = {how, background: '#000000', spread: {mode: 'dynspread', maxPx: 2}, ...(shading && {shading})};
        const {image, px} = ds.shadeWithInfo(a, opts);
        r.push({agg, how, px, image: Array.from(image.data).join(',')});
      }
      if (shading) continue;
      const spread = agg === 'count_cat'
        ? ds.spreadAggregate(a.data, W, H, {px: 1, ncat: 4})
        : ds.dynspreadAggregate(a.data, W, H, {maxPx: 2});
      r.push({agg, spread: Array.from(spread).map(String).join(',')});
    }
    pts.destroy();
    out[backend] = r;
  }
  return out;
}"""


def test_downstream_identical_to_cpu(ds_page):
    """Aggregate fields, shade, dynspread and categorical shading equal the CPU backend's."""
    enable_wasm(ds_page)
    res = ds_page.evaluate(DOWNSTREAM)
    for cpu, wasm in zip(res["cpu"], res["wasm"], strict=True):
        if "backend" in cpu:
            assert (cpu["backend"], wasm["backend"]) == ("cpu", "wasm")
            assert wasm["dropped"] == 0 and wasm["hasTiming"]
            cpu, wasm = (dict(d, backend=None) for d in (cpu, wasm))
        assert cpu == wasm, cpu.get("agg")
    assert ds_page.errors == []


def test_device_loss_falls_back_to_wasm(ds_page, require_webgpu):
    """After a device loss, fallbackBackend() picks wasm, which re-uploads and draws the same."""
    enable_wasm(ds_page)
    res = ds_page.evaluate(
        """async () => {
          const x = Float64Array.from({length: 50000}, (_, i) => ((i * 7919) % 64 + 0.5) / 64);
          const y = Float64Array.from({length: 50000}, (_, i) => ((i * 104729) % 48 + 0.5) / 48);
          const cv = new ds.Canvas({width: 64, height: 48, xRange: [0, 1], yRange: [0, 1]});
          const gpuPts = await ds.upload(x, y, null, {backend: 'webgpu'});
          const before = await cv.points(gpuPts, null);
          const losses = [];
          ds.onDeviceLost((info) => losses.push(info.reason));
          await ds.forceDeviceLoss();
          let lost = null;
          try { await cv.points(gpuPts, null); } catch (e) { lost = e.name; }
          const name = await ds.fallbackBackend();
          const pts = await ds.upload(x, y, null, {backend: name});
          const after = await cv.points(pts, null);
          return {lost, losses, name, backend: after.backend,
                  same: Array.from(before.data).join() === Array.from(after.data).join()};
        }"""
    )
    assert res["lost"] == "DeviceLostError" and res["losses"]
    assert res["name"] == "wasm" and res["backend"] == "wasm"
    assert res["same"]


@pytest.fixture
def bundle_only_server(tmp_path):
    """Serves a directory holding only index.html and the bundle, logging every request."""
    if not (ROOT / BUNDLE).exists():
        pytest.skip(f"{BUNDLE} is not built (npm run build)")
    (tmp_path / "datashader-wasm.mjs").write_bytes((ROOT / BUNDLE).read_bytes())
    (tmp_path / "index.html").write_text(
        "<!doctype html><html><body><script type='module'>"
        "import * as ds from './datashader-wasm.mjs'; window.ds = ds; window.ready = true;"
        "</script></body></html>"
    )
    seen = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            super().do_GET()

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", seen
    srv.shutdown()
    srv.server_close()


def test_inline_bundle_in_plain_page(browser_gpu, bundle_only_server):
    """dist/datashader-wasm.mjs alone gives WebGPU, WASM and the JS fallback, with no fetches."""
    base, seen = bundle_only_server
    page = browser_gpu.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    try:
        page.goto(f"{base}/index.html")
        page.wait_for_function("() => window.ready")
        res = page.evaluate(
            """async () => {
              const x = Float64Array.from({length: 1000}, (_, i) => (i % 100) / 99);
              const out = {names: ds.backends()};
              for (const backend of ['wasm', 'cpu']) {
                const cv = new ds.Canvas({width: 10, height: 10, xRange: [0, 1], yRange: [0, 1], backend});
                const a = await cv.points(x, x);
                out[backend] = {backend: a.backend, data: Array.from(a.data).join()};
              }
              out.img = ds.shade(await new ds.Canvas({width: 10, height: 10, xRange: [0, 1],
                                                       yRange: [0, 1], backend: 'wasm'}).points(x, x)).data.length;
              return out;
            }"""
        )
    finally:
        page.close()
    assert res["names"] == ["webgpu", "cpu", "wasm"]
    assert res["wasm"]["backend"] == "wasm" and res["wasm"]["data"] == res["cpu"]["data"]
    assert res["img"] == 400
    assert sorted(set(seen) - {"/favicon.ico"}) == ["/datashader-wasm.mjs", "/index.html"]
    assert errors == []


def test_bundle_page_has_wasm(browser_gpu, static_server):
    """The bundled module registers wasm by itself and exports what src/ plus src/wasm.js do."""
    page = open_ds_page(browser_gpu, static_server, BUNDLE)
    try:
        names = page.evaluate(
            f"""async () => {{
              const a = await import('{static_server}/src/datashader.js');
              const b = await import('{static_server}/src/wasm.js');
              return [[...Object.keys(a), ...Object.keys(b)].sort(), Object.keys(ds).sort(), ds.backends()];
            }}"""
        )
    finally:
        page.close()
    assert names[0] == names[1]
    assert "wasm" in names[2]


def test_zstd_wire_decode_main_and_worker(ds_page):
    """zstd wire fixtures fail clearly without WASM, then decode identically on main thread and Worker."""
    import json

    wire_dir = FIXTURES / "aggregate-wire"
    manifest = json.loads((wire_dir / "manifest.json").read_text())
    zstd_cases = [c for c in manifest if c["options"].get("codec") == "zstd"]
    assert zstd_cases
    sample = list((wire_dir / zstd_cases[0]["file"]).read_bytes())
    no_wasm = ds_page.evaluate(
        """async (bytes) => {
          try {
            await ds.decodeAggregate(new Uint8Array(bytes));
            return null;
          } catch (e) {
            return String(e?.message ?? e);
          }
        }""",
        sample,
    )
    assert no_wasm is not None and "datashader-wasm" in no_wasm
    enable_wasm(ds_page)
    payloads = [
        {"name": c["name"], "bytes": list((wire_dir / c["file"]).read_bytes()), "values": c["values"]}
        for c in zstd_cases
    ]
    res = ds_page.evaluate(
        """async (cases) => {
          const out = [];
          for (const c of cases) {
            const buf = new Uint8Array(c.bytes);
            const main = await ds.decodeAggregate(buf, {worker: false});
            const worker = await ds.decodeAggregate(buf, {worker: true});
            const fromWire = await ds.aggregateFromWire(buf, {worker: true});
            const asNums = (a) => Array.from(a, (v) => (Number.isNaN(v) ? null : v));
            out.push({
              name: c.name,
              codec: main.codec,
              main: asNums(main.data),
              worker: asNums(worker.data),
              wireCodec: fromWire.wire.codec,
            });
          }
          return out;
        }""",
        payloads,
    )
    for got, case in zip(res, zstd_cases, strict=True):
        assert got["codec"] == "zstd" and got["wireCodec"] == "zstd", case["name"]
        assert got["main"] == got["worker"], case["name"]
        assert got["main"] == case["values"], case["name"]
    assert ds_page.errors == []


def test_zstd_worker_init_failure_falls_back(ds_page):
    """A decode Worker that can't instantiate the zstd module decodes zstd on the main thread."""
    import json

    from conftest import MODULE

    if not MODULE.startswith("src/"):
        pytest.skip("needs the src/ modules to swap the wire WASM loader")
    enable_wasm(ds_page)
    wire_dir = FIXTURES / "aggregate-wire"
    manifest = json.loads((wire_dir / "manifest.json").read_text())
    case = next(c for c in manifest if c["options"].get("codec") == "zstd")
    res = ds_page.evaluate(
        """async (bytes) => {
          const wire = await import(new URL('/src/aggregate_wire.js', location.href).href);
          const real = await ds.wasmModule();
          // A valid module without the ds_zstd_* exports: the Worker can't use it.
          const empty = await WebAssembly.compile(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]));
          wire.setWireWasmLoader(async () => ({
            decompressZstd: (src, limit) => real.decompressZstd(src, limit),
            compiledModule: () => empty,
          }));
          try {
            const buf = new Uint8Array(bytes);
            const out = [];
            for (let i = 0; i < 2; i++) {
              const got = await ds.decodeAggregate(buf, {worker: true});
              out.push(Array.from(got.data, (v) => (Number.isNaN(v) ? null : v)));
            }
            return out;
          } finally {
            wire.setWireWasmLoader(ds.wasmModule);
          }
        }""",
        list((wire_dir / case["file"]).read_bytes()),
    )
    assert res == [case["values"], case["values"]]
    assert ds_page.errors == []


def test_zstd_frames_rejected_on_main_thread_and_worker(ds_page):
    """The hand-built frames of zstd-frames.json: corrupt sizes and checksums are rejected by the
    WASM decoder on the main thread and in the decode Worker, and the controls decode."""
    import json

    cases = json.loads((FIXTURES / "aggregate-wire" / "zstd-frames.json").read_text())
    enable_wasm(ds_page)
    res = ds_page.evaluate(
        """async (cases) => {
          const hex = (s) => Uint8Array.from(s.match(/../g), (b) => parseInt(b, 16));
          const run = async (buf, worker) => {
            try {
              return Array.from((await ds.decodeAggregate(buf, {worker})).data);
            } catch (e) {
              return String(e?.message ?? e);
            }
          };
          const out = [];
          for (const c of cases) {
            out.push([await run(hex(c.frame), false), await run(hex(c.frame), true)]);
          }
          return out;
        }""",
        cases,
    )
    for (main, worker), case in zip(res, cases, strict=True):
        for got in (main, worker):
            if case["valid"]:
                assert got == case["values"], case["name"]
            else:
                assert isinstance(got, str) and "corrupt zstd" in got, (case["name"], got)
    assert ds_page.errors == []


@pytest.mark.parametrize("failure", ["clone", "reply", "request"])
def test_zstd_worker_transport_failure_falls_back(ds_page, failure):
    """A decode Worker the module can't be posted to (DataCloneError), whose reply can't be
    deserialized, or which can't deserialize a request: the job and later ones decode on the
    main thread, and deflate keeps working."""
    import json

    enable_wasm(ds_page)
    wire_dir = FIXTURES / "aggregate-wire"
    manifest = json.loads((wire_dir / "manifest.json").read_text())
    zcase = next(c for c in manifest if c["name"] == "count_cat_zstd")
    dcase = next(c for c in manifest if c["name"] == "count_cat")
    res = ds_page.evaluate(
        """async ([failure, zbytes, dbytes]) => {
          const post = Worker.prototype.postMessage;
          let failed = 0;
          Worker.prototype.postMessage = function (msg, transfer) {
            if (!msg?.wasm) return post.call(this, msg, transfer);
            failed++;
            if (failure === 'clone') throw new DOMException('cannot clone the module', 'DataCloneError');
            if (failure === 'reply') return this.dispatchEvent(new MessageEvent('messageerror'));
            this.dispatchEvent(new MessageEvent('message', {data: {messageError: true}}));
          };
          try {
            const nums = (d) => Array.from(d.data, (v) => (Number.isNaN(v) ? null : v));
            const out = [];
            for (let i = 0; i < 2; i++) {
              out.push(nums(await ds.decodeAggregate(new Uint8Array(zbytes), {worker: true})));
            }
            out.push(nums(await ds.decodeAggregate(new Uint8Array(dbytes), {worker: true})));
            return {out, failed};
          } finally {
            Worker.prototype.postMessage = post;
          }
        }""",
        [failure, list((wire_dir / zcase["file"]).read_bytes()), list((wire_dir / dcase["file"]).read_bytes())],
    )
    assert res["out"] == [zcase["values"], zcase["values"], dcase["values"]]
    # The module is offered once: a failed send is not retried, and a worker whose messages
    # failed is not used again.
    assert res["failed"] == 1
    assert ds_page.errors == []
