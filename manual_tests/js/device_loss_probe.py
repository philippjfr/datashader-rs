"""Probe likely triggers of WebGPU device loss with the library directly (no Panel).

Each scenario runs on a fresh shared context and reports whether `device.lost` fired, with
reason and message, plus uncaptured errors and per-submission wall time. One browser.
"""

import http.server
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from playwright.sync_api import sync_playwright  # noqa: E402

from browser_utils import GPU_ARGS, JsHandler  # noqa: E402

JS = """async ({scenario}) => {
  const ctx = await ds.gpuContextForTests();
  const dev = ctx.device;
  const events = [];
  dev.lost.then((i) => events.push({lost: i.reason, message: i.message}));
  dev.addEventListener('uncapturederror', (e) => events.push({uncaptured: e.error.message.slice(0, 200)}));
  const t = () => performance.now();
  const rnd = (n, f) => { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = f(i); return a; };
  const out = {scenario, timings: {}};
  const canvas = document.createElement('canvas'); document.body.appendChild(canvas);
  const run = async (name, fn) => { const t0 = t(); try { await fn(); out.timings[name] = +(t() - t0).toFixed(1); } catch (e) { out.timings[name] = 'ERR ' + e.message.slice(0, 120); } };
  const n = 5e6;
  if (scenario === 'contention') {
    // all points in one cell: worst case for the float CAS loop
    const x = new Float32Array(n).fill(0.5), y = new Float32Array(n).fill(0.5), v = rnd(n, (i) => 1 + (i % 7));
    const pts = await ds.upload(x, y, v, {backend: 'webgpu'});
    for (const agg of ['count', 'sum', 'mean', 'min', 'max']) {
      await run('1cell ' + agg, async () => { const a = await new ds.Canvas({width: 600, height: 600, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'}).points(pts, null, {agg, keepOnGpu: true}); out['dropped_' + agg] = a.dropped; a.destroy(); });
    }
  } else if (scenario === 'bigcanvas') {
    const x = rnd(n, () => Math.random()), y = rnd(n, () => Math.random());
    const pts = await ds.upload(x, y, null, {backend: 'webgpu'});
    for (const [w, h] of [[2000, 2000], [4096, 4096]]) for (const how of ['linear', 'eq_hist']) for (const spread of [null, {mode: 'spread', px: 10}, {mode: 'dynspread', maxPx: 16}]) {
      await run(`${w}x${h} ${how} ${spread ? spread.mode : 'none'}`, async () => {
        const cv = new ds.Canvas({width: w, height: h, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu', memoryLimit: 2 ** 31});
        const a = await cv.points(pts, null, {agg: 'count', keepOnGpu: true});
        await ds.shadeToCanvas(a, canvas, {how, spread}); a.destroy();
      });
    }
  } else if (scenario === 'cat32') {
    const x = rnd(n, () => Math.random()), y = rnd(n, () => Math.random()), c = new Uint8Array(n); for (let i = 0; i < n; i++) c[i] = i % 32;
    const pts = await ds.upload(x, y, null, {backend: 'webgpu', categories: c, ncat: 32});
    for (const [w, h] of [[1600, 1000], [2000, 2000]]) for (const how of ['linear', 'eq_hist']) {
      await run(`cat32 ${w}x${h} ${how}`, async () => {
        const cv = new ds.Canvas({width: w, height: h, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu', memoryLimit: 2 ** 31});
        const a = await cv.points(pts, null, {agg: 'count_cat', keepOnGpu: true});
        await ds.shadeToCanvas(a, canvas, {how, spread: {mode: 'dynspread', maxPx: 16}}); a.destroy();
      });
    }
  } else if (scenario === 'many_devices') {
    // other pages/components requesting their own devices while ours is alive
    const adapter = await navigator.gpu.requestAdapter();
    const extra = [];
    for (let i = 0; i < 12; i++) { try { extra.push(await adapter.requestDevice()); } catch (e) { out['extra_' + i] = e.message.slice(0, 80); break; } }
    out.extra_devices = extra.length;
    await new Promise((r) => setTimeout(r, 500));
    for (const d of extra) d.destroy();
  } else if (scenario === 'leak') {
    const x = rnd(1e5, () => Math.random()), y = rnd(1e5, () => Math.random());
    const pts = await ds.upload(x, y, null, {backend: 'webgpu'});
    const before = (await ds.gpuStats()).liveBuffers;
    const cv = new ds.Canvas({width: 600, height: 600, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'});
    for (let i = 0; i < 200; i++) { const a = await cv.points(pts, null, {agg: i % 2 ? 'count' : 'count', keepOnGpu: true}); await ds.shadeToCanvas(a, canvas, {how: i % 2 ? 'eq_hist' : 'linear', spread: i % 3 ? {mode: 'dynspread', maxPx: 3} : null}); a.destroy(); }
    out.live_before = before; out.live_after = (await ds.gpuStats()).liveBuffers;
  }
  await new Promise((r) => setTimeout(r, 800));
  out.events = events;
  return out;
}"""


def main(scenarios):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), JsHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    with sync_playwright() as p:
        b = p.chromium.launch(args=GPU_ARGS)
        for sc in scenarios:
            pg = b.new_page()
            pg.goto(base + "/blank.html")
            pg.evaluate(f"async () => {{ window.ds = await import('{base}/src/datashader.js'); }}")
            try:
                print(json.dumps(pg.evaluate(JS, {"scenario": sc}), indent=1), flush=True)
            except Exception as e:
                print(sc, "EVAL ERROR", str(e)[:300], flush=True)
            pg.close()
        b.close()
    srv.shutdown()


if __name__ == "__main__":
    main(sys.argv[1:] or ["contention", "bigcanvas", "cat32", "many_devices", "leak"])
