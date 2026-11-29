"""Per-frame benchmark: aggregate + shade + present, GPU shade vs the old CPU shade path.

One browser, one data set at a time, inputs capped at 2e7 points. Each frame ends with
`await queue.onSubmittedWorkDone()` so GPU work is included. CPU-shade frames read the
aggregate back and putImageData into a 2d canvas (the pre-GPU-shade interactive path).
"""

import http.server
import json
import sys
import threading
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from playwright.sync_api import sync_playwright  # noqa: E402

from conftest import GPU_ARGS, _Handler  # noqa: E402

SIZES = [1_000_000, 5_000_000, 20_000_000]
CANVASES = [(600, 600), (1600, 1000)]
AGGS = ["count", "mean"]
HOWS = ["linear", "eq_hist"]
FRAMES = 15

JS = """async ({n, canvases, aggs, hows, frames}) => {
  // Gaussian blobs generated in the page in float32 to keep memory modest.
  const x = new Float32Array(n), y = new Float32Array(n), v = new Float32Array(n);
  let s = 12345;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let i = 0; i < n; i++) {
    const u = Math.sqrt(-2 * Math.log(rnd() + 1e-12)), t = 2 * Math.PI * rnd();
    x[i] = u * Math.cos(t); y[i] = u * Math.sin(t); v[i] = Math.sin(x[i]) + y[i];
  }
  const ctx = await ds.gpuContextForTests();
  const pts = await ds.upload(x, y, v, {backend: 'webgpu'});
  const cpts = await ds.upload(x, y, v, {backend: 'cpu'});
  const cGpu = document.createElement('canvas'), c2d = document.createElement('canvas');
  document.body.append(cGpu, c2d);
  const med = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1];
  const rows = [];
  for (const [w, h] of canvases) {
    c2d.width = w; c2d.height = h;
    for (const agg of aggs) for (const how of hows) {
      const cv = new ds.Canvas({width: w, height: h, xRange: [-4, 4], yRange: [-4, 4], backend: 'webgpu'});
      const ccv = new ds.Canvas({width: w, height: h, xRange: [-4, 4], yRange: [-4, 4], backend: 'cpu'});
      const res = {n, w, h, agg, how};
      // GPU shade path: aggregate stays on the device, shade writes the swapchain.
      const g = [], ga = [], gs = [];
      for (let f = -2; f < frames; f++) {
        const k = 1 - 0.02 * Math.max(f, 0);
        cv.xRange = [-4 * k, 4 * k]; cv.yRange = [-4 * k, 4 * k];
        const t0 = performance.now();
        const a = await cv.points(pts, null, {agg, keepOnGpu: true});
        const t1 = performance.now();
        await ds.shadeToCanvas(a, cGpu, {how, cmap: 'fire'});
        await ctx.device.queue.onSubmittedWorkDone();
        const t2 = performance.now();
        a.destroy();
        if (f >= 0) { g.push(t2 - t0); ga.push(t1 - t0); gs.push(t2 - t1); }
      }
      res.gpu_total = med(g); res.gpu_agg = med(ga); res.gpu_shade = med(gs);
      // Old path with a GPU aggregate: read back, CPU shade, putImageData.
      const o = [];
      for (let f = -1; f < frames; f++) {
        const k = 1 - 0.02 * Math.max(f, 0);
        cv.xRange = [-4 * k, 4 * k]; cv.yRange = [-4 * k, 4 * k];
        const t0 = performance.now();
        const a = await cv.points(pts, null, {agg});
        c2d.getContext('2d').putImageData(ds.shade(a, {how, cmap: 'fire'}), 0, 0);
        const t1 = performance.now();
        if (f >= 0) o.push(t1 - t0);
      }
      res.gpu_agg_cpu_shade_total = med(o);
      // Fully CPU backend frame, for reference.
      const c = [];
      for (let f = -1; f < Math.max(3, frames >> 2); f++) {
        const k = 1 - 0.02 * Math.max(f, 0);
        ccv.xRange = [-4 * k, 4 * k]; ccv.yRange = [-4 * k, 4 * k];
        const t0 = performance.now();
        const a = await ccv.points(cpts, null, {agg});
        c2d.getContext('2d').putImageData(ds.shade(a, {how, cmap: 'fire'}), 0, 0);
        const t1 = performance.now();
        if (f >= 0) c.push(t1 - t0);
      }
      res.cpu_total = med(c);
      rows.push(res);
    }
  }
  pts.destroy();
  return rows;
}"""


def main():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    rows = []
    with sync_playwright() as p:
        b = p.chromium.launch(args=GPU_ARGS)
        for n in SIZES:
            assert n <= 20_000_000
            free = psutil.virtual_memory()
            free_gb = (free.free + free.inactive) / 2**30
            assert free_gb > 8, f"only {free_gb:.1f} GB free+inactive"
            # A fresh page per size releases the previous arrays and GPU buffers.
            pg = b.new_page()
            pg.goto(base + "/blank.html")
            pg.evaluate(f"async () => {{ window.ds = await import('{base}/src/datashader.js'); }}")
            out = pg.evaluate(
                JS,
                dict(n=n, canvases=CANVASES, aggs=AGGS, hows=HOWS, frames=FRAMES),
            )
            for r in out:
                print(
                    json.dumps(
                        {k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()}
                    ),
                    flush=True,
                )
            rows += out
            pg.close()
        b.close()
    srv.shutdown()
    Path(__file__).with_name("bench_gpu_shade_results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
