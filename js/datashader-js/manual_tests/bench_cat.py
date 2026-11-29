"""Categorical benchmark: resident re-aggregate and full frame for count_cat.

Inputs capped at 2e7 points; one browser; a fresh page per point count so memory is
released. Compares clustered (gaussian blobs per category) with uniform data, GPU with CPU.
Frame = aggregate + shade + present, ending with `await queue.onSubmittedWorkDone()`.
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
NCATS = [3, 8, 32]
HOWS = ["linear", "eq_hist"]
FRAMES = 12

JS = """async ({n, canvases, ncats, hows, frames, skip32large}) => {
  const ctx = await ds.gpuContextForTests();
  const med = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1];
  const rows = [];
  for (const ncat of ncats) for (const layout of ['clustered', 'uniform']) {
    // Float32 points generated in the page. Clustered: one gaussian blob per category with
    // overlapping spread; uniform: positions and categories drawn independently.
    const x = new Float32Array(n), y = new Float32Array(n), c = new Uint8Array(n);
    let s = 987654321 + ncat;
    const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
    const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
    for (let i = 0; i < n; i++) {
      const k = Math.floor(rnd() * ncat); c[i] = k;
      if (layout === 'clustered') {
        const a = (k / ncat) * 2 * Math.PI;
        x[i] = Math.cos(a) * 1.2 + gauss() * 0.6; y[i] = Math.sin(a) * 1.2 + gauss() * 0.6;
      } else { x[i] = (rnd() - 0.5) * 6; y[i] = (rnd() - 0.5) * 6; }
    }
    const pts = await ds.upload(x, y, null, {backend: 'webgpu', categories: c, ncat});
    const cpts = (n <= 5e6) ? await ds.upload(x, y, null, {backend: 'cpu', categories: c, ncat}) : null;
    const cGpu = document.createElement('canvas'), c2d = document.createElement('canvas');
    document.body.append(cGpu, c2d);
    for (const [w, h] of canvases) {
      if (skip32large && ncat === 32 && w * h > 600 * 600) continue;
      c2d.width = w; c2d.height = h;
      for (const how of hows) {
        const cv = new ds.Canvas({width: w, height: h, xRange: [-4, 4], yRange: [-4, 4], backend: 'webgpu', memoryLimit: 2 ** 31});
        const res = {n, w, h, ncat, layout, how};
        const agg = [], frame = [];
        for (let f = -2; f < frames; f++) {
          const k = 1 - 0.02 * Math.max(f, 0);
          cv.xRange = [-4 * k, 4 * k]; cv.yRange = [-4 * k, 4 * k];
          const t0 = performance.now();
          const a = await cv.points(pts, null, {agg: 'count_cat', keepOnGpu: true});
          await ctx.device.queue.onSubmittedWorkDone();
          const t1 = performance.now();
          await ds.shadeToCanvas(a, cGpu, {how});
          const t2 = performance.now();
          a.destroy();
          if (f >= 0) { agg.push(t1 - t0); frame.push(t2 - t0); }
        }
        res.gpu_agg = med(agg); res.gpu_frame = med(frame);
        if (cpts) {
          const ccv = new ds.Canvas({width: w, height: h, xRange: [-4, 4], yRange: [-4, 4], backend: 'cpu', memoryLimit: 2 ** 31});
          const ca = [], cf = [];
          for (let f = -1; f < 3; f++) {
            const t0 = performance.now();
            const a = await ccv.points(cpts, null, {agg: 'count_cat'});
            const t1 = performance.now();
            c2d.getContext('2d').putImageData(ds.shade(a, {how}), 0, 0);
            const t2 = performance.now();
            if (f >= 0) { ca.push(t1 - t0); cf.push(t2 - t0); }
          }
          res.cpu_agg = med(ca); res.cpu_frame = med(cf);
        }
        rows.push(res);
      }
    }
    pts.destroy(); cpts?.destroy();
    cGpu.remove(); c2d.remove();
  }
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
            vm = psutil.virtual_memory()
            free_gb = (vm.free + vm.inactive) / 2**30
            assert free_gb > 8, f"only {free_gb:.1f} GB free+inactive"
            pg = b.new_page()
            pg.goto(base + "/blank.html")
            pg.evaluate(f"async () => {{ window.ds = await import('{base}/src/datashader.js'); }}")
            out = pg.evaluate(
                JS,
                dict(
                    n=n,
                    canvases=CANVASES,
                    ncats=NCATS,
                    hows=HOWS,
                    frames=FRAMES,
                    skip32large=n >= 20_000_000,
                ),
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
            vm = psutil.virtual_memory()
            print(
                f"after {n:.0e}: free+inactive {(vm.free + vm.inactive) / 2**30:.1f} GB", flush=True
            )
        b.close()
    srv.shutdown()
    Path(__file__).with_name("bench_cat_results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
