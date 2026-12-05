"""JS CPU, WASM and WebGPU in one headless Chromium: upload, resident aggregate and full frame.

600x600, eight gaussian clusters generated in the page, median of 7 views. Inputs capped at
5e6 points; run through scripts/browser-lock.sh, with LOCK-gpu for runs above 1e6 points:

    scripts/browser-lock.sh ./to.sh 600 pixi run -e js python \
        js/datashader-js/manual_tests/bench_backends.py 1e6 5e6
"""

import http.server
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from playwright.sync_api import sync_playwright  # noqa: E402

from conftest import _Handler  # noqa: E402

if sys.platform == "darwin":
    ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"]
else:
    # Without --ignore-gpu-blocklist and ANGLE on Vulkan, Linux headless Chromium uses SwiftShader.
    ARGS = [
        "--enable-unsafe-webgpu",
        "--ignore-gpu-blocklist",
        "--use-angle=vulkan",
        "--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan",
    ]
sizes = [int(float(s)) for s in sys.argv[1:]] or [1_000_000, 5_000_000]
out = Path(__file__).with_name("bench_backends_results.json")

JS = """async ({n, reps}) => {
  await import(new URL('/src/wasm.js', location.href).href);
  const x = new Float64Array(n), y = new Float64Array(n), v = new Float64Array(n), c = new Uint8Array(n);
  let s = 12345;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let i = 0; i < n; i++) {
    const k = i % 8, u = Math.sqrt(-2 * Math.log(rnd() + 1e-12)), t = 2 * Math.PI * rnd();
    x[i] = u * Math.cos(t) * 0.6 + 2 * Math.cos(k); y[i] = u * Math.sin(t) * 0.6 + 2 * Math.sin(k);
    v[i] = Math.sin(x[i]) + y[i]; c[i] = k;
  }
  const med = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1];
  const rows = [];
  const cGpu = document.createElement('canvas'), c2d = document.createElement('canvas');
  cGpu.width = c2d.width = 600; cGpu.height = c2d.height = 600;
  document.body.append(cGpu, c2d);
  for (const backend of ['cpu', 'wasm', 'webgpu']) {
    const t0 = performance.now();
    const pts = await ds.upload(x, y, v, {backend, categories: c, ncat: 8});
    const upload_ms = performance.now() - t0;
    for (const agg of ['count', 'mean', 'count_cat']) {
      const cv = new ds.Canvas({width: 600, height: 600, xRange: [-4, 4], yRange: [-4, 4], backend});
      const aggMs = [], frameMs = [];
      let first = null;
      for (let r = -1; r < reps; r++) {
        const k = 1 - 0.03 * Math.max(r, 0);
        cv.xRange = [-4 * k, 4 * k]; cv.yRange = [-4 * k, 4 * k];
        const ta = performance.now();
        const a = await cv.points(pts, null, {agg});
        const tb = performance.now();
        if (r < 0) first = tb - ta; else aggMs.push(tb - ta);
      }
      for (let r = -1; r < reps; r++) {
        const k = 1 - 0.03 * Math.max(r, 0);
        cv.xRange = [-4 * k, 4 * k]; cv.yRange = [-4 * k, 4 * k];
        const ta = performance.now();
        if (backend === 'webgpu') {
          const a = await cv.points(pts, null, {agg, keepOnGpu: true});
          await ds.shadeToCanvas(a, cGpu, {how: 'eq_hist'});
          a.destroy();
        } else {
          const a = await cv.points(pts, null, {agg});
          c2d.getContext('2d').putImageData(ds.shade(a, {how: 'eq_hist'}), 0, 0);
        }
        if (r >= 0) frameMs.push(performance.now() - ta);
      }
      rows.push({n, backend, agg, upload_ms, first_ms: first, agg_ms: med(aggMs), frame_ms: med(frameMs)});
    }
    pts.destroy();
  }
  return rows;
}"""


def main():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    rows = []
    with sync_playwright() as p:
        b = p.chromium.launch(args=ARGS)
        for n in sizes:
            assert n <= 5_000_000
            pg = b.new_page()
            pg.goto(base + "/blank.html")
            pg.evaluate(f"async () => {{ window.ds = await import('{base}/src/datashader.js'); }}")
            if not rows:
                print(json.dumps(pg.evaluate("() => ds.gpuInfo()")), flush=True)
            for r in pg.evaluate(JS, dict(n=n, reps=7)):
                rows.append(r)
                print(
                    json.dumps(
                        {k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}
                    ),
                    flush=True,
                )
            pg.close()
        b.close()
    srv.shutdown()
    out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
