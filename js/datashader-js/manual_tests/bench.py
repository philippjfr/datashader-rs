"""Browser benchmark of datashader.js (600x600). Inputs capped at 5e6 points, one browser."""

import http.server
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from playwright.sync_api import sync_playwright  # noqa: E402

from conftest import GPU_ARGS, _Handler  # noqa: E402

SIZES = [1_000_000, 5_000_000]
AGGS = ["count", "mean"]
REPEATS = 7

JS = """async ({n, backend, agg, repeats}) => {
  // Gaussian blobs generated in the page so no large transfer is involved.
  const x = new Float64Array(n), y = new Float64Array(n), v = new Float64Array(n);
  let s = 12345;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let i = 0; i < n; i++) {
    const u = Math.sqrt(-2 * Math.log(rnd() + 1e-12)), t = 2 * Math.PI * rnd();
    x[i] = u * Math.cos(t); y[i] = u * Math.sin(t); v[i] = Math.sin(x[i]) + y[i];
  }
  const t0 = performance.now();
  const pts = await ds.upload(x, y, agg === 'count' ? null : v, {backend});
  const upload_ms = performance.now() - t0;
  const cv = new ds.Canvas({width: 600, height: 600, xRange: [-4, 4], yRange: [-4, 4], backend});
  const agg_ms = [], shade_ms = [];
  let first_ms = null;
  for (let r = 0; r < repeats + 1; r++) {
    // Zoom-like changing views, all through the resident buffers.
    const k = 1 - 0.03 * r;
    cv.xRange = [-4 * k, 4 * k]; cv.yRange = [-4 * k, 4 * k];
    const a = await cv.points(pts, null, {agg});
    const t1 = performance.now();
    ds.shade(a, {how: 'eq_hist'});
    const sm = performance.now() - t1;
    if (r === 0) first_ms = a.timings.aggregate_ms;
    else { agg_ms.push(a.timings.aggregate_ms); shade_ms.push(sm); }
  }
  // One-shot call including the transfer of x/y/values to the device each time.
  const t2 = performance.now();
  await new ds.Canvas({width: 600, height: 600, xRange: [-4, 4], yRange: [-4, 4], backend})
    .points(x, y, {agg, values: agg === 'count' ? null : v});
  const oneshot_ms = performance.now() - t2;
  pts.destroy();
  const med = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1];
  return {upload_ms, first_ms, agg_ms: med(agg_ms), shade_ms: med(shade_ms), oneshot_ms};
}"""


def main():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    rows = []
    with sync_playwright() as p:
        b = p.chromium.launch(args=GPU_ARGS)
        pg = b.new_page()
        pg.goto(base + "/blank.html")
        pg.evaluate(f"async () => {{ window.ds = await import('{base}/src/datashader.js'); }}")
        print(json.dumps(pg.evaluate("() => ds.gpuInfo()")))
        for n in SIZES:
            assert n <= 5_000_000
            for agg in AGGS:
                for backend in ("cpu", "webgpu"):
                    r = pg.evaluate(JS, dict(n=n, backend=backend, agg=agg, repeats=REPEATS))
                    r.update(n=n, agg=agg, backend=backend)
                    rows.append(r)
                    print(
                        json.dumps(
                            {k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}
                        )
                    )
        b.close()
    srv.shutdown()
    Path(__file__).with_name("bench_results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
