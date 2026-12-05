"""WebGPU sum/mean benchmark under contention (800x600, at most 5e6 points, one browser).

Two layouts: five Gaussian blobs, and every point in one cell (the worst case for atomics).
Reports the median aggregate time with the result left on the device (`keepOnGpu`) and with
readback, next to count as the floor, plus how far the sum of all cells is from the float64
sum of the values.
"""

import http.server
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from playwright.sync_api import sync_playwright  # noqa: E402

from conftest import GPU_ARGS, _Handler  # noqa: E402

SIZES = [1_000_000, 5_000_000]
LAYOUTS = ["blobs", "one_cell"]
AGGS = ["count", "sum", "mean"]
REPEATS = 7

JS = """async ({n, layout, agg, repeats}) => {
  const x = new Float64Array(n), y = new Float64Array(n), v = new Float64Array(n);
  let s = 12345;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let i = 0; i < n; i++) {
    if (layout === 'one_cell') {
      x[i] = 0.5 + 1e-4 * rnd(); y[i] = 0.5 + 1e-4 * rnd();
    } else {
      const b = i % 5, u = Math.sqrt(-2 * Math.log(rnd() + 1e-12)), t = 2 * Math.PI * rnd();
      x[i] = 0.2 * b - 0.4 + 0.05 * u * Math.cos(t); y[i] = 0.1 * b - 0.2 + 0.05 * u * Math.sin(t);
    }
    v[i] = 1 + rnd();
  }
  let total = 0;
  for (let i = 0; i < n; i++) total += v[i];
  const pts = await ds.upload(x, y, agg === 'count' ? null : v, {backend: 'webgpu'});
  const cv = new ds.Canvas({width: 800, height: 600, xRange: [-1, 1], yRange: [-1, 1], backend: 'webgpu'});
  const gpu_ms = [], read_ms = [];
  let res = null;
  for (let r = 0; r < repeats + 1; r++) {
    const a = await cv.points(pts, null, {agg, keepOnGpu: true});
    if (r > 0) gpu_ms.push(a.timings.aggregate_ms);
    a.destroy();
    const t0 = performance.now();
    res = await cv.points(pts, null, {agg});
    if (r > 0) read_ms.push(performance.now() - t0);
  }
  pts.destroy();
  let got = 0;
  if (agg === 'sum') for (const c of res.data) { if (c === c) got += c; }
  const med = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1];
  return {gpu_ms: med(gpu_ms), read_ms: med(read_ms), dropped: res.dropped,
          sum_rel_err: agg === 'sum' ? Math.abs(got - total) / total : null};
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
            for layout in LAYOUTS:
                for agg in AGGS:
                    r = pg.evaluate(JS, dict(n=n, layout=layout, agg=agg, repeats=REPEATS))
                    r.update(n=n, layout=layout, agg=agg)
                    rows.append(r)
                    print(
                        json.dumps(
                            {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}
                        )
                    )
        b.close()
    srv.shutdown()
    out = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("bench_sum_results.json")
    Path(out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
