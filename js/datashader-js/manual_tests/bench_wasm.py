"""WASM vs JS CPU backend in headless Chromium: upload and resident re-aggregate.

Run under the browser lock after `scripts/check-mem.sh 8`:
`scripts/browser-lock.sh ./to.sh 900 pixi run -e panel python
js/datashader-js/manual_tests/bench_wasm.py`. A fresh page per point count releases
memory; results go to bench_wasm_results.json. WebGPU numbers are left to bench.py.
"""

import http.server
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from playwright.sync_api import sync_playwright  # noqa: E402

from conftest import GPU_ARGS, _Handler  # noqa: E402

SIZES = [100_000, 1_000_000, 5_000_000]
CANVASES = [(600, 600), (1600, 1000)]
AGGS = ["count", "sum", "mean", "max", "count_cat"]
REPS = 7

JS = """async ({n, canvases, aggs, reps}) => {
  await import(new URL('/src/wasm.js', location.href).href);
  const med = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1];
  let s = 12345;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
  const x = new Float64Array(n), y = new Float64Array(n), v = new Float64Array(n);
  const c = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const k = i % 5;
    x[i] = k + gauss() * 0.5; y[i] = (k % 3) + gauss() * 0.5; v[i] = gauss(); c[i] = k;
  }
  const rows = [];
  const pts = {};
  for (const backend of ['cpu', 'wasm']) {
    const t0 = performance.now();
    pts[backend] = await ds.upload(x, y, v, {backend, categories: c, ncat: 5});
    rows.push({n, backend, agg: 'upload', ms: performance.now() - t0});
  }
  for (const [w, h] of canvases) for (const agg of aggs) for (const backend of ['cpu', 'wasm']) {
    const cv = new ds.Canvas({width: w, height: h, xRange: [-2, 6], yRange: [-2, 4]});
    await cv.points(pts[backend], null, {agg});
    const t = [];
    for (let r = 0; r < reps; r++) {
      const t0 = performance.now();
      await cv.points(pts[backend], null, {agg});
      t.push(performance.now() - t0);
    }
    rows.push({n, backend, agg, canvas: `${w}x${h}`, ms: med(t)});
  }
  for (const p of Object.values(pts)) p.destroy();
  return rows;
}"""


def main():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    rows = []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=GPU_ARGS)
        version = browser.version
        for n in SIZES:
            page = browser.new_page()
            page.goto(f"{base}/blank.html")
            page.evaluate(
                f"async () => {{ window.ds = await import('{base}/src/datashader.js'); }}"
            )
            rows += page.evaluate(JS, dict(n=n, canvases=CANVASES, aggs=AGGS, reps=REPS))
            page.close()
        browser.close()
    srv.shutdown()
    out = Path(__file__).with_name("bench_wasm_results.json")
    out.write_text(json.dumps({"chromium": version, "rows": rows}, indent=1))
    key = {(r["n"], r["agg"], r.get("canvas"), r["backend"]): r["ms"] for r in rows}
    print(f"Chromium {version}, median of {REPS}")
    print(f"{'points':>9} {'canvas':>9} {'agg':>10} {'cpu ms':>8} {'wasm ms':>8} {'cpu/wasm':>9}")
    for n in SIZES:
        for canvas in [None] + [f"{w}x{h}" for w, h in CANVASES]:
            for agg in ["upload"] if canvas is None else AGGS:
                cpu, wasm = key[(n, agg, canvas, "cpu")], key[(n, agg, canvas, "wasm")]
                print(
                    f"{n:>9} {canvas or '-':>9} {agg:>10} {cpu:8.1f} {wasm:8.1f} {cpu / wasm:9.2f}"
                )


if __name__ == "__main__":
    main()
