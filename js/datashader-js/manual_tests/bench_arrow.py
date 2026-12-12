"""Arrow IPC input in headless Chromium: readArrow, then uploadArrow on each backend against
upload of the same columns as Float64Array copies (what a caller without Arrow passes).

Reads the IPC stream written by crates/datashader-py/manual_tests/bench_arrow.py --generate
(float32 x, y, v and a dictionary column) and checks its sha256 first. Median of 5. Run
through the browser lock, exclusively for runs above 1e6 points:

    scripts/browser-lock.sh --exclusive scripts/to.sh 600 pixi run -e js python \\
        js/datashader-js/manual_tests/bench_arrow.py ~/scratch/arrow-5e6.arrows
"""

import hashlib
import http.server
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
from playwright.sync_api import sync_playwright  # noqa: E402

from browser_utils import JsHandler, gpu_args  # noqa: E402

JS = """async ({reps}) => {
  await import(new URL('/src/wasm.js', location.href).href);
  const buf = await (await fetch('/_data/bench.arrows')).arrayBuffer();
  const med = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1];
  const time = async (fn) => {
    const ts = [];
    for (let r = 0; r < reps; r++) {
      const t = performance.now();
      await fn();
      ts.push(performance.now() - t);
    }
    return med(ts);
  };
  const out = {rows: 0, mb: buf.byteLength / 2 ** 20};
  out.read_ms = await time(() => ds.readArrow(buf));
  const table = ds.readArrow(buf);
  out.rows = table.numRows;
  out.columns_ms = await time(() => {
    const t = ds.readArrow(buf);
    for (const c of ['x', 'y', 'v']) t.column(c);
    t.codes('cat');
  });
  const x = Float64Array.from(table.column('x')), y = Float64Array.from(table.column('y'));
  const v = Float64Array.from(table.column('v')), c = Int32Array.from(table.codes('cat'));
  out.backends = {};
  for (const backend of ['cpu', 'wasm', 'webgpu']) {
    const arrow = await time(async () => {
      const p = await ds.uploadArrow(buf, {x: 'x', y: 'y', values: 'v', categories: 'cat', backend});
      p.destroy();
    });
    const f64 = await time(async () => {
      const p = await ds.upload(x, y, v, {backend, categories: c, ncat: 20});
      p.destroy();
    });
    out.backends[backend] = {upload_arrow_ms: arrow, upload_float64_ms: f64};
  }
  return out;
}"""


def main():
    path = Path(sys.argv[1]).expanduser()
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != Path(f"{path}.sha256").read_text().strip():
        raise SystemExit(f"{path} does not match its sha256")

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), JsHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    with sync_playwright() as p:
        browser = p.chromium.launch(args=gpu_args())
        page = browser.new_page()
        page.route("**/_data/bench.arrows", lambda r: r.fulfill(body=data))
        page.goto(f"{base}/blank.html")
        page.evaluate(f"async () => {{ window.ds = await import('{base}/src/datashader.js'); }}")
        res = page.evaluate(JS, {"reps": 5})
        browser.close()
    srv.shutdown()
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
