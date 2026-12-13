"""Decode time of encoded aggregates in headless Chromium (both main thread and decode Worker).

Reads the .dsag samples written by benchmarks/cpu/bench_server.py --out DIR and times
decodeAggregate(..., {worker: false}) and decodeAggregate(..., {worker: true}) for deflate
and zstd frames. Best of 5 after one warmup decode.

    scripts/browser-lock.sh --exclusive scripts/to.sh 600 pixi run -e js python \\
        benchmarks/browser/bench_aggregate_wire_browser.py DIR
"""

import argparse
import http.server
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from playwright.sync_api import sync_playwright  # noqa: E402

from browser_utils import JsHandler, gpu_args  # noqa: E402

JS = """async ({files, reps}) => {
  await import(new URL('/src/wasm.js', location.href).href);
  await ds.wasmModule();
  const results = [];
  for (const name of files) {
    const buf = await (await fetch('/_samples/' + name)).arrayBuffer();
    const header = ds.readAggregateHeader(buf);
    // Warm up both paths once (including WASM instantiation inside the Worker on the first zstd frame).
    await ds.decodeAggregate(buf, {worker: false});
    await ds.decodeAggregate(buf, {worker: true});
    const best = async (worker) => {
      let lo = Infinity;
      for (let i = 0; i < reps; i++) {
        const t = performance.now();
        await ds.decodeAggregate(buf, {worker});
        lo = Math.min(lo, performance.now() - t);
      }
      return lo;
    };
    const main_ms = await best(false);
    const worker_ms = await best(true);
    results.push({name, codec: header.codec, bytes: buf.byteLength, main_ms, worker_ms});
  }
  return results;
}"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    p.add_argument("--repeat", type=int, default=5)
    args = p.parse_args()
    sample_dir = args.dir.resolve()
    files = sorted(f.name for f in sample_dir.glob("*.dsag"))
    if not files:
        raise SystemExit(f"no .dsag files in {sample_dir}")

    class Handler(JsHandler):
        def do_GET(self):
            if self.path.startswith("/_samples/"):
                target = sample_dir / Path(self.path[len("/_samples/") :]).name
                if target.is_file():
                    data = target.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            super().do_GET()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=gpu_args())
            page = browser.new_page()
            page.goto(f"{base}/blank.html")
            page.evaluate(f"async () => {{ window.ds = await import('{base}/src/datashader.js'); }}")
            rows = page.evaluate(JS, {"files": files, "reps": args.repeat})
            browser.close()
    finally:
        srv.shutdown()
        srv.server_close()

    print("file,codec,bytes,main_ms,worker_ms")
    for r in rows:
        print(f"{r['name']},{r['codec']},{r['bytes']},{r['main_ms']:.2f},{r['worker_ms']:.2f}")


if __name__ == "__main__":
    main()
