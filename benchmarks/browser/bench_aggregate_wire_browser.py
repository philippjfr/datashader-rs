"""Decode time of encoded aggregates in headless Chromium (both main thread and decode Worker).

Reads the .dsag samples written by benchmarks/cpu/bench_server.py --out DIR and times
decodeAggregate(..., {worker: false}) and decodeAggregate(..., {worker: true}) for deflate
and zstd frames. Best of 5 after one warmup decode.

    scripts/browser-lock.sh --exclusive scripts/to.sh 600 pixi run -e js python \\
        benchmarks/browser/bench_aggregate_wire_browser.py DIR
"""

import argparse
import sys
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from playwright.sync_api import sync_playwright

from browser_utils import gpu_args, js_static_server, open_ds_page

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

    base, srv = js_static_server()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=gpu_args())
            page = open_ds_page(browser, base)
            page.route(
                "**/_samples/*",
                lambda r: r.fulfill(path=sample_dir / Path(urlsplit(r.request.url).path).name),
            )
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
