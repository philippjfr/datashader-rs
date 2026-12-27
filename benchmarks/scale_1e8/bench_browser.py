"""datashader.js in headless Chromium on the real GPU, up to 1e8 points.

Run from the repository root, under the browser lock, after scripts/check-mem.sh 24 and with
LOCK-gpu held, with crates/datashader-wasm/pkg built:

    scripts/browser-lock.sh scripts/to.sh 3600 pixi run --frozen -e js python \\
        benchmarks/scale_1e8/bench_browser.py [--sizes 1e7 5e7 1e8] [--backends webgpu wasm cpu]

For each backend and point count a fresh page fetches the f32 columns from ~/scratch/bench-1e8
and runs: a one-shot ds.upload, then count, mean and count_cat on both canvases (median of 5
after a warm-up) plus CPU shading of the result, then a chunked upload (first chunk with
`capacity`, the rest through Points.write). Every stage that fails records its error, so the
output shows where each path stops. Results go to results/browser.json next to the data.
"""

import argparse
import http.server
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests"))
from browser_utils import GPU_ARGS  # noqa: E402

JS_ROOT = REPO / "js" / "datashader-js"
WASM_PKG = REPO / "crates" / "datashader-wasm" / "pkg"
DATA = Path(os.path.expanduser(os.environ.get("BENCH_DATA", "~/scratch/bench-1e8")))
CANVASES = [(800, 600), (1600, 1200)]
AGGS = ["count", "mean", "count_cat"]
CHUNK = 10_000_000

PAGE = (
    b"<!doctype html><html><head><script type='importmap'>"
    b'{"imports": {"@holoviz/datashader-wasm": "/_wasm/datashader_wasm.js",'
    b' "@holoviz/datashader-wasm/inline": "/_wasm/datashader_wasm_inline.js"}}'
    b"</script></head><body></body></html>"
)


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(JS_ROOT), **kwargs)

    def translate_path(self, path):
        path = path.split("?")[0]
        if path.startswith("/_wasm/"):
            return str(WASM_PKG / path.removeprefix("/_wasm/"))
        if path.startswith("/_data/"):
            return str(DATA / Path(path).name)
        return super().translate_path(path)

    def do_GET(self):
        if self.path.split("?")[0] == "/blank.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(PAGE)
        else:
            super().do_GET()

    def log_message(self, *args):
        pass


LOAD_JS = """async ({n}) => {
  window.ds = await import('/src/datashader.js');
  await import('/src/wasm.js');
  const col = async (name, Ctor) => {
    const buf = await (await fetch(`/_data/${name}.npy`)).arrayBuffer();
    const hlen = new DataView(buf).getUint16(8, true);
    const rows = (buf.byteLength - 10 - hlen) / Ctor.BYTES_PER_ELEMENT;
    const data = new Ctor(buf, 10 + hlen, Math.min(n, rows));
    if (n <= rows) return data;
    // Past the file's rows (the --sizes probe above 1e8) the columns repeat.
    const out = new Ctor(n);
    for (let at = 0; at < n; at += rows) out.set(data.subarray(0, Math.min(rows, n - at)), at);
    return out;
  };
  const t0 = performance.now();
  window.cols = {x: await col('x_f32', Float32Array), y: await col('y_f32', Float32Array),
                 v: await col('v_f32', Float32Array), c: await col('cat_u8', Uint8Array)};
  return {fetch_ms: performance.now() - t0, info: await ds.gpuInfo().catch(e => String(e))};
}"""

RUN_JS = """async ({backend, canvases, aggs, chunk}) => {
  const {x, y, v, c} = window.cols;
  const n = x.length;
  const med = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1];
  const err = (e) => `${e?.name ?? 'Error'}: ${e?.message ?? e}`;
  const rows = [];
  let pts = null;
  let t0 = performance.now();
  try {
    pts = await ds.upload(x, y, v, {backend, categories: c, ncat: 10});
    rows.push({stage: 'upload', ms: performance.now() - t0});
  } catch (e) {
    rows.push({stage: 'upload', error: err(e)});
  }
  if (pts) {
    for (const [w, h] of canvases) for (const agg of aggs) {
      const cv = new ds.Canvas({width: w, height: h, xRange: [-8, 8], yRange: [-8, 8]});
      try {
        let a = await cv.points(pts, null, {agg});
        const t = [];
        for (let r = 0; r < 5; r++) {
          const s = performance.now();
          a = await cv.points(pts, null, {agg});
          t.push(performance.now() - s);
        }
        const st = [];
        for (let r = 0; r < 3; r++) {
          const s = performance.now();
          ds.shade(a, agg === 'count_cat' ? {} : {cmap: 'fire', how: 'eq_hist'});
          st.push(performance.now() - s);
        }
        rows.push({stage: agg, canvas: `${w}x${h}`, ms: med(t), shade_ms: med(st)});
      } catch (e) {
        rows.push({stage: agg, canvas: `${w}x${h}`, error: err(e)});
      }
    }
    pts.destroy();
    pts = null;
  }
  // Chunked: the first chunk sets the origin and reserves every row, the rest are written in.
  t0 = performance.now();
  try {
    const k = Math.min(chunk, n);
    pts = await ds.upload(x.subarray(0, k), y.subarray(0, k), v.subarray(0, k),
                          {backend, categories: c.subarray(0, k), ncat: 10, capacity: n});
    for (let s = k; s < n; s += chunk) {
      const e = Math.min(s + chunk, n);
      pts.write(s, x.subarray(s, e), y.subarray(s, e), v.subarray(s, e), c.subarray(s, e));
    }
    const cv = new ds.Canvas({width: 800, height: 600, xRange: [-8, 8], yRange: [-8, 8]});
    const a = await cv.points(pts, null, {agg: 'count'});
    let total = 0;
    for (const q of a.data) total += q;
    rows.push({stage: 'chunked upload + count 800x600', ms: performance.now() - t0, total});
  } catch (e) {
    rows.push({stage: 'chunked upload + count 800x600', error: err(e)});
  }
  pts?.destroy();
  return rows;
}"""


def chromium_rss_mb():
    """Peak RSS (VmHWM) per Chromium process type among the descendants of this process.

    Each page gets a fresh renderer, so its peak is that run's; the GPU process is shared, so
    its peak only grows over the run."""
    children = {}
    try:
        proc_entries = os.listdir("/proc")
    except OSError:
        return {}
    for pid in filter(str.isdigit, proc_entries):
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            ppid = int(stat[stat.rindex(")") + 2 :].split()[1])
            children.setdefault(ppid, []).append(int(pid))
        except (OSError, ValueError):
            pass
    peaks, todo = {}, list(children.get(os.getpid(), []))
    while todo:
        pid = todo.pop()
        todo += children.get(pid, [])
        try:
            # Chromium rewrites its argv into one space-separated string.
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
            if b"chrom" not in cmd.split(b" ", 1)[0]:
                continue
            m = re.search(rb"--type=([\w-]+)", cmd)
            kind = m.group(1).decode() if m else "browser"
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    mb = int(line.split()[1]) / 1024
                    peaks[kind] = max(peaks.get(kind, 0), mb)
        except OSError:
            pass
    return {k: round(v) for k, v in peaks.items()}


def gpu_used_mb():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if out.returncode != 0:
        return None
    parts = out.stdout.split()
    if not parts:
        return None
    try:
        val = float(parts[0])
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=float, nargs="+", default=[1e7, 2.5e7, 5e7, 1e8])
    p.add_argument("--backends", nargs="+", default=["webgpu", "wasm", "cpu"])
    args = p.parse_args()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    results = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=GPU_ARGS)
        version = browser.version
        print(f"Chromium {version}")
        for backend in args.backends:
            for size in args.sizes:
                n = int(size)
                row = {"backend": backend, "n": n}
                page = browser.new_page()
                page.set_default_timeout(1_200_000)
                try:
                    page.goto(f"{base}/blank.html")
                    loaded = page.evaluate(LOAD_JS, {"n": n})
                    row.update(fetch_ms=loaded["fetch_ms"], gpu_info=loaded["info"])
                    gpu0 = gpu_used_mb()
                    t = time.perf_counter()
                    row["rows"] = page.evaluate(
                        RUN_JS,
                        {
                            "backend": backend,
                            "canvases": CANVASES,
                            "aggs": AGGS,
                            "chunk": CHUNK,
                        },
                    )
                    row["wall_s"] = time.perf_counter() - t
                    row["chromium_peak_rss_mb"] = chromium_rss_mb()
                    row["gpu_used_mb_before_run"] = gpu0
                except PlaywrightError as e:
                    row["error"] = str(e).splitlines()[0]
                print(json.dumps(row, allow_nan=False), flush=True)
                results.append(row)
                try:
                    page.close()
                except PlaywrightError:
                    pass
        browser.close()
    srv.shutdown()
    out = DATA / "results" / "browser.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"chromium": version, "results": results}, indent=1, allow_nan=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
