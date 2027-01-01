"""Moving-window re-aggregation: a 3-day window stepped a day at a time over 30 days of events.

Each backend holds the points and their int64 millisecond times resident and re-aggregates a
800x600 count for every window; the median over the windows is reported next to the same
aggregate without a window. Backends: datashader_rs on the CPU (``AggregationService`` with
``time=``, as a Bokeh server answers ``time_window`` requests), datashader_rs.gpu (native
wgpu/Metal ``Points`` with times), and datashader-js in headless Chromium on 'wasm' and
'webgpu' (``Canvas.points({timeWindow})``). Times are in random order unless ``--sorted``.

Run ``scripts/check-mem.sh 8`` first; browser runs go through the exclusive lock:

    scripts/browser-lock.sh --exclusive scripts/to.sh 1800 pixi run python \\
        benchmarks/time_windows.py --n 1e7

``--n 1e8`` needs about 6 GB for the Python backends and is meant for machines with room for it;
``--skip-browser`` leaves out Chromium, whose tab holds the columns twice.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DAY = 86_400_000
T0 = 1_700_000_000_000
WIDTH, HEIGHT = 800, 600
X_RANGE, Y_RANGE = (-4.0, 4.0), (-3.0, 3.0)
WINDOWS = [(T0 + k * DAY, T0 + (k + 3) * DAY) for k in range(0, 27)]


def events(n, sorted_times=False, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1.2, n)
    y = rng.normal(0, 0.9, n)
    t = T0 + np.floor(rng.random(n) * 30 * DAY).astype(np.int64)
    if sorted_times:
        t.sort()
    return x, y, t


def median_ms(fn, reps):
    out = []
    for i in range(reps):
        t0 = time.perf_counter()
        fn(i)
        out.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(out)


def bench_cpu(x, y, t):
    from datashader_rs import AggregationService

    svc = AggregationService(x, y, time=t, time_unit="ms")
    base = {"x_range": X_RANGE, "y_range": Y_RANGE, "width": WIDTH, "height": HEIGHT, "agg": "count"}
    svc.aggregate(base)
    full = median_ms(lambda i: svc.aggregate(base), 7)
    window = median_ms(lambda i: svc.aggregate({**base, "time_window": WINDOWS[i % len(WINDOWS)]}), len(WINDOWS))
    select = median_ms(lambda i: svc.time.select(*WINDOWS[i % len(WINDOWS)], unit="ms"), len(WINDOWS))
    return {"backend": "cpu (datashader_rs)", "full_ms": full, "window_ms": window, "select_ms": select}


def bench_gpu(x, y, t):
    try:
        from datashader_rs import gpu
    except ImportError:
        return None
    pts = gpu.Points(x, y, times=t, time_unit="ms")
    args = (X_RANGE, Y_RANGE, WIDTH, HEIGHT, "count")
    pts.aggregate(*args)
    full = median_ms(lambda i: pts.aggregate(*args), 7)
    window = median_ms(lambda i: pts.aggregate(*args, time_window=WINDOWS[i % len(WINDOWS)]), len(WINDOWS))
    return {"backend": "gpu (datashader_rs.gpu)", "full_ms": full, "window_ms": window}


BROWSER_JS = """async ({n, sorted, windows, width, height, xRange, yRange, t0, day}) => {
  await import(new URL('/src/wasm.js', location.href).href);
  const x = new Float64Array(n), y = new Float64Array(n), t = new BigInt64Array(n);
  let s = 12345;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let i = 0; i < n; i++) {
    const u = Math.sqrt(-2 * Math.log(rnd() + 1e-12)), a = 2 * Math.PI * rnd();
    x[i] = u * Math.cos(a) * 1.2; y[i] = u * Math.sin(a) * 0.9;
    t[i] = BigInt(t0 + Math.floor(rnd() * 30 * day));
  }
  if (sorted) t.sort();
  const med = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1];
  const rows = [];
  for (const backend of ['wasm', 'webgpu']) {
    const tu = performance.now();
    const pts = await ds.upload(x, y, null, {backend, times: t, timeUnit: 'ms'});
    const upload_ms = performance.now() - tu;
    const cv = new ds.Canvas({width, height, xRange, yRange, backend});
    await cv.points(pts, null, {});
    const full = [], win = [], sel = [];
    for (let r = 0; r < 7; r++) {
      const a = performance.now(); await cv.points(pts, null, {}); full.push(performance.now() - a);
    }
    for (const w of windows) {
      const a = performance.now(); await cv.points(pts, null, {timeWindow: w}); win.push(performance.now() - a);
      const b = performance.now(); await pts.selectTime(w); sel.push(performance.now() - b);
    }
    rows.push({backend: `${backend} (datashader-js)`, upload_ms, full_ms: med(full), window_ms: med(win), select_ms: med(sel)});
    pts.destroy();
  }
  return rows;
}"""


def bench_browser(n, sorted_times):
    sys.path.insert(0, str(REPO / "tests"))
    from playwright.sync_api import sync_playwright

    from browser_utils import GPU_ARGS, js_static_server, open_ds_page

    base, srv = js_static_server()
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=GPU_ARGS)
            page = open_ds_page(b, base)
            args = {
                "n": n,
                "sorted": sorted_times,
                "windows": [list(w) for w in WINDOWS],
                "width": WIDTH,
                "height": HEIGHT,
                "xRange": list(X_RANGE),
                "yRange": list(Y_RANGE),
                "t0": T0,
                "day": DAY,
            }
            page.set_default_timeout(1_800_000)
            rows = page.evaluate(BROWSER_JS, args)
            b.close()
    finally:
        srv.shutdown()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", nargs="+", default=["1e7"], help="row counts (default 1e7)")
    ap.add_argument("--sorted", action="store_true", help="time-sorted rows (binary-searched windows)")
    ap.add_argument("--skip-browser", action="store_true")
    ap.add_argument("--out", default=None, help="write the rows as JSON here")
    opts = ap.parse_args()
    rows = []
    for n in (int(float(s)) for s in opts.n):
        x, y, t = events(n, opts.sorted)
        found = [bench_cpu(x, y, t), bench_gpu(x, y, t)]
        del x, y, t
        if not opts.skip_browser:
            found += bench_browser(n, opts.sorted)
        for r in found:
            if r is None:
                continue
            r.update(n=n, sorted=opts.sorted)
            rows.append(r)
            sel = f", select {r['select_ms']:.1f} ms" if "select_ms" in r else ""
            print(
                f"n={n:.0e} {r['backend']}: window {r['window_ms']:.1f} ms, full {r['full_ms']:.1f} ms{sel}", flush=True
            )
    if opts.out:
        Path(opts.out).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
