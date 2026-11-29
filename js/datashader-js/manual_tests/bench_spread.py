"""Added per-frame cost of spread and dynspread on top of a count eq_hist frame.

Inputs capped at 5e6 points; one browser, a fresh page per point count. Frame = aggregate +
shade + spread + present, ending with `await queue.onSubmittedWorkDone()`. GPU frames keep the
aggregate on the device; CPU frames are the typed-array backend with CPU shade and spread.
Datashader's own tf.spread / tf.dynspread time on the same shaded image is measured in Python.
"""

import http.server
import json
import sys
import threading
import time
from pathlib import Path

import datashader.transfer_functions as tf
import numpy as np
import psutil
import xarray as xr
from datashader.transfer_functions import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from playwright.sync_api import sync_playwright  # noqa: E402

from conftest import GPU_ARGS, _Handler  # noqa: E402

SIZES = [1_000_000, 5_000_000]
CANVASES = [(600, 600), (1600, 1000)]
VARIANTS = [
    ("none", None),
    ("spread px1", {"mode": "spread", "px": 1}),
    ("spread px2", {"mode": "spread", "px": 2}),
    ("spread px3", {"mode": "spread", "px": 3}),
    ("spread px5", {"mode": "spread", "px": 5}),
    ("dynspread max3", {"mode": "dynspread", "maxPx": 3}),
]
FRAMES = 12

JS = """async ({n, canvases, variants, frames}) => {
  const x = new Float32Array(n), y = new Float32Array(n);
  let s = 12345;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let i = 0; i < n; i++) {
    const u = Math.sqrt(-2 * Math.log(rnd() + 1e-12)), t = 2 * Math.PI * rnd();
    x[i] = u * Math.cos(t); y[i] = u * Math.sin(t);
  }
  const ctx = await ds.gpuContextForTests();
  const pts = await ds.upload(x, y, null, {backend: 'webgpu'});
  const cpts = await ds.upload(x, y, null, {backend: 'cpu'});
  const cGpu = document.createElement('canvas'), c2d = document.createElement('canvas');
  document.body.append(cGpu, c2d);
  const med = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1];
  const rows = [];
  for (const [w, h] of canvases) {
    c2d.width = w; c2d.height = h;
    const cv = new ds.Canvas({width: w, height: h, xRange: [-4, 4], yRange: [-4, 4], backend: 'webgpu'});
    const ccv = new ds.Canvas({width: w, height: h, xRange: [-4, 4], yRange: [-4, 4], backend: 'cpu'});
    for (const [name, spread] of variants) {
      const g = [], c = [];
      for (let f = -2; f < frames; f++) {
        const k = 1 - 0.02 * Math.max(f, 0);
        cv.xRange = [-4 * k, 4 * k]; cv.yRange = [-4 * k, 4 * k];
        const t0 = performance.now();
        const a = await cv.points(pts, null, {agg: 'count', keepOnGpu: true});
        await ds.shadeToCanvas(a, cGpu, {how: 'eq_hist', spread});
        const t1 = performance.now();
        a.destroy();
        if (f >= 0) g.push(t1 - t0);
      }
      for (let f = -1; f < Math.max(3, frames >> 2); f++) {
        const k = 1 - 0.02 * Math.max(f, 0);
        ccv.xRange = [-4 * k, 4 * k]; ccv.yRange = [-4 * k, 4 * k];
        const t0 = performance.now();
        const a = await ccv.points(cpts, null, {agg: 'count'});
        c2d.getContext('2d').putImageData(ds.shade(a, {how: 'eq_hist', spread}), 0, 0);
        const t1 = performance.now();
        if (f >= 0) c.push(t1 - t0);
      }
      rows.push({n, w, h, variant: name, gpu_frame: med(g), cpu_frame: med(c)});
    }
  }
  pts.destroy(); cpts.destroy();
  return rows;
}"""


def datashader_times():
    """tf.spread / tf.dynspread wall time on a shaded 600x600 and 1600x1000 gaussian image."""
    rng = np.random.default_rng(0)
    out = {}
    for w, h in [(600, 600), (1600, 1000)]:
        agg = np.zeros((h, w), np.uint32)
        xs = np.clip(rng.normal(w / 2, w / 8, 1_000_000).astype(int), 0, w - 1)
        ys = np.clip(rng.normal(h / 2, h / 8, 1_000_000).astype(int), 0, h - 1)
        np.add.at(agg, (ys, xs), 1)
        da = xr.DataArray(agg, dims=["y", "x"], coords={"y": np.arange(h), "x": np.arange(w)})
        img = tf.shade(da, how="eq_hist")
        assert isinstance(img, Image)
        for name, fn in [
            ("spread px1", lambda img=img: tf.spread(img, px=1)),
            ("spread px2", lambda img=img: tf.spread(img, px=2)),
            ("spread px3", lambda img=img: tf.spread(img, px=3)),
            ("spread px5", lambda img=img: tf.spread(img, px=5)),
            ("dynspread max3", lambda img=img: tf.dynspread(img, max_px=3)),
        ]:
            fn()  # warm the numba kernels
            t = []
            for _ in range(5):
                t0 = time.perf_counter()
                fn()
                t.append((time.perf_counter() - t0) * 1000)
            out[(w, h, name)] = float(np.median(t))
    return out


def main():
    vm = psutil.virtual_memory()
    assert (vm.free + vm.inactive) / 2**30 > 8
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    rows = []
    with sync_playwright() as p:
        b = p.chromium.launch(args=GPU_ARGS)
        for n in SIZES:
            assert n <= 5_000_000
            pg = b.new_page()
            pg.goto(base + "/blank.html")
            pg.evaluate(f"async () => {{ window.ds = await import('{base}/src/datashader.js'); }}")
            out = pg.evaluate(
                JS,
                dict(
                    n=n,
                    canvases=CANVASES,
                    frames=FRAMES,
                    variants=[[name, spread] for name, spread in VARIANTS],
                ),
            )
            rows += out
            for r in out:
                print(
                    json.dumps(
                        {k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()}
                    ),
                    flush=True,
                )
            pg.close()
        b.close()
    srv.shutdown()
    dt = datashader_times()
    for r in rows:
        r["datashader_ms"] = dt.get((r["w"], r["h"], r["variant"]))
    Path(__file__).with_name("bench_spread_results.json").write_text(json.dumps(rows, indent=1))
    for k, v in dt.items():
        print("datashader", k, round(v, 1), "ms")


if __name__ == "__main__":
    main()
