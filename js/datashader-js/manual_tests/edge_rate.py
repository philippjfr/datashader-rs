"""Count pixel-edge mismatches of CPU and WebGPU backends against datashader (1e6 points)."""

import sys
from pathlib import Path

import datashader as ds
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
import http.server  # noqa: E402
import threading  # noqa: E402

from playwright.sync_api import sync_playwright  # noqa: E402

from conftest import GPU_ARGS, _Handler  # noqa: E402

N, W = 1_000_000, 600
rng = np.random.default_rng(0)
x, y = rng.uniform(0, 1, N), rng.uniform(0, 1, N)
ref = (
    ds.Canvas(W, W, x_range=(0, 1), y_range=(0, 1))
    .points(pd.DataFrame({"x": x, "y": y}), "x", "y", ds.count())
    .values
)

srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}"
with sync_playwright() as p:
    b = p.chromium.launch(args=GPU_ARGS)
    pg = b.new_page()
    pg.goto(base + "/blank.html")
    pg.evaluate(f"async () => {{ window.ds = await import('{base}/src/datashader.js'); }}")
    pg.evaluate(
        "(a) => { window.x = new Float64Array(a[0]); window.y = new Float64Array(a[1]); }",
        [x.tolist(), y.tolist()],
    )
    for backend in ("cpu", "webgpu"):
        out = pg.evaluate(
            """async (backend) => {
              const c = new ds.Canvas({width: 600, height: 600, xRange: [0, 1], yRange: [0, 1], backend});
              const a = await c.points(window.x, window.y, {agg: 'count'});
              return Array.from(a.data);
            }""",
            backend,
        )
        d = np.abs(np.array(out).reshape(W, W) - ref).sum()
        print(f"{backend}: {int(d)} count units differ of {N} points ({d / N:.1e})")
    b.close()
srv.shutdown()
