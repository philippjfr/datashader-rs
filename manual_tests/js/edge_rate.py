"""Count pixel-edge mismatches of CPU and WebGPU backends against datashader (1e6 points)."""

import sys
from pathlib import Path

import datashader as ds
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from playwright.sync_api import sync_playwright

from browser_utils import GPU_ARGS, js_static_server, open_ds_page

N, W = 1_000_000, 600
rng = np.random.default_rng(0)
x, y = rng.uniform(0, 1, N), rng.uniform(0, 1, N)
ref = (
    ds.Canvas(W, W, x_range=(0, 1), y_range=(0, 1)).points(pd.DataFrame({"x": x, "y": y}), "x", "y", ds.count()).values
)

base, srv = js_static_server()
with sync_playwright() as p:
    b = p.chromium.launch(args=GPU_ARGS)
    pg = open_ds_page(b, base)
    pg.evaluate(
        "(a) => { window.x = new Float64Array(a[0]); window.y = new Float64Array(a[1]); }",
        [x.tolist(), y.tolist()],
    )
    for backend in ("cpu", "webgpu"):
        out = pg.evaluate(
            """async ([backend, w]) => {
              const c = new ds.Canvas({width: w, height: w, xRange: [0, 1], yRange: [0, 1], backend});
              const a = await c.points(window.x, window.y, {agg: 'count'});
              return Array.from(a.data);
            }""",
            [backend, W],
        )
        d = np.abs(np.array(out).reshape(W, W) - ref).sum()
        print(f"{backend}: {int(d)} count units differ of {N} points ({d / N:.1e})")
    b.close()
srv.shutdown()
