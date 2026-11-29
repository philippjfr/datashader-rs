import http.server
import sys
import threading

sys.path.insert(0, "tests")
sys.path.insert(0, ".")
from pathlib import Path

import conftest
import datashader as ds
import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright

from demo import make_data

x, y = make_data(1_000_000)
W, H = 743, 573
XR, YR = (-4, 4), (-3, 4)
Path("manual_tests/_x.bin").write_bytes(np.concatenate([x, y]).tobytes())
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), conftest._Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(args=conftest.GPU_ARGS)
    pg = b.new_page()
    pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/manual_tests/bench.html")
    pg.wait_for_function("window.ready === true")
    res = {}
    for be in ("cpu", "webgpu"):
        arr = pg.evaluate(
            """async ([W,H,be]) => {
          const buf = new Float32Array(await (await fetch('/manual_tests/_x.bin')).arrayBuffer())
          const n = buf.length/2
          const pts = await ds.upload(buf.subarray(0,n), buf.subarray(n), null, {backend: be})
          const cv = new ds.Canvas({width: W, height: H, xRange: [-4,4], yRange: [-3,4], backend: be})
          const agg = await cv.points(pts, null, {agg: 'count'})
          await agg.read()
          const d = Array.from(agg.data)
          return d
        }""",
            [W, H, be],
        )
        res[be] = np.array(arr).reshape(H, W)
    b.close()
srv.shutdown()
df = pd.DataFrame({"x": x, "y": y})
ref = ds.Canvas(plot_width=W, plot_height=H, x_range=XR, y_range=YR).points(df, "x", "y", ds.count()).values
for k, v in res.items():
    print(
        k,
        "total",
        v.sum(),
        "ref total",
        np.nansum(ref),
        "equal cells",
        (v == np.nan_to_num(ref)).mean(),
        "max abs diff",
        np.abs(v - np.nan_to_num(ref)).max(),
    )
