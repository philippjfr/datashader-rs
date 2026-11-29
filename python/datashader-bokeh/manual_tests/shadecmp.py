import http.server
import sys
import threading

sys.path.insert(0, "tests")
sys.path.insert(0, ".")
import conftest
import datashader as ds
import datashader.transfer_functions as tf
import numpy as np
import pandas as pd
import test_renderer as T
from playwright.sync_api import sync_playwright

from demo import make_data

x, y = make_data(1_000_000)
W, H = 743, 573
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), conftest._Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(args=conftest.GPU_ARGS)
    pg = b.new_page()
    pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/manual_tests/bench.html")
    pg.wait_for_function("window.ready === true")
    out = {}
    for name, mode in (("cpu_shade", "cpu"), ("gpu_shade", "gpu")):
        out[name] = pg.evaluate(
            """async ([W,H,mode]) => {
          const buf = new Float32Array(await (await fetch('/manual_tests/_x.bin')).arrayBuffer())
          const n = buf.length/2
          const pts = await ds.upload(buf.subarray(0,n), buf.subarray(n), null, {backend: 'webgpu'})
          const cv = new ds.Canvas({width: W, height: H, xRange: [-4,4], yRange: [-3,4]})
          const agg = await cv.points(pts, null, {agg: 'count', keepOnGpu: mode === 'gpu'})
          let img
          if (mode === 'gpu') img = await ds.shadeGpuToImageData(agg, {how: 'eq_hist', cmap: 'viridis'})
          else { await agg.read(); img = ds.shade(agg, {how: 'eq_hist', cmap: 'viridis'}) }
          return Array.from(img.data)
        }""",
            [W, H, mode],
        )
    b.close()
srv.shutdown()
df = pd.DataFrame({"x": x, "y": y})
agg = ds.Canvas(plot_width=W, plot_height=H, x_range=(-4, 4), y_range=(-3, 4)).points(df, "x", "y", ds.count())
ref = np.asarray(tf.shade(agg, cmap=T.mpl_cmap("viridis"), how="eq_hist").to_pil().convert("RGBA")).astype(int)
for k, v in out.items():
    a = np.array(v).reshape(H, W, 4).astype(int)
    d = np.abs(a - ref).max(-1)
    print(
        k,
        "alpha agree",
        ((a[..., 3] > 0) == (ref[..., 3] > 0)).mean(),
        "exact",
        (d == 0).mean(),
        "<=2",
        (d <= 2).mean(),
        "<=8",
        (d <= 8).mean(),
        "max",
        d.max(),
    )
