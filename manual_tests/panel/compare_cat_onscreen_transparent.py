"""Premultiplied swapchain with transparent empty cells over a white page, against datashader.

Drives shadeToCanvas directly on a canvas sitting on a white page (what the browser composites
for a transparent plot area) and compares the screenshot with datashader composited over white.
"""

import io
import sys
from pathlib import Path

import datashader as ds
import datashader.transfer_functions as tf
import numpy as np
import pandas as pd
from PIL import Image
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "examples" / "panel"
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(REPO / "tests")]
from app import make_classes
from browser_utils import GPU_ARGS, js_static_server
from test_demo_render import KEY, NAMES, W, b64, over_white

JS = """async ({x64, y64, c64, ncat, w, how, colors}) => {
  const bytes = (s) => Uint8Array.from(atob(s), (ch) => ch.charCodeAt(0));
  const x = new Float32Array(bytes(x64).buffer), y = new Float32Array(bytes(y64).buffer);
  const pts = await ds.upload(x, y, null, {backend: 'webgpu', categories: bytes(c64), ncat});
  const cv = new ds.Canvas({width: w, height: w, xRange: [-3, 3], yRange: [-3, 3], backend: 'webgpu'});
  const a = await cv.points(pts, null, {agg: 'count_cat', keepOnGpu: true});
  document.body.style.cssText = 'margin:0;background:#fff';
  const canvas = document.getElementById('c');
  await ds.shadeToCanvas(a, canvas, {how, colorKey: colors, background: null});
  await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
}"""


def main():
    x, y, c, _ = make_classes(1_000_000)
    df = pd.DataFrame({"x": x, "y": y, "cat": pd.Categorical.from_codes(c, NAMES)})
    agg = ds.Canvas(W, W, x_range=(-3, 3), y_range=(-3, 3)).points(df, "x", "y", agg=ds.by("cat", ds.count()))
    base, srv = js_static_server()
    with sync_playwright() as p:
        b = p.chromium.launch(args=GPU_ARGS)
        page = b.new_page(viewport={"width": 700, "height": 700})
        page.goto(base + "/blank.html")
        page.evaluate(f"async () => {{ window.ds = await import('{base}/src/datashader.js'); }}")
        for how in ("eq_hist", "log", "linear", "cbrt"):
            page.evaluate(
                JS,
                dict(
                    x64=b64(x.astype(np.float32)),
                    y64=b64(y.astype(np.float32)),
                    c64=b64(c),
                    ncat=len(NAMES),
                    w=W,
                    how=how,
                    colors=[KEY[n] for n in NAMES],
                ),
            )
            shot = np.asarray(Image.open(io.BytesIO(page.locator("#c").screenshot())).convert("RGB")).astype(int)
            img = tf.shade(agg, color_key=KEY, how=how)
            ref = over_white(img.values.view(np.uint8).reshape(W, W, 4)[::-1])
            d = np.abs(shot - ref)
            print(
                f"{how} transparent, premultiplied swapchain over white: max {d.max():.0f}, "
                f"mean {d.mean():.3f}, p99 {np.percentile(d, 99):.0f}"
            )
        b.close()
    srv.shutdown()


if __name__ == "__main__":
    main()
