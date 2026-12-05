"""Spread screenshots through the app (sparse points, blobs, categorical), GPU canvas
pixel-compared with real datashader (tf.spread/tf.dynspread over tf.set_background)."""

import io
import sys
import time
from pathlib import Path

import datashader as ds
import datashader.transfer_functions as tf
import numpy as np
import pandas as pd
import panel as pn
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import CLASSES, Demo, make_classes, make_points  # noqa: E402
from datashader_panel import SETS1TO3  # noqa: E402
from tests.conftest import free_port  # noqa: E402

PORT = free_port()

OUT = ROOT / "screenshots"
GPU_ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"]
NAMES = [n for n, _ in CLASSES]
KEY = dict(zip(NAMES, SETS1TO3, strict=False))
FIRE = None


def rendered(page):
    return page.evaluate("() => Number(window.__ds?.canvas.dataset.rendered || 0)")


def wait_after(page, n):
    page.wait_for_function(
        f"() => Number(window.__ds?.canvas.dataset.rendered || 0) > {n}", timeout=120_000
    )
    time.sleep(0.6)


def canvas_pixels(page):
    box = page.evaluate(
        "() => { const r = window.__ds.canvas.getBoundingClientRect();"
        " return {x: r.x, y: r.y, width: r.width, height: r.height}; }"
    )
    return np.asarray(Image.open(io.BytesIO(page.screenshot(clip=box))).convert("RGB")).astype(int)


def reference_count(x, y, how, spread, bg):
    """Datashader count image with fire colours, spread, then background."""
    from colorcet import fire

    agg = ds.Canvas(600, 600, x_range=(-3, 3), y_range=(-3, 3)).points(
        pd.DataFrame({"x": x, "y": y}), "x", "y", ds.count()
    )
    img = tf.shade(agg, cmap=fire, how=how)
    img = spread(img)
    img = tf.set_background(img, bg)
    return img.values.view(np.uint8).reshape(600, 600, 4)[::-1][..., :3].astype(int)


def reference_cat(x, y, c, how, spread, bg):
    df = pd.DataFrame({"x": x, "y": y, "cat": pd.Categorical.from_codes(c, NAMES)})
    agg = ds.Canvas(600, 600, x_range=(-3, 3), y_range=(-3, 3)).points(
        df, "x", "y", ds.by("cat", ds.count())
    )
    img = tf.set_background(spread(tf.shade(agg, color_key=KEY, how=how)), bg)
    return img.values.view(np.uint8).reshape(600, 600, 4)[::-1][..., :3].astype(int)


def compare(name, page, ref):
    shot = canvas_pixels(page)
    d = np.abs(shot - ref)
    print(
        f"{name}: canvas {shot.shape[1]}x{shot.shape[0]} max {d.max()}, mean {d.mean():.4f}, "
        f"p99 {np.percentile(d, 99):.0f}, px >2: {int((d.max(axis=2) > 2).sum())}"
    )
    page.screenshot(path=str(OUT / f"{name}.png"))
    print("   status:", DEMO._plot.status)


DEMO = None


def main():
    global DEMO
    DEMO = demo = Demo()
    plot = demo._plot
    server = pn.serve(
        demo, port=PORT, show=False, threaded=True, websocket_max_message_size=1 << 30
    )
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=GPU_ARGS)
            page = b.new_page(viewport={"width": 1400, "height": 900})
            page.on("pageerror", lambda e: print("pageerror:", e))
            page.goto(f"http://localhost:{PORT}/")
            page.wait_for_function("() => window.__ds?.canvas.dataset.rendered")

            def set_and_wait(**kw):
                if all(getattr(plot, k) == v for k, v in kw.items()):
                    return
                n = rendered(page)
                plot.param.update(**kw)
                wait_after(page, n)

            # 1. Sparse points, dynspread (n=2e4 is where it matters).
            n = rendered(page)
            demo.n_points = 20_000
            wait_after(page, n)
            set_and_wait(agg="count", how="eq_hist", cmap="fire", background="#000000")
            x, y, _ = make_points(20_000)
            set_and_wait(spread="none")
            page.screenshot(path=str(OUT / "spread_sparse_none.png"))
            set_and_wait(spread="dynspread", dynspread_threshold=0.5, dynspread_max_px=3)
            compare(
                "spread_sparse_dynspread",
                page,
                reference_count(x, y, "eq_hist", lambda i: tf.dynspread(i, max_px=3), "#000000"),
            )
            set_and_wait(spread="spread", spread_px=2, spread_shape="circle")
            compare(
                "spread_sparse_px2_circle",
                page,
                reference_count(x, y, "eq_hist", lambda i: tf.spread(i, px=2), "#000000"),
            )
            set_and_wait(spread_shape="square")
            compare(
                "spread_sparse_px2_square",
                page,
                reference_count(
                    x, y, "eq_hist", lambda i: tf.spread(i, px=2, shape="square"), "#000000"
                ),
            )

            # 1b. Very sparse points set straight on the component (the app minimum is 1e4 points,
            # where dynspread already picks px 0).
            set_and_wait(spread="none")
            n = rendered(page)
            rng = np.random.default_rng(3)
            xs, ys = rng.normal(0, 1, 400), rng.normal(0, 1, 400)
            plot.set_data(xs, ys, home_x=(-3.0, 3.0), home_y=(-3.0, 3.0))
            wait_after(page, n)
            page.screenshot(path=str(OUT / "spread_400pts_none.png"))
            set_and_wait(spread="dynspread", spread_shape="circle")
            compare(
                "spread_400pts_dynspread",
                page,
                reference_count(xs, ys, "eq_hist", lambda i: tf.dynspread(i, max_px=3), "#000000"),
            )
            n = rendered(page)
            plot.set_data(*make_points(20_000)[:2], home_x=(-3.0, 3.0), home_y=(-3.0, 3.0))
            wait_after(page, n)

            # 2. 1e6 blobs.
            set_and_wait(spread="none")
            n = rendered(page)
            demo.n_points = 1_000_000
            wait_after(page, n)
            x, y, _ = make_points(1_000_000)
            set_and_wait(spread="dynspread", spread_shape="circle")
            compare(
                "spread_blobs_dynspread",
                page,
                reference_count(x, y, "eq_hist", lambda i: tf.dynspread(i, max_px=3), "#000000"),
            )

            # 3. Categorical with spread, 1e5 points.
            n = rendered(page)
            demo.n_points = 100_000
            wait_after(page, n)
            n = rendered(page)
            demo.data_kind = "classes"
            wait_after(page, n)
            x, y, c, _ = make_classes(100_000)
            set_and_wait(spread="spread", spread_px=1, spread_shape="circle", how="eq_hist")
            compare(
                "spread_cat_px1",
                page,
                reference_cat(x, y, c, "eq_hist", lambda i: tf.spread(i, px=1), "#000000"),
            )
            set_and_wait(spread="dynspread")
            compare(
                "spread_cat_dynspread",
                page,
                reference_cat(x, y, c, "eq_hist", lambda i: tf.dynspread(i, max_px=3), "#000000"),
            )
            b.close()
    finally:
        server.stop()


if __name__ == "__main__":
    main()
