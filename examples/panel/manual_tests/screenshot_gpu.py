"""2e7-point screenshots of the GPU shade path, pixel-compared with the CPU shade path.

For each (agg, how) the app renders on WebGPU (screenshot of the page) and the same view is
rendered by the CPU backend; the canvas pixels are compared. One server, one browser.
"""

import io
import sys
import time
from pathlib import Path

import numpy as np
import panel as pn
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import Demo  # noqa: E402
from tests.conftest import free_port  # noqa: E402

PORT = free_port()

OUT = ROOT / "screenshots"
GPU_ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"]
CASES = [("count", "eq_hist", "fire"), ("mean", "log", "viridis")]


def rendered(page):
    return page.evaluate("() => Number(window.__ds?.canvas.dataset.rendered || 0)")


def wait_after(page, n, timeout=240):
    page.wait_for_function(
        f"() => Number(window.__ds?.canvas.dataset.rendered || 0) > {n}", timeout=timeout * 1000
    )
    time.sleep(0.6)


def canvas_pixels(page):
    box = page.evaluate(
        "() => { const r = window.__ds.canvas.getBoundingClientRect();"
        " return {x: r.x, y: r.y, width: r.width, height: r.height}; }"
    )
    png = page.screenshot(clip=box)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)


def main():
    demo = Demo()
    plot = demo._plot
    server = pn.serve(
        demo, port=PORT, show=False, threaded=True, websocket_max_message_size=1 << 30
    )
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=GPU_ARGS)
            page = browser.new_page(viewport={"width": 1400, "height": 900})
            page.on("pageerror", lambda e: print("pageerror:", e))
            page.goto(f"http://localhost:{PORT}/")
            page.wait_for_function("() => window.__ds?.canvas.dataset.rendered")
            n = rendered(page)
            demo.n_points = 20_000_000
            wait_after(page, n)
            for agg, how, cmap in CASES:
                n = rendered(page)
                plot.param.update(agg=agg, how=how, cmap=cmap, backend="webgpu")
                wait_after(page, n)
                gpu_status = plot.status
                name = f"gpushade_2e7_{agg}_{how}"
                page.screenshot(path=str(OUT / f"{name}.png"))
                gpu_px = canvas_pixels(page)
                n = rendered(page)
                plot.backend = "cpu"
                wait_after(page, n)
                cpu_status = plot.status
                cpu_px = canvas_pixels(page)
                Image.fromarray(cpu_px.astype(np.uint8)).save(OUT / f"{name}_cpu_canvas.png")
                diff = np.abs(gpu_px - cpu_px)
                print(name)
                print("  gpu:", gpu_status)
                print("  cpu:", cpu_status)
                print(
                    f"  canvas {gpu_px.shape[1]}x{gpu_px.shape[0]}: max diff {diff.max()}, "
                    f"mean diff {diff.mean():.4f}, pixels differing by >2: "
                    f"{int((diff.max(axis=2) > 2).sum())} of {diff.shape[0] * diff.shape[1]}",
                    flush=True,
                )
            browser.close()
    finally:
        server.stop()


if __name__ == "__main__":
    main()
