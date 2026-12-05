"""Serve app.py and save screenshots of several states. One server, one browser."""

import sys
import time
from pathlib import Path

import panel as pn
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import Demo  # noqa: E402
from tests.conftest import free_port  # noqa: E402

PORT = free_port()

OUT = ROOT / "screenshots"
GPU_ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"]


def wait_rendered(page, after, timeout=90):
    page.wait_for_function(
        f"() => Number(window.__ds?.canvas.dataset.rendered || 0) > {after}",
        timeout=timeout * 1000,
    )
    time.sleep(0.4)


def count(page):
    return page.evaluate("() => Number(window.__ds?.canvas.dataset.rendered || 0)")


def main():
    OUT.mkdir(exist_ok=True)
    demo = Demo()
    plot = demo._plot
    server = pn.serve(demo, port=PORT, show=False, threaded=True)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=GPU_ARGS)
            page = browser.new_page(viewport={"width": 1400, "height": 900})
            page.on("pageerror", lambda e: print("pageerror:", e))
            page.goto(f"http://localhost:{PORT}/")
            wait_rendered(page, 0)

            def shot(name):
                page.screenshot(path=str(OUT / f"{name}.png"))
                print(name, "->", plot.status)

            shot("demo_1e6_count")
            n = count(page)
            plot.param.update(agg="mean", cmap="viridis", how="linear")
            wait_rendered(page, n)
            shot("demo_1e6_mean_viridis")
            n = count(page)
            box = page.evaluate(
                "() => { const r = window.__ds.canvas.getBoundingClientRect();"
                " return [r.x + r.width * 0.667, r.y + r.height * 0.35]; }"
            )
            page.mouse.move(*box)
            for _ in range(2):
                page.mouse.wheel(0, -250)
                page.wait_for_timeout(60)
            time.sleep(0.5)
            shot("demo_zoomed_mean")
            n = count(page)
            plot.param.update(agg="count", cmap="inferno", how="eq_hist", backend="cpu")
            wait_rendered(page, n)
            shot("demo_cpu_zoomed_count")
            n = count(page)
            plot.param.update(backend="auto")
            demo.n_points = 5_000_000
            wait_rendered(page, n)
            time.sleep(1.0)
            shot("demo_5e6")
            browser.close()
    finally:
        server.stop()


if __name__ == "__main__":
    main()
