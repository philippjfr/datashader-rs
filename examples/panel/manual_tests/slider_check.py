"""Drive the Points slider through the UI to confirm it updates n_points and the plot."""

import sys
import time
from pathlib import Path

import panel as pn
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import MAX_POINTS, Demo  # noqa: E402
from tests.conftest import free_port  # noqa: E402

PORT = free_port()

GPU_ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"]


def main():
    demo = Demo()
    server = pn.serve(
        demo, port=PORT, show=False, threaded=True, websocket_max_message_size=1 << 30
    )
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=GPU_ARGS)
            page = browser.new_page(viewport={"width": 1400, "height": 900})
            page.goto(f"http://localhost:{PORT}/")
            page.wait_for_function("() => window.__ds?.canvas.dataset.rendered")
            slider = page.get_by_role("slider").first
            print("slider count:", page.get_by_role("slider").count())
            slider.focus()
            n0 = page.evaluate("() => Number(window.__ds.canvas.dataset.rendered)")
            page.keyboard.press("End")
            deadline = time.time() + 60
            while time.time() < deadline and demo.n_points != MAX_POINTS:
                time.sleep(0.2)
            print("n_points after End:", demo.n_points)
            page.wait_for_function(
                f"() => Number(window.__ds.canvas.dataset.rendered) > {n0}", timeout=120000
            )
            time.sleep(1)
            print(demo._plot.status)
            page.screenshot(path=str(ROOT / "screenshots" / "demo_slider_max.png"))
            browser.close()
    finally:
        server.stop()


if __name__ == "__main__":
    main()
