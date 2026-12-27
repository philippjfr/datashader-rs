"""2e7-point screenshots, GPU canvas pixel-compared with the CPU path.

By default renders categorical classes (`--mode cat`); `--mode gpu` renders the scalar GPU shade
cases (count/eq_hist/fire and mean/log/viridis). One server, one browser.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import panel as pn
from PIL import Image
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "examples" / "panel"
sys.path.insert(0, str(ROOT))
from app import Demo

OUT = ROOT / "screenshots"
sys.path.insert(0, str(REPO / "tests"))
from browser_utils import GPU_ARGS, canvas_pixels, free_port, rendered, wait_rendered

PORT = free_port()

CAT_CASES = [(f"cat_2e7_{how}", {"how": how}) for how in ("eq_hist", "log")]
GPU_CASES = [
    (f"gpushade_2e7_{agg}_{how}", {"agg": agg, "how": how, "cmap": cmap})
    for agg, how, cmap in (("count", "eq_hist", "fire"), ("mean", "log", "viridis"))
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("cat", "gpu"), default="cat")
    args = ap.parse_args()
    demo = Demo()
    plot = demo._plot
    server = pn.serve(demo, port=PORT, show=False, threaded=True, websocket_max_message_size=1 << 30)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=GPU_ARGS)
            page = browser.new_page(viewport={"width": 1400, "height": 900})
            page.on("pageerror", lambda e: print("pageerror:", e))
            page.goto(f"http://localhost:{PORT}/")
            page.wait_for_function("() => window.__ds?.canvas.dataset.rendered")
            n = rendered(page)
            demo.n_points = 20_000_000
            wait_rendered(page, n, timeout=240_000, settle=0.6)
            if args.mode == "cat":
                n = rendered(page)
                demo.data_kind = "classes"
                wait_rendered(page, n, timeout=240_000, settle=0.6)
                cases = CAT_CASES
            else:
                cases = GPU_CASES
            for name, updates in cases:
                n = rendered(page)
                plot.param.update(**updates, backend="webgpu")
                wait_rendered(page, n, timeout=240_000, settle=0.6)
                gpu_status = plot.status
                page.screenshot(path=str(OUT / f"{name}.png"))
                gpu_px = canvas_pixels(page)
                n = rendered(page)
                plot.backend = "cpu"
                wait_rendered(page, n, timeout=240_000, settle=0.6)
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
