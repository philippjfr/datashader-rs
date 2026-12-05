"""Stress the served app: cycle controls repeatedly, big canvases, watch device loss.

Starts its own server on a free port (the demo server is left alone). One browser.
"""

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

GPU_ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"]


def main(rounds=3):
    demo = Demo()
    plot = demo._plot
    server = pn.serve(demo, port=PORT, show=False, threaded=True)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=GPU_ARGS)
            page = b.new_page(viewport={"width": 1400, "height": 1000})
            errors = []
            page.on(
                "console",
                lambda m: m.type in ("error", "warning") and errors.append((m.type, m.text[:300])),
            )
            page.on("pageerror", lambda e: errors.append(("pageerror", str(e)[-300:])))
            page.goto(f"http://localhost:{PORT}/")
            page.wait_for_function("() => window.__ds?.canvas?.dataset.rendered", timeout=60000)
            page.evaluate(
                """async () => {
                  const ctx = await window.__ds.module.gpuContextForTests?.();
                }"""
            )
            page.evaluate("() => { window.__lost = []; navigator.gpu.requestAdapter; }")
            n = lambda: page.evaluate("() => Number(window.__ds.canvas.dataset.rendered)")  # noqa: E731

            def go(**kw):
                before = n()
                plot.param.update(**kw)
                try:
                    page.wait_for_function(
                        f"() => Number(window.__ds.canvas.dataset.rendered) > {before}",
                        timeout=30000,
                    )
                except Exception:
                    print("   no render for", kw)
                time.sleep(0.15)

            t0 = time.time()
            for r in range(rounds):
                for agg in ("count", "mean", "sum", "min", "max"):
                    go(agg=agg)
                for sp in ("spread", "dynspread", "none"):
                    go(spread=sp, spread_px=10, dynspread_max_px=10)
                go(canvas_width=1200, canvas_height=1200)
                for sp in ("spread", "dynspread"):
                    go(spread=sp)
                go(canvas_width=600, canvas_height=600, spread="none")
                for how in ("log", "eq_hist", "linear", "cbrt"):
                    go(how=how)
                demo.data_kind = "classes"
                time.sleep(2)
                go(spread="spread")
                go(canvas_width=1200, canvas_height=1200)
                go(backend="cpu")
                go(backend="webgpu")
                go(canvas_width=600, canvas_height=600, spread="none")
                demo.data_kind = "blobs"
                time.sleep(2)
                go(backend="auto", agg="count")
                print(
                    f"round {r + 1} done at {time.time() - t0:.0f}s, errors so far: {len(errors)}",
                    flush=True,
                )
            stats = page.evaluate("async () => await window.__ds.module.gpuStats()")
            print("stats", stats)
            for e in errors[:10]:
                print(e)
            b.close()
    finally:
        server.stop()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
