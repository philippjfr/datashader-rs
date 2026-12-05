"""One-off 2e7 check through the real app: count and mean on webgpu, then cpu once.

Serves app.Demo with the raised websocket limit, one browser, records the status line
timings and a screenshot. Memory is sampled from the server and browser processes.
"""

import json
import sys
import time
from pathlib import Path

import panel as pn
import psutil
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import Demo  # noqa: E402
from tests.conftest import free_port  # noqa: E402

PORT = free_port()

OUT = ROOT / "screenshots"
GPU_ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"]
N = 20_000_000


def rss_gb(procs):
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total / 2**30


def free_gb():
    vm = psutil.virtual_memory()
    return (vm.free + vm.inactive) / 2**30


def rendered(page):
    return page.evaluate("() => Number(window.__ds?.canvas.dataset.rendered || 0)")


def wait_after(page, n, timeout=240):
    page.wait_for_function(
        f"() => Number(window.__ds?.canvas.dataset.rendered || 0) > {n}", timeout=timeout * 1000
    )
    time.sleep(0.5)


def main():
    me = psutil.Process()
    demo = Demo()
    plot = demo._plot
    # Same limit as the pixi app task; pn.serve forwards it to Tornado.
    server = pn.serve(
        demo, port=PORT, show=False, threaded=True, websocket_max_message_size=1 << 30
    )
    results = []
    peak = {"free_gb_min": free_gb(), "server_rss_gb": 0.0, "browser_rss_gb": 0.0}

    def sample(browser_procs):
        peak["free_gb_min"] = min(peak["free_gb_min"], free_gb())
        peak["server_rss_gb"] = max(peak["server_rss_gb"], rss_gb([me]))
        peak["browser_rss_gb"] = max(peak["browser_rss_gb"], rss_gb(browser_procs))

    print(f"start: free+inactive {free_gb():.1f} GB, python rss {rss_gb([me]):.2f} GB", flush=True)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=GPU_ARGS)
            page = browser.new_page(viewport={"width": 1400, "height": 900})
            page.on("pageerror", lambda e: print("pageerror:", e))
            page.on(
                "console", lambda m: m.type == "error" and print("console error:", m.text[:300])
            )
            page.goto(f"http://localhost:{PORT}/")
            wait_after(page, 0)

            def browser_procs():
                root = psutil.Process(browser._impl_obj._connection._transport._proc.pid)
                return [root, *root.children(recursive=True)]

            try:
                bp = browser_procs()
            except Exception:
                bp = []

            def record(label):
                sample(bp)
                row = {"label": label, **plot.timings, "status": plot.status}
                results.append(row)
                print(json.dumps(row), flush=True)

            def refresh_bp():
                nonlocal bp
                try:
                    bp = browser_procs()
                except Exception:
                    pass

            # Load 2e7 points on the default (webgpu/auto, count) view.
            n0 = rendered(page)
            t0 = time.time()
            demo.n_points = N
            wait_after(page, n0)
            refresh_bp()
            print(f"load+first render {time.time() - t0:.1f}s", flush=True)
            record("webgpu count first")
            for agg in ("count", "mean"):
                if plot.agg != agg:
                    n = rendered(page)
                    plot.agg = agg
                    wait_after(page, n)
                # Second and third renders are the resident re-dispatch numbers.
                for k in range(3):
                    n = rendered(page)
                    plot.x_range = (-3.0 + 0.1 * (k + 1), 3.0 - 0.1 * (k + 1))
                    wait_after(page, n)
                    record(f"webgpu {agg} resident view {k}")
                refresh_bp()
                n = rendered(page)
                plot.x_range = (-3.0, 3.0)
                wait_after(page, n)
                page.screenshot(path=str(OUT / f"demo_2e7_{agg}_webgpu.png"))
            # CPU backend once: re-uploads on the CPU, count then mean.
            n = rendered(page)
            plot.param.update(backend="cpu", agg="count")
            wait_after(page, n)
            refresh_bp()
            record("cpu count first (includes cpu upload)")
            n = rendered(page)
            plot.x_range = (-2.9, 2.9)
            wait_after(page, n)
            record("cpu count resident")
            n = rendered(page)
            plot.agg = "mean"
            wait_after(page, n)
            record("cpu mean resident")
            page.screenshot(path=str(OUT / "demo_2e7_mean_cpu.png"))
            sample(bp)
            browser.close()
    finally:
        server.stop()
    print("peak:", json.dumps(peak))
    (ROOT / "manual_tests" / "bench_2e7_results.json").write_text(
        json.dumps({"rows": results, "peak": peak}, indent=1)
    )


if __name__ == "__main__":
    main()
