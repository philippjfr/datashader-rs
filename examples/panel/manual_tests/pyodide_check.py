"""Drive a built Pyodide app (dist/ locally or a live URL) with Playwright and report.

Usage: pyodide_check.py URL [--no-gpu] [--shots PREFIX]
Records time to first render, console errors, request hosts, and exercises widgets.
"""

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
GPU_ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"]


def rendered(page):
    return page.evaluate("() => Number(window.__ds?.canvas?.dataset.rendered || 0)")


def wait_render(page, after, timeout=300_000):
    page.wait_for_function(
        f"() => Number(window.__ds?.canvas?.dataset.rendered || 0) > {after}", timeout=timeout
    )
    time.sleep(0.5)


def pick(page, label, option):
    """Open a panel-material-ui Select by its label and click an option."""
    page.get_by_label(label, exact=True).first.click()
    page.get_by_role("option", name=option, exact=True).click()


def main(url, gpu=True, prefix="pyodide"):
    t0 = time.time()
    out = {}
    with sync_playwright() as p:
        b = p.chromium.launch(args=GPU_ARGS if gpu else [])
        page = b.new_page(viewport={"width": 1400, "height": 900})
        logs, hosts, bytes_in = [], set(), [0]
        page.on("console", lambda m: logs.append((m.type, m.text[:3000])))
        page.on("pageerror", lambda e: logs.append(("pageerror", str(e)[:3000])))
        page.on(
            "request",
            lambda r: hosts.add(r.url.split("/")[2]) if r.url.startswith("http") else None,
        )
        page.on(
            "response",
            lambda r: bytes_in.__setitem__(
                0, bytes_in[0] + int(r.headers.get("content-length", 0) or 0)
            ),
        )
        if not gpu:
            page.add_init_script("delete Navigator.prototype.gpu;")
        page.goto(url)
        wait_render(page, 0)
        out["first_render_s"] = round(time.time() - t0, 1)
        out["webgpu_in_page"] = page.evaluate("() => !!navigator.gpu")
        time.sleep(1.5)
        page.screenshot(path=str(ROOT / "screenshots" / f"{prefix}_1e6_count.png"))
        n = rendered(page)
        pick(page, "Aggregation", "mean")
        wait_render(page, n)
        n = rendered(page)
        pick(page, "Transfer function", "log")
        wait_render(page, n)
        page.screenshot(path=str(ROOT / "screenshots" / f"{prefix}_mean_log.png"))
        n = rendered(page)
        pick(page, "Data", "classes")
        wait_render(page, n, 300_000)
        page.screenshot(path=str(ROOT / "screenshots" / f"{prefix}_classes.png"))
        n = rendered(page)
        pick(page, "Spread", "dynspread")
        wait_render(page, n)
        page.screenshot(path=str(ROOT / "screenshots" / f"{prefix}_classes_spread.png"))
        out["note_text"] = page.get_by_text("WebGPU unavailable").count()
        out["errors"] = [(t, m) for t, m in logs if t in ("error", "pageerror")]
        out["hosts"] = sorted(hosts)
        out["downloaded_MB_declared"] = round(bytes_in[0] / 1e6, 1)
        b.close()
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    url = args[0]
    gpu = "--no-gpu" not in args
    prefix = args[args.index("--shots") + 1] if "--shots" in args else "pyodide"
    res = main(url, gpu, prefix)
    for k, v in res.items():
        print(k, v)
