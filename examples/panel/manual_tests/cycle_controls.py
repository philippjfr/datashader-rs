"""Cycle every control of the app in a browser and report page errors.

Usage: cycle_controls.py URL [--no-gpu] [--shots PREFIX]
Works on the served app and on a built Pyodide app. Selects are driven through the UI, so
this exercises the widget to param to JS path end to end.
"""

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
GPU_ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"]


def rendered(page):
    return page.evaluate("() => Number(window.__ds?.canvas?.dataset.rendered || 0)")


def settle(page, before, timeout=120_000, expect_render=True):
    """Wait for a re-render (or a short pause when none is expected)."""
    if expect_render:
        try:
            page.wait_for_function(
                f"() => Number(window.__ds?.canvas?.dataset.rendered || 0) > {before}",
                timeout=timeout,
            )
        except Exception:
            return False
    time.sleep(0.4)
    return True


def pick(page, label, option):
    page.get_by_label(label, exact=True).first.click()
    page.get_by_role("option", name=option, exact=True).click()


def canvas_hash(page):
    """Hash of the canvas as the page shows it, via a screenshot clip."""
    import hashlib

    box = page.evaluate(
        "() => { const r = window.__ds.canvas.getBoundingClientRect();"
        " return {x: r.x, y: r.y, width: r.width, height: r.height}; }"
    )
    return hashlib.md5(page.screenshot(clip=box)).hexdigest()


def run(url, gpu=True, prefix=None):
    results = []
    with sync_playwright() as p:
        b = p.chromium.launch(args=GPU_ARGS if gpu else [])
        page = b.new_page(viewport={"width": 1400, "height": 900})
        errors = []
        page.on(
            "console", lambda m: m.type == "error" and errors.append(("console", m.text[:1500]))
        )
        page.on("pageerror", lambda e: errors.append(("pageerror", str(e)[-1500:])))
        if not gpu:
            page.add_init_script("delete Navigator.prototype.gpu;")
        page.goto(url)
        page.wait_for_function("() => window.__ds?.canvas?.dataset.rendered", timeout=300_000)
        time.sleep(1.5)

        def step(name, action, expect_render=True):
            n_err = len(errors)
            before = rendered(page)
            h0 = canvas_hash(page)
            action()
            ok = settle(page, before, expect_render=expect_render)
            h1 = canvas_hash(page)
            results.append(
                dict(step=name, rendered=ok, changed=h0 != h1, new_errors=errors[n_err:])
            )

        for how in ("mean", "sum", "min", "max"):  # count is the starting aggregation
            step(f"agg {how}", lambda how=how: pick(page, "Aggregation", how))
        step("agg count", lambda: pick(page, "Aggregation", "count"))
        for mode in ("spread", "dynspread", "none", "spread"):
            step(f"spread {mode}", lambda mode=mode: pick(page, "Spread", mode))
        step("shape square", lambda: pick(page, "Shape", "square"))
        step("compositing add", lambda: pick(page, "Compositing", "add"))
        step("compositing saturate", lambda: pick(page, "Compositing", "saturate"))
        step("spread dynspread", lambda: pick(page, "Spread", "dynspread"))
        step("data classes", lambda: pick(page, "Data", "classes"))
        for mode in ("none", "spread", "dynspread"):
            step(f"cat spread {mode}", lambda mode=mode: pick(page, "Spread", mode))
        step("cat transfer log", lambda: pick(page, "Transfer function", "log"))
        step("data blobs", lambda: pick(page, "Data", "blobs"))
        step("backend cpu", lambda: pick(page, "Backend", "cpu"))
        for mode in ("spread", "dynspread", "none"):
            step(f"cpu spread {mode}", lambda mode=mode: pick(page, "Spread", mode))
        step("cpu data classes", lambda: pick(page, "Data", "classes"))
        step("cpu cat dynspread", lambda: pick(page, "Spread", "dynspread"))
        if prefix:
            page.screenshot(path=str(ROOT / "screenshots" / f"{prefix}_end.png"))
        all_errors = list(errors)
        b.close()
    return results, all_errors


if __name__ == "__main__":
    args = sys.argv[1:]
    gpu = "--no-gpu" not in args
    prefix = args[args.index("--shots") + 1] if "--shots" in args else None
    res, errs = run(args[0], gpu, prefix)
    bad = 0
    for r in res:
        flag = "ok " if r["rendered"] and not r["new_errors"] else "BAD"
        bad += flag == "BAD"
        print(
            f"{flag} {r['step']:24s} rendered={r['rendered']} changed={r['changed']} errors={len(r['new_errors'])}"
        )
        for kind, msg in r["new_errors"][:2]:
            print("     ", kind, msg.replace("\n", " ")[:260])
    print("total errors:", len(errs), "| bad steps:", bad)
