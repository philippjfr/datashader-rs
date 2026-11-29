"""Initial and zoomed screenshots of demo.html (one server, one browser)."""

import http.server
import sys
import threading

sys.path.insert(0, "tests")
sys.path.insert(0, ".")
import conftest
import test_renderer as T
from playwright.sync_api import sync_playwright

srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), conftest._Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(args=conftest.GPU_ARGS)
    pg = b.new_page(viewport={"width": 900, "height": 700}, device_scale_factor=2)
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
    pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/demo.html")
    pg.wait_for_function("window.Bokeh && Bokeh.index", timeout=60000)
    pg.evaluate(T.HELPER_JS)
    pg.wait_for_function(T.WAIT_FRAME, arg=1, timeout=60000)
    pg.wait_for_timeout(500)
    pg.screenshot(path="screenshots/demo_initial.png")
    geo = pg.evaluate(T.FRAME_JS)
    box = pg.locator("canvas").first.bounding_box()
    # zoom on the top blob at about (0, 1.8)
    sx = box["x"] + geo["left"] + geo["width"] * (0 - geo["xr"][0]) / (geo["xr"][1] - geo["xr"][0])
    sy = box["y"] + geo["top"] + geo["height"] * (geo["yr"][1] - 1.8) / (geo["yr"][1] - geo["yr"][0])
    pg.mouse.move(sx, sy)
    for _ in range(4):
        pg.mouse.wheel(0, -300)
        pg.wait_for_timeout(120)
    pg.wait_for_timeout(1000)
    pg.wait_for_function("() => { const d = window.__ds(); return !d.r.busy }")
    pg.screenshot(path="screenshots/demo_zoomed.png")
    print(pg.evaluate(T.FRAME_JS), "dpr 2 errors:", errs)
    b.close()
srv.shutdown()
