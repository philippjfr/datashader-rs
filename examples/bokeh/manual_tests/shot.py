"""Serve one HTML file from localhost in headless Chromium (WebGPU flags) and screenshot it.

scripts/browser-lock.sh scripts/to.sh 120 pixi run -e bokeh python examples/bokeh/manual_tests/shot.py PAGE.html OUT.png
"""

import http.server
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python" / "datashader-bokeh" / "tests"))
from conftest import GPU_ARGS  # noqa: E402

page = Path(sys.argv[1]).resolve()
out = sys.argv[2]


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(page.parent), **k)

    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(args=GPU_ARGS)
    pg = b.new_page(viewport={"width": 900, "height": 700})
    logs = []
    pg.on("console", lambda m: logs.append(f"[{m.type}] {m.text}"))
    pg.on("pageerror", lambda e: logs.append(f"[pageerror] {e}"))
    pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/{page.name}")
    time.sleep(3)
    pg.screenshot(path=out)
    print("\n".join(logs) or "no console output")
    b.close()
srv.shutdown()
