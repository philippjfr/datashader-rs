"""Load an html file from a localhost server in headless chromium (WebGPU flags) and screenshot it."""

import http.server
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
GPU_ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"]


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT), **k)

    def log_message(self, *a):
        pass


page_path, out = sys.argv[1], sys.argv[2]
backend = sys.argv[3] if len(sys.argv) > 3 else None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(args=GPU_ARGS)
    pg = b.new_page(viewport={"width": 900, "height": 700})
    logs = []
    if backend:
        pg.add_init_script(f"window.DATASHADER_BACKEND = '{backend}'")
    pg.on("console", lambda m: logs.append(f"[{m.type}] {m.text}"))
    pg.on("pageerror", lambda e: logs.append(f"[pageerror] {e}"))
    pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/{page_path}")
    time.sleep(3)
    pg.screenshot(path=out)
    print("\n".join(logs) or "no console output")
    b.close()
srv.shutdown()
