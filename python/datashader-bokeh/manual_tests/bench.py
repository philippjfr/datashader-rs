import http.server
import json
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
GPU_ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"]


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT), **k)

    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
cases = [(int(float(a)), int(b), int(c)) for a, b, c in (s.split(",") for s in sys.argv[1:])]
with sync_playwright() as p:
    b = p.chromium.launch(args=GPU_ARGS)
    pg = b.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
    pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/manual_tests/bench.html")
    pg.wait_for_function("window.ready === true", timeout=20000)
    print(pg.evaluate("async () => JSON.stringify(await ds.gpuInfo())"))
    for n, w, h in cases:
        res = pg.evaluate(f"runBench({n}, {w}, {h}, 1)")
        print(n, f"{w}x{h}", json.dumps(res))
    print("errors:", errs)
    b.close()
srv.shutdown()
