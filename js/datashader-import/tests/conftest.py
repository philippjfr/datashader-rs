"""Shared fixtures: a static server for datashader.js and a Chromium launcher with WebGPU flags."""

import http.server
import threading
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent

# Headless Chromium on macOS only exposes the Metal GPU with these flags; without
# --use-angle=metal it falls back to a SwiftShader software adapter.
GPU_ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"]

PAGE = b"<!doctype html><html><body><canvas id='c'></canvas></body></html>"


class _Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def do_GET(self):
        if self.path.split("?")[0] == "/blank.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(PAGE)
        else:
            super().do_GET()

    def log_message(self, *args):
        pass


@pytest.fixture(scope="session")
def static_server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


@pytest.fixture(scope="session")
def browser_gpu():
    with sync_playwright() as p:
        browser = p.chromium.launch(args=GPU_ARGS)
        yield browser
        browser.close()


@pytest.fixture
def ds_page(browser_gpu, static_server):
    """A localhost page (secure context) with datashader.js imported as window.ds."""
    page = browser_gpu.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"{static_server}/blank.html")
    page.evaluate(f"async () => {{ window.ds = await import('{static_server}/datashader.js'); }}")
    page.errors = errors
    yield page
    page.close()


@pytest.fixture(scope="session")
def webgpu_available(browser_gpu, static_server):
    page = browser_gpu.new_page()
    page.goto(f"{static_server}/blank.html")
    ok = page.evaluate("async () => !!navigator.gpu && !!(await navigator.gpu.requestAdapter())")
    page.close()
    return ok


@pytest.fixture
def require_webgpu(webgpu_available):
    if not webgpu_available:
        pytest.skip("no WebGPU adapter in this browser")
