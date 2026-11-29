"""Shared fixtures: a static server for datashader-js and a Chromium launcher with WebGPU flags.

The suite imports the unbundled src/datashader.js by default. DATASHADER_JS_MODULE selects
another entry relative to the package root, e.g. dist/datashader.mjs to run every test
against the bundle (build it first with `npm run build`).

Tests that need a WebGPU adapter are marked `gpu` at collection (they request the
`require_webgpu` fixture or a `webgpu` backend parameter), so `-m "not gpu"` deselects them.
DATASHADER_TEST_WEBGPU=0 launches Chromium with WebGPU disabled, so 'auto' resolves without it
and no software adapter is picked up on machines without a GPU (CI).

Pages carry an import map for the bare `datashader-wasm` specifier of src/wasm.js, served
from the built crates/datashader-wasm/pkg under /_wasm/.
"""

import http.server
import os
import threading
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
WASM_PKG = ROOT.parent.parent / "crates" / "datashader-wasm" / "pkg"
MODULE = os.environ.get("DATASHADER_JS_MODULE", "src/datashader.js")
BUNDLES = ("dist/datashader.mjs", "dist/datashader.min.mjs")

# Headless Chromium on macOS only exposes the Metal GPU with these flags; without
# --use-angle=metal it falls back to a SwiftShader software adapter.
GPU_ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"]
if os.environ.get("DATASHADER_TEST_WEBGPU") == "0":
    GPU_ARGS = ["--disable-blink-features=WebGPU"]

PAGE = (
    b"<!doctype html><html><head><script type='importmap'>"
    b'{"imports": {"datashader-wasm": "/_wasm/datashader_wasm.js",'
    b' "datashader-wasm/inline": "/_wasm/datashader_wasm_inline.js"}}'
    b"</script></head><body><canvas id='c'></canvas></body></html>"
)


def pytest_collection_modifyitems(items):
    for item in items:
        params = getattr(item, "callspec", None)
        if "require_webgpu" in item.fixturenames or (
            params is not None and params.params.get("backend") == "webgpu"
        ):
            item.add_marker(pytest.mark.gpu)


class _Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def translate_path(self, path):
        if path.startswith("/_wasm/"):
            return str(WASM_PKG / path.split("?")[0].removeprefix("/_wasm/"))
        return super().translate_path(path)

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


def open_ds_page(browser, base, module=MODULE):
    """A localhost page (secure context) with `module` imported as window.ds."""
    if not (ROOT / module).exists():
        pytest.skip(f"{module} is not built (npm run build)")
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"{base}/blank.html")
    page.evaluate(f"async () => {{ window.ds = await import('{base}/{module}'); }}")
    page.errors = errors
    return page


def enable_wasm(page):
    """Register the 'wasm' backend in `page` (importing src/wasm.js next to src/ modules).

    Skips when the page's module cannot get it: a bundle without the WASM backend, or an
    unbuilt crates/datashader-wasm/pkg.
    """
    if not (WASM_PKG / "datashader_wasm_bg.wasm").exists():
        pytest.skip("datashader-wasm is not built (npm run build)")
    ok = page.evaluate(
        f"""async () => {{
          if (!ds.backends().includes('wasm') && '{MODULE}'.startsWith('src/')) {{
            await import(new URL('/src/wasm.js', location.href).href);
          }}
          return ds.backends().includes('wasm');
        }}"""
    )
    if not ok:
        pytest.skip("the page imports a bundle without the wasm backend")


@pytest.fixture
def ds_page(browser_gpu, static_server):
    """A page with the module under test imported as window.ds."""
    page = open_ds_page(browser_gpu, static_server)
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
