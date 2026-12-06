"""Shared fixtures: a static server for datashader-js and a Chromium launcher with WebGPU flags.

The suite imports the unbundled src/datashader.js by default. DATASHADER_JS_MODULE selects
another entry relative to the package root, e.g. dist/datashader.mjs to run every test
against the bundle (build it first with `npm run build`).

Tests that need a WebGPU adapter are marked `gpu` at collection (they request the
`require_webgpu` fixture or a `webgpu` backend parameter), so `-m "not gpu"` deselects them.
DATASHADER_TEST_WEBGPU=0 launches Chromium with WebGPU disabled, so 'auto' resolves without it
and no software adapter is picked up on machines without a GPU (CI).

`gpu` tests fail when Chromium hands out a software adapter (SwiftShader, llvmpipe), since
that means the launch flags missed the real GPU. DATASHADER_TEST_SOFTWARE_GPU=1 accepts one.

Pages carry an import map for the bare `datashader-wasm` specifier of src/wasm.js, served
from the built crates/datashader-wasm/pkg under /_wasm/.
"""

import http.server
import os
import sys
import threading
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
WASM_PKG = ROOT.parent.parent / "crates" / "datashader-wasm" / "pkg"
FIXTURES = ROOT.parent.parent / "tests" / "fixtures"
MODULE = os.environ.get("DATASHADER_JS_MODULE", "src/datashader.js")
BUNDLES = ("dist/datashader.mjs", "dist/datashader.min.mjs")


def gpu_args(platform=sys.platform):
    """Chromium flags that give headless WebGPU the real GPU on `platform`.

    Without them headless Chromium falls back to a SwiftShader software adapter: macOS needs
    ANGLE on Metal, Linux needs ANGLE on Vulkan and the GPU blocklist ignored.
    """
    if os.environ.get("DATASHADER_TEST_WEBGPU") == "0":
        return ["--disable-blink-features=WebGPU"]
    if platform == "darwin":
        return ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"]
    if platform.startswith("linux"):
        return [
            "--enable-unsafe-webgpu",
            "--ignore-gpu-blocklist",
            "--use-angle=vulkan",
            "--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan",
        ]
    return ["--enable-unsafe-webgpu"]


GPU_ARGS = gpu_args()


def secure_origin_args(url):
    """Flags that let a page from `url` use WebGPU when it is not a secure context.

    navigator.gpu only exists in secure contexts: https, localhost and 127.0.0.1. A plain http
    page from another machine (a server on the LAN) needs its origin marked as secure, which
    Playwright's headless shell ignores: launch with ``channel="chromium"`` (new headless).
    """
    parts = urlsplit(url)
    if (
        parts.scheme != "http"
        or parts.hostname in ("localhost", "127.0.0.1", "::1")
        or (parts.hostname or "").endswith(".localhost")
    ):
        return []
    return [f"--unsafely-treat-insecure-origin-as-secure={parts.scheme}://{parts.netloc}"]


# Resolves to null without an adapter, else what the adapter says about itself.
ADAPTER_JS = """async () => {
  if (!navigator.gpu) return null;
  const a = await navigator.gpu.requestAdapter();
  if (!a) return null;
  const i = a.info ?? (a.requestAdapterInfo ? await a.requestAdapterInfo() : {});
  return {vendor: i.vendor ?? '', architecture: i.architecture ?? '', device: i.device ?? '',
          description: i.description ?? '', fallback: !!(a.isFallbackAdapter || i.isFallbackAdapter)};
}"""

SOFTWARE_ADAPTERS = ("swiftshader", "llvmpipe", "lavapipe")


def describe_adapter(info):
    return " ".join(
        v for k in ("vendor", "architecture", "device", "description") if (v := info.get(k))
    )


def is_software_adapter(info):
    text = describe_adapter(info).lower()
    return info.get("fallback", False) or any(name in text for name in SOFTWARE_ADAPTERS)


def check_real_gpu(info):
    """Fail when `info` is a software adapter, unless DATASHADER_TEST_SOFTWARE_GPU=1."""
    if info is None or os.environ.get("DATASHADER_TEST_SOFTWARE_GPU") == "1":
        return
    if is_software_adapter(info):
        pytest.fail(
            f"WebGPU adapter is a software renderer ({describe_adapter(info) or 'fallback'}); "
            f"Chromium was launched with {GPU_ARGS}. Set DATASHADER_TEST_SOFTWARE_GPU=1 to "
            "accept it, or DATASHADER_TEST_WEBGPU=0 to run without WebGPU.",
            pytrace=False,
        )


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
        if path.startswith("/_fixtures/"):
            return str(FIXTURES / path.split("?")[0].removeprefix("/_fixtures/"))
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


def enable_worker(page, **options):
    """Register the 'worker' backend in `page` with `options` (src/ modules only).

    Skips for a bundle under test, which has no worker entry, or an unbuilt datashader-wasm.
    """
    if not MODULE.startswith("src/"):
        pytest.skip("the worker backend is only in src/ (datashader-js/worker)")
    if not (WASM_PKG / "datashader_wasm_bg.wasm").exists():
        pytest.skip("datashader-wasm is not built (npm run build)")
    page.evaluate(
        """async (options) => {
          window.dsw = await import(new URL('/src/worker.js', location.href).href);
          dsw.registerWorkerBackend(options);
        }""",
        options,
    )


@pytest.fixture
def ds_page(browser_gpu, static_server):
    """A page with the module under test imported as window.ds."""
    page = open_ds_page(browser_gpu, static_server)
    yield page
    page.close()


@pytest.fixture(scope="session")
def gpu_adapter(browser_gpu, static_server):
    """The adapter Chromium hands out (vendor, architecture, ...), or None without WebGPU."""
    page = browser_gpu.new_page()
    page.goto(f"{static_server}/blank.html")
    info = page.evaluate(ADAPTER_JS)
    page.close()
    return info


@pytest.fixture(scope="session")
def webgpu_available(gpu_adapter):
    return gpu_adapter is not None


@pytest.fixture(autouse=True)
def real_gpu(request):
    if request.node.get_closest_marker("gpu") is not None:
        check_real_gpu(request.getfixturevalue("gpu_adapter"))


@pytest.fixture
def require_webgpu(gpu_adapter):
    if gpu_adapter is None:
        pytest.skip("no WebGPU adapter in this browser")
    check_real_gpu(gpu_adapter)
