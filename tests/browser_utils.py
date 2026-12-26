"""Shared Playwright, WebGPU, and static HTTP server helpers for browser tests and scripts.

DATASHADER_TEST_WEBGPU=0 launches Chromium with WebGPU disabled, so 'auto' resolves without it
and no software adapter is picked up on machines without a GPU (CI).

`gpu` tests fail when Chromium hands out a software adapter (SwiftShader, llvmpipe, lavapipe),
since that means the launch flags missed the real GPU. DATASHADER_TEST_SOFTWARE_GPU=1 accepts one.
"""

import http.server
import os
import socket
import sys
import threading
from pathlib import Path
from urllib.parse import unquote, urlsplit

REPO = Path(__file__).resolve().parent.parent
JS_ROOT = REPO / "js" / "datashader-js"
WASM_PKG = REPO / "crates" / "datashader-wasm" / "pkg"
FIXTURES = REPO / "tests" / "fixtures"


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
    return " ".join(v for k in ("vendor", "architecture", "device", "description") if (v := info.get(k)))


def is_software_adapter(info):
    text = describe_adapter(info).lower()
    return info.get("fallback", False) or any(name in text for name in SOFTWARE_ADAPTERS)


def check_real_gpu(info):
    """Fail when `info` is a software adapter, unless DATASHADER_TEST_SOFTWARE_GPU=1."""
    if info is None or os.environ.get("DATASHADER_TEST_SOFTWARE_GPU") == "1":
        return
    if is_software_adapter(info):
        import pytest

        pytest.fail(
            f"WebGPU adapter is a software renderer ({describe_adapter(info) or 'fallback'}); "
            f"Chromium was launched with {GPU_ARGS}. Set DATASHADER_TEST_SOFTWARE_GPU=1 to "
            "accept it, or DATASHADER_TEST_WEBGPU=0 to run without WebGPU.",
            pytrace=False,
        )


def free_port():
    """An unused localhost port, so concurrent runs don't collide."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def static_server(directory, port=0):
    """A localhost server over `directory`; returns (base url, list of requested paths, server)."""
    requests = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(directory), **kwargs)

        def do_GET(self):
            requests.append(self.path)
            super().do_GET()

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}", requests, srv


JS_PAGE = (
    b"<!doctype html><html><head><script type='importmap'>"
    b'{"imports": {"@holoviz/datashader-wasm": "/_wasm/datashader_wasm.js",'
    b' "@holoviz/datashader-wasm/inline": "/_wasm/datashader_wasm_inline.js"}}'
    b"</script></head><body><canvas id='c'></canvas></body></html>"
)


class JsHandler(http.server.SimpleHTTPRequestHandler):
    """Serves js/datashader-js with /_wasm/, /_fixtures/, and an import-mapped /blank.html."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(JS_ROOT), **kwargs)

    def translate_path(self, path):
        clean = unquote(path.split("?", 1)[0].split("#", 1)[0])
        for prefix, root in (("/_wasm/", WASM_PKG), ("/_fixtures/", FIXTURES)):
            if clean.startswith(prefix):
                root_resolved = root.resolve()
                p = (root_resolved / clean.removeprefix(prefix)).resolve()
                return str(p) if p.is_relative_to(root_resolved) else ""
        return super().translate_path(path)

    def do_GET(self):
        if self.path.split("?")[0] == "/blank.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(JS_PAGE)
        else:
            super().do_GET()

    def log_message(self, *args):
        pass


def js_static_server(port=0):
    """A localhost server for datashader-js; returns (base url, server)."""
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), JsHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}", srv


def open_ds_page(browser, base, module="src/datashader.js"):
    """A localhost page (secure context) with `module` imported as window.ds."""
    if not (JS_ROOT / module).exists():
        import pytest

        pytest.skip(f"{module} is not built (npm run build)")
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"{base}/blank.html")
    page.evaluate(f"async () => {{ window.ds = await import('{base}/{module}'); }}")
    page.errors = errors
    return page
