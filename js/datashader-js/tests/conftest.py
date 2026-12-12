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

import os

import pytest
from playwright.sync_api import sync_playwright

from browser_utils import (
    ADAPTER_JS,
    FIXTURES,
    GPU_ARGS,
    JS_PAGE,
    JS_ROOT,
    WASM_PKG,
    JsHandler,
    check_real_gpu,
    js_static_server,
)
from browser_utils import (
    open_ds_page as _open_ds_page,
)

ROOT = JS_ROOT
PAGE = JS_PAGE
_Handler = JsHandler
MODULE = os.environ.get("DATASHADER_JS_MODULE", "src/datashader.js")
BUNDLES = ("dist/datashader.mjs", "dist/datashader.min.mjs")

__all__ = [
    "BUNDLES",
    "FIXTURES",
    "GPU_ARGS",
    "MODULE",
    "PAGE",
    "ROOT",
    "WASM_PKG",
    "_Handler",
    "enable_wasm",
    "enable_worker",
    "open_ds_page",
]


def pytest_collection_modifyitems(items):
    for item in items:
        params = getattr(item, "callspec", None)
        if "require_webgpu" in item.fixturenames or (params is not None and params.params.get("backend") == "webgpu"):
            item.add_marker(pytest.mark.gpu)


@pytest.fixture(scope="session")
def static_server():
    url, srv = js_static_server()
    yield url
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
    return _open_ds_page(browser, base, module=module)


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
