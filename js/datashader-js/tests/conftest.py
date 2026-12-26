"""Shared fixtures: a static server for datashader-js and a Chromium launcher with WebGPU flags.

The suite imports the unbundled src/datashader.js by default. DATASHADER_JS_MODULE selects
another entry relative to the package root, e.g. dist/datashader.mjs to run every test
against the bundle (build it first with `npm run build`).

Tests that need a WebGPU adapter are marked `gpu` at collection (they request the
`require_webgpu` fixture or a `webgpu` backend parameter), so `-m "not gpu"` deselects them.
See tests/browser_utils.py for DATASHADER_TEST_WEBGPU and DATASHADER_TEST_SOFTWARE_GPU.

Pages carry an import map for `@holoviz/datashader-wasm` and `@holoviz/datashader-wasm/inline`
(imported by src/wasm.js and src/wasm_inline.js), served from crates/datashader-wasm/pkg under
/_wasm/.
"""

import os

import numpy as np
import pytest
from browser_fixtures import (  # noqa: F401
    browser_gpu,
    gpu_adapter,
    real_gpu,
    static_server,
    webgpu_available,
)

from browser_utils import WASM_PKG
from browser_utils import open_ds_page as _open_ds_page

MODULE = os.environ.get("DATASHADER_JS_MODULE", "src/datashader.js")
BUNDLES = ("dist/datashader.mjs", "dist/datashader.min.mjs")

MK_AGG_JS = """
const mkAgg = async (vals, kind, w, h, ncat = 0) => {
  const ctx = await ds.gpuContextForTests();
  const data = kind === 'count' ? Uint32Array.from(vals.map(t => t ?? 0)) : Float32Array.from(vals.map(t => t ?? NaN));
  const buf = ctx.buffer({size: Math.max(16, data.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST});
  ctx.device.queue.writeBuffer(buf, 0, data);
  return {ctx, data, agg: new ds.Aggregate({width: w, height: h, ncat, data: null,
    gpu: {buffer: buf, ctx, type: kind === 'count' ? 'u32' : 'f32', ncat, destroy: () => buf.destroy()}})};
};
"""


def nan_to_null(a):
    """Encode floats for JSON transport, turning NaN into None."""
    return [None if np.isnan(t) else float(t) for t in a]


def decode_rgba(flat, h, w):
    """Decode flat JS ImageData bytes into (h, w, 4) int32 in datashader orientation (y_min first)."""
    return np.array(flat, dtype=np.uint8).reshape(h, w, 4)[::-1].astype(np.int32)


def evaluate_with_columns(page, script, arg, cols):
    """Serve numpy arrays under /_cols/<key> while running `page.evaluate(script, arg)`."""
    body = {k: np.ascontiguousarray(a).tobytes() for k, a in cols.items()}
    page.route("**/_cols/*", lambda route: route.fulfill(body=body[route.request.url[-1]]))
    try:
        return page.evaluate(script, arg)
    finally:
        page.unroute("**/_cols/*")


def pytest_collection_modifyitems(items):
    for item in items:
        params = getattr(item, "callspec", None)
        if "require_webgpu" in item.fixturenames or (params is not None and params.params.get("backend") == "webgpu"):
            item.add_marker(pytest.mark.gpu)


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
def ds_page(browser_gpu, static_server):  # noqa: F811
    """A page with the module under test imported as window.ds."""
    page = open_ds_page(browser_gpu, static_server)
    yield page
    page.close()


@pytest.fixture
def require_webgpu(gpu_adapter):  # noqa: F811
    if gpu_adapter is None:
        pytest.skip("no WebGPU adapter in this browser")
