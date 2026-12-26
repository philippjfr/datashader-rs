"""Shared pytest fixtures for Playwright/WebGPU suites that serve js/datashader-js."""

import pytest
from playwright.sync_api import sync_playwright

from browser_utils import ADAPTER_JS, GPU_ARGS, check_real_gpu, js_static_server, open_ds_page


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


@pytest.fixture
def ds_page(browser_gpu, static_server):
    """A page with datashader-js imported as window.ds."""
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
