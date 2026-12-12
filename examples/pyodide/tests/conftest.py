"""Fixtures for the Pyodide example tests."""

import sys
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[3]
BOKEH_TESTS = REPO / "python" / "datashader-bokeh" / "tests"
BOKEH_EXAMPLES = REPO / "examples" / "bokeh"
for path in (REPO / "tests", BOKEH_TESTS, BOKEH_EXAMPLES):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from browser_utils import ADAPTER_JS, GPU_ARGS, check_real_gpu, static_server  # noqa: E402

__all__ = ["REPO", "static_server"]


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs a WebGPU adapter in headless Chromium")
    config.addinivalue_line("markers", "slow: boots Pyodide from its CDN; deselected unless -m names it")


def pytest_collection_modifyitems(config, items):
    if "slow" in config.getoption("markexpr"):
        return
    slow = [item for item in items if item.get_closest_marker("slow")]
    if slow:
        config.hook.pytest_deselected(items=slow)
        items[:] = [item for item in items if not item.get_closest_marker("slow")]


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(args=GPU_ARGS)
        yield b
        b.close()


@pytest.fixture(scope="session")
def gpu_adapter(browser, tmp_path_factory):
    """The adapter Chromium hands out (vendor, architecture, ...), or None without WebGPU."""
    pages_dir = tmp_path_factory.mktemp("pages")
    (pages_dir / "blank.html").write_text("<!doctype html><html><body></body></html>")
    url, _, srv = static_server(pages_dir)
    try:
        page = browser.new_page()
        page.goto(f"{url}/blank.html")
        info = page.evaluate(ADAPTER_JS)
        page.close()
        return info
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture(autouse=True)
def real_gpu(request):
    if request.node.get_closest_marker("gpu") is not None:
        check_real_gpu(request.getfixturevalue("gpu_adapter"))
