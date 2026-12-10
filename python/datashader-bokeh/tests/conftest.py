"""Fixtures: a static server over an empty directory of test pages and one headless Chromium.

Pages are written by `bokeh.embed.file_html` with INLINE resources into a fresh directory, and
the server serves nothing else, so every rendering test also checks that the output is
self-contained.
"""

import http.server
import importlib.util
import os
import sys
import threading
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[3]
EXAMPLES = REPO / "examples" / "bokeh"
sys.path.insert(0, str(EXAMPLES))

# Server-side tests use datashader_rs. Without an install, take the in-tree build of
# `pixi run -e rust build`, for this process and the Bokeh servers the tests start.
RS_PYTHON = REPO / "crates" / "datashader-py" / "python"
if importlib.util.find_spec("datashader_rs") is None and any((RS_PYTHON / "datashader_rs").glob("_native*")):
    sys.path.insert(0, str(RS_PYTHON))
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (str(RS_PYTHON), os.environ.get("PYTHONPATH")) if p)
HAS_RS = importlib.util.find_spec("datashader_rs") is not None

# The Chromium GPU flags and the software-adapter check are shared with the datashader-js suite.
_spec = importlib.util.spec_from_file_location(
    "datashader_js_conftest", REPO / "js" / "datashader-js" / "tests" / "conftest.py"
)
_js = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_js)
GPU_ARGS = _js.GPU_ARGS


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs a WebGPU adapter in headless Chromium")
    config.addinivalue_line("markers", "slow: boots Pyodide from its CDN; deselected unless -m names it")
    config.addinivalue_line("markers", "datashader_rs: needs datashader_rs; skipped without it")
    if not HAS_RS and os.environ.get("DATASHADER_RS_REQUIRED") == "1":
        raise pytest.UsageError("DATASHADER_RS_REQUIRED=1 but datashader_rs is not importable (pixi run -e rust build)")


def pytest_collection_modifyitems(config, items):
    # The HoloViews tests import Panel, whose models add a script to every page Bokeh
    # renders afterwards in this process, so they run after the other tests.
    items.sort(key=lambda item: item.path.name.startswith("test_holoviews"))
    if not HAS_RS:
        skip = pytest.mark.skip(reason="datashader_rs is not built (pixi run -e rust build)")
        for item in items:
            if item.get_closest_marker("datashader_rs"):
                item.add_marker(skip)
    # Not addopts = "-m 'not slow'": a -m on the command line (CI's "not gpu") would replace it.
    if "slow" in config.getoption("markexpr"):
        return
    slow = [item for item in items if item.get_closest_marker("slow")]
    if slow:
        config.hook.pytest_deselected(items=slow)
        items[:] = [item for item in items if not item.get_closest_marker("slow")]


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


@pytest.fixture(scope="session")
def pages_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("pages")


@pytest.fixture(scope="session")
def server(pages_dir):
    url, _, srv = static_server(pages_dir)
    yield url
    srv.shutdown()
    srv.server_close()


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(args=GPU_ARGS)
        yield b
        b.close()


@pytest.fixture(scope="session")
def gpu_adapter(browser, server, pages_dir):
    """The adapter Chromium hands out (vendor, architecture, ...), or None without WebGPU."""
    (pages_dir / "blank.html").write_text("<!doctype html><html><body></body></html>")
    page = browser.new_page()
    page.goto(f"{server}/blank.html")
    info = page.evaluate(_js.ADAPTER_JS)
    page.close()
    return info


@pytest.fixture(autouse=True)
def real_gpu(request):
    if request.node.get_closest_marker("gpu") is not None:
        _js.check_real_gpu(request.getfixturevalue("gpu_adapter"))
