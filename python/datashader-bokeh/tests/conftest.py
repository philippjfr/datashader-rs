"""Fixtures: a static server over an empty directory of test pages and one headless Chromium.

Pages are written by `bokeh.embed.file_html` with INLINE resources into a fresh directory, and
the server serves nothing else, so every rendering test also checks that the output is
self-contained.
"""

import http.server
import sys
import threading
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[3]
EXAMPLES = REPO / "examples" / "bokeh"
sys.path.insert(0, str(EXAMPLES))

# Without --use-angle=metal headless Chromium on macOS falls back to a SwiftShader adapter.
GPU_ARGS = ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"]


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs a WebGPU adapter in headless Chromium")
    config.addinivalue_line("markers", "slow: boots Pyodide from its CDN; deselected unless -m names it")


def pytest_collection_modifyitems(config, items):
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
