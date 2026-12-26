"""Fixtures: a static server over an empty directory of test pages and one headless Chromium.

Pages are written by `bokeh.embed.file_html` with INLINE resources into a fresh directory, and
the server serves nothing else, so every rendering test also checks that the output is
self-contained.
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[3]
EXAMPLES = REPO / "examples" / "bokeh"
for path in (REPO / "tests", EXAMPLES):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# Server-side tests use datashader_rs (installed into this env by `pixi run build`).
HAS_RS = importlib.util.find_spec("datashader_rs") is not None

from browser_utils import ADAPTER_JS, GPU_ARGS, check_real_gpu, static_server  # noqa: E402

__all__ = ["EXAMPLES", "GPU_ARGS", "HAS_RS", "REPO", "static_server"]


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs a WebGPU adapter in headless Chromium")
    config.addinivalue_line("markers", "datashader_rs: needs datashader_rs; skipped without it")
    if not HAS_RS and os.environ.get("DATASHADER_RS_REQUIRED") == "1":
        raise pytest.UsageError("DATASHADER_RS_REQUIRED=1 but datashader_rs is not importable (pixi run build)")


def pytest_collection_modifyitems(config, items):
    # The HoloViews tests import Panel, whose models add a script to every page Bokeh
    # renders afterwards in this process, so they run after the other tests.
    items.sort(key=lambda item: item.path.name.startswith("test_holoviews"))
    if not HAS_RS:
        skip = pytest.mark.skip(reason="datashader_rs is not built (pixi run build)")
        for item in items:
            if item.get_closest_marker("datashader_rs"):
                item.add_marker(skip)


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
    info = page.evaluate(ADAPTER_JS)
    page.close()
    return info


@pytest.fixture(autouse=True)
def real_gpu(request):
    if request.node.get_closest_marker("gpu") is not None:
        check_real_gpu(request.getfixturevalue("gpu_adapter"))


@pytest.fixture
def page(browser, built):
    from helpers import open_page

    pg = open_page(browser, built["url"])
    yield pg
    pg.close()


@pytest.fixture
def session_doc():
    """A document as a Bokeh server session's: it has a session context."""
    from helpers import in_session

    doc, _ = in_session()
    return doc


@pytest.fixture(scope="module")
def dsh():
    hv = pytest.importorskip("holoviews")
    hv.extension("bokeh")
    import datashader_bokeh.holoviews as dsh_mod

    return dsh_mod


@pytest.fixture
def registered(dsh):
    dsh.register()
    yield
    dsh.unregister()
