"""The Pyodide example: Pyodide installs Bokeh and the datashader-bokeh wheel with micropip and
renders the figure through BokehJS from the CDN and the extension from the wheel.

Needs a built examples/pyodide/dist (`pixi run -e bokeh build-pyodide`) and network access to
the Pyodide CDN, PyPI and cdn.bokeh.org; deselected unless `-m slow` (`pixi run -e bokeh
test-pyodide`). DATASHADER_TEST_PORT picks the server's port (default: any free one).
"""

import os
import sys
import time

import pytest

from browser_utils import static_server
from conftest import REPO
from helpers import BACKENDS, FRAME_JS, HELPER_JS, WAIT_FRAME, compare, grab_frame, reference
from test_hover import hover, pick_cells, ref_agg

EXAMPLE = REPO / "examples" / "pyodide"
DIST = EXAMPLE / "dist"
N = 1_000_000
# Pyodide, its packages, Bokeh and BokehJS are fetched on every page load.
BOOT_TIMEOUT = 240_000

pytestmark = pytest.mark.slow

sys.path.insert(0, str(EXAMPLE))
from app import make_data  # noqa: E402


@pytest.fixture(scope="module")
def site():
    if not (DIST / "index.html").exists() or not list(DIST.glob("*.whl")):
        pytest.skip("examples/pyodide/dist not built (pixi run -e bokeh build-pyodide)")
    url, _, srv = static_server(DIST, port=int(os.environ.get("DATASHADER_TEST_PORT", 0)))
    yield url
    srv.shutdown()
    srv.server_close()


@pytest.fixture(scope="module")
def data():
    return make_data(N)


@pytest.mark.parametrize("backend", BACKENDS)
def test_pyodide_page_matches_datashader(browser, site, data, backend):
    page = browser.new_page(viewport={"width": 1000, "height": 800})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    try:
        t0 = time.monotonic()
        page.goto(f"{site}/?backend={backend}&n={N}")
        page.wait_for_function("document.body.dataset.ready", timeout=BOOT_TIMEOUT)
        assert page.evaluate("document.body.dataset.ready") == "1", page.inner_text("#status")
        page.evaluate(HELPER_JS)
        page.wait_for_function(WAIT_FRAME, arg=1, timeout=60_000)
        print(f"{backend}: first frame after {time.monotonic() - t0:.1f} s")

        geo = page.evaluate(FRAME_JS)
        assert geo["active_backend"] == backend
        arr, geo = grab_frame(page)
        h, w = arr.shape[:2]
        same, mae = compare(arr, reference(data, geo["xr"], geo["yr"], w, h, cmap="fire"))
        print(f"{backend}: {same:.4f} within 8/255, mean abs error {mae:.2f}")
        assert same > 0.99

        # The hover tool reads the aggregate: its count matches datashader's in a few cells.
        page.evaluate(
            """() => {
              const {view} = window.__ds()
              const tool = [...view.tool_views.values()].find(t => t.ttmodels != null && t.stats != null)
              tool.model.tooltips = [["col", "$col"], ["row", "$row"], ["value", "@value{0}"]]
            }"""
        )
        counts, unsure = ref_agg(data, geo, "count")
        for col, row in pick_cells(counts, unsure, "count", k=3):
            tip = hover(page, col, row)
            assert tip["visible"], (col, row, tip)
            rows = dict(tip["rows"])
            c, r = int(rows["col"]), int(rows["row"])
            assert abs(c - col) <= 1 and abs(r - row) <= 1, (col, row, rows)
            assert int(rows["value"]) == counts[r, c], (c, r, rows)
        assert not errors, errors
    finally:
        page.close()
