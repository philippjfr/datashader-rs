"""The Reset tool clears a DatashaderRenderer's selection, like Bokeh's for glyph renderers.

With the plot's reset_policy "standard" the selection and its highlight go and Python sees
selection None, in client, server and hybrid mode and through a HoloViews Selection1D stream;
with "event_only" the selection stays.
"""

import socket
import subprocess
import sys
import textwrap
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from bokeh.embed import file_html
from bokeh.models import ColumnDataSource, ResetTool
from bokeh.plotting import figure
from bokeh.resources import INLINE

from datashader_bokeh import DatashaderRenderer
from helpers import HELPER_JS, WAIT_FRAMES_GT, grab_frame, open_page

TESTS = Path(__file__).resolve().parent

RESET = '[title="Reset"]'


def halves(frame):
    h, w = frame.shape[:2]
    pad = w // 10
    left = frame[:, pad : w // 2 - pad, :3].reshape(-1, 3).mean(axis=0)
    right = frame[:, w // 2 + pad : w - pad, :3].reshape(-1, 3).mean(axis=0)
    return left, right


def selected_page(pages_dir, server, name, backend, reset_policy):
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, 500_000)
    y = rng.uniform(0, 1, 500_000)
    fig = figure(width=400, height=300, x_range=(0, 1), y_range=(0, 1), tools="", reset_policy=reset_policy)
    fig.add_tools(ResetTool())
    r = DatashaderRenderer(
        source=ColumnDataSource({"x": x, "y": y}),
        x="x",
        y="y",
        backend=backend,
        cmap=["green", "green"],
        selection_color="blue",
        nonselection_color="red",
        nonselection_alpha=0.4,
    )
    r.set_selection(x < 0.5)
    fig.renderers.append(r)
    (pages_dir / f"{name}.html").write_text(file_html(fig, INLINE, "test"))
    return f"{server}/{name}.html"


@pytest.mark.parametrize("backend", [pytest.param("webgpu", marks=pytest.mark.gpu), "wasm"])
def test_reset_clears_the_selection_and_its_highlight(browser, server, pages_dir, backend):
    pg = open_page(browser, selected_page(pages_dir, server, f"reset_{backend}", backend, "standard"))
    try:
        left, right = halves(grab_frame(pg)[0])
        assert left[2] > 230 and right[0] > 240, (left, right)
        frames = pg.evaluate("() => window.__ds().r.stats.frames")
        pg.locator(RESET).click()
        pg.wait_for_function("() => window.__ds().r.model.selection == null", timeout=10000)
        pg.wait_for_function(WAIT_FRAMES_GT, arg=frames, timeout=10000)
        left, right = halves(grab_frame(pg)[0])
        assert np.abs(left - right).max() < 10 and left[1] > left[0] + 50, (left, right)
        assert pg.evaluate("() => window.__ds().r.model.selection_id") >= 0
        assert not pg.errors, pg.errors
    finally:
        pg.close()


def test_event_only_reset_keeps_the_selection(browser, server, pages_dir):
    pg = open_page(browser, selected_page(pages_dir, server, "reset_event_only", "wasm", "event_only"))
    try:
        pg.evaluate(
            """() => { const {view} = window.__ds()
            window.__resets = 0
            view.model.on_event("reset", () => { window.__resets++ }) }"""
        )
        pg.locator(RESET).click()
        pg.wait_for_function("() => window.__resets == 1", timeout=10000)
        assert pg.evaluate("() => window.__ds().r.model.selection != null")
        left, right = halves(grab_frame(pg)[0])
        assert left[2] > 230 and right[0] > 240, (left, right)
        assert not pg.errors, pg.errors
    finally:
        pg.close()


APP = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {tests!r})
    import numpy as np
    from bokeh.io import curdoc
    from bokeh.models import ColumnDataSource
    from bokeh.plotting import figure

    from datashader_bokeh import DatashaderRenderer, ViewportHybrid
    import server_stub

    N = 50_000
    rng = np.random.default_rng(5)
    pts = rng.normal(0, 1, (N, 2))
    data = {{"x": pts[:, 0], "y": pts[:, 1]}}
    mode = curdoc().session_context.request.arguments["mode"][0].decode()

    def report(index):
        print("SELECTION", mode, "none" if index is None else len(index), flush=True)

    if mode == "holoviews":
        import holoviews as hv
        hv.extension("bokeh")
        from datashader_bokeh.holoviews import register
        register()
        el = hv.Points(data, ["x", "y"]).opts(
            datashade_threshold=0, points_threshold=0, tools=["box_select"], active_tools=["box_select"],
            width=500, height=400, xlim=(-4, 4), ylim=(-4, 4),
        )
        stream = hv.streams.Selection1D(source=el)
        stream.add_subscriber(lambda index: report(index))
        hv.renderer("bokeh").server_doc(el, doc=curdoc())
    else:
        fig = figure(width=500, height=400, x_range=(-4, 4), y_range=(-4, 4), tools="reset")
        if mode == "client":
            r = DatashaderRenderer(source=ColumnDataSource(data), x="x", y="y", backend="wasm")
        else:
            r = DatashaderRenderer(x="x", y="y", backend="wasm")
            if mode == "server":
                r.aggregation = "server"
                r.on_aggregate_request(lambda request: server_stub.aggregate(data, request))
            else:
                index = server_stub.ScanIndex(pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32))
                ViewportHybrid(r, data, aggregate=server_stub.aggregate, index=index, budget=1_000)
        r.set_selection(pts[:, 0] < 0)
        r.on_change("selection", lambda attr, old, new: report(None if new is None else r.selection_mask(N).nonzero()[0]))
        fig.renderers.append(r)
        curdoc().add_root(fig)
    """
)


@pytest.fixture(scope="module")
def reset_server(tmp_path_factory):
    d = tmp_path_factory.mktemp("reset_app")
    (d / "main.py").write_text(APP.format(tests=str(TESTS)))
    log = d / "bokeh.log"
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    url = f"http://localhost:{port}/{d.name}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "bokeh", "serve", str(d), "--port", str(port)],
        stdout=log.open("w"),
        stderr=subprocess.STDOUT,
    )
    try:
        for _ in range(60):
            if proc.poll() is not None:
                pytest.fail(f"bokeh serve exited with {proc.returncode}: {log.read_text()}")
            try:
                urllib.request.urlopen(f"{url}?mode=client", timeout=5).close()
                break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.fail("bokeh server did not start")
        yield url, log
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(10)
    assert "Error running application handler" not in log.read_text(), log.read_text()


def wait_for_log(log, line, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if line in log.read_text().splitlines():
            return
        time.sleep(0.1)
    pytest.fail(f"{line!r} not in the server log:\n{log.read_text()}")


@pytest.mark.parametrize("mode", ["client", "server", "hybrid", "holoviews"])
def test_reset_clears_the_selection_in_python(browser, reset_server, mode):
    if mode == "holoviews":
        pytest.importorskip("holoviews")
    url, log = reset_server
    pg = browser.new_page(viewport={"width": 800, "height": 600})
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    try:
        pg.goto(f"{url}?mode={mode}")
        pg.wait_for_function("window.Bokeh && Bokeh.index && Object.keys(Bokeh.index).length > 0", timeout=30000)
        pg.evaluate(HELPER_JS)
        pg.wait_for_function(
            "() => { const d = window.__ds(); return d != null && d.r.stats.frames > 0 }", timeout=30000
        )
        if mode == "holoviews":
            left, top, width, height = pg.evaluate(
                "() => { const b = window.__ds().view.frame.bbox; return [b.left, b.top, b.width, b.height] }"
            )
            box = pg.locator(".bk-Canvas, canvas").first.bounding_box()
            ox, oy = box["x"] + left, box["y"] + top
            pg.mouse.move(ox + 0.2 * width, oy + 0.2 * height)
            pg.mouse.down()
            pg.mouse.move(ox + 0.6 * width, oy + 0.7 * height, steps=4)
            pg.mouse.up()
            pg.wait_for_function("() => window.__ds().r.model.selection != null", timeout=10000)
            deadline = time.monotonic() + 10
            while not any(
                ln.startswith("SELECTION holoviews ") and ln != "SELECTION holoviews 0"
                for ln in log.read_text().splitlines()
            ):
                assert time.monotonic() < deadline, log.read_text()
                time.sleep(0.1)
            expected = f"SELECTION {mode} 0"
        else:
            assert pg.evaluate("() => window.__ds().r.model.selection != null")
            expected = f"SELECTION {mode} none"
        pg.locator(RESET).click()
        pg.wait_for_function("() => window.__ds().r.model.selection == null", timeout=10000)
        wait_for_log(log, expected)
        assert not errors, errors
    finally:
        pg.close()
