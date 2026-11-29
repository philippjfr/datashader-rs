"""The bokeh serve example: the server serves the extension and the app renders and round-trips."""

import os
import subprocess
import sys
import time
import urllib.request

import numpy as np
import pytest

from conftest import EXAMPLES
from helpers import FRAME_JS, WAIT_UPLOADS_GT, grab_frame, open_page

# Not 5077/5078, which other demos on this machine use; DSB_TEST_PORT moves it.
PORT = int(os.environ.get("DSB_TEST_PORT", "5081"))
URL = f"http://localhost:{PORT}/server_app"


@pytest.fixture(scope="module")
def bokeh_server(tmp_path_factory):
    """Starts the example app and yields the path of its log; stops the server afterwards."""
    log = tmp_path_factory.mktemp("server") / "bokeh.log"
    proc = subprocess.Popen(
        [sys.executable, "-m", "bokeh", "serve", str(EXAMPLES / "server_app"), "--port", str(PORT)],
        stdout=log.open("w"),
        stderr=subprocess.STDOUT,
    )
    try:
        for _ in range(60):
            if proc.poll() is not None:
                pytest.fail(f"bokeh serve exited with {proc.returncode}")
            try:
                urllib.request.urlopen(URL, timeout=5).close()
                break
            except OSError:
                time.sleep(1)
        else:
            pytest.fail("bokeh server did not start")
        yield log
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(10)


def test_server_app_renders_and_round_trips(bokeh_server, browser):
    pg = open_page(browser, URL)
    try:
        ext = [
            u
            for u in pg.evaluate("() => performance.getEntriesByType('resource').map(e => e.name)")
            if "/static/extensions/datashader_bokeh/" in u
        ]
        assert ext, "the extension bundle was not loaded from the server's extension route"
        arr, geo = grab_frame(pg)
        assert (arr[..., :3].sum(axis=-1) < 3 * 240).mean() > 0.1
        assert geo["active_backend"] in ("webgpu", "cpu")
        # active_backend syncs back to Python, whose callback writes it into the status Div.
        status = f"<b>backend:</b> {geo['active_backend']}"
        pg.wait_for_function(
            "(s) => [...Bokeh.documents[0].all_models].some(m => typeof m.text == 'string' && m.text.includes(s))",
            arg=status,
            timeout=30000,
        )
        # A widget change goes to the server, whose callback sets values and agg on the renderer.
        uploads = geo["stats"]["uploads"]
        pg.evaluate(
            "() => { const s = [...Bokeh.documents[0].all_models].find(m => m.title == 'agg'); s.value = 'mean' }"
        )
        pg.wait_for_function(WAIT_UPLOADS_GT, arg=uploads, timeout=30000)
        state = pg.evaluate(FRAME_JS)
        model = pg.evaluate("() => { const m = window.__ds().r.model; return [m.agg, m.values] }")
        assert model == ["mean", "v"]
        after, _ = grab_frame(pg)
        hh, ww = min(arr.shape[0], after.shape[0]), min(arr.shape[1], after.shape[1])
        assert np.abs(arr[:hh, :ww].astype(int) - after[:hh, :ww].astype(int)).mean() > 5
        assert state["stats"]["frames"] > geo["stats"]["frames"]
        assert not pg.errors, pg.errors
    finally:
        pg.close()
    assert "Error running application handler" not in bokeh_server.read_text(), bokeh_server.read_text()
