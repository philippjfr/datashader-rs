"""A HoloViews hybrid plot under ``panel serve`` writes its frames without Bokeh's document lock.

The app holds the server's socket write of one aggregate frame, as a socket whose buffers are
full does until the link has carried the frame, and checks whether a locked session callback
scheduled meanwhile runs before the write completes.
"""

import json
import os
import textwrap

import pytest

pytest.importorskip("holoviews")

from helpers import bokeh_serve  # noqa: E402
from test_server_aggregation import WAIT_SETTLED, open_raw, set_view  # noqa: E402

TESTS = os.path.dirname(os.path.abspath(__file__))
HOLD_SECONDS = 4

APP = textwrap.dedent(
    """
    import asyncio
    import json
    import sys
    import time
    from pathlib import Path

    sys.path.insert(0, {tests!r})

    import holoviews as hv
    import panel as pn
    from tornado.websocket import WebSocketHandler

    import datashader_bokeh.holoviews as dsh
    from test_holoviews_hybrid import served_data

    OUT = Path(__file__).parent
    HOLD_SECONDS = {hold}

    async def hold(handler, nbytes):
        \"\"\"Keeps the write pending for HOLD_SECONDS, or until a locked callback has run.\"\"\"
        doc = handler.connection.session.document
        loop = asyncio.get_running_loop()
        ran = asyncio.Event()
        t0 = time.perf_counter()
        doc.add_next_tick_callback(lambda: loop.call_soon_threadsafe(ran.set))
        try:
            await asyncio.wait_for(ran.wait(), HOLD_SECONDS)
        except TimeoutError:
            pass
        name = doc.session_context.request.arguments["name"][0].decode()
        result = {{"tick_ran": ran.is_set(), "ms": (time.perf_counter() - t0) * 1000, "bytes": nbytes}}
        (OUT / f"{{name}}.json").write_text(json.dumps(result))

    if not hasattr(WebSocketHandler, "_held_write"):
        write_message = WebSocketHandler._held_write = WebSocketHandler.write_message

        def held_write(self, message, binary=False):
            # The second frame of each socket, after the first view has drawn; later writes on
            # the socket wait behind it, as they would behind a frame the kernel has not taken.
            gate = getattr(self, "_gate", None)
            if gate is None and binary and bytes(message[:4]) == b"DSAG":
                self._frames = getattr(self, "_frames", 0) + 1
                if self._frames == 2:
                    gate = asyncio.ensure_future(hold(self, len(message)))
            if gate is None:
                return write_message(self, message, binary)

            async def after():
                await gate
                await write_message(self, message, binary)

            self._gate = future = asyncio.ensure_future(after())
            future.add_done_callback(lambda f: setattr(self, "_gate", None) if self._gate is f else None)
            return future

        WebSocketHandler.write_message = held_write

    pn.extension()
    hv.extension("bokeh")
    dsh.register()
    args = pn.state.session_args
    options = dict(preview_frames=False, client_rows_allowed=False)
    if args.get("unlocked", [b"1"])[0] == b"0":
        options["unlocked"] = None
    points = hv.Points(served_data(), ["x", "y"], ["cat"]).opts(
        color="cat", width=500, height=400, xlim=(-4, 4), ylim=(-3, 4),
        server_threshold=50_000, datashade_threshold=10_000, hybrid_options=options,
    )
    pn.pane.HoloViews(points).servable()
    """
)


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    # Not at collection: Panel adds its script to every page Bokeh renders after it is imported.
    pytest.importorskip("panel")
    d = tmp_path_factory.mktemp("hv_unlocked")
    (d / "main.py").write_text(APP.format(tests=TESTS, hold=HOLD_SECONDS))
    with bokeh_serve(d, command="panel") as (url, log):
        yield url, d
    assert "Traceback" not in log.read_text(), log.read_text()


def held_frame(browser, app, name, unlocked):
    url, d = app
    pg = open_raw(browser, f"{url}?name={name}&unlocked={int(unlocked)}")
    try:
        pg.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        # The next frame's write is held; the frame still arrives once it is released.
        set_view(pg, (-2, 2), (-1, 2))
        assert not pg.errors, pg.errors
    finally:
        pg.close()
    return json.loads((d / f"{name}.json").read_text())


@pytest.mark.datashader_rs
def test_a_pending_frame_write_does_not_hold_the_document_lock(browser, app):
    from datashader_bokeh.holoviews import _panel_unlocked

    if _panel_unlocked() is None:
        pytest.skip("Panel 1.10 writes the changes of a locked callback inside the lock")
    result = held_frame(browser, app, "unlocked", True)
    assert result["tick_ran"] and result["ms"] < HOLD_SECONDS * 1000 / 2, result


@pytest.mark.datashader_rs
def test_without_unlocked_the_pending_write_holds_the_document_lock(browser, app):
    # The control: Bokeh writes the frame inside its lock, so the callback waits for the write.
    result = held_frame(browser, app, "locked", False)
    assert not result["tick_ran"], result


@pytest.mark.parametrize(
    "version, supported", [("1.10.0", False), ("1.10.3", False), ("1.11.0", True), ("1.11.2", True), ("1.12.0a1", True)]
)
def test_the_plot_unlocks_only_from_panel_1_11(monkeypatch, version, supported):
    pn = pytest.importorskip("panel")
    from datashader_bokeh.holoviews import _panel_unlocked, _PanelUnlocked

    monkeypatch.setattr(pn, "__version__", version)
    unlocked = _panel_unlocked()
    assert isinstance(unlocked, _PanelUnlocked) if supported else unlocked is None
