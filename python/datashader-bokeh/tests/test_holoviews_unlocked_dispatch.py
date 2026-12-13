"""Frames written with Panel's ``unlocked`` in a real Bokeh server session.

A DatashaderRenderer is served by ``pn.serve`` in this process. Its session's connection is
replaced by a fake one that records each message in the order the socket would write it and can
hold the write of a frame, as a socket whose buffers are full does until the link has carried
it. Both the Tornado write lock and the one of Bokeh's ASGI transport are used. The answers come
from the renderer's background thread and are set in Bokeh's locked callbacks, with Panel's
dispatch and the plot's ``unlocked`` (see ``datashader_bokeh.holoviews._panel_unlocked``).

The module is named for the HoloViews tests, so it runs after the browser tests: importing Panel
adds its script to every page Bokeh renders afterwards.
"""

import asyncio
import contextvars
import socket
import threading
import time
import urllib.request

import numpy as np
import pytest

pytest.importorskip("holoviews")

from datashader_bokeh import DatashaderRenderer  # noqa: E402
from test_server_aggregation import request  # noqa: E402

SETTLE = 0.3


def wait_until(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError("condition not met")
        time.sleep(0.01)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeSocket:
    """Records messages in write order; ``hold_frame`` holds the write of the n-th frame."""

    def __init__(self, asgi):
        if asgi:
            from bokeh.server.asgi import _WriteLock

            self.write_lock = _WriteLock()
        else:
            import tornado.locks

            self.write_lock = tornado.locks.Lock()
        self.messages = []
        self.frames = 0
        self.hold_frame = None
        self.held = None

    async def write(self, message):
        events = message.content["events"]
        if any(e.get("attr") == "aggregate_response" for e in events):
            self.frames += 1
            if self.frames == self.hold_frame:
                self.held = asyncio.Event()
                await self.held.wait()
        self.messages.append([(e.get("attr", e.get("kind")), e.get("new")) for e in events])

    def waiters(self):
        lock = self.write_lock
        inner = getattr(lock, "_lock", None)
        waiters = getattr(inner, "_waiters", None) if inner is not None else lock._block._waiters
        return len(waiters or ())


class FakeConnection:
    def __init__(self, asgi):
        from bokeh.protocol import Protocol

        self._socket = FakeSocket(asgi)
        self.protocol = Protocol()

    async def send_message(self, message):
        # As Bokeh's WSHandler and its ASGI transport write a message.
        with await self._socket.write_lock.acquire():
            await self._socket.write(message)


class Served:
    """One session of a served renderer, with a fake connection."""

    def __init__(self, server, doc, models, asgi, monkeypatch):
        from panel.io.document import extra_socket_handlers
        from panel.io.state import state

        self.server, self.doc, self.models = server, doc, models
        self.r = models["renderer"]
        self.session = doc.session_context.session
        self.loop = doc.session_context.server_context.application_context.io_loop.asyncio_loop
        self.conn = FakeConnection(asgi)
        self.socket = self.conn._socket
        monkeypatch.setitem(state._loaded, doc, True)
        monkeypatch.setitem(state._connected, doc, True)
        monkeypatch.setattr(self.session, "_subscribed_connections", {self.conn})
        monkeypatch.setitem(
            extra_socket_handlers,
            FakeSocket,
            lambda conn, msg=None: [asyncio.ensure_future(conn._socket.write(msg))],
        )
        doc.models.flush_synced()
        self.calls, self.answered = [], []
        self.r.on_aggregate_answered(lambda q: self.answered.append(q["id"]))

    def aggregate(self, q):
        self.calls.append(q["id"])
        return np.full((q["height"], q["width"], 2), q["id"], np.uint32)

    def on_loop(self, func):
        """Runs ``func`` on the server's loop in a fresh context, outside the document lock."""
        done = threading.Event()

        def run():
            try:
                func()
            finally:
                done.set()

        self.loop.call_soon_threadsafe(run, context=contextvars.Context())
        assert done.wait(5)

    def locked(self, func, *args):
        """Runs ``func(*args)`` in a locked callback, as Bokeh runs a browser patch."""

        async def run():
            await self.session.with_document_locked(func, *args)

        asyncio.run_coroutine_threadsafe(run(), self.loop).result(5)

    def ask(self, rid):
        self.locked(lambda: self.r._answer(request(id=rid)))

    def release_frame(self):
        held = self.socket.held
        self.loop.call_soon_threadsafe(held.set)

    def tick_runs(self):
        """Whether a locked next-tick callback runs within a second."""
        ran = threading.Event()
        self.doc.add_next_tick_callback(ran.set)
        return ran.wait(1)

    def frames(self):
        return [m for m in self.socket.messages if any(a == "aggregate_response" for a, _ in m)]


@pytest.fixture
def serve(monkeypatch):
    pn = pytest.importorskip("panel")
    from bokeh.layouts import column
    from bokeh.models import Div
    from bokeh.plotting import figure

    from datashader_bokeh.holoviews import _panel_unlocked

    if _panel_unlocked() is None:
        pytest.skip("Panel writes frames from locked callbacks without the lock from 1.11")
    servers = []

    def start(asgi=False, setup=None):
        sessions = []

        def app():
            fig = figure(width=200, height=150)
            r = DatashaderRenderer(
                aggregation="server", x="x", y="y", values="v", agg="count_cat", category="cat", categories=["a", "b"]
            )
            fig.renderers.append(r)
            div = Div(text="")
            models = {"renderer": r, "div": div, "figure": fig}
            sessions.append((pn.state.curdoc, models))
            return pn.pane.Bokeh(column(fig, div))

        port = free_port()
        server = pn.serve({"/": app}, port=port, threaded=True, show=False, start=True)
        servers.append(server)
        wait_until(lambda: _get(f"http://127.0.0.1:{port}/"))
        wait_until(lambda: bool(sessions))
        doc, models = sessions[0]
        served = Served(server, doc, models, asgi, monkeypatch)
        r = models["renderer"]
        if setup is not None:
            served.locked(setup, served)
        else:
            served.locked(lambda: r.on_aggregate_request(served.aggregate, background=True, unlocked=_panel_unlocked()))
        return served

    yield start
    for server in servers:
        server.stop()


def _get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status == 200
    except OSError:
        return False


@pytest.mark.parametrize("asgi", [False, True], ids=["tornado", "asgi"])
def test_a_held_frame_write_releases_the_lock_and_holds_back_the_next_answer(serve, asgi):
    s = serve(asgi=asgi)
    s.socket.hold_frame = 1
    s.ask(1)
    wait_until(lambda: s.socket.held is not None)
    # The frame waits on the socket while the session's other callbacks run.
    assert s.tick_runs()
    wait_until(lambda: not s.session._lock.locked())
    s.ask(2)
    s.ask(3)
    time.sleep(SETTLE)
    assert s.calls == [1] and s.answered == []
    s.release_frame()
    wait_until(lambda: len(s.frames()) == 2)
    wait_until(lambda: s.answered == [1, 3])
    assert s.calls == [1, 3]


@pytest.mark.parametrize("asgi", [False, True], ids=["tornado", "asgi"])
def test_a_frame_queued_behind_panel_writes_holds_back_the_next_answer(serve, asgi):
    from panel.io.document import unlocked
    from panel.io.state import set_curdoc

    s = serve(asgi=asgi)
    lock = s.socket.write_lock
    release = threading.Event()

    async def block():
        with await lock.acquire():
            await asyncio.get_running_loop().run_in_executor(None, release.wait, 10)

    asyncio.run_coroutine_threadsafe(block(), s.loop)
    wait_until(lambda: _held(lock))

    def change():
        with set_curdoc(s.doc), unlocked():
            s.models["div"].text = "first"

    # Panel's dispatcher takes this batch and waits for the socket; the frame queues behind it.
    s.on_loop(change)
    wait_until(lambda: s.socket.waiters() == 1)
    s.socket.hold_frame = 1
    s.ask(1)
    wait_until(lambda: s.calls == [1])
    time.sleep(SETTLE)
    # The answer time is set outside the lock too: while it waits for the socket, the session's
    # other callbacks run.
    try:
        assert s.tick_runs()
    finally:
        release.set()
    wait_until(lambda: s.socket.held is not None)
    # The answer time was queued behind Panel's batch and goes out with the frame, which waits.
    assert [[a for a, _ in m] for m in s.socket.messages] == [["text"]]
    s.ask(2)
    s.ask(3)
    time.sleep(SETTLE)
    assert s.calls == [1] and s.answered == []
    s.release_frame()
    wait_until(lambda: s.answered == [1, 3])
    assert s.calls == [1, 3]


def _held(lock):
    inner = getattr(lock, "_lock", None)
    return inner.locked() if inner is not None else lock._block._value == 0


def test_python_listeners_of_the_response_and_of_answered_changes_are_notified(serve):
    s = serve()
    responses, texts = [], []
    div = s.models["div"]

    def setup(served):
        from datashader_bokeh.holoviews import _panel_unlocked

        r = served.r
        r.on_aggregate_request(served.aggregate, background=True, unlocked=_panel_unlocked())
        r.on_aggregate_answered(lambda q: setattr(div, "text", f"answered {q['id']}"))
        div.on_change("text", lambda attr, old, new: texts.append(new))

    s.locked(setup, s)
    s.ask(1)
    wait_until(lambda: texts == ["answered 1"])
    # The answer time goes first in a message of its own, then the frame, then the change made
    # once it is written.
    wait_until(lambda: len(s.socket.messages) == 3)
    assert [a for a, _ in s.socket.messages[0]] == ["aggregate_timing"]
    assert s.frames() == [s.socket.messages[1]]
    assert s.socket.messages[2] == [("text", "answered 1")]

    s.locked(lambda: s.r.on_change("aggregate_response", lambda attr, old, new: responses.append(len(new))))
    s.socket.hold_frame = 2
    s.ask(2)
    wait_until(lambda: s.socket.held is not None)
    assert len(responses) == 1
    # With a Python listener the frame is sent by Bokeh, inside the lock, as without unlocked.
    assert not s.tick_runs()
    s.release_frame()
    wait_until(lambda: texts == ["answered 1", "answered 2"])


def test_a_box_replacing_another_is_cleared_before_its_rows_arrive(serve):
    from server_stub import ScanIndex

    from datashader_bokeh import ViewportHybrid
    from datashader_bokeh.holoviews import _panel_unlocked
    from test_viewport import Recorder, make

    hybrids = []

    def setup(served):
        r = DatashaderRenderer(x="x", y="y", values="v", category="cat", agg="mean", aggregation="server")
        served.models["figure"].renderers.append(r)
        served.r = r
        data = make()
        index = ScanIndex(np.asarray(data["x"], np.float32), np.asarray(data["y"], np.float32))
        hybrids.append(
            ViewportHybrid(
                r,
                data,
                aggregate=Recorder(),
                index=index,
                budget=200,
                min_margin=0.5,
                max_margin=0.5,
                background=True,
                unlocked=_panel_unlocked(),
            )
        )

    s = serve(setup=setup)
    h = hybrids[0]

    def ask(rid, lo):
        q = {
            "id": rid,
            "x_range": [lo, lo + 1],
            "y_range": [lo, lo + 1],
            "width": 40,
            "height": 30,
            "agg": "mean",
            "values": "v",
            "category": "cat",
            "categories": s.r.categories,
        }
        s.locked(lambda: s.r._answer(q))

    ask(1, 4)
    wait_until(lambda: h.shipped == 1)
    ask(2, 6)
    wait_until(lambda: h.shipped == 2 and s.r.resident_region == (5.5, 7.5, 5.5, 7.5))
    attrs = [a for m in s.socket.messages for a, _ in m]
    second = attrs.index("aggregate_response", attrs.index("aggregate_response") + 1)
    assert attrs[second:] == ["aggregate_response", "resident_region", "incoming_rows", "data", "resident_region"]
    regions = [new for m in s.socket.messages for a, new in m if a == "resident_region"]
    assert regions[-2:] == [None, [5.5, 7.5, 5.5, 7.5]]
