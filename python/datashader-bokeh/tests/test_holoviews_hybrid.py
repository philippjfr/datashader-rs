"""DatashaderPointPlot above server_threshold: rows on the server behind a ViewportHybrid.

The unit tests stand in for a Bokeh server session with a document that has a session context.
The served test runs a HoloViews app under ``panel serve`` with a lowered server_threshold and
checks the whole path: server frames, a shipped box drawn locally, markers inside it reporting
dataset rows, box and lasso selections reaching Selection1D as dataset rows, reset, and swaps
between the three modes on element updates.
"""

import logging
import os
import textwrap
import threading
import weakref

import numpy as np
import pandas as pd
import pytest

hv = pytest.importorskip("holoviews")

from bokeh.document import Document  # noqa: E402
from test_points import hover_at  # noqa: E402
from test_server_aggregation import WAIT_SETTLED, open_raw, set_view  # noqa: E402

from datashader_bokeh import DatashaderRenderer  # noqa: E402
from helpers import POINTS_STATE_JS, bokeh_serve, in_view, isolated_rows, zoom  # noqa: E402

TESTS = os.path.dirname(os.path.abspath(__file__))
ROW_COLUMN = "_ds_row"


@pytest.fixture(scope="module")
def dsh():
    hv.extension("bokeh")
    import datashader_bokeh.holoviews as dsh

    return dsh


@pytest.fixture(autouse=True)
def registered(dsh):
    dsh.register()
    yield
    dsh.unregister()


class Session:
    pass


@pytest.fixture
def session_doc():
    """A document as a Bokeh server session's: it has a session context."""
    doc = Document()
    session = Session()
    doc._session_context = weakref.ref(session)
    doc._test_session = session
    return doc


def frame(n, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "y": rng.normal(size=n),
            "v": rng.random(n),
            "c": rng.choice(["a", "b", "c"], n),
        }
    )


OPTS = {"server_threshold": 5000, "datashade_threshold": 1000, "hybrid_options": {"preview_frames": False}}


def points(n, seed=0, **opts):
    return hv.Points(frame(n, seed), ["x", "y"], ["v", "c"]).opts(**{**OPTS, **opts})


def served_plot(obj, doc):
    return hv.renderer("bokeh").instance(mode="server").get_plot(obj, doc=doc)


def ds_renderer(plot):
    (r,) = [r for r in plot.state.renderers if isinstance(r, DatashaderRenderer)]
    return r


def mode(plot):
    rs = [r for r in plot.state.renderers if isinstance(r, DatashaderRenderer)]
    if not rs:
        return "scatter"
    return "hybrid" if rs[0].aggregation == "server" else "client"


def test_above_server_threshold_in_a_session_keeps_the_rows_on_the_server(session_doc):
    plot = served_plot(points(20_000, color="c"), session_doc)
    r = ds_renderer(plot)
    assert mode(plot) == "hybrid"
    assert r.row_column == ROW_COLUMN
    assert {k: len(v) for k, v in r.source.data.items()} == {"x": 0, "y": 0, "_ds_category": 0, ROW_COLUMN: 0}
    assert r.agg == "count_cat" and r.categories == ["a", "b", "c"]
    assert r.origin is not None and r.data_bounds is not None
    hybrid = plot._hybrid
    assert hybrid.rows == 20_000
    assert hybrid.columns[ROW_COLUMN].tolist() == list(range(20_000))


def test_numeric_colour_and_labels_go_with_the_boxes(session_doc):
    plot = served_plot(points(20_000, color="v", labels="c"), session_doc)
    r = ds_renderer(plot)
    assert r.agg == "mean"
    assert set(plot._hybrid.columns) == {"x", "y", "_ds_values", "_ds_label", ROW_COLUMN}
    assert "_ds_label" in r.source.data
    # The markers' colormap spans the dataset's values, not the empty source's.
    color = plot.handles["points_renderer"].glyph.fill_color
    low, high = color.transform.low, color.transform.high
    assert 0 <= low < 0.01 and 0.99 < high <= 1


@pytest.mark.parametrize(
    "n, opts, expected",
    [
        (20_000, {}, "hybrid"),
        (5000, {}, "client"),
        (20_000, {"server_threshold": None}, "client"),
        (500, {}, "scatter"),
        (20_000, {"datashade_threshold": None}, "scatter"),
    ],
)
def test_mode_by_rows(session_doc, n, opts, expected):
    assert mode(served_plot(points(n, **opts), session_doc)) == expected


def test_default_thresholds(dsh):
    assert dsh.DatashaderPointPlot.server_threshold == 10_000_000
    assert dsh.DatashaderPointPlot.datashade_threshold == 100_000


def test_without_a_session_every_row_goes_to_the_browser_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        plot = hv.renderer("bokeh").get_plot(points(20_000))
        hv.renderer("bokeh").get_plot(points(20_000))
    assert mode(plot) == "client"
    assert len(ds_renderer(plot).source.data["x"]) == 20_000
    warnings = [r for r in caplog.records if "server_threshold" in r.getMessage()]
    # Once per plot.
    assert len(warnings) == 2
    assert "20,000 rows is above server_threshold (5,000)" in warnings[0].getMessage()


def test_a_server_mode_render_into_a_plain_document_stays_in_the_browser(caplog):
    # As Panel's save(): a server-mode renderer, a document without a session.
    with caplog.at_level(logging.WARNING):
        plot = served_plot(points(20_000), Document())
    assert mode(plot) == "client"
    assert len(ds_renderer(plot).source.data["x"]) == 20_000
    assert sum("server_threshold" in r.getMessage() for r in caplog.records) == 1


def test_the_session_document_decides_after_the_plot_is_built(session_doc, caplog):
    # HoloViews builds the plot before it sets the document: built as client mode, the plot
    # swaps to hybrid once it learns of the session, before anything was sent, and does not warn.
    with caplog.at_level(logging.WARNING):
        plot = served_plot(points(20_000), session_doc)
    assert plot.document is session_doc
    assert mode(plot) == "hybrid"
    assert len([r for r in plot.state.renderers if isinstance(r, DatashaderRenderer)]) == 1
    assert not [r for r in caplog.records if "server_threshold" in r.getMessage()]


def test_the_current_session_document_decides_while_building(session_doc, monkeypatch, dsh):
    monkeypatch.setattr(dsh, "_current_document", lambda: session_doc)
    built = []
    original = dsh.DatashaderPointPlot._swap
    monkeypatch.setattr(dsh.DatashaderPointPlot, "_swap", lambda self, *a: built.append(a) or original(self, *a))
    plot = served_plot(points(20_000), session_doc)
    assert mode(plot) == "hybrid" and not built


class FakeComm:
    id = "comm-1"


def test_a_jupyter_comm_keeps_the_rows_in_the_kernel_and_pushes_the_answers(monkeypatch):
    import panel.io.notebook

    pushed = []
    monkeypatch.setattr(panel.io.notebook, "push", lambda doc, comm, msg=None: pushed.append((comm, msg)))
    comm, doc = FakeComm(), Document()
    el = points(20_000, hybrid_options={"preview_frames": False, "budget": 100})
    plot = hv.renderer("bokeh").get_plot(el, doc=doc, comm=comm)
    assert mode(plot) == "hybrid"
    r = ds_renderer(plot)
    doc.add_root(plot.state)
    request = {"id": 0, "x_range": [-4, 4], "y_range": [-4, 4], "width": 40, "height": 30}
    request.update(agg=r.agg, values=r.values, category=r.category, categories=r.categories)
    # As Panel applies the browser's message: the browser's own change is not sent back.
    r.set_from_json("aggregate_request", request, setter=comm.id)
    assert r.aggregate_response is not None
    assert len(pushed) == 1 and pushed[0][0] is comm
    events = pushed[0][1].content["events"]
    assert [(e["attr"], e["model"]["id"]) for e in events] == [("aggregate_response", r.id)]


def test_a_jupyter_comm_pushes_the_label_answers(monkeypatch):
    import panel.io.notebook

    pushed = []
    monkeypatch.setattr(panel.io.notebook, "push", lambda doc, comm, msg=None: pushed.append((comm, msg)))
    comm, doc = FakeComm(), Document()
    el = points(20_000, color="c", labels=True, hybrid_options={"preview_frames": False, "budget": 100})
    plot = hv.renderer("bokeh").get_plot(el, doc=doc, comm=comm)
    doc.add_root(plot.state)
    labels = plot.handles["labels"]
    assert labels.server_labels
    request = {"id": 0, "x_range": [-4, 4], "y_range": [-4, 4], "width": 50, "height": 40, "previous": []}
    labels.set_from_json("label_request", request, setter=comm.id)
    assert labels.label_response["id"] == 0
    events = [e for _, msg in pushed for e in msg.content["events"]]
    assert [(e["attr"], e["model"]["id"]) for e in events] == [("label_response", labels.id)]


def test_no_comm_hybrid_in_pyodide(monkeypatch, dsh):
    monkeypatch.setattr(dsh, "_in_pyodide", lambda: True)
    plot = hv.renderer("bokeh").get_plot(points(20_000), doc=Document(), comm=FakeComm())
    assert mode(plot) == "client"


def _dmap(**opts):
    data = frame(20_000, seed=3)
    return (
        hv.DynamicMap(lambda n: hv.Points(data.iloc[:n], ["x", "y"], ["v", "c"]), kdims="n")
        .redim.values(n=[500, 3000, 8000, 20_000])
        .opts(hv.opts.Points(color="c", tools=["box_select"], **{**OPTS, **opts}))
    )


def _aggregate_threads():
    return [t for t in threading.enumerate() if t.name.startswith("datashader-aggregate")]


def test_element_updates_swap_between_the_three_modes(session_doc):
    plot = served_plot(_dmap(), session_doc)
    fig = plot.state
    seen = []
    for n in [20_000, 8000, 3000, 20_000, 500, 8000, 20_000]:
        plot.update((n,))
        seen.append(mode(plot))
        rs = [r for r in fig.renderers if isinstance(r, DatashaderRenderer)]
        assert len(rs) <= 1
        if seen[-1] == "hybrid":
            assert plot._hybrid.rows == n and plot._hybrid.renderer is rs[0]
            assert len(rs[0].source.data["x"]) == 0
        else:
            assert plot._hybrid is None
            if rs:
                assert len(rs[0].source.data["x"]) == n and rs[0].row_column is None and rs[0].origin is None
    assert seen == ["hybrid", "hybrid", "client", "hybrid", "scatter", "hybrid", "hybrid"]


def test_new_data_closes_the_previous_hybrid(session_doc):
    plot = served_plot(_dmap(), session_doc)
    plot.update((20_000,))
    first = plot._hybrid
    r = first.renderer
    plot.update((8000,))
    assert first.closed and plot._hybrid is not first and plot._hybrid.renderer is r
    assert r._aggregate_callback == plot._hybrid._answer
    # The new data's bounds, not the old ones.
    x = plot._hybrid.columns["x"]
    assert r.data_bounds[:2] == (float(x.min()), float(x.max()))
    plot.update((3000,))
    assert plot._hybrid is None and plot.handles["glyph_renderer"] is not r


def test_hybrid_labels_are_answered_by_the_server_and_follow_the_swaps(session_doc):
    plot = served_plot(_dmap(labels=True, hybrid_options={"preview_frames": False, "background": False}), session_doc)
    plot.update((20_000,))
    labels = plot.handles["labels"]
    assert plot._hybrid.labels is labels and labels.server_labels
    request = {"id": 0, "x_range": [-4, 4], "y_range": [-4, 4], "width": 50, "height": 40, "previous": []}
    labels.set_from_json("label_request", request)
    assert sorted(labels.label_response["category"]) == [0, 1, 2]
    first = plot._hybrid
    plot.update((8000,))
    assert plot._hybrid is not first and plot._hybrid.labels is plot.handles["labels"]
    assert plot.handles["labels"].server_labels
    # Client mode: the browser holds every row and labels them itself.
    plot.update((3000,))
    assert not labels.server_labels


def test_session_end_closes_the_hybrid(session_doc):
    plot = served_plot(points(20_000), session_doc)
    hybrid = plot._hybrid
    for callback in list(session_doc.session_destroyed_callbacks):
        callback(None)
    assert hybrid.closed and plot._hybrid is None


def _collected(ref):
    import gc

    gc.collect()
    return ref() is None


def test_cleanup_closes_the_hybrid_and_lets_the_plot_go(session_doc):
    # As when a Panel pane's object is replaced: the session goes on, the plot is cleaned up.
    plot = served_plot(points(20_000), session_doc)
    hybrid, ref = plot._hybrid, weakref.ref(plot)
    plot.cleanup()
    assert hybrid.closed and plot._hybrid is None
    del plot
    assert _collected(ref)


def test_a_cleaned_up_overlay_lets_its_hybrid_layer_go(session_doc, dsh):
    plot = served_plot(points(20_000) * hv.Curve([(0, 0), (1, 1)]), session_doc)
    (layer,) = [p for p in plot.traverse(lambda p: p) if isinstance(p, dsh.DatashaderPointPlot)]
    assert layer._shown_mode() == "hybrid"
    ref = weakref.ref(layer)
    plot.cleanup()
    del plot, layer
    assert _collected(ref)


def test_cleanup_stops_the_comm_pushes(monkeypatch):
    import panel.io.notebook

    monkeypatch.setattr(panel.io.notebook, "push", lambda doc, comm, msg=None: None)
    doc = Document()
    plot = hv.renderer("bokeh").get_plot(points(20_000), doc=doc, comm=FakeComm())
    hooks = len(doc.callbacks._change_callbacks)
    ref = weakref.ref(plot)
    plot.cleanup()
    assert len(doc.callbacks._change_callbacks) == hooks - 1
    del plot
    assert _collected(ref)


def test_selection1d_gets_dataset_rows(session_doc):
    el = points(20_000)
    sel = hv.streams.Selection1D(source=el)
    plot = served_plot(el, session_doc)
    r = ds_renderer(plot)
    # The server's answer: a bitmask over the whole dataset.
    hybrid = plot._hybrid
    mask = np.asarray(hybrid.service.select({"type": "box", "x_range": (0.5, 1.0), "y_range": (0.5, 1.0)}).to_bools())
    r.set_selection(mask)
    x, y = el.dimension_values("x").astype(np.float32), el.dimension_values("y").astype(np.float32)
    expected = np.flatnonzero((x >= 0.5) & (x <= 1.0) & (y >= 0.5) & (y <= 1.0))
    assert sel.index == expected.tolist()
    r.selection = None
    assert sel.index == []


def test_selected_option_sets_a_dataset_wide_selection(session_doc):
    plot = served_plot(_dmap(selected=[1, 19_999]), session_doc)
    plot.update((20_000,))
    r = ds_renderer(plot)
    assert np.flatnonzero(r.selection_mask(20_000)).tolist() == [1, 19_999]


def test_link_selections_selects_over_the_whole_element(session_doc, dsh):
    def selection_xy():
        streams = hv.streams.Stream.registry.values()
        return {id(s): s for ss in streams for s in ss if isinstance(s, hv.streams.SelectionXY)}

    before = selection_xy()
    el = points(20_000)
    ls = hv.link_selections.instance()
    plot = served_plot(ls(el), session_doc)
    layers = [p for p in plot.traverse(lambda p: p) if isinstance(p, dsh.DatashaderPointPlot)]
    assert [p._shown_mode() for p in layers] == ["hybrid", "hybrid"]
    # The box select tool's geometry event, as HoloViews' SelectionXY callback passes it on.
    (stream,) = [s for k, s in selection_xy().items() if k not in before]
    stream.event(bounds=(0.5, 0.5, 1.0, 1.0), x_selection=(0.5, 1.0), y_selection=(0.5, 1.0))
    x, y = el.dimension_values("x"), el.dimension_values("y")
    assert len(ls.filter(el)) == int(((x >= 0.5) & (x <= 1) & (y >= 0.5) & (y <= 1)).sum()) > 0


def test_without_datashader_rs_the_browser_gets_every_row(session_doc, dsh, monkeypatch, caplog):
    monkeypatch.setattr(dsh, "_has_datashader_rs", lambda: False)
    with caplog.at_level(logging.WARNING):
        plot = served_plot(points(20_000), session_doc)
    assert mode(plot) == "client"
    (warning,) = [r.getMessage() for r in caplog.records if "server_threshold" in r.getMessage()]
    assert "needs datashader-rs" in warning


# ---------------------------------------------------------------- Bokeh server

N = 200_000

APP = textwrap.dedent(
    """
    import json
    import sys
    import threading
    sys.path.insert(0, {tests!r})

    import holoviews as hv
    import numpy as np
    import panel as pn
    from bokeh.models import Div

    import datashader_bokeh.holoviews as dsh
    from test_holoviews_hybrid import served_data

    pn.extension()
    hv.extension("bokeh")
    dsh.register()
    df = served_data()
    pipe = hv.streams.Pipe(data=df)
    dmap = hv.DynamicMap(lambda data: hv.Points(data, ["x", "y"], ["cat"]), streams=[pipe]).opts(
        hv.opts.Points(
            color="cat", width=500, height=400, xlim=(-4, 4), ylim=(-3, 4), tools=["box_select", "lasso_select", "hover"],
            server_threshold=50_000, datashade_threshold=10_000, points_threshold=300,
            hybrid_options=dict(budget=30_000, min_margin=0.5, max_margin=0.5),
        )
    )
    sel = hv.streams.Selection1D(source=dmap)
    info = Div(name="info", text="{{}}")
    # The test sets its value to "rows:sequence number" to send the first rows of the data.
    ctl = pn.widgets.TextInput(name="ctl", value="")

    def report(index):
        idx = np.asarray(index, dtype=np.int64)
        info.text = json.dumps({{"n": len(idx), "sum": int(idx.sum()), "max": int(idx.max(initial=-1))}})

    sel.add_subscriber(report)

    def update(event):
        pipe.send(df.iloc[: int(event.new.split(":")[0])])
        threads = [t.name for t in threading.enumerate() if t.name.startswith("datashader-aggregate")]
        info.tags = [len(threads)]

    ctl.param.watch(update, "value")
    pn.Column(pn.pane.HoloViews(dmap), pn.pane.Bokeh(info), ctl).servable()
    """
)


def served_data():
    rng = np.random.default_rng(5)
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
    idx = rng.integers(0, 3, N)
    pts = centers[idx] + rng.normal(0, 1, (N, 2)) * np.array([0.5, 0.35, 0.25])[idx, None]
    return pd.DataFrame({"x": pts[:, 0], "y": pts[:, 1], "cat": pd.Categorical(np.array(["a", "b", "c"])[idx])})


@pytest.fixture(scope="module")
def app_url(tmp_path_factory):
    d = tmp_path_factory.mktemp("hv_hybrid")
    (d / "main.py").write_text(APP.format(tests=TESTS))
    with bokeh_serve(d, command="panel") as (url, log):
        yield url
    assert "Traceback" not in log.read_text(), log.read_text()


INFO = "() => JSON.parse(Bokeh.documents[0].get_model_by_name('info').text)"
LOCAL = """() => { const d = window.__ds()
  return d.r.model.resident_region != null && d.r.model.active_backend != "server" && !d.r.busy
    && d.r.stats.drawn == d.r.stats.frames && d.r.has_finished() }"""


def wait_info(pg, n):
    pg.wait_for_function(f"() => ({INFO})().n == {n}", timeout=30000)


def expected_rect(data, x0, x1, y0, y1):
    x, y = data["x"].to_numpy(np.float32), data["y"].to_numpy(np.float32)
    return np.flatnonzero((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))


def test_served_hybrid_plot(browser, app_url):
    data = served_data()
    pg = open_raw(browser, app_url)
    try:
        pg.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        # Server frames over the whole dataset; no rows in the browser.
        state = pg.evaluate(
            "() => { const {r} = window.__ds(); return [r.model.aggregation, r.model.active_backend, "
            "r.model.source.get_length(), r.model.row_column] }"
        )
        assert state == ["server", "server", 0, ROW_COLUMN]

        # A small view gets a box of rows, drawn here; pans inside it need no request.
        set_view(pg, (1.6, 2.4), (1.2, 1.8))
        pg.wait_for_function(LOCAL, timeout=60000)
        rows = pg.evaluate("() => window.__ds().r.model.source.get_length()")
        assert 0 < rows <= 30_000
        requests = pg.evaluate("() => window.__ds().r.stats.requests")
        set_view(pg, (1.7, 2.5), (1.25, 1.85))
        assert pg.evaluate("() => window.__ds().r.stats.requests") == requests

        # Zoomed in to a few hundred rows: markers, whose rows map to the dataset's.
        view = ((1.8, 2.2), (1.3, 1.6))
        state = zoom(pg, view, switches=1)
        assert state["points_mode"] and 0 < len(state["shown"]) <= 300
        ids = pg.evaluate(
            "(rows) => { const ids = window.__ds().r.dataset_rows(); return rows.map((i) => ids[i]) }", state["shown"]
        )
        assert np.allclose(state["marker_x"], data["x"].to_numpy(np.float32)[ids], atol=1e-6)
        # Box rows are not dataset rows; the hover reports the dataset's.
        assert ids != state["shown"]
        coords = {"x": data["x"].to_numpy(), "y": data["y"].to_numpy()}
        inside = np.asarray(ids)[in_view(coords["x"][ids], coords["y"][ids], view)]
        row = int(np.intersect1d(isolated_rows(coords, np.asarray(ids), 0.02), inside)[0])
        tip = hover_at(pg, coords["x"][row], coords["y"][row])
        assert tip["visible"] and tip["stats"]["last_row"] == row

        # A box selection is answered by the server, over the whole dataset, and drawn on the
        # markers through the row column.
        rect = (1.85, 2.1, 1.35, 1.5)
        pg.evaluate(
            "([x0, x1, y0, y1]) => window.__ds().r.select_geometry({type: 'rect', x0, x1, y0, y1}, 'replace')",
            list(rect),
        )
        expected = expected_rect(data, *rect)
        wait_info(pg, len(expected))
        info = pg.evaluate(INFO)
        assert info["sum"] == int(expected.sum())
        pg.wait_for_function(
            "() => window.__ds().r.model.points_renderer.data_source.selected.indices.length > 0", timeout=10000
        )
        state = pg.evaluate(POINTS_STATE_JS)
        marked = {ids[state["shown"].index(i)] for i in np.asarray(state["shown"])[state["selected"]]}
        assert marked == set(expected) & set(ids)

        # Wide views and a lasso: still dataset rows, far beyond any box.
        set_view(pg, (-4, 4), (-3, 4))
        poly = {"x": [-3.0, 0.0, -3.0], "y": [-3.0, -1.0, 1.0]}
        pg.evaluate("(g) => window.__ds().r.select_geometry({type: 'poly', ...g}, 'replace')", poly)
        pg.wait_for_function(f"() => ({INFO})().n > 1000", timeout=30000)
        info = pg.evaluate(INFO)
        assert info["max"] > 30_000

        # Reset clears the selection, and Selection1D with it.
        pg.locator('[title="Reset"]').first.click()
        wait_info(pg, 0)
        assert not pg.errors, pg.errors

        # Element updates: client mode below server_threshold, then a scatter, then hybrid again.
        def send(n):
            seq = pg.evaluate("() => window.__seq = (window.__seq ?? 0) + 1")
            pg.evaluate(
                "(v) => { [...Bokeh.documents[0].all_models].find((m) => m.title == 'ctl' && 'value_input' in m).value = v }",
                f"{n}:{seq}",
            )

        # New data above the threshold: the same renderer, a new ViewportHybrid and a new frame.
        before = pg.evaluate("() => { const r = window.__ds().r; return [r.model.id, r.stats.responses] }")
        send(100_000)
        pg.wait_for_function(
            "([id, n]) => { const r = window.__ds().r; return r.model.id == id && r.stats.responses > n "
            "&& r.model.aggregation == 'server' && !r.busy }",
            arg=before,
            timeout=30000,
        )

        send(30_000)
        pg.wait_for_function(
            "() => { const d = window.__ds(); return d != null && d.r.model.aggregation == 'client' "
            "&& d.r.model.source.get_length() == 30000 && d.r.model.row_column == null }",
            timeout=30000,
        )
        pg.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        send(5000)
        pg.wait_for_function("() => window.__ds() == null", timeout=30000)
        send(N)
        pg.wait_for_function(
            "() => { const d = window.__ds(); return d != null && d.r.model.aggregation == 'server' }", timeout=30000
        )
        pg.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        # The worker threads of the hybrids before it were shut down.
        threads = pg.evaluate("() => Bokeh.documents[0].get_model_by_name('info').tags[0]")
        assert threads <= 1
        # The swap from a scatter glyph leaves a LegendItem labelled by a field of the cleared
        # source; BokehJS logs these two errors for it in client mode too (server_threshold=None).
        swap_errors = ("Bad column name on label", "indices is unset")
        errors = [e for e in pg.errors if not any(s in e for s in swap_errors)]
        assert not errors, errors
    finally:
        pg.close()
