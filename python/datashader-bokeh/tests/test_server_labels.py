"""DatashaderLabels where the browser does not hold the rows: anchors from the server.

The unit tests check the label requests and their answers in Python. The served tests run a
Bokeh app whose labels are answered by an AggregationService: in client mode the browser's own
anchors and the server's for the same view and grid must be equal on every backend; behind a
ViewportHybrid the labels of wide views come from the server and those of a shipped box from the
browser; and a HoloViews plot above server_threshold labels its wide views.
"""

import importlib.util
import os
import textwrap
import weakref

import numpy as np
import pandas as pd
import pytest
from bokeh.document import Document
from bokeh.models import ColumnDataSource
from test_labels import LABELS_JS, NAMES, WAIT_LABELS, check_layout, make_data, placed

from datashader_bokeh import DatashaderLabels, DatashaderRenderer, ViewportHybrid
from helpers import BACKENDS, bokeh_serve

pytest.importorskip("datashader_rs")

TESTS = os.path.dirname(os.path.abspath(__file__))
N = 200_000


def subtype_codes(fine):
    names = sorted(set(fine))
    return np.searchsorted(names, fine).astype(np.int16), names


def hybrid(n=N, budget=50_000, **kw):
    x, y, coarse, fine = make_data(n)
    codes, names = subtype_codes(fine)
    r = DatashaderRenderer(
        source=ColumnDataSource({"x": x[:0], "y": y[:0]}), x="x", y="y", category="cell_type", agg="count_cat"
    )
    data = {"x": x, "y": y, "cell_type": coarse, "subtype": codes}
    h = ViewportHybrid(r, data, extra_columns=["subtype"], budget=budget, preview_frames=False, **kw)
    labels = DatashaderLabels(points=r, fine_by="subtype", fine_categories=names)
    return h, labels, names


def ask(labels, **kw):
    request = {"id": 1, "x_range": [-10, 10], "y_range": [-10, 7.5], "width": 100, "height": 75, "previous": []}
    labels.label_response = None
    labels.set_from_json("label_request", {**request, **kw})
    return labels.label_response


# ---------------------------------------------------------------- Python (no browser)


def test_hybrid_labels_are_answered_from_the_service():
    h, labels, fine_names = hybrid()
    h.serve_labels(labels)
    assert labels.server_labels
    res = ask(labels)
    assert res["id"] == 1 and res["parents"] is not None
    texts = sorted(NAMES[c] for c in res["category"])
    assert texts == sorted(NAMES + ["T cell"]) and set(res["level"]) == {0}
    # Most rows first, anchors in data coordinates inside their cluster.
    assert res["count"] == sorted(res["count"], reverse=True)
    neuron = res["category"].index(NAMES.index("Neuron"))
    assert abs(np.hypot(res["x"][neuron], res["y"][neuron] + 9.0) - 5.0) < 1.0
    res = ask(labels, id=2, x_range=[-2.5, 2.5], y_range=[-2, 2])
    assert sorted(fine_names[c] for c in res["category"]) == ["Monocyte 1", "Monocyte 2", "Monocyte 3"]
    assert {NAMES[res["parents"][c]] for c in res["category"]} == {"Monocyte"}


def test_a_kept_anchor_returns_exactly_where_it_was():
    h, labels, _ = hybrid()
    h.serve_labels(labels)
    first = ask(labels)
    previous = [
        [lv, c, x, y] for lv, c, x, y in zip(first["level"], first["category"], first["x"], first["y"], strict=True)
    ]
    # A small pan: every anchor stays on its region, so each keeps its position exactly.
    res = ask(labels, id=2, x_range=[-9.9, 10.1], previous=previous)
    assert sorted(res["previous"]) == list(range(len(previous)))
    for i, k in enumerate(res["previous"]):
        assert (res["x"][i], res["y"][i]) == (previous[k][2], previous[k][3])


@pytest.mark.parametrize(
    "bad",
    [
        {"id": "1"},
        {"width": 0},
        {"height": 10_000},
        {"x_range": [1, 1]},
        {"y_range": [0, float("nan")]},
        {"previous": [[0, 1, 2]]},
        {"previous": [[0, 1, 2, float("inf")]]},
    ],
)
def test_invalid_requests_are_ignored(bad, caplog):
    h, labels, _ = hybrid(n=20_000)
    h.serve_labels(labels)
    assert ask(labels, **bad) is None
    assert "invalid label request" in caplog.text


def test_a_failing_grid_answers_with_an_error(caplog):
    labels = DatashaderLabels(points=DatashaderRenderer(x="x", y="y", category="c", aggregation="server"))
    labels.on_label_request(lambda column, request: 1 / 0)
    assert ask(labels) == {"id": 1, "error": True}
    assert "label request 1 failed" in caplog.text


def test_without_a_server_nothing_is_answered():
    labels = DatashaderLabels(points=DatashaderRenderer(x="x", y="y", category="c", aggregation="server"))
    assert not labels.server_labels
    assert ask(labels) is None


def test_serving_other_labels_or_closing_stops_the_previous():
    h, labels, names = hybrid(n=20_000)
    h.serve_labels(labels)
    other = DatashaderLabels(points=h.renderer, fine_by="subtype", fine_categories=names)
    h.serve_labels(other)
    assert other.server_labels and not labels.server_labels
    assert ask(labels) is None and ask(other) is not None
    h.close()
    assert not other.server_labels and h.labels is None


def test_serve_labels_checks_its_columns():
    h, labels, _ = hybrid(n=20_000)
    labels.fine_by = None
    labels.by = "missing"
    with pytest.raises(ValueError, match="not a column"):
        h.serve_labels(labels)
    with pytest.raises(ValueError, match="this ViewportHybrid's renderer"):
        h.serve_labels(DatashaderLabels(points=DatashaderRenderer(x="x", y="y")))


class Session:
    pass


def test_background_answers_go_out_on_the_session_thread_and_latest_wins():
    h, labels, _ = hybrid(n=20_000, background=True)
    doc = Document()
    session = Session()
    doc._session_context = weakref.ref(session)
    doc.add_root(h.renderer)
    doc.add_root(labels)
    ticks = []
    doc.add_next_tick_callback = lambda cb: ticks.append(cb)
    h.serve_labels(labels)
    ask(labels, id=1)
    ask(labels, id=2)
    ask(labels, id=3)
    state = labels._label_worker
    assert state["busy"]
    # The first is computed; the second is replaced by the third while it runs.
    import time

    deadline = time.monotonic() + 30
    while not ticks and time.monotonic() < deadline:
        time.sleep(0.01)
    ticks.pop()()
    # Dropped: a newer request waits.
    assert labels.label_response is None
    while not ticks and time.monotonic() < deadline:
        time.sleep(0.01)
    ticks.pop()()
    assert labels.label_response["id"] == 3 and not state["busy"]
    labels.stop_serving()
    assert labels._label_counts is None


def test_a_job_queued_before_new_data_does_not_cache_its_parents_for_it():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from datashader_rs import label_parents

    h, labels, _ = hybrid(n=20_000, background=True)
    doc = Document()
    session = Session()
    doc._session_context = weakref.ref(session)
    doc.add_root(h.renderer)
    doc.add_root(labels)
    doc.add_next_tick_callback = lambda cb: None
    h.serve_labels(labels)
    # The worker is busy, so the job waits in its queue while new data is served.
    release = threading.Event()
    pool = ThreadPoolExecutor(1)
    pool.submit(release.wait)
    labels.__dict__["_label_worker"] = {"busy": False, "waiting": None, "pool": pool}
    ask(labels, id=1)
    h.close()
    labels.set_from_json("label_request", None)
    x, y, coarse, fine = make_data(20_000)
    codes, names = subtype_codes(fine)
    moved = ((codes + 1) % len(names)).astype(np.int16)
    data = {"x": x, "y": y, "cell_type": coarse, "subtype": moved}
    h2 = ViewportHybrid(h.renderer, data, extra_columns=["subtype"], budget=50_000, preview_frames=False)
    h2.serve_labels(labels)
    release.set()
    pool.shutdown(wait=True)
    (c, nc), (f, nf) = h2.service.category_codes("cell_type"), h2.service.category_codes("subtype")
    want = label_parents(c, f, nc, nf).tolist()
    assert ask(labels, id=2)["parents"][: len(want)] == want


def test_service_columns_can_be_added_once():
    from datashader_rs.server import AggregationService

    svc = AggregationService(np.zeros(3), np.zeros(3))
    svc.add_columns({"c": pd.Categorical(["a", "b", "a"])})
    codes, ncat = svc.category_codes("c")
    assert codes.tolist() == [0, 1, 0] and ncat == 2
    with pytest.raises(ValueError, match="already there"):
        svc.add_columns({"c": pd.Categorical(["a", "b", "a"])})
    with pytest.raises(ValueError, match="length"):
        svc.add_columns({"d": np.zeros(2)})
    with pytest.raises(KeyError):
        svc.category_codes("d")


# ---------------------------------------------------------------- served (browser)

APP = textwrap.dedent(
    """
    import sys

    sys.path.insert(0, {tests!r})
    import numpy as np
    from bokeh.io import curdoc
    from bokeh.models import ColumnDataSource
    from bokeh.plotting import figure
    from datashader_rs.server import AggregationService
    import pandas as pd

    from datashader_bokeh import DatashaderLabels, DatashaderRenderer, ViewportHybrid
    from test_labels import make_data
    from test_server_labels import subtype_codes

    args = curdoc().session_context.request.arguments
    mode = args.get("mode", [b"parity"])[0].decode()
    backend = args.get("backend", [b"cpu"])[0].decode()
    x, y, coarse, fine = make_data({n})
    codes, fine_names = subtype_codes(fine)
    fig = figure(width=800, height=600, x_range=(-10, 10), y_range=(-10, 7.5))
    if mode == "parity":
        cats = pd.Categorical(coarse)
        svc = AggregationService(x, y, {{"cell_type": cats, "subtype": pd.Categorical.from_codes(codes, fine_names)}},
                                 origin="min")
        source = ColumnDataSource({{"x": x, "y": y, "cell_type": cats.codes.astype(np.int16), "subtype": codes}})
        r = DatashaderRenderer(source=source, x="x", y="y", category="cell_type", categories=list(cats.categories),
                               agg="count_cat", backend=backend, origin=svc.origin)
        labels = DatashaderLabels(points=r, fine_by="subtype", fine_categories=fine_names)
        labels.serve(svc)
    else:
        r = DatashaderRenderer(source=ColumnDataSource({{"x": x[:0], "y": y[:0]}}), x="x", y="y",
                               category="cell_type", agg="count_cat", backend=backend)
        data = {{"x": x, "y": y, "cell_type": coarse, "subtype": codes}}
        h = ViewportHybrid(r, data, extra_columns=["subtype"], budget=50_000, background=True, preview_frames=False)
        labels = DatashaderLabels(points=r, fine_by="subtype", fine_categories=fine_names)
        h.serve_labels(labels)
    fig.renderers += [r, labels]
    curdoc().add_root(fig)
    """
)


@pytest.fixture(scope="module")
def app_url(tmp_path_factory):
    d = tmp_path_factory.mktemp("labels_app")
    (d / "main.py").write_text(APP.format(tests=TESTS, n=N))
    with bokeh_serve(d) as (url, log):
        yield url


def open_labels(browser, url):
    pg = browser.new_page(viewport={"width": 1000, "height": 800})
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.goto(url)
    pg.wait_for_function("window.Bokeh && Bokeh.index && Object.keys(Bokeh.index).length > 0", timeout=30000)
    pg.evaluate(LABELS_JS)
    pg.wait_for_function(WAIT_LABELS, arg=0, timeout=60000)
    pg.errors = errors
    return pg


def set_view(pg, xr, yr, until="true"):
    n = pg.evaluate("() => window.__labels().l.label_stats.layouts")
    moved = pg.evaluate(
        """([xr, yr]) => { const {view} = window.__labels()
           const {x_range, y_range} = view.frame
           const moved = x_range.start != xr[0] || x_range.end != xr[1] || y_range.start != yr[0] || y_range.end != yr[1]
           x_range.setv({start: xr[0], end: xr[1]})
           y_range.setv({start: yr[0], end: yr[1]})
           return moved }""",
        [list(xr), list(yr)],
    )
    if moved:
        pg.wait_for_function(WAIT_LABELS, arg=n, timeout=60000)
    pg.wait_for_function(
        f"() => {{ const {{l}} = window.__labels(); return ({WAIT_LABELS})(0) && ({until}) }}", timeout=60000
    )
    return placed(pg)


# The browser's anchors from its own grid of the view and the server's for the same grid, both
# without previous anchors, so that neither keeps an earlier position.
PARITY_JS = """async () => {
  const {view, l} = window.__labels()
  const res = l.points_view.label_points()
  if (typeof res == "string") return {error: res}
  const {bbox, x_range, y_range} = view.frame
  const cell = Math.max(1, l.model.cell_size)
  const gw = Math.max(1, Math.round(bbox.width/cell)), gh = Math.max(1, Math.round(bbox.height/cell))
  const saved = l.previous
  l.previous = []
  try {
    const by = l.model.by ?? l.model.points.category
    const client = await l.client_anchors(res, by, gw, gh)
    const server = await l.server_anchors(gw, gh, [x_range.start, x_range.end], [y_range.start, y_range.end])
    return {client: client.anchors, server, grid: [gw, gh]}
  } finally {
    l.previous = saved
  }
}"""

PARITY_VIEWS = [
    ((-10, 10), (-10, 7.5)),
    ((-2.5, 2.5), (-2.0, 2.0)),
    ((-8.3, -3.1), (-6.2, -1.7)),
    ((3.9, 8.2), (2.6, 5.9)),
    ((-6.0, 6.0), (-10.0, -3.0)),
    ((-0.31, 0.47), (-0.2, 0.33)),
]


def assert_same_anchors(res):
    client, server = res["client"], res["server"]
    got = [
        (
            server["level"][i],
            server["category"][i],
            server["count"][i],
            server["cells"][i],
            server["x"][i],
            server["y"][i],
        )
        for i in range(len(server["level"]))
    ]
    want = [(a["level"], a["category"], a["count"], a["cells"], a["x"], a["y"]) for a in client]
    assert got == want, (res["grid"], got, want)


@pytest.mark.parametrize("backend", BACKENDS)
def test_client_and_server_anchors_match(browser, app_url, backend):
    pg = open_labels(browser, f"{app_url}?mode=parity&backend={backend}")
    try:
        assert pg.evaluate("() => window.__labels().l.model.server_labels")
        compared = 0
        for xr, yr in PARITY_VIEWS:
            set_view(pg, xr, yr)
            res = pg.evaluate(PARITY_JS)
            assert "error" not in res, res
            assert res["client"], (xr, yr)
            assert_same_anchors(res)
            compared += len(res["client"])
        # Fine labels took part: the Monocyte view is labelled by its subtypes.
        assert compared > len(PARITY_VIEWS)
        assert pg.evaluate("() => window.__labels().l.label_stats.errors") == 0
        assert not pg.errors, pg.errors
    finally:
        pg.close()


LOCAL = "l.points_view.label_points() != 'server' && l.label_stats.source == 'client'"
SERVER = "l.label_stats.source == 'server'"


@pytest.mark.parametrize("backend", ["cpu", pytest.param("webgpu", marks=pytest.mark.gpu)])
def test_hybrid_labels_come_from_the_server_until_a_box_holds_the_view(browser, app_url, backend):
    pg = open_labels(browser, f"{app_url}?mode=hybrid&backend={backend}")
    try:
        # Wide: the rows stay on the server, which finds the anchors; the browser places them.
        res = set_view(pg, (-10, 10), (-10, 7.5), until=SERVER)
        assert sorted(label["text"] for label in res["labels"]) == sorted(NAMES + ["T cell"])
        check_layout(res)
        sizes = [label["size"] for label in res["labels"]]
        assert max(sizes) == 15 and min(sizes) >= 11
        # A small pan keeps every label where it was.
        anchors = pg.evaluate("() => window.__labels().l.labels.map(l => [l.text, l.ax, l.ay, l.offset])")
        set_view(pg, (-9.8, 10.2), (-10, 7.5), until=SERVER)
        after = pg.evaluate("() => window.__labels().l.labels.map(l => [l.text, l.ax, l.ay, l.offset])")
        assert sorted(after) == sorted(anchors)

        # Zoomed in to a box's worth of rows: the browser labels its subtypes from the box.
        res = set_view(pg, (-2.5, 2.5), (-2.0, 2.0), until=LOCAL)
        assert sorted(label["text"] for label in res["labels"]) == ["Monocyte 1", "Monocyte 2", "Monocyte 3"]
        rows = pg.evaluate("() => window.__labels().l.model.points.source.get_length()")
        assert 0 < rows <= 50_000
        # And the server agrees on the box's view.
        assert_same_anchors(pg.evaluate(PARITY_JS))

        # Out again: back to the server's anchors.
        res = set_view(pg, (-10, 10), (-10, 7.5), until=SERVER)
        assert sorted(label["text"] for label in res["labels"]) == sorted(NAMES + ["T cell"])
        stats = pg.evaluate("() => window.__labels().l.label_stats")
        assert stats["errors"] == 0, stats
        assert not pg.errors, pg.errors
        print(f"server labels ({backend}): {stats['last_ms']}")
    finally:
        pg.close()


def test_a_view_made_again_over_the_same_labels_asks_the_server_again(browser, app_url):
    pg = open_labels(browser, f"{app_url}?mode=hybrid&backend=cpu")
    try:
        res = set_view(pg, (-10, 10), (-10, 7.5), until=SERVER)
        assert res["labels"]
        # The new view's first request is for the view the model's last request was for.
        pg.evaluate(
            """async () => { const {view, l} = window.__labels()
               view.renderer_views.delete(l.model)
               l.remove()
               await view.build_renderer_views()
               view.request_paint(view.renderer_views.get(l.model)) }"""
        )
        pg.wait_for_function(
            f"() => {{ const d = window.__labels(); return d != null && ({WAIT_LABELS})(0) && d.l.label_stats.source == 'server' }}",
            timeout=10000,
        )
        res = placed(pg)
        assert sorted(label["text"] for label in res["labels"]) == sorted(NAMES + ["T cell"])
        assert pg.evaluate("() => window.__labels().l.label_stats.errors") == 0
        assert not pg.errors, pg.errors
    finally:
        pg.close()


HV_APP = textwrap.dedent(
    """
    import sys

    sys.path.insert(0, {tests!r})
    import holoviews as hv
    import panel as pn
    import pandas as pd

    import datashader_bokeh.holoviews as dsh
    from test_labels import make_data

    pn.extension()
    hv.extension("bokeh")
    dsh.register()
    x, y, coarse, fine = make_data({n})
    df = pd.DataFrame({{"x": x, "y": y, "cell_type": pd.Categorical(coarse), "subtype": pd.Categorical(fine)}})
    points = hv.Points(df, ["x", "y"], ["cell_type", "subtype"]).opts(
        color="cell_type", width=800, height=600, xlim=(-10, 10), ylim=(-10, 7.5), labels=True,
        fine_labels="subtype", server_threshold=50_000, datashade_threshold=10_000,
        hybrid_options=dict(budget=50_000, preview_frames=False),
    )
    pn.panel(points).servable()
    """
)


@pytest.fixture(scope="module")
def hv_url(tmp_path_factory):
    # Not imported here: Panel adds its resources to every later standalone page of the session.
    for name in ("holoviews", "panel"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(f"needs {name}")
    d = tmp_path_factory.mktemp("hv_labels")
    (d / "main.py").write_text(HV_APP.format(tests=TESTS, n=N))
    with bokeh_serve(d, command="panel") as (url, log):
        yield url


def test_holoviews_hybrid_plot_labels_wide_views(browser, hv_url):
    pg = open_labels(browser, hv_url)
    try:
        assert pg.evaluate("() => window.__labels().l.model.points.aggregation") == "server"
        res = set_view(pg, (-10, 10), (-10, 7.5), until=SERVER)
        assert sorted(label["text"] for label in res["labels"]) == sorted(NAMES + ["T cell"])
        res = set_view(pg, (-2.5, 2.5), (-2.0, 2.0), until=LOCAL)
        assert sorted(label["text"] for label in res["labels"]) == ["Monocyte 1", "Monocyte 2", "Monocyte 3"]
        assert_same_anchors(pg.evaluate(PARITY_JS))
        assert pg.evaluate("() => window.__labels().l.label_stats.errors") == 0
        assert not pg.errors, pg.errors
    finally:
        pg.close()
