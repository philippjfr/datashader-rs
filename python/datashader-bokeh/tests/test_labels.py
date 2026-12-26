"""DatashaderLabels: cluster labels from the renderer's points on every backend."""

import numpy as np
import pytest
from bokeh.embed import file_html
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure
from bokeh.resources import INLINE

from datashader_bokeh import DatashaderLabels, DatashaderRenderer
from helpers import BACKENDS, open_page

N = 200_000
# Coarse clusters: (name, centre, spread, subtypes). "T cell" is split into two islands and
# "Neuron" is a half ring whose mean falls into empty space.
BLOBS = [
    ("B cell", (-6.0, 4.0), 0.7, 2),
    ("T cell", (-6.0, -4.0), 0.6, 2),
    ("T cell", (6.0, -5.0), 0.6, 2),
    ("Monocyte", (0.0, 0.0), 0.9, 3),
    ("Erythroid", (6.0, 4.0), 0.5, 2),
]
NAMES = ["B cell", "Erythroid", "Monocyte", "Neuron", "T cell"]

LABELS_JS = """() => {
  window.__labels = () => {
    const walk = (v) => {
      if (v.renderer_views) {
        const r = [...v.renderer_views.values()].find(x => x.label_stats)
        if (r) return {view: v, l: r}
      }
      for (const c of (v.child_views ?? [])) { const f = walk(c); if (f) return f }
      return null
    }
    for (const v of [...Bokeh.index]) { const f = walk(v); if (f) return f }
    return null
  }
}"""
WAIT_LABELS = (
    "(n) => { const d = window.__labels(); return d != null && d.l.label_stats.layouts > n && d.l.has_finished() }"
)
PLACED_JS = """() => {
  const {view, l} = window.__labels()
  const b = view.frame.bbox
  return {labels: l.placed_labels(), stats: {...l.label_stats},
          frame: [b.left, b.top, b.width, b.height]}
}"""


def make_data(n=N, seed=3):
    rng = np.random.default_rng(seed)
    per = n // (len(BLOBS) + 1)
    xs, ys, coarse, fine = [], [], [], []
    for name, (cx, cy), s, nsub in BLOBS:
        sub = rng.integers(0, nsub, per)
        # Subtypes sit side by side inside their cluster.
        offs = (sub - (nsub - 1) / 2) * 1.6 * s
        xs.append(cx + offs + rng.normal(0, s * 0.45, per))
        ys.append(cy + rng.normal(0, s, per))
        coarse += [name] * per
        fine += [f"{name} {k + 1}" for k in sub]
    t = rng.uniform(0, np.pi, per)
    r = 5.0 + rng.normal(0, 0.25, per)
    xs.append(r * np.cos(t))
    ys.append(-9.0 + r * np.sin(t))
    coarse += ["Neuron"] * per
    fine += ["Neuron 1"] * per
    return np.concatenate(xs), np.concatenate(ys), np.array(coarse), np.array(fine)


@pytest.fixture(scope="module", params=BACKENDS)
def built(request, server, pages_dir):
    backend = request.param
    x, y, coarse, fine = make_data()
    source = ColumnDataSource({"x": x, "y": y, "cell_type": coarse, "subtype": fine, "v": x * y})
    fig = figure(width=800, height=600, x_range=(-10, 10), y_range=(-10, 7.5))
    renderer = DatashaderRenderer(source=source, x="x", y="y", category="cell_type", agg="count_cat", backend=backend)
    labels = DatashaderLabels(points=renderer, fine_by="subtype")
    fig.renderers += [renderer, labels]
    assert renderer.categories == NAMES
    assert source.data["subtype"].dtype == np.int16 and len(labels.fine_categories) == 10
    name = f"labels_{backend}.html"
    (pages_dir / name).write_text(file_html(fig, INLINE, "test"))
    return {"url": f"{server}/{name}", "backend": backend}


@pytest.fixture
def page(browser, built):
    pg = open_page(browser, built["url"])
    pg.evaluate(LABELS_JS)
    pg.wait_for_function(WAIT_LABELS, arg=0, timeout=30000)
    yield pg
    pg.close()


def placed(page):
    return page.evaluate(PLACED_JS)


def set_view(page, xr, yr):
    n = page.evaluate("() => window.__labels().l.label_stats.layouts")
    page.evaluate(
        """([xr, yr]) => { const {view} = window.__labels()
           view.frame.x_range.setv({start: xr[0], end: xr[1]})
           view.frame.y_range.setv({start: yr[0], end: yr[1]}) }""",
        [xr, yr],
    )
    page.wait_for_function(WAIT_LABELS, arg=n, timeout=30000)
    return placed(page)


def check_layout(res):
    left, top, w, h = res["frame"]
    boxes = res["labels"]
    for i, a in enumerate(boxes):
        assert left - 0.5 <= a["x"] - a["width"] / 2 and a["x"] + a["width"] / 2 <= left + w + 0.5, a
        assert top - 0.5 <= a["y"] - a["height"] / 2 and a["y"] + a["height"] / 2 <= top + h + 0.5, a
        for b in boxes[i + 1 :]:
            apart = abs(a["x"] - b["x"]) * 2 >= a["width"] + b["width"] or abs(a["y"] - b["y"]) * 2 >= (
                a["height"] + b["height"]
            )
            assert apart, (a, b)


def test_labels_name_every_cluster_without_overlap(page, built):
    res = placed(page)
    assert not page.errors, page.errors
    texts = sorted(label["text"] for label in res["labels"])
    # Zoomed out: coarse names only, T cell once per island.
    assert texts == sorted(NAMES + ["T cell"]), texts
    check_layout(res)
    # Sizes in CSS pixels by visible points: the largest cluster at font_size, none below min_font_size.
    sizes = [label["size"] for label in res["labels"]]
    assert max(sizes) == 15 and min(sizes) >= 11, sizes
    print(f"labels ({built['backend']}): {res['stats']['last_ms']}")


def test_curved_cluster_label_sits_on_the_ring(page):
    res = page.evaluate(
        """() => { const {view, l} = window.__labels()
           const n = l.placed_labels().find(p => p.text == 'Neuron')
           const a = l.labels.find(p => p.text == 'Neuron')
           return {x: a.ax, y: a.ay} }"""
    )
    radius = np.hypot(res["x"], res["y"] + 9.0)
    assert abs(radius - 5.0) < 1.0, res


def test_zooming_into_a_cluster_shows_its_subtypes(page):
    res = set_view(page, (-2.5, 2.5), (-2.0, 2.0))
    texts = sorted(label["text"] for label in res["labels"])
    assert texts == ["Monocyte 1", "Monocyte 2", "Monocyte 3"], texts
    check_layout(res)
    res = set_view(page, (-10, 10), (-10, 7.5))
    assert "Monocyte" in [label["text"] for label in res["labels"]]


def test_labels_stay_put_under_a_small_pan(page):
    before = {(lb["text"], round(lb["x"])): lb for lb in placed(page)["labels"]}
    anchors = page.evaluate("() => window.__labels().l.labels.map(l => [l.text, l.ax, l.ay, l.offset])")
    set_view(page, (-9.8, 10.2), (-10, 7.5))
    after = page.evaluate("() => window.__labels().l.labels.map(l => [l.text, l.ax, l.ay, l.offset])")
    assert sorted(after) == sorted(anchors)
    assert len(before) == len(after)


def test_colour_changes_lay_the_labels_out_again(page):
    colors = "() => new Set(window.__labels().l.labels.map((l) => l.color)).size"
    assert page.evaluate(colors) == 1
    n = page.evaluate("() => window.__labels().l.label_stats.layouts")
    page.evaluate("() => { window.__labels().l.model.category_colors = true }")
    page.wait_for_function(WAIT_LABELS, arg=n, timeout=30000)
    assert page.evaluate(colors) > 1


def test_labels_by_a_column_the_renderer_does_not_aggregate(browser, server, pages_dir):
    x, y, coarse, _ = make_data(50_000)
    source = ColumnDataSource({"x": x, "y": y, "v": x * y, "cell_type": coarse})
    fig = figure(width=600, height=500, x_range=(-10, 10), y_range=(-10, 7.5))
    renderer = DatashaderRenderer(source=source, x="x", y="y", values="v", agg="mean", backend="cpu")
    labels = DatashaderLabels(points=renderer, by="cell_type", max_labels=3)
    fig.renderers += [renderer, labels]
    assert labels.categories == NAMES
    (pages_dir / "labels_by.html").write_text(file_html(fig, INLINE, "test"))
    pg = open_page(browser, f"{server}/labels_by.html")
    pg.evaluate(LABELS_JS)
    pg.wait_for_function(WAIT_LABELS, arg=0, timeout=30000)
    res = placed(pg)
    assert not pg.errors, pg.errors
    assert len(res["labels"]) == 3
    assert all(label["level"] == 0 and label["text"] in NAMES for label in res["labels"])
    pg.close()


def test_model_encodes_string_columns():
    source = ColumnDataSource({"x": [0.0, 1.0], "y": [0.0, 1.0], "c": ["b", "a"], "f": ["b2", "a1"]})
    r = DatashaderRenderer(source=source, x="x", y="y")
    labels = DatashaderLabels(points=r, by="c")
    assert labels.categories == ["a", "b"] and list(source.data["c"]) == [1, 0]
    labels.fine_by = "f"
    assert labels.fine_categories == ["a1", "b2"] and list(source.data["f"]) == [1, 0]


def test_labels_follow_a_data_change_during_their_upload(browser, server, pages_dir):
    # `by` is not the renderer's category, so the labels upload points of their own.
    x, y, coarse, _ = make_data(50_000)
    source = ColumnDataSource({"x": x, "y": y, "v": x * y, "cell_type": coarse})
    fig = figure(width=600, height=500, x_range=(-10, 10), y_range=(-10, 7.5))
    renderer = DatashaderRenderer(source=source, x="x", y="y", values="v", agg="mean", backend="cpu")
    labels = DatashaderLabels(points=renderer, by="cell_type")
    fig.renderers += [renderer, labels]
    (pages_dir / "labels_race.html").write_text(file_html(fig, INLINE, "test"))
    pg = open_page(browser, f"{server}/labels_race.html")
    pg.evaluate(LABELS_JS)
    pg.wait_for_function(WAIT_LABELS, arg=0, timeout=30000)
    n = pg.evaluate("() => window.__labels().l.label_stats.layouts")
    # Mirror x while the labels' upload of the old columns is still in flight.
    pg.evaluate(
        """() => { const {l} = window.__labels()
           const src = l.model.points.source
           const own = l.own_points.bind(l)
           l.own_points = (...args) => {
             const uploading = own(...args)
             l.own_points = own
             src.data = {...src.data, x: src.data.x.map((v) => -v)}
             return uploading
           }
           src.data = {...src.data, v: src.data.v.map((v) => v + 1)} }"""
    )
    pg.wait_for_function(WAIT_LABELS, arg=n + 1, timeout=30000)
    anchors = dict(pg.evaluate("() => window.__labels().l.labels.map((l) => [l.text, l.ax])"))
    assert not pg.errors, pg.errors
    assert anchors["Erythroid"] < 0 and anchors["B cell"] > 0, anchors
    pg.close()


def test_parents_cache_uses_pre_await_version(browser, server, pages_dir):
    # Change coarse codes mid-layout (during canvas.points) so parents computed from the old
    # columns must not be cached under the new data_version.
    x, y, coarse, fine = make_data(40_000)
    source = ColumnDataSource({"x": x, "y": y, "cell_type": coarse, "subtype": fine})
    fig = figure(width=600, height=500, x_range=(-10, 10), y_range=(-10, 7.5))
    renderer = DatashaderRenderer(source=source, x="x", y="y", category="cell_type", agg="count_cat", backend="cpu")
    labels = DatashaderLabels(points=renderer, fine_by="subtype")
    fig.renderers += [renderer, labels]
    (pages_dir / "labels_parents_race.html").write_text(file_html(fig, INLINE, "test"))
    pg = open_page(browser, f"{server}/labels_parents_race.html")
    try:
        pg.evaluate(LABELS_JS)
        pg.wait_for_function(WAIT_LABELS, arg=0, timeout=30000)
        ncat = len(NAMES)
        initial = pg.evaluate("() => Array.from(window.__labels().l.parents.value)")
        expected = [(p + 1) % ncat for p in initial]
        n = pg.evaluate("() => window.__labels().l.label_stats.layouts")
        pg.evaluate(
            """(ncat) => {
               const {l} = window.__labels()
               const src = l.model.points.source
               const pts = l.own.get("subtype").points
               const orig = pts.aggregate.bind(pts)
               let fired = false
               pts.aggregate = function(...args) {
                 if (!fired) {
                   fired = true
                   pts.aggregate = orig
                   const shifted = src.data.cell_type.map((c) => (c + 1) % ncat)
                   src.data = {...src.data, cell_type: shifted}
                 }
                 return orig(...args)
               }
               const xr = l.plot_view.frame.x_range
               xr.setv({start: xr.start + 0.1, end: xr.end + 0.1})
            }""",
            ncat,
        )
        pg.wait_for_function(WAIT_LABELS, arg=n + 1, timeout=30000)
        settled = pg.evaluate("() => Array.from(window.__labels().l.parents.value)")
        assert not pg.errors, pg.errors
        assert settled == expected, (initial, settled, expected)
    finally:
        pg.close()


def test_halo_and_leader_line_changes_repaint(page):
    counts = page.evaluate(
        """() => {
           const {l} = window.__labels()
           let calls = 0
           const orig = l.request_paint.bind(l)
           l.request_paint = () => { calls++; return orig() }
           const out = {}
           l.model.halo_width = 0
           out.halo_width = calls
           l.model.halo_color = "red"
           out.halo_color = calls
           l.model.leader_lines = false
           out.leader_lines = calls
           l.request_paint = orig
           return out
        }"""
    )
    assert counts == {"halo_width": 1, "halo_color": 2, "leader_lines": 3}, counts


def test_reassigning_points_rebinds_signals_and_clears_own_points(browser, server, pages_dir):
    rng = np.random.default_rng(7)
    n = 2_000
    src1 = ColumnDataSource(
        {
            "x": np.concatenate([rng.normal(-6, 0.3, n), rng.normal(-3, 0.3, n)]),
            "y": np.concatenate([rng.normal(0, 0.3, n), rng.normal(0, 0.3, n)]),
            "grp": ["A"] * n + ["B"] * n,
        }
    )
    src2 = ColumnDataSource(
        {
            "x": np.concatenate([rng.normal(3, 0.3, n), rng.normal(6, 0.3, n)]),
            "y": np.concatenate([rng.normal(0, 0.3, n), rng.normal(0, 0.3, n)]),
            "grp": ["A"] * n + ["B"] * n,
        }
    )
    fig = figure(width=600, height=400, x_range=(-10, 10), y_range=(-4, 4))
    r1 = DatashaderRenderer(source=src1, x="x", y="y", backend="cpu")
    r2 = DatashaderRenderer(source=src2, x="x", y="y", backend="cpu")
    labels = DatashaderLabels(points=r1, by="grp", categories=["A", "B"])
    # Encode src2.grp to matching integer codes as well.
    src2.data["grp"] = np.array([0] * n + [1] * n, dtype=np.int16)
    fig.renderers += [r1, r2, labels]
    (pages_dir / "labels_reassign.html").write_text(file_html(fig, INLINE, "test"))
    pg = open_page(browser, f"{server}/labels_reassign.html")
    try:
        pg.evaluate(LABELS_JS)
        pg.wait_for_function(WAIT_LABELS, arg=0, timeout=30000)
        a1 = dict(pg.evaluate("() => window.__labels().l.labels.map((l) => [l.text, l.ax])"))
        assert a1["A"] < 0 and a1["B"] < 0, a1

        # Reassign points to r2; own_points cache for r1 must be dropped and r2 laid out.
        n0 = pg.evaluate("() => window.__labels().l.label_stats.layouts")
        pg.evaluate(
            """() => {
               const {view, l} = window.__labels()
               const r2 = view.model.renderers.find((r) => r !== l.model.points && r !== l.model)
               l.model.points = r2
            }"""
        )
        pg.wait_for_function(WAIT_LABELS, arg=n0, timeout=30000)
        a2 = dict(pg.evaluate("() => window.__labels().l.labels.map((l) => [l.text, l.ax])"))
        assert a2["A"] > 0 and a2["B"] > 0, a2

        # Mutating r2's source must trigger a new layout via the rebound signals.
        n1 = pg.evaluate("() => window.__labels().l.label_stats.layouts")
        pg.evaluate(
            """() => {
               const {l} = window.__labels()
               const src = l.model.points.source
               src.data = {...src.data, x: src.data.x.map((v) => -v)}
            }"""
        )
        pg.wait_for_function(WAIT_LABELS, arg=n1, timeout=30000)
        a3 = dict(pg.evaluate("() => window.__labels().l.labels.map((l) => [l.text, l.ax])"))
        assert a3["A"] < 0 and a3["B"] < 0, a3
        assert not pg.errors, pg.errors
    finally:
        pg.close()


def test_failed_layout_retries_and_gives_up_on_permanent_error(page):
    # 1. Transient failure: fails once for a new view, then retries automatically without moving.
    n0 = page.evaluate("() => window.__labels().l.label_stats.layouts")
    e0 = page.evaluate("() => window.__labels().l.label_stats.errors")
    page.evaluate(
        """() => {
           const {view, l} = window.__labels()
           const orig = l.client_anchors.bind(l)
           let failed = false
           l.client_anchors = async (...args) => {
             if (!failed) {
               failed = true
               throw new Error("transient timeout")
             }
             l.client_anchors = orig
             return orig(...args)
           }
           view.frame.x_range.setv({start: -2.5, end: 2.5})
           view.frame.y_range.setv({start: -2.0, end: 2.0})
        }"""
    )
    page.wait_for_function(WAIT_LABELS, arg=n0, timeout=10000)
    res = placed(page)
    assert res["stats"]["errors"] == e0 + 1
    assert sorted(label["text"] for label in res["labels"]) == ["Monocyte 1", "Monocyte 2", "Monocyte 3"]

    # 2. Permanent failure: stops retrying after a few attempts and reports has_finished().
    e1 = res["stats"]["errors"]
    page.evaluate(
        """() => {
           const {view, l} = window.__labels()
           l.client_anchors = async () => { throw new Error("permanent failure") }
           view.frame.x_range.setv({start: -10, end: 10})
           view.frame.y_range.setv({start: -10, end: 7.5})
        }"""
    )
    page.wait_for_function(
        "(e1) => { const {l} = window.__labels(); return l.label_stats.errors > e1 && l.has_finished() }",
        arg=e1,
        timeout=10000,
    )
    errors_after = page.evaluate("() => window.__labels().l.label_stats.errors")
    assert 2 <= errors_after - e1 <= 5, errors_after - e1
