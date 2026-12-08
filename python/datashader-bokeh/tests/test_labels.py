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
