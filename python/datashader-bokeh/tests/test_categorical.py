"""count_cat with a category column and color_key, against datashader's ds.by plus tf.shade."""

import numpy as np
import pandas as pd
import pytest
from bokeh.embed import file_html
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure
from bokeh.resources import INLINE

from datashader_bokeh import DatashaderRenderer
from datashader_bokeh.renderer import categorical_codes
from demo import make_data
from helpers import BACKENDS, FRAME_JS, WAIT_FRAMES_GT, compare, grab_frame, open_page, reference

N = 1_000_000
NAMES = ["d", "a", "c", "b"]


def make_cat_data(n=N):
    x, y, v = make_data(n)
    rng = np.random.default_rng(7)
    # Categories follow the geometry with noise, so most pixels mix several of them.
    base = (x > 0).astype(int) + 2 * (y > 1).astype(int)
    k = np.where(rng.random(n) < 0.7, base, rng.integers(0, 4, n))
    return x, y, v, np.array(NAMES)[k]


@pytest.fixture(scope="module", params=BACKENDS)
def built(request, server, pages_dir):
    backend = request.param
    x, y, v, labels = make_cat_data()
    # Strings in the source: the renderer replaces them with codes and sets the names.
    source = ColumnDataSource({"x": x, "y": y, "v": v, "cat": labels})
    fig = figure(width=800, height=600, x_range=(-4, 4), y_range=(-3, 4))
    renderer = DatashaderRenderer(source=source, x="x", y="y", category="cat", agg="count_cat", backend=backend)
    fig.renderers.append(renderer)
    assert renderer.categories == sorted(NAMES)
    assert source.data["cat"].dtype == np.int16
    name = f"categorical_{backend}.html"
    (pages_dir / name).write_text(file_html(fig, INLINE, "test"))
    data = {"x": x, "y": y, "cat": source.data["cat"]}
    return {"url": f"{server}/{name}", "data": data, "backend": backend, "names": renderer.categories}


@pytest.fixture
def page(browser, built):
    pg = open_page(browser, built["url"])
    yield pg
    pg.close()


def check(page, built, label, **kw):
    arr, geo = grab_frame(page)
    assert not page.errors, page.errors
    w, h = round(geo["width"]), round(geo["height"])
    ref = reference(built["data"], geo["xr"], geo["yr"], w, h, agg="count_cat", categories=built["names"], **kw)
    same, mae = compare(arr, ref)
    print(f"count_cat {label} ({built['backend']}): {same:.4f} within 8/255, mean abs err {mae:.2f}")
    assert same > 0.99
    return geo["stats"]


def restyle(page, attrs):
    s0 = page.evaluate(FRAME_JS)["stats"]
    page.evaluate("(attrs) => { window.__ds().r.model.setv(attrs) }", attrs)
    page.wait_for_function(WAIT_FRAMES_GT, arg=s0["frames"], timeout=30000)
    page.wait_for_timeout(200)
    return s0


def test_default_color_key_matches_datashader(page, built):
    stats = check(page, built, "Sets1to3 eq_hist")
    assert stats["uploads"] == 1


@pytest.mark.parametrize(
    "attrs, kw",
    [
        ({"color_key": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]}, {}),
        ({"color_key": {"a": "red", "b": "#00aa00", "c": "blue", "d": "#999900"}, "how": "log"}, {}),
        ({"how": "linear", "alpha": 200, "min_alpha": 80}, {}),
        ({"how": "cbrt", "color_baseline": 0}, {}),
    ],
    ids=["list", "dict-log", "linear-alpha", "cbrt-baseline"],
)
def test_shading_options_match_datashader(page, built, attrs, kw):
    """Categorical shading options match tf.shade. count_cat with the default mixing keeps
    colour sums, so a new colour key aggregates again and other options re-shade."""
    s0 = restyle(page, attrs)
    ref_kw = dict(attrs)
    if isinstance(ref_kw.get("color_key"), dict):
        from matplotlib.colors import to_hex

        ref_kw["color_key"] = {k: to_hex(c) for k, c in ref_kw["color_key"].items()}
    stats = check(page, built, str(attrs), **ref_kw, **kw)
    assert stats["uploads"] == s0["uploads"]
    assert stats["aggregations"] == s0["aggregations"] + ("color_key" in attrs)


def test_switching_agg_keeps_the_upload(page, built):
    """count and count_cat share the resident points; switching only re-aggregates."""
    s0 = restyle(page, {"agg": "count"})
    arr, geo = grab_frame(page)
    w, h = round(geo["width"]), round(geo["height"])
    same, _ = compare(arr, reference(built["data"], geo["xr"], geo["yr"], w, h))
    assert same > 0.99
    assert geo["stats"]["uploads"] == s0["uploads"]
    restyle(page, {"agg": "count_cat"})
    stats = check(page, built, "back to count_cat")
    assert stats["uploads"] == s0["uploads"]


def test_string_labels_in_the_browser_are_mapped_by_name(browser, server, pages_dir):
    """Strings that reach the browser (here a JS-side data change) are coded through `categories`."""
    source = ColumnDataSource({"x": np.array([0.33, 1.33], "f4"), "y": np.array([0.37, 0.37], "f4"), "cat": ["b", "a"]})
    fig = figure(width=300, height=200, x_range=(0, 2), y_range=(0, 1))
    color_key = {"a": "#ff0000", "b": "#0000ff"}
    renderer = DatashaderRenderer(
        source=source, x="x", y="y", category="cat", agg="count_cat", color_key=color_key, backend="cpu"
    )
    fig.renderers.append(renderer)
    assert renderer.categories == ["a", "b"]
    (pages_dir / "cat_stream.html").write_text(file_html(fig, INLINE, "test"))
    pg = open_page(browser, f"{server}/cat_stream.html")
    try:
        f0 = pg.evaluate(FRAME_JS)["stats"]["frames"]
        pg.evaluate("""() => {
          const s = window.__ds().r.model.source
          s.data = {x: [0.33, 1.33, 0.63, 1.63], y: [0.37, 0.37, 0.13, 0.13], cat: ['b', 'a', 'a', 'zzz']}
        }""")
        pg.wait_for_function(WAIT_FRAMES_GT, arg=f0, timeout=30000)
        pg.wait_for_timeout(200)
        arr, _ = grab_frame(pg)
        assert not pg.errors, pg.errors
        # Left half: a 'b' and an 'a' point; right half: an 'a' (the unknown label is skipped).
        reds = (arr[..., 0] > 200) & (arr[..., 2] < 60)
        blues = (arr[..., 2] > 200) & (arr[..., 0] < 60)
        w = arr.shape[1]
        assert reds[:, : w // 2].any() and blues[:, : w // 2].any()
        assert reds[:, w // 2 :].any() and not blues[:, w // 2 :].any()
    finally:
        pg.close()


def test_categorical_codes():
    codes, names = categorical_codes(pd.Series(pd.Categorical(["x", "y", "x"], categories=["y", "x"])))
    assert names == ["y", "x"] and codes.tolist() == [1, 0, 1]
    codes, names = categorical_codes(
        pd.Categorical(["x", None, "z", "y"], categories=["x", "y", "z"]), categories=["y", "x"]
    )
    assert names == ["y", "x"] and codes.tolist() == [1, -1, -1, 0]
    codes, names = categorical_codes(np.array(["b", "a", "c"]), categories=["c", "b"])
    assert names == ["c", "b"] and codes.tolist() == [1, -1, 0]
    codes, names = categorical_codes(np.array([2, 0], np.int64))
    assert names is None and codes.tolist() == [2, 0]
    with pytest.raises(ValueError, match="at most 256"):
        categorical_codes(np.arange(300).astype(str))


AGG_JS = "() => { const a = window.__ds().r.aggregate; return {agg: a.agg, ncat: a.ncat} }"


def test_mix_keeps_colour_sums(page, built):
    """count_cat with the default mixing keeps colour sums and the predominance and entropy
    shadings their summaries; a positive color_baseline needs every category's count."""
    restyle(page, {"shading": "mix", "color_baseline": None, "how": "linear"})
    assert page.evaluate(AGG_JS) == {"agg": "color_sum", "ncat": 4}
    restyle(page, {"color_baseline": 1})
    assert page.evaluate(AGG_JS) == {"agg": "count_cat", "ncat": 4}
    for shading, agg in (("predominance", "predominance"), ("entropy", "entropy_count")):
        restyle(page, {"color_baseline": None, "shading": shading})
        assert page.evaluate(AGG_JS) == {"agg": agg, "ncat": 4}, shading
    restyle(page, {"shading": "mix"})
    assert page.evaluate(AGG_JS)["agg"] == "color_sum"
