"""spread and dynspread re-shade the kept aggregate and match tf.spread and tf.dynspread."""

import numpy as np
import pytest
from bokeh.embed import file_html
from bokeh.resources import INLINE

from demo import make_figure
from helpers import BACKENDS, FRAME_JS, WAIT_FRAMES_GT, compare, grab_frame, open_page, reference

# Sparse, so that spreading changes most painted pixels. Only painted pixels are compared,
# since the background would dominate the match otherwise.
N = 3_000

CASES = [
    ({"spread": 1}, {"px": 1}),
    ({"spread": 2, "shape": "square"}, {"px": 2, "shape": "square"}),
    ({"dynspread": True}, {"threshold": 0.5, "max_px": 3}),
    (
        {"dynspread": True, "threshold": 0.9, "max_px": 5, "shape": "square"},
        {"threshold": 0.9, "max_px": 5, "shape": "square"},
    ),
    ({"spread": 2, "dynspread": True, "threshold": 0.9, "max_px": 5}, {"px": 2}),
]


@pytest.fixture(scope="module", params=BACKENDS)
def built(request, server, pages_dir):
    backend = request.param
    fig, _, source = make_figure(N, backend=backend, how="linear")
    name = f"spread_{backend}.html"
    (pages_dir / name).write_text(file_html(fig, INLINE, "test"))
    return {"url": f"{server}/{name}", "data": source.data, "backend": backend}


@pytest.fixture(scope="module")
def page(browser, built):
    pg = open_page(browser, built["url"])
    yield pg
    pg.close()


@pytest.mark.parametrize(
    "attrs, ref_spread", CASES, ids=["spread1", "square2", "dyn", "dyn-0.9-5-square", "spread-over-dyn"]
)
def test_spread_matches_datashader(page, built, attrs, ref_spread):
    s0 = page.evaluate(FRAME_JS)["stats"]
    base = {"spread": 0, "shape": "circle", "dynspread": False, "threshold": 0.5, "max_px": 3}
    page.evaluate("(attrs) => { window.__ds().r.model.setv(attrs) }", {**base, **attrs})
    page.wait_for_function(WAIT_FRAMES_GT, arg=s0["frames"], timeout=30000)
    page.wait_for_timeout(200)
    arr, geo = grab_frame(page)
    assert not page.errors, page.errors
    s1 = geo["stats"]
    assert s1["uploads"] == s0["uploads"] == 1
    assert s1["aggregations"] == s0["aggregations"], "a spread change must not re-aggregate"
    w, h = round(geo["width"]), round(geo["height"])
    ref = reference(built["data"], geo["xr"], geo["yr"], w, h, how="linear", spread=ref_spread)
    same, mae = compare(arr, ref, inked=True)
    print(f"{attrs} ({built['backend']}): {same:.4f} inked pixels within 8/255, mean abs err {mae:.2f}")
    assert same > 0.99
    # The spread image differs from the unspread one. With the defaults, dynspread keeps this
    # image as is (datashader picks px 0 too); the other cases spread it.
    if attrs != {"dynspread": True}:
        plain_ref = reference(built["data"], geo["xr"], geo["yr"], w, h, how="linear")
        assert not np.array_equal(plain_ref, ref)
        plain, _ = compare(arr, plain_ref, inked=True)
        assert plain < 0.9


def test_spread_follows_range_changes(page, built):
    """After a zoom the image is re-aggregated and still spread like datashader."""
    page.evaluate("() => { window.__ds().r.model.setv({spread: 1, dynspread: false, shape: 'circle'}) }")
    s0 = page.evaluate(FRAME_JS)["stats"]
    page.evaluate("""() => {
      const {view} = window.__ds()
      view.frame.x_range.setv({start: -3, end: 1})
      view.frame.y_range.setv({start: -2.5, end: 1.5})
    }""")
    page.wait_for_function(WAIT_FRAMES_GT, arg=s0["frames"], timeout=30000)
    page.wait_for_timeout(300)
    arr, geo = grab_frame(page)
    assert geo["stats"]["aggregations"] > s0["aggregations"]
    w, h = round(geo["width"]), round(geo["height"])
    ref = reference(built["data"], geo["xr"], geo["yr"], w, h, how="linear", spread={"px": 1})
    same, mae = compare(arr, ref, inked=True)
    print(f"spread after zoom ({built['backend']}): {same:.4f} inked pixels within 8/255, mean abs err {mae:.2f}")
    assert same > 0.99
