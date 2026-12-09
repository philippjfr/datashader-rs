"""End-to-end checks of DatashaderRenderer against datashader, on the WebGPU and CPU backends."""

import numpy as np
import pytest
from bokeh.embed import file_html
from bokeh.resources import INLINE

from demo import make_figure
from helpers import (
    BACKENDS,
    FRAME_JS,
    WAIT_FRAME,
    WAIT_FRAMES_GT,
    WAIT_UPLOADS_GT,
    compare,
    draw_order,
    grab_frame,
    open_page,
    reference,
)

N = 1_000_000
W, H = 800, 600


@pytest.fixture(scope="module", params=BACKENDS)
def built(request, server, pages_dir):
    backend = request.param
    fig, renderer, source = make_figure(N, W, H, backend=backend)
    name = f"renderer_{backend}.html"
    (pages_dir / name).write_text(file_html(fig, INLINE, "test"))
    return {"url": f"{server}/{name}", "data": source.data, "backend": backend}


@pytest.fixture
def page(browser, built):
    pg = open_page(browser, built["url"])
    yield pg
    pg.close()


def test_initial_render_matches_datashader(page, built):
    arr, geo = grab_frame(page)
    assert not page.errors, page.errors
    assert geo["active_backend"] == built["backend"]
    assert geo["dpr"] == 1
    w, h = round(geo["width"]), round(geo["height"])
    assert arr.shape[:2] == (h, w)
    assert (h, w) == (573, 743)
    nonwhite = (arr[..., :3].sum(axis=-1) < 3 * 240).mean()
    assert nonwhite > 0.1
    same, mae = compare(arr, reference(built["data"], geo["xr"], geo["yr"], w, h))
    print(f"initial ({built['backend']}): {same:.4f} pixels within 8/255, mean abs err {mae:.2f}")
    assert same > 0.99


def test_range_change_reaggregates(page, built):
    before, _ = grab_frame(page)
    n0 = page.evaluate(FRAME_JS)["stats"]["frames"]
    page.evaluate("""() => {
      const {view} = window.__ds()
      view.frame.x_range.setv({start: -1, end: 2})
      view.frame.y_range.setv({start: -1.5, end: 2.5})
    }""")
    page.wait_for_function(WAIT_FRAMES_GT, arg=n0, timeout=30000)
    page.wait_for_timeout(300)
    after, geo = grab_frame(page)
    assert not page.errors, page.errors
    assert geo["xr"] == [-1, 2]
    # Frame size can change with the tick label width, so compare the shared corner only.
    hh, ww = min(before.shape[0], after.shape[0]), min(before.shape[1], after.shape[1])
    assert np.abs(before[:hh, :ww].astype(int) - after[:hh, :ww].astype(int)).mean() > 5
    w, h = round(geo["width"]), round(geo["height"])
    same, mae = compare(after, reference(built["data"], geo["xr"], geo["yr"], w, h))
    print(f"zoomed ({built['backend']}): {same:.4f} pixels within 8/255, mean abs err {mae:.2f}")
    assert same > 0.99


@pytest.mark.parametrize("agg", ["sum", "mean", "min", "max"])
def test_value_reductions_match_datashader(page, built, agg):
    s0 = page.evaluate(FRAME_JS)["stats"]
    page.evaluate(f"""() => {{
      const m = window.__ds().r.model
      m.setv({{values: 'v', agg: '{agg}'}})
    }}""")
    page.wait_for_function(WAIT_UPLOADS_GT, arg=s0["uploads"], timeout=30000)
    page.wait_for_function(WAIT_FRAMES_GT, arg=s0["frames"], timeout=30000)
    page.wait_for_timeout(300)
    arr, geo = grab_frame(page)
    assert not page.errors, page.errors
    assert geo["stats"]["uploads"] == s0["uploads"] + 1
    w, h = round(geo["width"]), round(geo["height"])
    same, mae = compare(arr, reference(built["data"], geo["xr"], geo["yr"], w, h, agg=agg))
    print(f"{agg} ({built['backend']}): {same:.4f} pixels within 8/255, mean abs err {mae:.2f}")
    assert same > 0.99
    # The reductions are told apart: the frame does not also match the count image.
    as_count, _ = compare(arr, reference(built["data"], geo["xr"], geo["yr"], w, h))
    assert as_count < 0.95


def test_style_change_reshades_without_upload(page, built):
    s0 = page.evaluate(FRAME_JS)["stats"]
    assert s0["uploads"] == 1
    page.evaluate("() => { window.__ds().r.model.cmap = 'inferno' }")
    page.wait_for_function(WAIT_FRAMES_GT, arg=s0["frames"], timeout=30000)
    s1 = page.evaluate(FRAME_JS)["stats"]
    assert s1["uploads"] == 1, s1
    assert s1["shades"] > s0["shades"]
    arr, geo = grab_frame(page)
    w, h = round(geo["width"]), round(geo["height"])
    same, _ = compare(arr, reference(built["data"], geo["xr"], geo["yr"], w, h, cmap="inferno"))
    assert same > 0.99


def test_cmap_list_matches_datashader(page, built):
    import colorcet

    palette = list(colorcet.kbc)[::-1]
    s0 = page.evaluate(FRAME_JS)["stats"]
    page.evaluate("(p) => { window.__ds().r.model.cmap = p }", palette)
    page.wait_for_function(WAIT_FRAMES_GT, arg=s0["frames"], timeout=30000)
    arr, geo = grab_frame(page)
    assert not page.errors, page.errors
    w, h = round(geo["width"]), round(geo["height"])
    same, _ = compare(arr, reference(built["data"], geo["xr"], geo["yr"], w, h, cmap=palette))
    assert same > 0.99


def test_source_change_reuploads(page, built):
    s0 = page.evaluate(FRAME_JS)["stats"]
    page.evaluate("""() => {
      const m = window.__ds().r.model
      const col = (name) => m.source.get_column(name)
      const x = new Float32Array(col('x'))
      for (let i = 0; i < x.length; i++) x[i] += 0.5
      m.source.data = {x, y: col('y'), v: col('v')}
    }""")
    page.wait_for_function(WAIT_UPLOADS_GT, arg=s0["uploads"], timeout=30000)
    s1 = page.evaluate(FRAME_JS)["stats"]
    assert s1["uploads"] == s0["uploads"] + 1
    assert not page.errors, page.errors


def test_wheel_zoom_and_pan_reaggregate(page, built):
    """Real mouse wheel and drag events change the range and the image follows."""
    geo = page.evaluate(FRAME_JS)
    box = page.locator(".bk-Canvas, canvas").first.bounding_box()
    cx = box["x"] + geo["left"] + geo["width"] / 2
    cy = box["y"] + geo["top"] + geo["height"] / 2
    f0 = geo["stats"]["frames"]
    page.mouse.move(cx, cy)
    page.mouse.wheel(0, -400)
    page.wait_for_function(WAIT_FRAMES_GT, arg=f0, timeout=30000)
    page.wait_for_timeout(400)
    zoomed = page.evaluate(FRAME_JS)
    assert zoomed["xr"][1] - zoomed["xr"][0] < 8 - 1e-6
    f1 = zoomed["stats"]["frames"]
    page.mouse.down()
    page.mouse.move(cx + 120, cy + 60, steps=8)
    page.mouse.up()
    page.wait_for_function(WAIT_FRAMES_GT, arg=f1, timeout=30000)
    page.wait_for_timeout(400)
    arr, panned = grab_frame(page)
    assert panned["xr"][0] < zoomed["xr"][0]
    assert not page.errors, page.errors
    ref = reference(built["data"], panned["xr"], panned["yr"], arr.shape[1], arr.shape[0])
    same, mae = compare(arr, ref)
    print(f"after wheel+pan ({built['backend']}): {same:.4f} within 8/255, mean abs err {mae:.2f}")
    assert same > 0.99


def test_has_finished_and_export(page, built):
    """The document reports idle after a range change, and canvas export returns pixels."""
    page.evaluate("() => { window.__ds().view.frame.x_range.setv({start: -2, end: 2}) }")
    page.wait_for_function(
        "() => { const {view, r} = window.__ds(); return view.has_finished() && !r.busy }", timeout=30000
    )
    size = page.evaluate(
        """async () => {
      const {view} = window.__ds()
      const blob = await view.export("png").to_blob()
      return blob.size
    }"""
    )
    assert size > 10_000


def test_hidpi_matches_datashader(browser, built):
    """At device_scale_factor 2 the aggregate is rendered at frame size * 2 and still matches."""
    pg = open_page(browser, built["url"], dpr=2)
    try:
        pg.wait_for_timeout(300)
        arr, geo = grab_frame(pg)
        assert geo["dpr"] == 2 and not pg.errors, pg.errors
        ref = reference(built["data"], geo["xr"], geo["yr"], arr.shape[1], arr.shape[0])
        same, mae = compare(arr, ref)
        print(
            f"dpr2 ({built['backend']}): {same:.4f} within 8/255, mean abs err {mae:.2f}, {arr.shape[1]}x{arr.shape[0]}"
        )
        assert same > 0.99
    finally:
        pg.close()


def test_data_range_autoranges_to_the_data(browser, server, pages_dir):
    """Without explicit ranges, DataRange1d spans the source through the view's bounds()."""
    from bokeh.models import ColumnDataSource
    from bokeh.plotting import figure

    from datashader_bokeh import DatashaderRenderer

    x = np.linspace(10, 20, 1000, dtype=np.float32)
    source = ColumnDataSource({"x": x, "y": x * 2})
    fig = figure(width=400, height=300)
    fig.renderers.append(DatashaderRenderer(source=source, x="x", y="y", backend="cpu"))
    (pages_dir / "autorange.html").write_text(file_html(fig, INLINE, "autorange"))
    pg = open_page(browser, f"{server}/autorange.html")
    try:
        pg.wait_for_function(WAIT_FRAME, arg=1, timeout=30000)
        geo = pg.evaluate(FRAME_JS)
        assert geo["xr"][0] < 10 < 20 < geo["xr"][1] < 22
        assert geo["yr"][0] < 20 < 40 < geo["yr"][1] < 44
        assert not pg.errors, pg.errors
    finally:
        pg.close()


def test_draws_over_tiles_and_under_later_glyphs():
    from bokeh.models import WMTSTileSource
    from bokeh.plotting import figure

    from datashader_bokeh import DatashaderRenderer

    fig = figure(x_axis_type="mercator", y_axis_type="mercator")
    renderer = DatashaderRenderer(x="x", y="y")
    fig.renderers.append(renderer)
    tiles = fig.add_tile(WMTSTileSource(url="http://x/{Z}/{X}/{Y}.png"))
    markers = fig.scatter([0], [0])
    assert renderer.level == "glyph"
    assert draw_order(fig) == [tiles, renderer, markers]
