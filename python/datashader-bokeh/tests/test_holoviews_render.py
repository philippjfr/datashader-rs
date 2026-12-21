"""A datashaded hv.Points page draws what datashader draws for the same view."""

import numpy as np
import pandas as pd
import pytest

hv = pytest.importorskip("holoviews")

from bokeh.embed import file_html  # noqa: E402
from bokeh.resources import INLINE  # noqa: E402

from datashader_bokeh import DatashaderRenderer  # noqa: E402
from helpers import (  # noqa: E402
    BACKENDS,
    POINTS_STATE_JS,
    compare,
    grab_frame,
    in_view,
    isolated_rows,
    open_page,
    pixel,
    points_rows,
    reference,
    zoom,
)

N = 1_000_000


def make_points():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(2, N))
    base = (x > 0).astype(int) + 2 * (y > 0.5).astype(int)
    k = np.where(rng.random(N) < 0.7, base, rng.integers(0, 4, N))
    df = pd.DataFrame({"x": x, "y": y, "species": np.array(["d", "a", "c", "b"])[k]})
    return hv.Points(df, ["x", "y"], ["species"]).opts(width=800, height=600, legend_position="right")


CASES = {
    "count": {"cmap": "fire"},
    "count_cat": {"color": "species", "cmap": ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]},
}


@pytest.fixture(scope="module", params=BACKENDS)
def backend(request):
    return request.param


@pytest.fixture(scope="module", params=list(CASES))
def built(request, backend, server, pages_dir):
    # Imported here, not at collection: see test_holoviews.py.
    hv.extension("bokeh")
    from datashader_bokeh.holoviews import register, unregister

    register()
    try:
        fig = hv.render(make_points().opts(**CASES[request.param]))
    finally:
        unregister()
    (renderer,) = [r for r in fig.renderers if isinstance(r, DatashaderRenderer)]
    renderer.backend = backend
    name = f"holoviews_{request.param}_{backend}.html"
    (pages_dir / name).write_text(file_html(fig, INLINE, "test"))
    return {"url": f"{server}/{name}", "renderer": renderer, "case": request.param, "backend": backend}


def test_datashaded_points_match_datashader(browser, built):
    requests = []
    page = open_page(browser, built["url"], requests=requests)
    try:
        arr, geo = grab_frame(page)
        assert geo["active_backend"] == built["backend"]
        # hv.extension imports Panel, which adds its module shim to INLINE resources; the
        # static test server does not have it and the page does not need it.
        others = [u for u in requests if u != built["url"] and "/extensions/panel/" not in u]
        assert not others, others
        errors = [e for e in page.errors if not e.startswith("Failed to load resource")]
        assert not errors, errors
    finally:
        page.close()
    r = built["renderer"]
    data = {"x": r.source.data["x"], "y": r.source.data["y"]}
    w, h = round(geo["width"]), round(geo["height"])
    if r.agg == "count_cat":
        data["cat"] = r.source.data[r.category]
        kw = {
            "agg": "count_cat",
            "categories": r.categories,
            "color_key": dict(zip(r.categories, r.color_key, strict=True)),
        }
    else:
        kw = {"cmap": list(r.cmap)}
    ref = reference(data, geo["xr"], geo["yr"], w, h, how=r.how, **kw)
    same, mae = compare(arr, ref)
    print(f"hv.Points {built['case']} ({built['backend']}): {same:.4f} within 8/255, mean abs err {mae:.2f}")
    # The image is mostly inked (1e6 normal points), so the whole frame is compared.
    assert (ref[..., 3] > 0).mean() > 0.2
    assert same > 0.99


# A sparse corner of the normal cloud: a few dozen rows, far below points_threshold.
SPARSE_VIEW = ((2.5, 3.5), (2.5, 3.5))


def test_zoomed_in_rows_are_drawn_as_markers(browser, built):
    from PIL import ImageColor

    r = built["renderer"]
    glyph = r.points_renderer
    assert r.points_threshold == 50_000 and glyph is not None
    x, y = r.source.data["x"], r.source.data["y"]
    page = open_page(browser, built["url"])
    try:
        frames = page.evaluate(POINTS_STATE_JS)["stats"]["frames"]
        state = zoom(page, SPARSE_VIEW, switches=1)
        shown = points_rows(x, y, SPARSE_VIEW, r.points_threshold)
        assert state["points_mode"] and state["shown"] == shown.tolist()
        assert state["drawn_rows"] == len(shown)
        rows = in_view(x, y, SPARSE_VIEW)
        assert len(rows) > 10
        assert state["stats"]["frames"] == frames
        color = glyph.glyph.fill_color
        for row in np.intersect1d(isolated_rows({"x": x, "y": y}, shown, 0.03), rows)[:10]:
            if r.agg == "count_cat":
                want = color.transform.palette[r.source.data[r.category][row]]
                assert want == r.color_key[r.source.data[r.category][row]]
            else:
                # The colour of single-count pixels, the colormap's first.
                assert r.points_density_color
                want = r.cmap[0]
            rgba = pixel(page, x[row], y[row])
            want = ImageColor.getrgb(want)[:3]
            assert max(abs(a - b) for a, b in zip(rgba[:3], want, strict=True)) <= 3, (row, rgba, want)
        state = zoom(page, ((-4, 4), (-4, 4)), switches=2)
        assert not state["points_mode"] and state["drawn_rows"] == 0
        assert state["stats"]["frames"] > frames
        errors = [e for e in page.errors if not e.startswith("Failed to load resource")]
        assert not errors, errors
    finally:
        page.close()
