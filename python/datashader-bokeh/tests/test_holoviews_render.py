"""A datashaded hv.Points page draws what datashader draws for the same view."""

import numpy as np
import pandas as pd
import pytest

hv = pytest.importorskip("holoviews")

from bokeh.embed import file_html  # noqa: E402
from bokeh.resources import INLINE  # noqa: E402

from datashader_bokeh import DatashaderRenderer  # noqa: E402
from helpers import BACKENDS, compare, grab_frame, open_page, reference  # noqa: E402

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
