"""The HoloViews ``track`` option of hv.Points and hv.Path.

In its own test_holoviews file: holoviews.plotting.bokeh imports Panel, which changes every page
Bokeh renders in this process afterwards, so conftest runs these files after the browser tests.
"""

import pytest

rs = pytest.importorskip("datashader_rs")
if not hasattr(rs, "Tracks"):
    pytest.skip("datashader-rs without Tracks", allow_module_level=True)

from datashader_bokeh import DatashaderRenderer  # noqa: E402
from test_tracks import ships  # noqa: E402


@pytest.mark.parametrize("kind", ["Points", "Path"])
def test_holoviews_track_option(session_doc, kind):
    hv = pytest.importorskip("holoviews")
    hv.extension("bokeh")
    from datashader_bokeh import DatashaderHoverTool, DatashaderLassoSelectTool, DatashaderTapTool
    from datashader_bokeh.holoviews import register, unregister

    register()
    try:
        df = ships()
        el = getattr(hv, kind)(df, ["x", "y"], ["ship", "t", "speed", "kind"]).opts(
            track="ship",
            track_time="t",
            color="kind",
            tools=["box_select", "lasso_select", "tap", "hover"],
            selection_color="#00bbff",
            nonselection_alpha=0.35,
        )
        plot = hv.renderer("bokeh").instance(mode="server").get_plot(el, doc=session_doc)
        (r,) = [r for r in plot.state.renderers if isinstance(r, DatashaderRenderer)]
        assert r.aggregation == "server" and r.agg == "count_cat" and r.categories == ["cargo", "tanker"]
        tools = {type(t) for t in plot.state.toolbar.tools}
        assert {DatashaderLassoSelectTool, DatashaderTapTool, DatashaderHoverTool} <= tools
        assert r.selection_color == "#00bbff" and r.nonselection_alpha == 0.35
        box, lasso = plot.handles["box_select"], plot.handles["lasso_select"]
        assert "change:mode" in box.js_property_callbacks and "change:mode" in lasso.js_property_callbacks
        svc = plot._tracks_service
        assert svc.tracks.count == 40
        rows = svc.select({"type": "box", "x_range": (-0.2, 0.2), "y_range": (-1.05, -0.55)})
        r.selection = rows.encode()
        assert r.highlight_predicates[0]["values"] == [1010, 1011, 1012, 1013, 1014]
        assert r.hover_columns == ["track", "points", "start", "end", "length"]
    finally:
        unregister()
