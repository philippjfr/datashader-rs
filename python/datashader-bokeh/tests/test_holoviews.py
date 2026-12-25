"""DatashaderPointPlot: hv.Points drawn by a DatashaderRenderer above datashade_threshold rows."""

import logging

import numpy as np
import pandas as pd
import pytest

hv = pytest.importorskip("holoviews")

from bokeh.models import BoxSelectTool, GlyphRenderer, HoverTool, LassoSelectTool  # noqa: E402
from holoviews.core.options import Store  # noqa: E402

from datashader_bokeh import (  # noqa: E402
    DatashaderBoxSelectTool,
    DatashaderHoverTool,
    DatashaderLabels,
    DatashaderLassoSelectTool,
    DatashaderRenderer,
)
from helpers import draw_order  # noqa: E402

# holoviews.plotting.bokeh imports Panel, whose models add a script to every page Bokeh
# renders in this process afterwards, so it is imported by the fixture, and conftest runs
# these tests after the other browser tests.
CATEGORY_COLUMN = "_ds_category"
VALUES_COLUMN = "_ds_values"


@pytest.fixture(scope="module")
def dsh():
    hv.extension("bokeh")
    import datashader_bokeh.holoviews as dsh

    assert (dsh.CATEGORY_COLUMN, dsh.VALUES_COLUMN) == (CATEGORY_COLUMN, VALUES_COLUMN)
    return dsh


@pytest.fixture(autouse=True)
def registered(dsh):
    dsh.register()
    yield
    dsh.unregister()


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


def points(n, **opts):
    return hv.Points(frame(n), ["x", "y"], ["v", "c"]).opts(**opts)


def ds_renderers(fig):
    return [r for r in fig.renderers if isinstance(r, DatashaderRenderer)]


def glyph_renderers(fig):
    """The scatter glyphs, without legend proxies and the DatashaderRenderers' points renderers."""
    points = {id(r.points_renderer) for r in ds_renderers(fig)}
    return [
        r
        for r in fig.renderers
        if isinstance(r, GlyphRenderer) and "datashader_legend" not in r.tags and id(r) not in points
    ]


def test_register_and_unregister(dsh):
    from holoviews.plotting.bokeh.chart import PointPlot

    assert Store.registry["bokeh"][hv.Points] is dsh.DatashaderPointPlot
    dsh.unregister()
    assert Store.registry["bokeh"][hv.Points] is PointPlot
    dsh.register()
    dsh.register()
    dsh.unregister()
    assert Store.registry["bokeh"][hv.Points] is PointPlot
    dsh.register()


def test_options_validate_once_registered(dsh):
    el = points(10, datashade_threshold=0, how="log", spread=1)
    assert ds_renderers(hv.render(el))
    dsh.unregister()
    assert not ds_renderers(hv.render(points(10)))


def test_above_threshold_draws_through_datashader_renderer():
    fig = hv.render(points(2000, datashade_threshold=1000))
    (renderer,) = ds_renderers(fig)
    assert not glyph_renderers(fig)
    assert (renderer.x, renderer.y, renderer.agg, renderer.how) == ("x", "y", "count", "eq_hist")
    assert renderer.source.data["x"].shape == (2000,)
    # Only the coordinates go to the browser; hover columns are not needed for aggregates.
    assert sorted(renderer.source.data) == ["x", "y"]
    assert len(renderer.cmap) == 256


def test_at_or_below_threshold_is_a_plain_point_plot(dsh):
    el = points(1000, datashade_threshold=1000, color="c", size=4)
    fig = hv.render(el)
    dsh.unregister()
    ref = hv.render(el)
    assert not ds_renderers(fig)
    (glyph,) = glyph_renderers(fig)
    (ref_glyph,) = glyph_renderers(ref)
    assert type(glyph.glyph) is type(ref_glyph.glyph)
    assert sorted(glyph.data_source.data) == sorted(ref_glyph.data_source.data)
    assert glyph.glyph.size == ref_glyph.glyph.size


def test_threshold_zero_and_none():
    assert ds_renderers(hv.render(points(10, datashade_threshold=0)))
    assert not ds_renderers(hv.render(points(200_000, datashade_threshold=None)))


def test_default_threshold(dsh):
    assert dsh.DatashaderPointPlot.datashade_threshold == 100_000
    assert not ds_renderers(hv.render(points(100_000)))
    assert ds_renderers(hv.render(points(100_001)))


def test_categorical_color_is_count_cat():
    fig = hv.render(points(2000, datashade_threshold=0, color="c", cmap=["red", "green", "blue"]))
    (renderer,) = ds_renderers(fig)
    assert renderer.agg == "count_cat"
    assert renderer.category == CATEGORY_COLUMN
    codes = renderer.source.data[CATEGORY_COLUMN]
    assert codes.dtype == np.int16
    names = renderer.categories
    assert sorted(names) == ["a", "b", "c"]
    np.testing.assert_array_equal(np.array(names)[codes], frame(2000)["c"].to_numpy())
    assert renderer.color_key == ["red", "green", "blue"]
    # The legend lists the categories with their colours.
    (legend,) = fig.legend
    assert [item.label.value for item in legend.items] == names


def test_categorical_dim_expression_and_dict_cmap():
    cmap = {"a": "#ff0000", "b": "#00ff00", "c": "#0000ff"}
    fig = hv.render(points(2000, datashade_threshold=0, color=hv.dim("c"), cmap=cmap))
    (renderer,) = ds_renderers(fig)
    assert renderer.agg == "count_cat"
    assert dict(zip(renderer.categories, renderer.color_key, strict=True)) == cmap


def test_numeric_color_is_mean():
    fig = hv.render(points(2000, datashade_threshold=0, color="v"))
    (renderer,) = ds_renderers(fig)
    assert (renderer.agg, renderer.values) == ("mean", VALUES_COLUMN)
    data = renderer.source.data[VALUES_COLUMN]
    assert data.dtype == np.float32
    np.testing.assert_allclose(data, frame(2000)["v"].to_numpy(), rtol=1e-6)
    fig = hv.render(points(2000, datashade_threshold=0, color=hv.dim("v") * 2))
    (renderer,) = ds_renderers(fig)
    np.testing.assert_allclose(renderer.source.data[VALUES_COLUMN], 2 * frame(2000)["v"].to_numpy(), rtol=1e-6)


def test_plot_options_map_to_renderer():
    el = points(
        2000,
        datashade_threshold=0,
        agg="count",
        how="log",
        spread=2,
        dynspread=True,
        max_px=5,
        threshold=0.7,
        shading="predominance",
        cmap="fire",
        nonselection_alpha=0.1,
        selection_color="red",
    )
    (renderer,) = ds_renderers(hv.render(el))
    props = {k: getattr(renderer, k) for k in ("agg", "how", "spread", "dynspread", "max_px", "threshold", "shading")}
    assert props == {
        "agg": "count",
        "how": "log",
        "spread": 2,
        "dynspread": True,
        "max_px": 5,
        "threshold": 0.7,
        "shading": "predominance",
    }
    assert (renderer.nonselection_alpha, renderer.selection_color) == (0.1, "red")
    import colorcet

    assert renderer.cmap[0].lower() == colorcet.fire[0].lower()


def test_scatter_only_options_warn_once(caplog):
    el = points(2000, datashade_threshold=0, points_threshold=0, size=10, marker="square", line_width=2)
    with caplog.at_level(logging.WARNING):
        hv.render(el)
    msgs = [r.getMessage() for r in caplog.records if "no effect" in r.getMessage()]
    assert len(msgs) == 1
    assert "line_width, marker, size" in msgs[0]
    caplog.clear()
    # With markers when zoomed in, only what the markers cannot use is ignored.
    el = points(2000, datashade_threshold=0, size=10, marker="square", radius=0.1)
    with caplog.at_level(logging.WARNING):
        hv.render(el)
    msgs = [r.getMessage() for r in caplog.records if "no effect" in r.getMessage()]
    assert len(msgs) == 1
    assert msgs[0].startswith("radius has no effect")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        hv.render(points(2000, datashade_threshold=0))
    assert not [r for r in caplog.records if "no effect" in r.getMessage()]


def test_alpha_warns_unless_count_cat(caplog):
    with caplog.at_level(logging.WARNING):
        (renderer,) = ds_renderers(hv.render(points(2000, datashade_threshold=0, alpha=0.5)))
    assert renderer.agg == "count"
    msgs = [r.getMessage() for r in caplog.records if "alpha only sets" in r.getMessage()]
    assert len(msgs) == 1 and "agg='count'" in msgs[0] and "markers" in msgs[0]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        hv.render(points(2000, datashade_threshold=0, points_threshold=0, alpha=0.5))
    msgs = [r.getMessage() for r in caplog.records if "alpha only sets" in r.getMessage()]
    assert len(msgs) == 1 and msgs[0].endswith("is ignored.")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        (renderer,) = ds_renderers(hv.render(points(2000, datashade_threshold=0, color="c", alpha=0.5)))
    assert (renderer.agg, renderer.alpha) == ("count_cat", 128)
    assert not [r for r in caplog.records if "alpha" in r.getMessage()]


def test_tools_are_substituted():
    el = points(2000, datashade_threshold=0, tools=["hover", "box_select", "lasso_select"])
    fig = hv.render(el)
    tools = fig.toolbar.tools
    (renderer,) = ds_renderers(fig)
    (hover,) = [t for t in tools if isinstance(t, DatashaderHoverTool)]
    assert hover.renderers == [renderer]
    assert not [t for t in tools if isinstance(t, HoverTool)]
    assert [type(t) for t in tools if isinstance(t, BoxSelectTool)] == [DatashaderBoxSelectTool]
    assert [type(t) for t in tools if isinstance(t, LassoSelectTool)] == [DatashaderLassoSelectTool]


def test_select_tool_instances_keep_their_properties():
    el = points(2000, datashade_threshold=0, tools=[BoxSelectTool(dimensions="width")])
    (box,) = [t for t in hv.render(el).toolbar.tools if isinstance(t, BoxSelectTool)]
    assert type(box) is DatashaderBoxSelectTool
    assert box.dimensions == "width"


def test_below_threshold_keeps_hover_tool():
    fig = hv.render(points(100, tools=["hover"]))
    assert [type(t) for t in fig.toolbar.tools if "Hover" in type(t).__name__] == [HoverTool]


def _dmap():
    def make(n):
        return hv.Points(frame(n, seed=n), ["x", "y"], ["v", "c"]).opts(
            color="c", tools=["hover"], datashade_threshold=1000
        )

    return hv.DynamicMap(make, kdims="n").redim.values(n=[500, 5000])


def _hovers(fig):
    return [type(t) for t in fig.toolbar.tools if "Hover" in type(t).__name__]


def test_dynamic_map_swaps_renderer_in_place():
    plot = hv.renderer("bokeh").get_plot(_dmap())
    fig, source = plot.state, plot.handles["source"]
    assert glyph_renderers(fig) and not ds_renderers(fig)
    assert _hovers(fig) == [HoverTool]

    plot.update((5000,))
    (renderer,) = ds_renderers(fig)
    assert not glyph_renderers(fig)
    assert plot.handles["glyph_renderer"] is renderer
    assert renderer.source is source is plot.handles["source"]
    assert sorted(source.data) == [CATEGORY_COLUMN, "x", "y"]
    assert len(source.data["x"]) == 5000
    assert _hovers(fig) == [DatashaderHoverTool]
    assert "hover" not in plot.handles
    assert [i.label.value for i in fig.legend[0].items] == renderer.categories

    plot.update((500,))
    assert not ds_renderers(fig)
    (glyph,) = glyph_renderers(fig)
    assert plot.handles["glyph_renderer"] is glyph
    assert glyph.data_source is source
    assert CATEGORY_COLUMN not in source.data
    assert len(source.data["x"]) == 500
    assert _hovers(fig) == [HoverTool]
    assert plot.handles["hover"].renderers == [glyph]
    assert not [r for r in fig.renderers if "datashader_legend" in r.tags]

    plot.update((5000,))
    (renderer2,) = ds_renderers(fig)
    assert renderer2 is not renderer
    (hover,) = [t for t in fig.toolbar.tools if isinstance(t, DatashaderHoverTool)]
    assert hover.renderers == [renderer2]


@pytest.mark.parametrize("color", [None, "c"])
def test_swaps_in_an_overlay_leave_one_renderer_per_legend_item(color):
    from bokeh.models import DataRenderer

    def make(n):
        opts = {"datashade_threshold": 1000} if color is None else {"datashade_threshold": 1000, "color": color}
        return hv.Points(frame(n, seed=n), ["x", "y"], ["v", "c"], label="P").opts(**opts)

    # n=0 hides the points, so the overlay drops their legend items before the next crossing.
    hmap = hv.HoloMap({n: make(n) for n in (0, 500, 5000)}, kdims="n")
    plot = hv.renderer("bokeh").get_plot(hmap * hv.Curve([(0, 0), (1, 1)], label="line"))
    fig = plot.state
    for n in (5000, 500, 0, 5000, 500, 5000, 500):
        plot.update((n,))
        live = [item for legend in fig.legend for item in legend.items]
        for item in [*plot.handles["legend_items"], *live]:
            assert all(r in fig.renderers for r in item.renderers)
        assert all(len(item.renderers) == 1 for item in live)
        assert [m for m in fig.references() if isinstance(m, DataRenderer) and m not in fig.renderers] == []


@pytest.mark.parametrize("color", [None, "c"])
def test_a_crossing_computes_the_frame_data_once(dsh, monkeypatch, color):
    calls = []
    frame_data = dsh.DatashaderPointPlot._frame_data
    codes = dsh.categorical_codes

    def counting_frame_data(self, element, ranges, style):
        calls.append(len(element))
        return frame_data(self, element, ranges, style)

    def counting_codes(values, factors=None):
        calls.append("codes")
        return codes(values, factors)

    monkeypatch.setattr(dsh.DatashaderPointPlot, "_frame_data", counting_frame_data)
    monkeypatch.setattr(dsh, "categorical_codes", counting_codes)

    def make(n):
        opts = {"datashade_threshold": 1000} if color is None else {"datashade_threshold": 1000, "color": color}
        return hv.Points(frame(n, seed=n), ["x", "y"], ["v", "c"]).opts(**opts)

    plot = hv.renderer("bokeh").get_plot(hv.DynamicMap(make, kdims="n").redim.values(n=[500, 5000]))
    codes_once = ["codes"] if color else []
    for n in (5000, 500, 5000):
        calls.clear()
        plot.update((n,))
        assert calls == ([n, *codes_once] if n > 1000 else [n])
    assert len(plot.handles["source"].data["x"]) == 5000


@pytest.mark.parametrize("color", [None, "c"])
def test_a_crossing_after_an_unchanged_frame_fills_the_source(color):
    opts = {"datashade_threshold": 1000} if color is None else {"datashade_threshold": 1000, "color": color}
    elements = {n: hv.Points(frame(n, seed=n), ["x", "y"], ["v", "c"]).opts(**opts) for n in (500, 5000)}
    stream = hv.streams.Stream.define("N", n=500)()
    plot = hv.renderer("bokeh").get_plot(hv.DynamicMap(lambda n: elements[n], streams=[stream]))
    # Returning the same element again leaves the source static right before each crossing.
    for n in (500, 5000, 5000, 500):
        stream.event(n=n)
        assert len(plot.handles["source"].data["x"]) == n


def test_dynamic_map_update_above_threshold_updates_renderer():
    def make(n):
        return hv.Points(frame(n, seed=n), ["x", "y"], ["v", "c"]).opts(datashade_threshold=0, how="linear")

    dmap = hv.DynamicMap(make, kdims="n").redim.values(n=[2000, 3000])
    plot = hv.renderer("bokeh").get_plot(dmap)
    (renderer,) = ds_renderers(plot.state)
    plot.update((3000,))
    assert ds_renderers(plot.state) == [renderer]
    assert len(renderer.source.data["x"]) == 3000
    assert renderer.how == "linear"


def test_stream_updates_options():
    stream = hv.streams.Stream.define("Agg", how="eq_hist")()
    dmap = hv.DynamicMap(lambda how: points(2000, datashade_threshold=0, how=how), streams=[stream])
    plot = hv.renderer("bokeh").get_plot(dmap)
    (renderer,) = ds_renderers(plot.state)
    stream.event(how="cbrt")
    assert renderer.how == "cbrt"


def test_selection1d_stream_receives_renderer_selection():
    el = points(2000, datashade_threshold=0, tools=["box_select"])
    sel = hv.streams.Selection1D(source=el)
    plot = hv.renderer("bokeh").get_plot(el)
    (renderer,) = ds_renderers(plot.state)
    mask = np.zeros(2000, bool)
    mask[[3, 10, 1999]] = True
    renderer.set_selection(mask)
    assert sel.index == [3, 10, 1999]


@pytest.mark.skipif("mask" not in hv.streams.Selection1D.param, reason="Selection1D takes no mask")
def test_selection1d_stream_receives_renderer_selection_as_mask():
    el = points(2000, datashade_threshold=0, tools=["box_select"])
    sel = hv.streams.Selection1D(source=el)
    received = []
    sel.add_subscriber(lambda mask: received.append(mask))
    plot = hv.renderer("bokeh").get_plot(el)
    (renderer,) = ds_renderers(plot.state)
    mask = np.zeros(2000, bool)
    mask[[3, 10, 1999]] = True
    renderer.set_selection(mask)
    assert received[-1].dtype == bool
    np.testing.assert_array_equal(received[-1], mask)
    assert sel.index == [3, 10, 1999]
    renderer.selection = None
    assert received[-1] is None
    assert sel.index == []


def test_selected_option_sets_renderer_selection():
    (renderer,) = ds_renderers(hv.render(points(2000, datashade_threshold=0, selected=[1, 5])))
    assert np.flatnonzero(renderer.selection_mask(2000)).tolist() == [1, 5]


def test_overlay_with_curve():
    el = points(2000, datashade_threshold=0) * hv.Curve([(0, 0), (1, 1)])
    fig = hv.render(el)
    assert len(ds_renderers(fig)) == 1
    assert len(glyph_renderers(fig)) == 1


def test_draws_over_tiles_and_under_the_elements_after_it():
    from bokeh.models import TileRenderer

    cat = points(2000, datashade_threshold=0, color="c", cmap=["red", "green", "blue"], labels=True)
    fig = hv.render(hv.Tiles("http://x/{Z}/{X}/{Y}.png") * cat * hv.Points([(0, 0)]))
    (tiles,) = [r for r in fig.renderers if isinstance(r, TileRenderer)]
    (renderer,) = ds_renderers(fig)
    (markers,) = glyph_renderers(fig)
    (labels,) = [r for r in fig.renderers if isinstance(r, DatashaderLabels)]
    order = draw_order(fig)
    assert order.index(tiles) < order.index(renderer) < order.index(markers) < order.index(labels)
    # The renderer's own markers take its place when zoomed in.
    assert order.index(tiles) < order.index(renderer.points_renderer) < order.index(markers)


def test_swaps_keep_the_place_in_the_overlay():
    from bokeh.models import TileRenderer

    def make(n):
        return hv.Points(frame(n, seed=n), ["x", "y"], ["v", "c"]).opts(color="c", datashade_threshold=1000)

    dmap = hv.DynamicMap(make, kdims="n").redim.values(n=[500, 5000])
    plot = hv.renderer("bokeh").get_plot(hv.Tiles("http://x/{Z}/{X}/{Y}.png") * dmap * hv.Points([(0, 0)]))
    fig = plot.state
    (tiles,) = [r for r in fig.renderers if isinstance(r, TileRenderer)]
    markers = plot.subplots[("Points", "II")].handles["glyph_renderer"]
    for n in (5000, 500, 5000):
        plot.update((n,))
        order = draw_order(fig)
        own = [plot.subplots[("Points", "I")].handles["glyph_renderer"]]
        if n > 1000:
            own.append(own[0].points_renderer)
        assert all(order.index(tiles) < order.index(r) < order.index(markers) for r in own)


def test_direct_use_without_register(dsh):
    dsh.unregister()
    plot = dsh.DatashaderPointPlot(points(10), renderer=hv.renderer("bokeh"), datashade_threshold=0)
    assert ds_renderers(plot.initialize_plot())


def test_holomap_swaps_renderer():
    hmap = hv.HoloMap({n: points(n, datashade_threshold=1000) for n in (500, 5000)}, kdims="n")
    plot = hv.renderer("bokeh").get_plot(hmap)
    # The plot is built from the last frame, then shows the first.
    assert not ds_renderers(plot.state) and glyph_renderers(plot.state)
    assert len(plot.handles["source"].data["x"]) == 500
    plot.update((5000,))
    assert ds_renderers(plot.state) and not glyph_renderers(plot.state)
    assert len(plot.handles["source"].data["x"]) == 5000


def test_box_and_lasso_modes_are_linked_between_the_new_tools():
    el = points(2000, datashade_threshold=0, tools=[BoxSelectTool(), LassoSelectTool()])
    tools = hv.render(el).toolbar.tools
    (box,) = [t for t in tools if isinstance(t, DatashaderBoxSelectTool)]
    (lasso,) = [t for t in tools if isinstance(t, DatashaderLassoSelectTool)]
    (link,) = box.js_property_callbacks["change:mode"]
    assert link.args["other"] is lasso
    (link,) = lasso.js_property_callbacks["change:mode"]
    assert link.args["other"] is box


def test_same_element_again_keeps_the_reduction():
    stream = hv.streams.Stream.define("How", how="eq_hist")()
    el = points(2000, datashade_threshold=0, color="v")
    dmap = hv.DynamicMap(lambda how: el.opts(how=how), streams=[stream])
    plot = hv.renderer("bokeh").get_plot(dmap)
    (renderer,) = ds_renderers(plot.state)
    stream.event(how="log")
    assert plot.static_source
    assert (renderer.agg, renderer.values, renderer.how) == ("mean", VALUES_COLUMN, "log")


def test_overlay_legends():
    cat = points(2000, datashade_threshold=0, color="c", cmap=["red", "green", "blue"])
    fig = hv.render(cat * hv.Curve([(0, 0), (1, 1)], label="line"))
    labels = [item.label.value for leg in fig.legend for item in leg.items]
    assert sorted(labels) == ["a", "b", "c", "line"]
    fig = hv.render(points(2000, datashade_threshold=0).relabel("A") * points(3000, datashade_threshold=0).relabel("B"))
    assert [item.label.value for leg in fig.legend for item in leg.items] == ["A", "B"]
    assert len(ds_renderers(fig)) == 2


# Markers when zoomed in


def points_renderer(fig):
    (renderer,) = ds_renderers(fig)
    glyph = renderer.points_renderer
    assert glyph is not None and glyph in fig.renderers
    return renderer, glyph


def test_points_renderer_shares_the_source_and_style():
    fig = hv.render(points(2000, datashade_threshold=0, size=7, marker="square", alpha=0.6, line_color="black"))
    renderer, glyph = points_renderer(fig)
    assert renderer.points_threshold == 50_000
    assert glyph.data_source is not renderer.source
    assert set(glyph.data_source.data) == set(renderer.source.data)
    assert not any(len(v) for v in glyph.data_source.data.values())
    assert (glyph.glyph.x, glyph.glyph.y) == (renderer.x, renderer.y)
    assert (glyph.glyph.size, glyph.glyph.marker, glyph.glyph.fill_alpha) == (7, "square", 0.6)
    assert glyph.glyph.line_color == "black"
    # Drawn above the image, and not part of the legend.
    assert fig.renderers.index(glyph) > fig.renderers.index(renderer)
    assert not [item for legend in fig.legend for item in legend.items if glyph in item.renderers]


def test_an_explicit_alpha_turns_the_density_alpha_off():
    renderer, glyph = points_renderer(hv.render(points(2000, datashade_threshold=0)))
    assert renderer.points_density_alpha
    assert glyph.glyph.fill_alpha == 1.0
    for opts in ({"alpha": 0.6}, {"fill_alpha": 0.3}, {"line_alpha": 0.5}):
        renderer, glyph = points_renderer(hv.render(points(2000, datashade_threshold=0, **opts)))
        assert not renderer.points_density_alpha, opts
    # muted_alpha and the selection alphas are not the markers' own.
    renderer, _ = points_renderer(
        hv.render(points(2000, datashade_threshold=0, muted_alpha=0.1, nonselection_alpha=0.05))
    )
    assert renderer.points_density_alpha


def test_density_alpha_follows_alpha_updates():
    def make(n):
        el = hv.Points(frame(n), ["x", "y"], ["v", "c"]).opts(datashade_threshold=0)
        return el.opts(alpha=0.5) if n > 3000 else el

    plot = hv.renderer("bokeh").get_plot(hv.DynamicMap(make, kdims="n").redim.values(n=[2000, 4000]))
    renderer, _ = points_renderer(plot.state)
    assert renderer.points_density_alpha
    plot.update((4000,))
    assert not renderer.points_density_alpha


def test_an_explicit_color_turns_the_density_color_off():
    renderer, _ = points_renderer(hv.render(points(2000, datashade_threshold=0)))
    assert renderer.agg == "count" and renderer.points_density_color
    for opts in ({"color": "red"}, {"fill_color": "red"}, {"line_color": "black"}):
        renderer, glyph = points_renderer(hv.render(points(2000, datashade_threshold=0, **opts)))
        assert not renderer.points_density_color, opts
    # The user's colour is the markers'.
    assert glyph.glyph.line_color == "black"


def test_density_color_follows_color_updates():
    def make(n):
        el = hv.Points(frame(n), ["x", "y"], ["v", "c"]).opts(datashade_threshold=0)
        return el.opts(color="red") if n > 3000 else el

    plot = hv.renderer("bokeh").get_plot(hv.DynamicMap(make, kdims="n").redim.values(n=[2000, 4000]))
    renderer, _ = points_renderer(plot.state)
    assert renderer.points_density_color
    plot.update((4000,))
    assert not renderer.points_density_color


def test_points_threshold_option():
    fig = hv.render(points(2000, datashade_threshold=0, points_threshold=500))
    renderer, _ = points_renderer(fig)
    assert renderer.points_threshold == 500
    (renderer,) = ds_renderers(hv.render(points(2000, datashade_threshold=0, points_threshold=0)))
    assert renderer.points_renderer is None and renderer.points_threshold == 0
    fig = hv.render(points(2000))
    assert not ds_renderers(fig)


def test_marker_colours_follow_the_color_key():
    fig = hv.render(points(2000, datashade_threshold=0, color="c", cmap={"a": "red", "b": "green", "c": "blue"}))
    renderer, glyph = points_renderer(fig)
    color = glyph.glyph.fill_color
    assert color.field == CATEGORY_COLUMN
    mapper = color.transform
    assert list(mapper.palette) == list(renderer.color_key)
    assert dict(zip(renderer.categories, mapper.palette, strict=True)) == {"a": "red", "b": "green", "c": "blue"}
    assert (mapper.low, mapper.high) == (-0.5, 2.5)
    assert glyph.nonselection_glyph.fill_color.field == CATEGORY_COLUMN
    # One legend entry per category, whichever state the view is in.
    labels = [item.label["value"] for legend in fig.legend for item in legend.items]
    assert sorted(labels) == ["a", "b", "c"]


def test_marker_colours_for_numeric_and_no_colour_dimension():
    fig = hv.render(points(2000, datashade_threshold=0, color="v", cmap="fire"))
    renderer, glyph = points_renderer(fig)
    color = glyph.glyph.fill_color
    assert color.field == VALUES_COLUMN
    values = renderer.source.data[VALUES_COLUMN]
    assert (color.transform.low, color.transform.high) == pytest.approx((values.min(), values.max()))
    assert list(color.transform.palette) == list(renderer.cmap)
    fig = hv.render(points(2000, datashade_threshold=0, color="orange"))
    _, glyph = points_renderer(fig)
    assert glyph.glyph.fill_color == "orange"


def test_marker_colours_follow_category_updates():
    def make(n):
        df = frame(n, seed=n)
        if n > 3000:
            df["c"] = df["c"].replace("c", "d")
        return hv.Points(df, ["x", "y"], ["v", "c"]).opts(datashade_threshold=0, color="c")

    plot = hv.renderer("bokeh").get_plot(hv.DynamicMap(make, kdims="n").redim.values(n=[2000, 4000]))
    renderer, glyph = points_renderer(plot.state)
    plot.update((4000,))
    assert renderer.points_renderer is glyph
    assert list(glyph.glyph.fill_color.transform.palette) == list(renderer.color_key)


def test_swaps_add_and_remove_the_points_renderer():
    def make(n):
        return hv.Points(frame(n, seed=n), ["x", "y"], ["v", "c"]).opts(datashade_threshold=1000, color="c")

    plot = hv.renderer("bokeh").get_plot(hv.DynamicMap(make, kdims="n").redim.values(n=[500, 5000]))
    fig = plot.state
    for n in (5000, 500, 5000, 500):
        plot.update((n,))
        ds = ds_renderers(fig)
        scatter = [r for r in fig.renderers if isinstance(r, GlyphRenderer) and "datashader_legend" not in r.tags]
        if n > 1000:
            (renderer,) = ds
            assert scatter == [renderer.points_renderer]
        else:
            assert not ds and len(scatter) == 1
            assert scatter[0].data_source is plot.handles["source"]


def test_marker_tooltips_name_the_dimensions():
    el = hv.Points(frame(2000), ["x", "y"], ["v", "c"]).opts(datashade_threshold=0, color="c", tools=["hover"])
    fig = hv.render(el.redim.label(x="Easting", c="Kind"))
    (hover,) = [t for t in fig.toolbar.tools if isinstance(t, DatashaderHoverTool)]
    assert hover.point_tooltips == [("Easting", "@{x}"), ("y", "@{y}"), ("Kind", f"@{{{CATEGORY_COLUMN}}}")]
    fig = hv.render(points(2000, datashade_threshold=0, color="v", tools=["hover"]))
    (hover,) = [t for t in fig.toolbar.tools if isinstance(t, DatashaderHoverTool)]
    assert hover.point_tooltips == [("x", "@{x}"), ("y", "@{y}"), ("v", f"@{{{VALUES_COLUMN}}}")]


def labelled(fig):
    from datashader_bokeh import DatashaderLabels

    return [r for r in fig.renderers if isinstance(r, DatashaderLabels)]


def test_labels_true_labels_the_color_categories():
    fig = hv.render(points(200, color="c", labels=True, datashade_threshold=0))
    (r,) = ds_renderers(fig)
    (labels,) = labelled(fig)
    assert labels.points is r and labels.by is None and labels.fine_by is None
    assert fig.renderers.index(labels) > fig.renderers.index(r)
    # Labelling the color dimension by name reuses the renderer's category column too.
    fig = hv.render(points(200, color="c", labels="c", datashade_threshold=0))
    assert labelled(fig)[0].by is None


def test_labels_by_another_dimension_with_fine_labels_and_options():
    df = frame(300)
    df["coarse"] = np.where(df.x > 0, "right", "left")
    df["fine"] = df.coarse + np.where(df.y > 0, " top", " bottom")
    el = hv.Points(df, ["x", "y"], ["v", "c", "coarse", "fine"]).opts(
        color="v", labels="coarse", fine_labels="fine", label_options={"font_size": 16}, datashade_threshold=0
    )
    fig = hv.render(el)
    (r,) = ds_renderers(fig)
    (labels,) = labelled(fig)
    assert r.agg == "mean"
    assert labels.by == "_ds_label" and labels.categories == ["left", "right"]
    assert labels.fine_by == "_ds_fine_label" and len(labels.fine_categories) == 4
    assert labels.font_size == 16
    codes = r.source.data["_ds_label"]
    assert codes.dtype == np.int16 and (codes == (df.x > 0)).all()


def test_labels_true_without_categories_warns(caplog):
    with caplog.at_level(logging.WARNING):
        fig = hv.render(points(200, labels=True, datashade_threshold=0))
    assert not labelled(fig)
    assert "labels=True needs a categorical color dimension" in caplog.text


def test_labels_follow_the_renderer_across_swaps():
    def make(n):
        return points(n, color="c")

    dmap = hv.DynamicMap(make, kdims="n").redim.values(n=[50, 500]).opts(labels=True, datashade_threshold=100)
    plot = hv.renderer("bokeh").get_plot(dmap)
    fig = plot.state
    assert not labelled(fig)
    plot.update((500,))
    (r,) = ds_renderers(fig)
    (labels,) = labelled(fig)
    assert labels.points is r
    plot.update((50,))
    assert not labelled(fig) and not ds_renderers(fig)
