"""The HoloViews route for choropleths from points: ``ZonalChoropleth.element`` as an hv.Polygons
coloured by its value dimension, recomputed by a DynamicMap for each time window."""

import numpy as np
import pytest

rs = pytest.importorskip("datashader_rs")
if not hasattr(rs, "Zones"):
    pytest.skip("datashader-rs without Zones", allow_module_level=True)

from datashader_bokeh import ZonalChoropleth  # noqa: E402
from test_zonal import DAY, T0, grid, points, service_of  # noqa: E402


def test_element_values_and_dynamic_map(dsh, registered):
    hv = pytest.importorskip("holoviews")
    from bokeh.models import LinearColorMapper

    data = points(20_000)
    zones = rs.Zones(grid())
    names = np.array([f"square {i}" for i in range(12)])
    ch = ZonalChoropleth(service_of(data), grid(), properties={"name": names})
    el = ch.element()
    assert isinstance(el, hv.Polygons) and len(el) == 12
    assert [d.name for d in el.vdims] == ["name", "count"]
    np.testing.assert_array_equal(el.dimension_values("count", expanded=False), ch.values)
    assert list(el.dimension_values("name", expanded=False)) == list(names)

    # Below server_threshold, register() keeps HoloViews' own patches with a colour mapper and hover.
    plot = hv.renderer("bokeh").get_plot(el.opts(color="count", cmap="viridis", tools=["hover"]))
    glyph = plot.handles["glyph"]
    assert isinstance(glyph.fill_color.transform, LinearColorMapper)
    np.testing.assert_array_equal(plot.handles["source"].data["count"], ch.values)

    window = hv.streams.Stream.define("Window", time_window=(T0, T0 + DAY))()
    dmap = hv.DynamicMap(lambda time_window: ch.element(time_window=time_window), streams=[window])
    plot = hv.renderer("bokeh").get_plot(dmap.opts(color="count", tools=["hover"]))
    t = data["t"].astype(np.int64)
    want = zones.aggregate(data["x"], data["y"], selection=t < T0 + DAY)
    np.testing.assert_array_equal(plot.handles["source"].data["count"], want)
    window.event(time_window=(T0 + 2 * DAY, T0 + 4 * DAY))
    keep = (t >= T0 + 2 * DAY) & (t < T0 + 4 * DAY)
    np.testing.assert_array_equal(
        plot.handles["source"].data["count"], zones.aggregate(data["x"], data["y"], selection=keep)
    )
    # element() does not change the choropleth's own state.
    assert ch.time_window is None


def test_element_with_holes_multipolygons_and_empty(dsh, registered):
    hv = pytest.importorskip("holoviews")
    square = [(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)]
    hole = [(1, 1), (1, 3), (3, 3), (3, 1), (1, 1)]
    right = [(5, 0), (6, 0), (6, 1), (5, 1), (5, 0)]
    top = [(5, 3), (6, 3), (6, 4), (5, 4), (5, 3)]
    coords = np.array(square + hole + right + top, dtype=np.float64)
    # Zone 0: a square with a hole; zone 1: two squares; zone 2: empty.
    offsets = [np.array([0, 5, 10, 15, 20]), np.array([0, 2, 3, 4]), np.array([0, 1, 3, 3])]
    x = np.array([0.5, 2.0, 5.5, 5.5, 8.0])
    y = np.array([0.5, 2.0, 0.5, 3.5, 8.0])
    ch = ZonalChoropleth({"x": x, "y": y}, (coords, offsets))
    np.testing.assert_array_equal(ch.values, [1, 2, 0])
    el = ch.element()
    assert len(el) == 3
    data = ch.polygon_data()
    assert [len(d["holes"]) for d in data] == [1, 2, 1]
    assert len(data[0]["holes"][0]) == 1 and data[2]["holes"] == [[]]
    plot = hv.renderer("bokeh").get_plot(el.opts(color="count", tools=["hover"]))
    # HoloViews draws nothing for the empty zone.
    np.testing.assert_array_equal(plot.handles["source"].data["count"], [1, 2])
