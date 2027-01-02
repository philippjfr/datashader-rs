"""A choropleth straight from raw points: run `bokeh serve examples/zonal/bokeh_app.py`.

Three million synthetic pings over two weeks (see regions.py; no real data) stay in Python in a
datashader_rs AggregationService. A ZonalChoropleth counts the pings in each of 1320 synthetic
regions, or averages their signal strength, and fills the regions by that value; hover shows a
region's value. The time slider recomputes every region for its window (a few milliseconds for
the three million pings) and the play button replays the fortnight. Lasso an area to count only
the pings inside it, and show the pings themselves as a density layer over the regions.

ZONAL_PINGS sets the number of pings (3,000,000 by default).
"""

import os
import sys
from pathlib import Path

import datashader_rs as rs
import numpy as np
import pandas as pd
from bokeh.io import curdoc
from bokeh.layouts import column, row
from bokeh.models import Div, InlineStyleSheet, RadioButtonGroup, Toggle, WMTSTileSource
from bokeh.plotting import figure
from datashader_rs.server import AggregationService

from datashader_bokeh import DatashaderLassoSelectTool, DatashaderRenderer, ZonalChoropleth, time_slider

sys.path.insert(0, str(Path(__file__).parent))
import regions  # noqa: E402

DARK_WIDGET = InlineStyleSheet(css=":host, .bk-slider-title { color: #e6e9ef; }")

pings = regions.generate(int(os.environ.get("ZONAL_PINGS", 3_000_000)))
coords, offsets, names = regions.regions()
x, y = rs.lnglat_to_meters(pings["lon"], pings["lat"])
service = AggregationService(
    x,
    y,
    {"signal": pings["signal"], "kind": pd.Categorical.from_codes(pings["kind"], regions.KINDS)},
    coordinates="mercator",
    time=pings["time"],
)

x0, y0, x1, y1 = regions.BOUNDS
(mx0, mx1), (my0, my1) = rs.lnglat_to_meters(np.array([x0, x1]), np.array([y0, y1]))
plot = figure(
    x_range=(mx0, mx1),
    y_range=(my0, my1),
    x_axis_type="mercator",
    y_axis_type="mercator",
    sizing_mode="stretch_both",
    min_height=600,
    tools="pan,wheel_zoom,reset",
    active_scroll="wheel_zoom",
    match_aspect=True,
    background_fill_color="#222327",
    border_fill_color="#0b0d12",
    outline_line_color=None,
    toolbar_location="above",
)
plot.axis.visible = False
plot.grid.visible = False
plot.add_tile(
    WMTSTileSource(
        url="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{Z}/{Y}/{X}",
        attribution="Tiles &copy; Esri, HERE, Garmin, &copy; OpenStreetMap contributors",
        max_zoom=16,
    )
)

style = dict(
    polygon_coordinates="lnglat",
    properties={"region": names},
    fill_alpha=0.7,
    line_color="#11141c",
    line_width=0.4,
    hover_line_color="#ffffff",
)
counts = ZonalChoropleth(service, (coords, offsets), "count", value_name="pings", cmap="Inferno256", how="log", **style)
signal = ZonalChoropleth(
    service, (coords, offsets), "mean", "signal", value_name="mean signal (dBm)", cmap="Viridis256", **style
)
for choropleth in (counts, signal):
    choropleth.add_to(plot, color_bar=True)
    plot.right[-1].update(background_fill_color="#0b0d12", major_label_text_color="#e6e9ef", title_text_color="#e6e9ef")
signal.renderer.visible = False
plot.right[-1].visible = False

density = DatashaderRenderer(
    x="x",
    y="y",
    aggregation="server",
    agg="count",
    cmap="fire",
    how="eq_hist",
    selection_policy="geometry",
    selection_color="#ffffff",
    visible=False,
    data_bounds=(float(x.min()), float(x.max()), float(y.min()), float(y.max())),
)
density.on_aggregate_request(service.handle, background=True)
plot.renderers.append(density)
lasso = DatashaderLassoSelectTool(datashader_renderers=[density])
plot.add_tools(lasso)
for choropleth in (counts, signal):
    choropleth.follow_selection(density)

slider = time_slider(
    density,
    regions.START,
    regions.START + np.timedelta64(regions.DAYS, "D"),
    window=regions.DAY_MS,
    play_step=3 * regions.HOUR_MS,
    interval=300,
    sizing_mode="stretch_width",
)
slider.link(counts)
slider.link(signal)
slider.slider.stylesheets = [DARK_WIDGET]
slider.layout.sizing_mode = "stretch_width"

metric = RadioButtonGroup(labels=["Pings", "Mean signal"], active=0)
show_pings = Toggle(label="Show pings", active=False, width=110)


def switch(attr, old, new):
    for i, choropleth in enumerate((counts, signal)):
        choropleth.renderer.visible = i == new
        plot.right[i].visible = i == new


metric.on_change("active", switch)
show_pings.js_link("active", density, "visible")

header = Div(
    text=f"<b>{len(x):,} synthetic pings</b> in {len(names):,} synthetic regions over {regions.DAYS} days<br>"
    "<span style='color:#8a94a6'>Each region is filled by the pings inside it in the time window; "
    "hover for its value, lasso an area to count only the pings inside it, press play to replay "
    "the fortnight.</span>",
    styles={"color": "#e6e9ef", "font-size": "13px"},
    sizing_mode="stretch_width",
)

curdoc().theme = "dark_minimal"
curdoc().title = "Choropleth from points"
curdoc().add_root(
    column(
        row(header, metric, show_pings, sizing_mode="stretch_width"),
        plot,
        slider.layout,
        sizing_mode="stretch_both",
        styles={"background": "#0b0d12", "padding": "8px"},
    )
)
