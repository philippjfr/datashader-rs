"""Synthetic AIS ship traffic on a basemap, in tile mode: run `bokeh serve examples/ais/bokeh_app.py`.

About 1e7 position reports of 5000 ships over two weeks (see ais.py; no real data) stay in
Python, where a datashader_rs AggregationService aggregates whole map tiles for the browser,
coloured by vessel type. Panning and zooming back redraw cached tiles, and the time slider asks
for the tiles of each window (cached too, so replaying a window is instant). Draw a polygon with
the lasso to pick the ships that passed through it within the window: their tracks are drawn
over the density and listed on the right.

AIS_SHIPS and AIS_REPORTS set the fleet size and reports per ship (5000 x 2000 by default).
AIS_GEOPARQUET reads the reports from a GeoParquet file instead, such as the one
`python examples/ais/ais.py --geoparquet examples/ais/data/ais.parquet` writes.
"""

import os
import sys
from pathlib import Path

import datashader_rs as rs
import numpy as np
import pandas as pd
from bokeh.io import curdoc
from bokeh.layouts import column, row
from bokeh.models import (
    ColumnDataSource,
    DataTable,
    Div,
    InlineStyleSheet,
    LabelSet,
    NumberFormatter,
    TableColumn,
    WMTSTileSource,
)
from bokeh.plotting import figure
from datashader_rs.server import AggregationService

from datashader_bokeh import DatashaderLassoSelectTool, DatashaderRenderer, TrackAggregationService, time_slider

sys.path.insert(0, str(Path(__file__).parent))
import ais  # noqa: E402

HOUR = 3_600_000
DARK_TABLE = InlineStyleSheet(
    css=""".slick-header-column, .slick-cell { background: #141824 !important; color: #e6e9ef; border-color: #232a3a; }
.slick-row.odd .slick-cell { background: #181d2b !important; }
.slick-viewport, .bk-data-table { background: #141824; }"""
)
DARK_WIDGET = InlineStyleSheet(css=":host, .bk-slider-title { color: #e6e9ef; }")
MAX_SHIPS = 150

if os.environ.get("AIS_GEOPARQUET"):
    cols = ais.read_geoparquet(os.environ["AIS_GEOPARQUET"])
else:
    cols = ais.generate(int(os.environ.get("AIS_SHIPS", 5000)), int(os.environ.get("AIS_REPORTS", 2000)))
n = len(cols["lon"])
x, y = rs.lnglat_to_meters(cols["lon"], cols["lat"])
t_ms = cols["time"].astype(np.int64)
types = pd.Categorical.from_codes(cols["type"], ais.TYPES)
service = AggregationService(x, y, {"type": types}, time=cols["time"])

(x0, x1), (y0, y1) = rs.lnglat_to_meters(np.array([-3.5, 12.5]), np.array([49.2, 61.0]))
plot = figure(
    x_range=(x0, x1),
    y_range=(y0, y1),
    x_axis_type="mercator",
    y_axis_type="mercator",
    sizing_mode="stretch_both",
    min_height=600,
    tools="pan,wheel_zoom,reset",
    active_scroll="wheel_zoom",
    match_aspect=True,
    # Bokeh leaves hairline gaps between basemap tiles; the basemap's own grey hides them.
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

density = DatashaderRenderer(
    x="x",
    y="y",
    aggregation="server",
    agg="count_cat",
    category="type",
    categories=ais.TYPES,
    color_key=ais.COLORS,
    how="eq_hist",
    min_alpha=70,
    tile_mode=True,
    selection_policy="geometry",
    selection_color="#ffffff",
    data_bounds=(float(x.min()), float(x.max()), float(y.min()), float(y.max())),
)
density.on_aggregate_request(service.handle, background=True)
density.on_tile_request(service)
plot.renderers.append(density)

tracks = DatashaderRenderer(
    x="x",
    y="y",
    aggregation="server",
    agg="count",
    cmap=["#5fd3ff", "#ffffff"],
    how="eq_hist",
    spread=0,
    dynspread=False,
    visible=False,
)
plot.renderers.append(tracks)

ports = {name: rs.lnglat_to_meters(np.array([lon]), np.array([lat])) for name, (lon, lat) in ais.PORTS.items()}
labels = ColumnDataSource(
    {"x": [p[0][0] for p in ports.values()], "y": [p[1][0] for p in ports.values()], "name": list(ports)}
)
plot.scatter("x", "y", source=labels, size=4, color="#cfd8e3")
plot.add_layout(
    LabelSet(
        x="x", y="y", text="name", source=labels, x_offset=6, y_offset=2, text_color="#cfd8e3", text_font_size="11px"
    )
)
plot.add_tools(DatashaderLassoSelectTool(datashader_renderers=[density]))
plot.toolbar.active_drag = plot.select_one({"type": DatashaderLassoSelectTool}) or "auto"

slider = time_slider(
    density,
    ais.START,
    ais.START + np.timedelta64(ais.DAYS, "D"),
    value=(ais.START, ais.START + np.timedelta64(ais.DAYS, "D")),
    window=24 * HOUR,
    play_step=2 * HOUR,
    interval=250,
    sizing_mode="stretch_width",
)
slider.slider.stylesheets = [DARK_WIDGET]

legend = " ".join(
    f"<span style='color:{c}'>&#9679;</span> {name}" for name, c in zip(ais.TYPES, ais.COLORS, strict=True)
)
header = Div(
    text=f"<b>{n:,} synthetic AIS reports</b> from {len(np.unique(cols['mmsi'])):,} ships over {ais.DAYS} days "
    f"&nbsp; {legend}<br><span style='color:#8a94a6'>Lasso an area to see the tracks of the ships that crossed it "
    "in the time window; narrow the window and press play to replay the fortnight.</span>",
    styles={"color": "#e6e9ef", "font-size": "13px"},
    sizing_mode="stretch_width",
)
summary = Div(text="No ships selected.", styles={"color": "#e6e9ef"}, width=340)
ships = ColumnDataSource({"mmsi": [], "type": [], "reports": [], "knots": []})
table = DataTable(
    source=ships,
    columns=[
        TableColumn(field="mmsi", title="MMSI"),
        TableColumn(field="type", title="Type"),
        TableColumn(field="reports", title="Reports"),
        TableColumn(field="knots", title="Max knots", formatter=NumberFormatter(format="0.0")),
    ],
    width=340,
    height=560,
    index_position=None,
    stylesheets=[DARK_TABLE],
)


def geometry_request(g):
    if g["type"] == "rect":
        return {"type": "box", "x_range": [g["x0"], g["x1"]], "y_range": [g["y0"], g["y1"]]}
    return {"type": "polygon", "polygon": [list(p) for p in zip(g["x"], g["y"], strict=True)]}


def select(attr, old, new):
    if new is None or new.get("geometry") is None:
        tracks.visible = False
        summary.text = "No ships selected."
        ships.data = {k: [] for k in ships.data}
        return
    rows = service.select(geometry_request(new["geometry"])).to_indices()
    window = density.time_window
    if window is not None:
        t = t_ms[rows]
        rows = rows[(t >= window[0]) & (t < window[1])]
    mmsi, first = np.unique(cols["mmsi"][rows], return_index=True)
    shown = mmsi[:MAX_SHIPS]
    mine = np.flatnonzero(np.isin(cols["mmsi"], shown))
    kinds = cols["type"][rows][first]
    counts = pd.Series(np.asarray(ais.TYPES)[kinds]).value_counts()
    summary.text = (
        f"<b>{len(mmsi):,} ships</b>, {len(rows):,} reports in the area<br>"
        + ", ".join(f"{counts.get(k, 0)} {k.lower()}" for k in ais.TYPES if counts.get(k, 0))
        + (
            f"<br><span style='color:#8a94a6'>Tracks of the first {MAX_SHIPS} drawn.</span>"
            if len(mmsi) > MAX_SHIPS
            else ""
        )
    )
    per_ship = pd.DataFrame({"mmsi": cols["mmsi"][rows], "speed": cols["speed"][rows]}).groupby("mmsi")["speed"]
    ships.data = {
        "mmsi": mmsi,
        "type": np.asarray(ais.TYPES)[kinds],
        "reports": per_ship.size().reindex(mmsi).to_numpy(),
        "knots": per_ship.max().reindex(mmsi).to_numpy(),
    }
    if len(mine) == 0:
        tracks.visible = False
        return
    tr = rs.Tracks(
        x[mine], y[mine], cols["mmsi"][mine], t_ms[mine], max_gap=2 * HOUR, max_jump=60_000, coordinates="mercator"
    )
    # The tracks are only drawn: answering their aggregates is enough, and replaces the last
    # lasso's service instead of adding a selection listener per lasso.
    tracks.on_aggregate_request(TrackAggregationService(tr).handle)
    tracks.visible = True
    tracks.refresh()


density.on_change("selection_geometry", select)


def reselect(attr, old, new):
    # The table and tracks are of the reports in the time window, as on the deck.gl page.
    if density.selection_geometry is not None:
        select(attr, None, density.selection_geometry)


density.on_change("time_window", reselect)

curdoc().theme = "dark_minimal"
curdoc().title = "Synthetic AIS traffic"
curdoc().add_root(
    column(
        header,
        row(plot, column(summary, table, width=350), sizing_mode="stretch_both"),
        slider.layout,
        sizing_mode="stretch_both",
        styles={"background": "#0b0d12", "padding": "8px"},
    )
)
