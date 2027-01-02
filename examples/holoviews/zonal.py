"""A HoloViews choropleth straight from points, recomputed for a time window.

Two million synthetic pings (examples/zonal/regions.py, no real data) are counted in 1320
synthetic regions by a datashader_rs AggregationService. ``ZonalChoropleth.element`` returns
the regions as an ``hv.Polygons`` with the count as a value dimension, coloured by it, and a
DynamicMap bound to the slider asks for the counts of each new window. Hover shows a region's
name and count.

    pixi run panel serve examples/holoviews/zonal.py

ZONAL_PINGS sets the number of pings (2,000,000 by default).
"""

import os
import sys
from pathlib import Path

import holoviews as hv
import numpy as np
import panel as pn
from datashader_rs.server import AggregationService

from datashader_bokeh import ZonalChoropleth

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "zonal"))
import regions  # noqa: E402

hv.extension("bokeh")

pings = regions.generate(int(os.environ.get("ZONAL_PINGS", 2_000_000)))
coords, offsets, names = regions.regions()
# coordinates="lnglat" holds the pings in Web Mercator metres, as hv.Tiles wants them; the
# regions stay in degrees and are drawn in metres.
service = AggregationService(
    pings["lon"], pings["lat"], {"signal": pings["signal"]}, coordinates="lnglat", time=pings["time"]
)
zones = ZonalChoropleth(service, (coords, offsets), polygon_coordinates="lnglat", properties={"region": names})

start = regions.START.astype("datetime64[ms]").item()
end = (regions.START + np.timedelta64(regions.DAYS, "D")).astype("datetime64[ms]").item()
window = pn.ui.DatetimeRangeSlider(
    label="Time window", start=start, end=end, value=(start, start + (end - start) / regions.DAYS), step=3_600_000
)


def choropleth(time_window):
    return zones.element(time_window=time_window).opts(
        color="count",
        cmap="inferno",
        cnorm="eq_hist",
        colorbar=True,
        alpha=0.75,
        line_color="#11141c",
        line_width=0.4,
        tools=["hover"],
    )


tiles = hv.Tiles(
    "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{Z}/{Y}/{X}",
    name="Esri dark grey",
)
plot = (tiles * hv.DynamicMap(pn.bind(choropleth, window.param.value))).opts(
    responsive=True, min_height=650, xaxis=None, yaxis=None, title=f"{len(service):,} synthetic pings per region"
)

pn.Column(window, pn.pane.HoloViews(plot, sizing_mode="stretch_both"), sizing_mode="stretch_both").servable()
