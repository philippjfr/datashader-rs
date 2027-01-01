"""Run with `bokeh serve examples/bokeh/time_window.py`. Add ?client=1 for resident rows.

Two weeks of synthetic vessel positions in the North Sea, scrubbed through a six-hour window
with a time slider; the play button steps the window an hour at a time. In server mode a
datashader_rs.AggregationService answers each window; with ?client=1 the rows and their times
are in the browser and every window re-aggregates them there (on the GPU with WebGPU).
"""

import numpy as np
from bokeh.io import curdoc
from bokeh.layouts import column
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure

from datashader_bokeh import DatashaderRenderer, time_slider

HOUR = 3_600_000
START = np.datetime64("2024-03-01T00:00", "ms")
DAYS = 14
PORTS = {
    "Rotterdam": (4.05, 51.95),
    "Hamburg": (9.95, 53.54),
    "Antwerp": (4.30, 51.30),
    "Felixstowe": (1.35, 51.95),
    "Aberdeen": (-2.07, 57.14),
    "Bergen": (5.30, 60.39),
    "Esbjerg": (8.43, 55.47),
    "Hull": (-0.33, 53.74),
}


def voyages(n_ships=3000, n=2_000_000, seed=7):
    """Positions of ships sailing between random pairs of ports, sampled at random times."""
    rng = np.random.default_rng(seed)
    ports = np.array(list(PORTS.values()))
    a, b = rng.integers(0, len(ports), (2, n_ships))
    b = np.where(a == b, (b + 1) % len(ports), b)
    depart = rng.random(n_ships) * DAYS * 24 * HOUR
    knots = rng.uniform(10, 18, n_ships)
    # Rough distance in nautical miles (a degree of latitude is 60), for the voyage's duration.
    d = ports[b] - ports[a]
    nm = 60 * np.hypot(d[:, 0] * np.cos(np.radians(55)), d[:, 1])
    hours = nm / knots
    ship = rng.integers(0, n_ships, n)
    frac = rng.random(n)
    t = depart[ship] + frac * hours[ship] * HOUR
    # A bend through open water, so routes are not straight lines over land.
    bend = np.sin(np.pi * frac)[:, None] * np.array([1.5, 0.8])
    pos = ports[a[ship]] + frac[:, None] * d[ship] + bend + rng.normal(0, 0.05, (n, 2))
    keep = t < DAYS * 24 * HOUR
    lng, lat, t = pos[keep, 0], pos[keep, 1], t[keep]
    x = np.radians(lng) * 6378137.0
    y = np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * 6378137.0
    return x, y, START + t.astype("timedelta64[ms]")


x, y, t = voyages()
plot = figure(
    width=900,
    height=600,
    x_range=(-500_000, 1_400_000),
    y_range=(6_500_000, 8_500_000),
    x_axis_type="mercator",
    y_axis_type="mercator",
    active_scroll="wheel_zoom",
)
plot.add_tile("OpenStreetMap Mapnik")
renderer = DatashaderRenderer(x="x", y="y", cmap="fire", how="eq_hist")
if "client" in curdoc().session_context.request.arguments:
    renderer.source = ColumnDataSource(dict(x=x, y=y, t=t))
    renderer.time = "t"
else:
    from datashader_rs import AggregationService

    service = AggregationService(x, y, time=t)
    renderer.aggregation = "server"
    renderer.on_aggregate_request(service.handle, preview=service.preview, background=True)
plot.renderers.append(renderer)
end = START + np.timedelta64(DAYS, "D")
slider = time_slider(renderer, START, end, window=6 * HOUR, play_step=HOUR, interval=150, width=780)
curdoc().add_root(column(plot, slider.layout))
