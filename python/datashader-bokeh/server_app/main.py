"""Bokeh server app: DatashaderRenderer with widgets.

    pixi run bokeh serve server_app --port 5078 --websocket-max-message-size 1073741824

then open http://localhost:5078/server_app. datashader.js is served from server_app/static/
(symlinks to the modules in the project root) at /server_app/static/datashader.js.
"""

import sys
from pathlib import Path

import numpy as np
from bokeh.io import curdoc
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Div, Select, Slider
from bokeh.plotting import figure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from datashader_bokeh import DatashaderRenderer  # noqa: E402

APP = Path(__file__).resolve().parent.name
MAX_POINTS = 5_000_000


def make_data(n, seed=1):
    rng = np.random.default_rng(seed)
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
    scales = np.array([0.5, 0.35, 0.25])
    idx = rng.integers(0, len(centers), n)
    pts = centers[idx] + rng.normal(0, 1, (n, 2)) * scales[idx, None]
    # Values vary smoothly in space so sum/mean/min/max look different from count.
    v = np.sin(pts[:, 0] * 1.5) + np.cos(pts[:, 1] * 2.0) + rng.normal(0, 0.2, n)
    return {"x": pts[:, 0].astype(np.float32), "y": pts[:, 1].astype(np.float32), "v": v.astype(np.float32)}


source = ColumnDataSource(make_data(1_000_000))

fig = figure(
    width=800,
    height=600,
    x_range=(-4, 4),
    y_range=(-3, 4),
    tools="pan,wheel_zoom,box_zoom,reset,save",
    active_scroll="wheel_zoom",
    title="datashader.js in Bokeh",
)
renderer = DatashaderRenderer(
    source=source,
    x="x",
    y="y",
    module_url=f"/{APP}/static/datashader.js",
)
fig.renderers.append(renderer)

agg = Select(title="agg", value="count", options=["count", "sum", "mean", "min", "max"], width=150)
how = Select(title="how", value="eq_hist", options=["linear", "log", "cbrt", "eq_hist"], width=150)
cmap = Select(title="cmap", value="viridis", options=["viridis", "fire", "inferno", "magma", "blues"], width=150)
npoints = Slider(title="points (millions)", start=0.1, end=MAX_POINTS / 1e6, value=1.0, step=0.1, width=310)
status = Div(text="", width=310)


def update_status(n=None):
    n = len(source.data["x"]) if n is None else n
    status.text = (
        f"<b>backend:</b> {renderer.backend or 'pending'}<br><b>points:</b> {n:,}<br><b>agg:</b> {renderer.agg}"
    )


def on_agg(attr, old, new):
    # The view re-aggregates on every property change, so never expose agg != count without values.
    if new == "count":
        renderer.agg = "count"
        renderer.values = None
    else:
        renderer.values = "v"
        renderer.agg = new
    update_status()


def on_how(attr, old, new):
    renderer.how = new


def on_cmap(attr, old, new):
    renderer.cmap = new


def on_points(attr, old, new):
    n = int(round(new * 1e6))
    # A single assignment is one change event, so the view uploads x, y and v together.
    source.data = make_data(n)
    update_status(n)


def on_backend(attr, old, new):
    update_status()


renderer.on_change("backend", on_backend)
agg.on_change("value", on_agg)
how.on_change("value", on_how)
cmap.on_change("value", on_cmap)
npoints.on_change("value_throttled", on_points)
update_status()

controls = column(agg, how, cmap, npoints, status, width=330)
curdoc().add_root(row(fig, controls))
curdoc().title = "datashader-bokeh"
