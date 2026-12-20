"""Bokeh server app: DatashaderRenderer with widgets.

    pixi run serve      # then open http://localhost:5080/server_app

Bokeh serves the extension bundle from /static/extensions/datashader_bokeh/.
"""

import numpy as np
from bokeh.io import curdoc
from bokeh.layouts import column, row
from bokeh.models import Button, Checkbox, ColumnDataSource, Div, PreText, Select, Slider
from bokeh.palettes import Colorblind3
from bokeh.plotting import figure

from datashader_bokeh import (
    DatashaderBoxSelectTool,
    DatashaderHoverTool,
    DatashaderLassoSelectTool,
    DatashaderRenderer,
    DatashaderTapTool,
)

MAX_POINTS = 5_000_000


CATEGORIES = ["west", "east", "north"]
rng = np.random.default_rng()


def make_data(n, seed=1):
    rng = np.random.default_rng(seed)
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
    scales = np.array([0.5, 0.35, 0.25])
    idx = rng.integers(0, len(centers), n)
    pts = centers[idx] + rng.normal(0, 1, (n, 2)) * scales[idx, None]
    # Values vary smoothly in space so sum/mean/min/max look different from count.
    v = np.sin(pts[:, 0] * 1.5) + np.cos(pts[:, 1] * 2.0) + rng.normal(0, 0.2, n)
    return {
        "x": pts[:, 0].astype(np.float32),
        "y": pts[:, 1].astype(np.float32),
        "v": v.astype(np.float32),
        # The blob each point was drawn from, as codes into CATEGORIES.
        "blob": idx.astype(np.int16),
    }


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
    category="blob",
    categories=CATEGORIES,
    color_key=list(Colorblind3),
    selection_policy="geometry",
    hover_columns=["blob"],
)
fig.renderers.append(renderer)
fig.add_tools(
    DatashaderHoverTool(), DatashaderBoxSelectTool(), DatashaderLassoSelectTool(), DatashaderTapTool(mode="replace")
)
for name, color in zip(CATEGORIES, Colorblind3, strict=True):
    fig.scatter([], [], color=color, legend_label=name)
fig.legend.visible = False
renderer.link_legend(fig.legend[0])

selection = PreText(text="Box, lasso or tap a point.", width=310)


def describe_selection(attr, old, new):
    if new is None:
        selection.text = "Box, lasso or tap a point."
        return
    g = new["geometry"]
    if g["type"] == "rect":
        label = f"x: {g['x0']:.2f} to {g['x1']:.2f}\ny: {g['y0']:.2f} to {g['y1']:.2f}"
    elif g["type"] == "poly":
        label = f"{len(g['x'])} vertices"
    elif g["type"] == "tap":
        label = "No point nearby"
        if g["row"] is not None:
            label = f"Row {g['row']}"
            code = g["keys"].get("blob")
            if code is not None and 0 <= code < len(CATEGORIES):
                label += f", blob {CATEGORIES[code]}"
    else:
        label = g["category"]
    selection.text = f"{g['type']} ({new['mode']})\n{label}"


renderer.on_change("selection_geometry", describe_selection)

agg = Select(title="agg", value="count", options=["count", "sum", "mean", "min", "max", "count_cat"], width=150)
how = Select(title="how", value="eq_hist", options=["linear", "log", "cbrt", "eq_hist"], width=150)
cmap = Select(title="cmap", value="viridis", options=["viridis", "fire", "inferno", "magma", "blues"], width=150)
npoints = Slider(title="points (millions)", start=0.1, end=MAX_POINTS / 1e6, value=1.0, step=0.1, width=310)
spread = Slider(title="spread (px)", start=0, end=5, value=0, step=1, width=310)
dynspread = Checkbox(label="dynspread", active=True)
stream = Button(label="Stream 100k points (rollover 5M)", width=310)
status = Div(text="", width=310)


def describe_client(caps):
    if caps is None:
        return "pending"
    gpu = caps.webgpu
    parts = [
        "no WebGPU"
        if gpu is None
        else f"WebGPU ({gpu.vendor or 'unknown'}{', software' if gpu.is_fallback_adapter else ''})"
    ]
    if caps.device_memory_gb is not None:
        parts.append(f"{caps.device_memory_gb:g} GB")
    if caps.hardware_concurrency is not None:
        parts.append(f"{caps.hardware_concurrency} cores")
    if caps.bandwidth is not None:
        parts.append(f"{caps.bandwidth.mbps:,.0f} Mbps")
    return ", ".join(parts)


def update_status(n=None):
    n = len(source.data["x"]) if n is None else n
    status.text = (
        f"<b>backend:</b> {renderer.active_backend or 'pending'}<br><b>points:</b> {n:,}<br><b>agg:</b> {renderer.agg}"
        f"<br><b>client:</b> {describe_client(renderer.client_capabilities)}"
    )


def on_agg(attr, old, new):
    fig.legend.visible = new == "count_cat"
    # Never expose agg != count without values.
    if new in ("count", "count_cat"):
        renderer.agg = new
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


def on_spread(attr, old, new):
    renderer.spread = new


def on_dynspread(attr, old, new):
    renderer.dynspread = new


def on_stream():
    # The browser writes only these rows into its resident buffers.
    source.stream(make_data(100_000, seed=int(rng.integers(1 << 31))), rollover=MAX_POINTS)
    update_status()


def on_backend(attr, old, new):
    update_status()


renderer.on_change("active_backend", on_backend)
renderer.on_change("capabilities", on_backend)
agg.on_change("value", on_agg)
how.on_change("value", on_how)
cmap.on_change("value", on_cmap)
npoints.on_change("value_throttled", on_points)
spread.on_change("value", on_spread)
dynspread.on_change("active", on_dynspread)
stream.on_click(on_stream)
update_status()

controls = column(agg, how, cmap, spread, dynspread, npoints, stream, status, selection, width=330)
curdoc().add_root(row(fig, controls))
curdoc().title = "datashader-bokeh"
