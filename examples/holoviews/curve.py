"""Interactive 1D downsampling of a 5M-sample curve.

Run with: pixi run panel serve examples/holoviews/curve.py
"""

import os

import holoviews as hv
import numpy as np
import panel as pn
import panel_material_ui as pmui

import datashader_bokeh.holoviews as dsh
from datashader_bokeh import DatashaderCurve

pn.extension()
hv.extension("bokeh")
dsh.register()

N = int(os.environ.get("DS_CURVE_POINTS", 5_000_000))
rng = np.random.default_rng(42)
x = np.linspace(0.0, 1000.0, N, dtype=np.float64)
y = np.sin(x * 0.04) + 0.4 * np.sin(x * 0.37) + 0.15 * np.cos(x * 3.1) + rng.normal(0.0, 0.08, size=N)
# Insert two short NaN gaps to show gap preservation.
y[N // 3 : N // 3 + N // 100] = np.nan
y[2 * N // 3 : 2 * N // 3 + N // 200] = np.nan

algorithm = pmui.Select(
    label="Algorithm",
    options=["lttb", "minmax", "m4", "minmax-lttb"],
    value="minmax-lttb",
)
n_out = pmui.IntSlider(
    label="Target points (n_out)",
    start=100,
    end=4000,
    step=100,
    value=1000,
)

curve = hv.Curve((x, y), "time", "signal").opts(
    responsive=True,
    height=420,
    tools=["xwheel_zoom", "xpan", "xbox_zoom", "reset"],
    active_tools=["xwheel_zoom"],
    downsample_threshold=50_000,
    algorithm=algorithm.value,
    n_out=n_out.value,
)

plot = hv.renderer("bokeh").instance(mode="server").get_plot(curve, doc=pn.state.curdoc).state
controller = next(r for r in plot.renderers if isinstance(r, DatashaderCurve))
# Link widgets to the controller so changing algorithm or n_out keeps the current zoom.
algorithm.jslink(controller, value="algorithm")
n_out.jslink(controller, value="n_out")

pn.Column(
    f"## {N:,} samples with server-side 1D downsampling",
    pn.Row(algorithm, n_out),
    plot,
).servable()
