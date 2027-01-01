"""Interactive 1D downsampling and dense line rasterization for large curves.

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
    label="Algorithm (sparse)",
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
how = pmui.Select(
    label="Normalization (dense)",
    options=["eq_hist", "log", "linear", "cbrt"],
    value="eq_hist",
)

curve = hv.Curve((x, y), "time", "signal").opts(
    responsive=True,
    height=380,
    tools=["wheel_zoom", "pan", "box_zoom", "reset"],
    active_tools=["wheel_zoom"],
    downsample_threshold=50_000,
    rasterize_threshold=128,
    cmap="fire",
    how=how.value,
    algorithm=algorithm.value,
    n_out=n_out.value,
)

plot = hv.renderer("bokeh").instance(mode="server").get_plot(curve, doc=pn.state.curdoc).state
controller = next(r for r in plot.renderers if isinstance(r, DatashaderCurve))
# Link widgets so changing sparse or dense options keeps the current zoom.
algorithm.jslink(controller, value="algorithm")
n_out.jslink(controller, value="n_out")
if controller.aggregate_renderer is not None:
    how.jslink(controller.aggregate_renderer, value="how")

# An NdOverlay of many shorter curves uses the same dense-to-line switch.
n_curves, n_samples = 64, 10_000
t = np.linspace(0.0, 100.0, n_samples, dtype=np.float64)
overlay = hv.NdOverlay(
    {
        i: hv.Curve((t, np.sin(t * 0.25 + i * 0.1) + 0.15 * np.cos(t * 1.9 + i * 0.3)), "time", "signal").opts(
            downsample_threshold=50_000,
            rasterize_threshold=128,
            cmap="viridis",
            how="eq_hist",
        )
        for i in range(n_curves)
    },
    kdims="series",
).opts(
    responsive=True,
    height=320,
    show_legend=False,
    tools=["wheel_zoom", "pan", "box_zoom", "reset"],
    active_tools=["wheel_zoom"],
)
overlay_plot = hv.renderer("bokeh").instance(mode="server").get_plot(overlay, doc=pn.state.curdoc).state

pn.Column(
    f"## {N:,} samples: datashaded when dense, 1D downsampled on zoom",
    "Wide views with at least 128 visible samples per pixel render as a server-side line count grid; "
    "zooming in below 64 samples per pixel switches to downsampled Bokeh lines.",
    pn.Row(algorithm, n_out, how),
    plot,
    f"### {n_curves} overlaid curves ({n_curves * n_samples:,} samples total)",
    overlay_plot,
).servable()
