"""Run with pixi run panel serve examples/holoviews/histogram.py."""

import holoviews as hv
import numpy as np
import panel as pn
import panel_material_ui as pmui

from datashader_bokeh.holoviews import histogram

pn.extension()
hv.extension("bokeh")

rng = np.random.default_rng(42)
group = rng.integers(0, 3, 1_000_000, dtype=np.int32)
values = rng.normal(group, 0.45) + rng.normal(0, 0.1, group.size)
sample = hv.Dataset({"value": values, "group": group}, kdims=["value", "group"])
width = pmui.IntSlider(label="Pixels per bin", start=1, end=20, value=4)
density = pmui.Switch(label="Density", value=False)


bars = histogram(sample, "value", category="group").opts(
    responsive=True, height=400, tools=["xwheel_zoom", "xpan"], active_tools=["xwheel_zoom"], ylabel=""
)
plot = hv.render(bars)
# Change the existing renderer so adjusting a slider keeps the zoom and the resident column.
width.jslink(plot.renderers[0], value="bin_px")
density.jslink(plot.renderers[0], value="normalize")

pn.Column("## One million observations", pn.Row(width, density), plot).servable()
