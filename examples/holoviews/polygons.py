"""Run with pixi run bokeh serve examples/holoviews/polygons.py."""

import holoviews as hv
import numpy as np
from bokeh.io import curdoc

from datashader_bokeh.holoviews import register

hv.extension("bokeh")
register()

rng = np.random.default_rng(42)
theta = np.linspace(0, 2 * np.pi, 65)
unit = np.column_stack((np.cos(theta), np.sin(theta)))
rings = []
for center in rng.normal(size=(1600, 2)):
    radius = rng.uniform(0.03, 0.25)
    x, y = (center + radius * unit).T
    rings.append(dict(x=x, y=y, holes=[[center + 0.7 * radius * unit]], radius=radius))

plot = hv.Polygons(rings, vdims=["radius"]).opts(
    color="radius",
    agg="mean",
    cmap="viridis",
    how="linear",
    dynspread=False,
    width=800,
    height=600,
    title="Mean radius of overlapping rings",
)
doc = curdoc()
doc.add_root(hv.renderer("bokeh").instance(mode="server").get_plot(plot, doc=doc).state)
