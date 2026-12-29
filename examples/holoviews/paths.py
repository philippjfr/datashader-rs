"""Run with pixi run bokeh serve examples/holoviews/paths.py."""

import holoviews as hv
import numpy as np
from bokeh.io import curdoc

from datashader_bokeh.holoviews import register

hv.extension("bokeh")
register()

rng = np.random.default_rng(42)
tracks = []
for _ in range(500):
    n = rng.integers(400, 800)
    t = np.linspace(0, 2 * np.pi, n)
    r = 1 + np.cumsum(rng.normal(0, 0.012, n))
    tracks.append(dict(x=r * np.cos(t), y=r * np.sin(t), group="inner" if r[-1] < 1 else "outer"))
paths = hv.Path(tracks, vdims=["group"]).opts(
    by="group", color_key={"inner": "#2166ac", "outer": "#d6604d"}, show_legend=True, title="Tracks by end radius"
)

x, y = rng.normal(size=(2, 250_000))
segments = hv.Segments((x, y, x - 0.1 * y, y + 0.1 * x)).opts(cmap="fire", title="Tangents")
plots = (paths + segments).opts(hv.opts.Path(width=500, height=500), hv.opts.Segments(width=500, height=500))
doc = curdoc()
doc.add_root(hv.renderer("bokeh").instance(mode="server").get_plot(plots, doc=doc).state)
