"""The figure the Pyodide page renders: gaussian blobs aggregated by datashader-bokeh.

It runs unchanged in CPython, where the Pyodide test builds the same points for its reference.
"""

import numpy as np
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure

from datashader_bokeh import DatashaderHoverTool, DatashaderRenderer


def make_data(n=1_000_000, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
    scales = np.array([0.5, 0.35, 0.25])
    idx = rng.integers(0, len(centers), n)
    pts = centers[idx] + rng.normal(0, 1, (n, 2)) * scales[idx, None]
    return {"x": pts[:, 0].astype(np.float32), "y": pts[:, 1].astype(np.float32)}


def make_figure(n=1_000_000, backend="auto"):
    fig = figure(
        width=800,
        height=600,
        x_range=(-4, 4),
        y_range=(-3, 4),
        tools="pan,wheel_zoom,box_zoom,reset",
        active_scroll="wheel_zoom",
    )
    renderer = DatashaderRenderer(
        source=ColumnDataSource(make_data(n)), x="x", y="y", cmap="fire", how="eq_hist", backend=backend
    )
    fig.renderers.append(renderer)
    fig.add_tools(DatashaderHoverTool())
    return fig
