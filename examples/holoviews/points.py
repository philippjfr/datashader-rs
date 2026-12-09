"""hv.Points with 3 million rows and a categorical colour, drawn by a DatashaderRenderer.

`register()` makes DatashaderPointPlot the plot class of hv.Points, so the element is written as
usual; above `datashade_threshold` rows (100,000 by default) it is aggregated and shaded in
the browser on every pan and zoom instead of drawn as 3 million scatter markers. Zoom into the
sparse edge of a cluster: once at most `points_threshold` rows (50,000 by default) are in view,
they are drawn as markers of `size` 6 in their species' colour, and zooming out brings the
aggregate back.

    pixi run -e bokeh demo-holoviews   # writes examples/holoviews/points.html
    python -m http.server 8765 --directory examples/holoviews   # open http://localhost:8765/points.html
    pixi run -e bokeh panel serve examples/holoviews/points.py  # or as a Panel app

WebGPU needs a secure context, so open the HTML from localhost; from file:// it uses the CPU.
"""

from pathlib import Path

import holoviews as hv
import numpy as np
import pandas as pd

from datashader_bokeh.holoviews import register

hv.extension("bokeh")
register()

HERE = Path(__file__).parent


def make_data(n=3_000_000, seed=0):
    rng = np.random.default_rng(seed)
    species = np.array(["alpha", "beta", "gamma", "delta"])
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8), (1.5, -1.5)])
    scales = np.array([0.6, 0.4, 0.3, 0.5])
    k = rng.integers(0, len(species), n)
    xy = centers[k] + rng.normal(0, 1, (n, 2)) * scales[k, None]
    return pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "species": pd.Categorical(species[k])})


def make_plot(n=3_000_000):
    return hv.Points(make_data(n), ["x", "y"], ["species"]).opts(
        color="species",
        cmap="Category10",
        size=6,
        tools=["hover", "box_select", "lasso_select"],
        active_tools=["wheel_zoom"],
        width=900,
        height=650,
        legend_position="right",
        title=f"{n:,} points",
    )


if __name__ == "__main__":
    hv.save(make_plot(), HERE / "points.html", resources="inline")
    print(f"wrote {HERE / 'points.html'}")
elif __name__.startswith("bokeh_app"):
    import panel as pn

    pn.pane.HoloViews(make_plot()).servable()
