"""Write demo.html: 1e6 gaussian-blob points aggregated in the browser inside a Bokeh figure.

Zoomed in to at most 50,000 points, they are drawn as markers instead of the aggregate
(`add_points`). The file is self-contained (BokehJS, the extension and the data are inlined). WebGPU needs a
secure context, so open it from a localhost server; from file:// it uses the CPU backend:

    pixi run -e bokeh demo
    python -m http.server 8765 --directory examples/bokeh   # then open http://localhost:8765/demo.html
"""

from pathlib import Path

import numpy as np
from bokeh.embed import file_html
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure
from bokeh.resources import INLINE

from datashader_bokeh import DatashaderRenderer

HERE = Path(__file__).parent


def make_data(n=1_000_000, seed=1):
    rng = np.random.default_rng(seed)
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
    scales = np.array([0.5, 0.35, 0.25])
    idx = rng.integers(0, len(centers), n)
    pts = centers[idx] + rng.normal(0, 1, (n, 2)) * scales[idx, None]
    # Values vary smoothly in space so sum, mean, min and max look different from count.
    v = np.sin(pts[:, 0] * 1.5) + np.cos(pts[:, 1] * 2.0) + rng.normal(0, 0.2, n)
    return pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32), v.astype(np.float32)


def make_figure(n=1_000_000, width=800, height=600, **renderer_kw):
    x, y, v = make_data(n)
    source = ColumnDataSource({"x": x, "y": y, "v": v})
    fig = figure(
        width=width,
        height=height,
        x_range=(-4, 4),
        y_range=(-3, 4),
        tools="pan,wheel_zoom,box_zoom,reset,save",
        active_scroll="wheel_zoom",
    )
    renderer = DatashaderRenderer(source=source, x="x", y="y", **renderer_kw)
    fig.renderers.append(renderer)
    return fig, renderer, source


if __name__ == "__main__":
    fig, renderer, _ = make_figure()
    fig.output_backend = "webgl"
    renderer.add_points(fig, size=4, color="#3b528b")
    (HERE / "demo.html").write_text(file_html(fig, INLINE, "datashader-bokeh demo"))
    print("wrote demo.html")
