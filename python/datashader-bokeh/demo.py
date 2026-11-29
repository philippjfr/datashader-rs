"""Build demo.html: 1e6 gaussian-blob points rendered by datashader.js inside a Bokeh figure.

Serve this directory from localhost (WebGPU needs a secure context) and open demo.html:

    python -m http.server 8765   # then visit http://localhost:8765/demo.html
"""

import sys
from pathlib import Path

import numpy as np
from bokeh.embed import file_html
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure
from bokeh.resources import INLINE

sys.path.insert(0, str(Path(__file__).parent / "python"))
from datashader_bokeh import DatashaderRenderer  # noqa: E402

HERE = Path(__file__).parent


def make_data(n=1_000_000, seed=1):
    rng = np.random.default_rng(seed)
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
    scales = np.array([0.5, 0.35, 0.25])
    idx = rng.integers(0, len(centers), n)
    pts = centers[idx] + rng.normal(0, 1, (n, 2)) * scales[idx, None]
    return pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32)


def make_figure(n=1_000_000, width=800, height=600, **renderer_kw):
    x, y = make_data(n)
    source = ColumnDataSource({"x": x, "y": y})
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
    fig, _, _ = make_figure()
    (HERE / "demo.html").write_text(file_html(fig, INLINE, "datashader.js Bokeh renderer"))
    print("wrote demo.html")
