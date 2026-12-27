"""Server-mode benchmark app: count_cat frames from an AggregationService (see bench_data.py).

    BENCH_DATASET=census BENCH_N=1e7 bokeh serve benchmarks/server_frames ...
    BENCH_DATASET=atlas BENCH_ATLAS=<dir> bokeh serve benchmarks/server_frames ...

Query arguments: ``backend`` (auto, webgpu, wasm or cpu), ``sums`` (the renderer's
``server_color_sum_categories``, ``none`` to always send counts), and ``max_px`` and
``max_bytes`` (``max_server_pixels`` and ``max_server_bytes``, ``none`` for no cap). Frames are
asked for at the device's pixel ratio, and a DatashaderHoverTool shows the per-category counts.
run.py traces it with examples/bokeh/census_hybrid/trace.py.
"""

import sys
from pathlib import Path

from bokeh.io import curdoc
from bokeh.plotting import figure

sys.path.insert(0, str(Path(__file__).parent))
from bench_data import service  # noqa: E402

from datashader_bokeh import DatashaderHoverTool, DatashaderRenderer  # noqa: E402

svc, names, (x0, x1, y0, y1), origin = service()
args = {k: v[0].decode() for k, v in curdoc().session_context.request.arguments.items()}


def int_arg(name):
    v = args[name]
    return None if v == "none" else int(float(v))


fig = figure(
    frame_width=1465,
    frame_height=890,
    x_range=(x0, x1),
    y_range=(y0, y1),
    tools="pan,wheel_zoom",
    active_scroll="wheel_zoom",
    background_fill_color="black",
)
caps = {
    prop: int_arg(key)
    for key, prop in (
        ("sums", "server_color_sum_categories"),
        ("max_px", "max_server_pixels"),
        ("max_bytes", "max_server_bytes"),
    )
    if key in args
}
r = DatashaderRenderer(
    aggregation="server",
    x="x",
    y="y",
    category="cat",
    categories=names,
    agg="count_cat",
    how="eq_hist",
    shading="mix",
    origin=origin,
    data_bounds=(x0, x1, y0, y1),
    server_pixel_ratio=None,
    backend=args.get("backend", "auto"),
    **caps,
)
r.on_aggregate_request(svc.handle)
r.on_hover_request(svc.nearest_rows, cells=svc.cell_counts)
fig.renderers.append(r)
fig.add_tools(DatashaderHoverTool())
curdoc().add_root(fig)
