"""Run with `bokeh serve examples/bokeh/highlight.py`. Add ?client=1 for resident rows."""

import numpy as np
import pandas as pd
from bokeh.io import curdoc
from bokeh.layouts import column
from bokeh.models import CheckboxButtonGroup, ColumnDataSource, RangeSlider
from bokeh.plotting import figure

from datashader_bokeh import DatashaderRenderer

rng = np.random.default_rng(42)
n = 500_000
names = ["Cargo", "Passenger", "Tanker"]
kind = pd.Categorical.from_codes(rng.integers(0, 3, n), names)
speed = rng.uniform(0, 30, n)
x = rng.normal(kind.codes - 1, 0.8, n)
y = rng.normal((speed - 15) / 8, 0.6, n)
plot = figure(width=740, height=440, x_range=(-4, 4), y_range=(-4, 4), active_scroll="wheel_zoom")
renderer = DatashaderRenderer(
    x="x",
    y="y",
    agg="count_cat",
    category="kind",
    categories=names,
    highlight_predicates=[],
    color_key=["#0066cc", "#e5471e", "#228855"],
    shading="predominance",
)
if "client" in curdoc().session_context.request.arguments:
    renderer.source = ColumnDataSource(dict(x=x, y=y, kind=kind.codes, speed=speed))
else:
    from datashader_rs import AggregationService

    service = AggregationService(x, y, {"kind": kind, "speed": speed})
    renderer.aggregation = "server"
    renderer.on_aggregate_request(service.handle, overlay=service.handle_overlay, background=True)
plot.renderers.append(renderer)
legend = CheckboxButtonGroup(labels=names, active=[0, 1, 2])
knots = RangeSlider(title="Speed (knots)", start=0, end=30, step=1, value=(0, 30), width=740)


def highlight(attr, old, new):
    predicates = []
    if knots.value != (0, 30):
        predicates.append(dict(field="speed", op="range", values=list(knots.value)))
    if len(legend.active) < len(names):
        predicates.append(dict(field="kind", op="in", values=[names[i] for i in legend.active]))
    renderer.highlight_predicates = predicates


legend.on_change("active", highlight)
knots.on_change("value_throttled", highlight)
curdoc().add_root(column(legend, knots, plot))
