"""Time windows on HoloViews points: the ``time`` and ``time_window`` plot options, a stream bound
with ``time_window_hook`` and a ``time_slider`` linked through its hook."""

import numpy as np
import pytest

from datashader_bokeh import DatashaderRenderer, time_slider
from test_time_window import DAY, T0, events


def test_holoviews_time_options(dsh, registered):
    hv = pytest.importorskip("holoviews")
    import pandas as pd

    data = events(1000)
    df = pd.DataFrame({"x": data["x"], "y": data["y"], "t": pd.to_datetime(data["t"], unit="ms")})
    window = (pd.Timestamp(T0 + DAY, unit="ms"), pd.Timestamp(T0 + 2 * DAY, unit="ms"))
    el = hv.Points(df, ["x", "y"], ["t"]).opts(datashade_threshold=0, time="t", time_window=window)
    plot = hv.renderer("bokeh").get_plot(el)
    r = plot.handles["glyph_renderer"]
    assert isinstance(r, DatashaderRenderer)
    assert r.time == dsh.TIME_COLUMN
    np.testing.assert_array_equal(r.source.data[dsh.TIME_COLUMN], data["t"])
    assert r.time_window == (T0 + DAY, T0 + 2 * DAY)
    # A stream moves the window without re-rendering the element.
    stream = hv.streams.Stream.define("Window", time_window=(T0, T0 + DAY))()
    el2 = hv.Points(df, ["x", "y"], ["t"]).opts(datashade_threshold=0, time="t", hooks=[dsh.time_window_hook(stream)])
    r2 = hv.renderer("bokeh").get_plot(el2).handles["glyph_renderer"]
    assert r2.time_window == (T0, T0 + DAY)
    stream.event(time_window=(T0 + 3 * DAY, None))
    assert r2.time_window == (T0 + 3 * DAY, None)
    # And a time_slider through its hook.
    ts = time_slider(None, T0, T0 + 30 * DAY, window=DAY)
    el3 = hv.Points(df, ["x", "y"], ["t"]).opts(datashade_threshold=0, time="t", hooks=[ts.hook])
    r3 = hv.renderer("bokeh").get_plot(el3).handles["glyph_renderer"]
    assert ts.renderers == [r3] and r3.time_window == (T0, T0 + DAY)
