"""A Bokeh renderer that aggregates and shades points in the browser with datashader.js."""

from pathlib import Path

from bokeh.core.properties import Color, Enum, Instance, Nullable, Override, String
from bokeh.models import ColumnDataSource, Renderer

HERE = Path(__file__).parent


class DatashaderRenderer(Renderer):
    __implementation__ = str(HERE / "datashader_renderer.ts")

    source = Instance(ColumnDataSource)
    x = String()
    y = String()
    values = Nullable(String)
    agg = Enum("count", "sum", "mean", "min", "max", default="count")
    how = Enum("linear", "log", "cbrt", "eq_hist", default="eq_hist")
    cmap = String(default="viridis")
    background = Nullable(Color)
    # URL of datashader.js, resolved against the page. None falls back to window.DATASHADER_JS_URL,
    # then /datashader.js on the page's origin.
    module_url = Nullable(String)
    # Set by the browser after the first upload: "webgpu" or "cpu". Informational.
    backend = Nullable(String)
    level = Override(default="image")
