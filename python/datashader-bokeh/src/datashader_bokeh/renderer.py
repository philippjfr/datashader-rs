"""A Bokeh renderer that aggregates and shades points in the browser with datashader-js."""

from bokeh.core.properties import Color, Enum, Instance, Nullable, Override, Readonly, String
from bokeh.models import ColumnDataSource, Renderer


class DatashaderRenderer(Renderer):
    """Aggregates the points of a ``ColumnDataSource`` onto the plot frame and shades them.

    The browser aggregates at the frame size times the device pixel ratio on every range
    change, on WebGPU when available and on the CPU otherwise.
    """

    __view_module__ = "datashader_bokeh"

    source = Instance(ColumnDataSource, help="Source holding the point columns.")
    x = String(help="Column with the x coordinates.")
    y = String(help="Column with the y coordinates.")
    values = Nullable(String, help="Column aggregated by sum, mean, min and max.")
    agg = Enum("count", "sum", "mean", "min", "max", default="count", help="Reduction per pixel.")
    how = Enum("linear", "log", "cbrt", "eq_hist", default="eq_hist", help="Normalization before colormapping.")
    cmap = String(default="viridis", help="datashader-js colormap: fire, viridis, blues, inferno or magma.")
    background = Nullable(Color, help="Colour under empty pixels; None leaves them transparent.")
    backend = String(
        default="auto",
        help="datashader-js backend: 'auto' (WebGPU, falling back to the CPU), 'webgpu' or 'cpu'.",
    )
    active_backend = Readonly(
        Nullable(String), default=None, help="Backend the browser used for the last upload, e.g. 'webgpu' or 'cpu'."
    )
    level = Override(default="image")
