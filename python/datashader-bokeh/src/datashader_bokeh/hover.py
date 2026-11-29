"""A hover tool that reports the aggregate value under the cursor of a DatashaderRenderer."""

from bokeh.core.enums import TooltipAttachment
from bokeh.core.properties import Auto, Bool, Dict, Either, Enum, Instance, List, Nullable, String, Tuple
from bokeh.models import CustomJSHover, InspectTool

from .renderer import DatashaderRenderer


class DatashaderHoverTool(InspectTool):
    """Shows the aggregate value of the pixel under the cursor in a Bokeh tooltip.

    The value is the renderer's aggregate for that pixel before spreading: the count for
    ``count``, the reduced value for ``sum``, ``mean``, ``min`` and ``max``, and the count per
    category for ``count_cat``. Empty pixels show no tooltip. ``tooltips`` uses HoverTool's
    syntax with these fields:

    - ``$x``, ``$y``: data coordinates of the cursor; ``$sx``, ``$sy``: screen coordinates;
      ``$col``, ``$row``: the aggregate cell, counted from x_min and y_min in device pixels.
    - ``@value``: the aggregate value (the total count for ``count_cat``).
    - ``@count``, ``@sum``, ``@mean``, ``@min``, ``@max``: the same value under the name of
      the reduction; ``count_cat`` sets ``@count`` to the total.
    - ``@{name}``: the count of category ``name`` (``count_cat``).
    """

    __view_module__ = "datashader_bokeh"

    tooltips = Nullable(
        Either(String, List(Tuple(String, String))),
        help="(label, field) rows or an HTML template, as in HoverTool. None shows x, y and the "
        "aggregate value, and for count_cat the total and each category present in the pixel.",
    )
    formatters = Dict(
        String,
        Either(Enum("numeral", "datetime", "printf"), Instance(CustomJSHover)),
        help="Formatters for tooltip fields, as in HoverTool.",
    )
    renderers = Either(
        Auto, List(Instance(DatashaderRenderer)), default="auto", help="Renderers to inspect; 'auto' is all of them."
    )
    show_arrow = Bool(default=True, help="Draw an arrow from the tooltip to the cursor.")
    attachment = Enum(TooltipAttachment, default="horizontal", help="Where the tooltip sits relative to the cursor.")
