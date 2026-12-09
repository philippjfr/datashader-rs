"""A hover tool that reports the aggregate value under the cursor of a DatashaderRenderer."""

from bokeh.core.enums import TooltipAttachment
from bokeh.core.properties import (
    Auto,
    Bool,
    Dict,
    Either,
    Enum,
    Instance,
    Int,
    List,
    NonNegative,
    Nullable,
    String,
    Tuple,
)
from bokeh.models import CustomJSHover, InspectTool

from .renderer import DatashaderRenderer


class DatashaderHoverTool(InspectTool):
    """Shows the aggregate value of the pixel under the cursor in a Bokeh tooltip.

    The value is the renderer's aggregate for that pixel before spreading: the count for
    ``count``, the reduced value for ``sum``, ``mean``, ``min`` and ``max``, and the count per
    category for ``count_cat``. When the pixel under the cursor is empty the tooltip snaps to
    the nearest non-empty pixel within ``radius`` screen pixels and describes that pixel; with
    no such pixel, or with ``radius=0``, it shows nothing. ``tooltips`` uses HoverTool's
    syntax with these fields:

    - ``$x``, ``$y``: data coordinates of the cursor; ``$sx``, ``$sy``: screen coordinates;
      ``$col``, ``$row``: the aggregate cell, counted from x_min and y_min in device pixels.
      After snapping, ``$x``, ``$y``, ``$col`` and ``$row`` are those of the pixel snapped to
      (``$x``, ``$y`` its centre).
    - ``@value``: the aggregate value (the total count for ``count_cat``).
    - ``@count``, ``@sum``, ``@mean``, ``@min``, ``@max``: the same value under the name of
      the reduction; ``count_cat`` sets ``@count`` to the total.
    - ``@{name}``: the count of category ``name`` (``count_cat``).

    With ``rows=True`` the tooltip also shows the row nearest to the cursor within
    ``row_radius`` pixels: ``$index`` is its row number and ``@{column}`` the values of the
    renderer's ``hover_columns``. The row comes from the points in the browser in client mode
    and from the server in server mode (``DatashaderRenderer.on_hover_request``).

    While a renderer draws the rows in view as markers (``points_renderer``), the tooltip
    describes the marker nearest to the cursor within ``radius`` or ``row_radius`` pixels
    instead: ``point_tooltips``, or by default its coordinates and ``hover_columns`` (every
    column without them), with category codes shown as their names.
    """

    __view_module__ = "datashader_bokeh"

    tooltips = Nullable(
        Either(String, List(Tuple(String, String))),
        help="(label, field) rows or an HTML template, as in HoverTool. None shows x, y and the "
        "aggregate value, and for count_cat the total and each category present in the pixel.",
    )
    point_tooltips = Nullable(
        Either(String, List(Tuple(String, String))),
        help="(label, field) rows or an HTML template for a marker in points mode; fields are the "
        "source's columns (@{column}) and $index, $x, $y. None shows x, y and hover_columns.",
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
    rows = Bool(default=False, help="Also show the nearest row and its hover_columns values.")
    row_radius = Int(default=5, help="How far from the cursor, in screen pixels, a row is looked for.")
    radius = NonNegative(Int)(
        default=5,
        help="How far from the cursor, in screen pixels, the tooltip snaps to a non-empty pixel when the "
        "pixel under the cursor is empty. 0 reads only the pixel under the cursor.",
    )
