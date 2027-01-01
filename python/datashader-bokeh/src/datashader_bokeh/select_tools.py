"""Selection tools for DatashaderRenderers."""

from bokeh.core.properties import Auto, Either, Instance, List
from bokeh.models import BoxSelectTool, LassoSelectTool, TapTool

from .renderer import DatashaderRenderer

_RENDERERS_HELP = (
    "DatashaderRenderers to select on; 'auto' is all of them in the plot. ``renderers`` still picks the glyph "
    "renderers the tool selects as Bokeh's tool does."
)


class DatashaderBoxSelectTool(BoxSelectTool):
    """A BoxSelectTool that also selects the rows of DatashaderRenderers.

    The rows inside the box become each renderer's ``selection`` bitmask, combined with the
    current selection by the tool's ``mode`` or the modifier keys (Shift appends, Ctrl
    intersects, Shift+Ctrl subtracts). Escape and the tool's clear action clear it, invert
    inverts it. With the points in the browser the selection is computed there, otherwise
    the renderer asks the server (``DatashaderRenderer.on_selection_request``).

    With ``selection_policy="geometry"`` the renderer reports only the finished gesture
    and mode in ``selection_geometry``. The outline shows only the latest gesture, even in
    append, intersect, subtract or xor mode. Escape clears the region. Invert requires a mask.

    Bokeh's own BoxSelectTool also selects on DatashaderRenderers, but always replaces the
    selection and cannot clear it.
    """

    __view_module__ = "datashader_bokeh"

    datashader_renderers = Either(Auto, List(Instance(DatashaderRenderer)), default="auto", help=_RENDERERS_HELP)


class DatashaderLassoSelectTool(LassoSelectTool):
    """A LassoSelectTool that also selects the rows of DatashaderRenderers.

    Behaves as ``DatashaderBoxSelectTool`` with a lasso.
    """

    __view_module__ = "datashader_bokeh"

    datashader_renderers = Either(Auto, List(Instance(DatashaderRenderer)), default="auto", help=_RENDERERS_HELP)


class DatashaderTapTool(TapTool):
    """Report the nearest row for renderers with ``selection_policy="geometry"``, and select the
    rows within a few pixels of the tap for renderers with ``selection_policy="mask"`` (whole
    tracks for a renderer answered by a ``TrackAggregationService``).

    Like Bokeh's TapTool, the default mode is toggle (reported as xor). Set
    ``mode="replace"`` for a single selection. Shift appends.
    """

    __view_module__ = "datashader_bokeh"

    datashader_renderers = Either(Auto, List(Instance(DatashaderRenderer)), default="auto", help=_RENDERERS_HELP)
