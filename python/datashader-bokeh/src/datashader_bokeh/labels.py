"""Cluster labels over the points of a DatashaderRenderer."""

from bokeh.core.properties import (
    Bool,
    Color,
    Float,
    Instance,
    Int,
    List,
    NonNegative,
    Nullable,
    Override,
    Required,
    String,
)
from bokeh.models import Renderer

from .renderer import DatashaderRenderer, categorical_codes


class DatashaderLabels(Renderer):
    """Names the clusters of a categorical column where they are dense in the current view.

    The labels are computed in the browser from the DatashaderRenderer's ``source``: no rows are
    sent twice, and when ``by`` is the renderer's ``category`` the points it already holds are
    aggregated again on a coarse grid (``cell_size`` screen pixels per cell). Each category's
    density on that grid is smoothed and split into dense regions; every region that holds at
    least ``min_share`` of the category's visible points gets a label at its density peak, so
    a category split into islands is labelled on each of them. Labels are placed without
    overlap, most points first, next to their anchor with a leader line when they don't fit
    on it, and laid out again after every pan or zoom, keeping their previous position while
    it is still on the cluster.

    With ``fine_by`` (a finer column, such as subtypes of the cell types in ``by``), a coarse
    group whose dense regions cover ``fine_coverage`` of the view is labelled by its fine
    categories instead, so zooming into a cluster names its parts.

    String or categorical ``by`` and ``fine_by`` columns are replaced in the source by integer
    codes, with the names in ``categories`` and ``fine_categories``. Labels are drawn only
    where the browser aggregates (client mode, or a ``resident_region`` that holds the view).
    """

    __view_module__ = "datashader_bokeh"

    points = Required(Instance(DatashaderRenderer), help="The renderer whose source and points are labelled.")
    by = Nullable(String, help="Category column to label; None labels the renderer's ``category``.")
    categories = Nullable(
        List(String),
        help="Names of the ``by`` codes; None uses the renderer's ``categories`` when ``by`` is its category.",
    )
    fine_by = Nullable(String, help="A finer category column shown when a coarse group fills the view.")
    fine_categories = Nullable(List(String), help="Names of the ``fine_by`` codes.")
    text_color = Color(default="#1f1f1f", help="Colour of the label text.")
    halo_color = Nullable(
        Color, help="Outline drawn around the text; None uses the renderer's background or the plot's."
    )
    halo_width = NonNegative(Float, default=2.5, help="Width of the outline in pixels; 0 draws none.")
    category_colors = Bool(default=False, help="Colour each label like its category in the renderer's ``color_key``.")
    font_size = NonNegative(
        Float, default=15, help="Font size in CSS pixels of the label with the most visible points."
    )
    min_font_size = Nullable(
        NonNegative(Float),
        default=11,
        help="Font size of the label with the fewest visible points; the others scale with the square root "
        "of their share. None draws every label at ``font_size``.",
    )
    font_weight = String(default="bold", help="CSS font weight.")
    font_family = String(default="sans-serif", help="CSS font family.")
    max_labels = NonNegative(Int, default=60, help="Most labels drawn at once.")
    cell_size = NonNegative(Int, default=8, help="Screen pixels per cell of the density grid labels are found on.")
    smooth = NonNegative(Int, default=1, help="Radius in cells of the smoothing of each category's density.")
    threshold = Float(default=0.15, help="Share of a category's peak density that bounds its dense regions.")
    min_share = Float(default=0.1, help="Share of a category's visible points a region needs to be labelled.")
    min_count = NonNegative(Int, default=10, help="Points a region needs to be labelled.")
    min_purity = Float(
        default=0.2,
        help="Share of all points in a region that must be of its category, so a category "
        "sprinkled through another's cluster is not labelled there.",
    )
    fine_coverage = Float(
        default=0.2, help="Share of the view a coarse group must cover before its fine categories are shown."
    )
    gap = NonNegative(Float, default=4, help="Pixels kept between labels.")
    leader_lines = Bool(default=True, help="Draw a line from an offset label to its anchor.")
    level = Override(default="annotation")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._encode()
        self._initialized = True

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name in ("by", "fine_by", "points") and getattr(self, "_initialized", False):
            self._encode()

    def _encode(self):
        """Replace string or categorical label columns in the source by int codes."""
        import numpy as np

        points = self.points
        if points is None or points.source is None:
            return
        data = points.source.data
        for column, names_attr in (("by", "categories"), ("fine_by", "fine_categories")):
            name = getattr(self, column)
            if name is None or name not in data or name == points.category:
                continue
            col = data[name]
            if np.asarray(col).dtype.kind in "iu" and getattr(col, "cat", None) is None:
                continue
            codes, names = categorical_codes(col, getattr(self, names_attr))
            data[name] = codes
            setattr(self, names_attr, names)
