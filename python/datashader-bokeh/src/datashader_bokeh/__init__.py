"""Datashader-style aggregation and shading in the browser as a Bokeh renderer."""

import bokeh

__version__ = "0.3.0"

# The prebuilt extension links against BokehJS internals, which change between minor
# releases; keep in sync with pyproject.toml and extension/package.json.
BOKEH_MINOR = "3.10"

if ".".join(bokeh.__version__.split(".")[:2]) != BOKEH_MINOR:
    raise ImportError(
        f"datashader-bokeh {__version__} requires Bokeh {BOKEH_MINOR}.x, but Bokeh {bokeh.__version__} is installed"
    )

from .capabilities import ClientCapabilities  # noqa: E402
from .curve import DatashaderCurve, add_curve  # noqa: E402
from .histogram import add_histogram  # noqa: E402
from .hover import DatashaderHoverTool  # noqa: E402
from .labels import DatashaderLabels  # noqa: E402
from .progressive import ProgressiveStart  # noqa: E402
from .renderer import DatashaderRenderer  # noqa: E402
from .select_tools import DatashaderBoxSelectTool, DatashaderLassoSelectTool, DatashaderTapTool  # noqa: E402
from .time_slider import TimeSlider, time_slider  # noqa: E402
from .tracks import TRACK_TOOLTIPS, TrackAggregationService  # noqa: E402
from .viewport import ViewportHybrid  # noqa: E402
from .zonal import ZonalChoropleth  # noqa: E402

__all__ = [
    "ClientCapabilities",
    "DatashaderBoxSelectTool",
    "DatashaderCurve",
    "DatashaderHoverTool",
    "DatashaderLabels",
    "DatashaderLassoSelectTool",
    "DatashaderRenderer",
    "DatashaderTapTool",
    "ProgressiveStart",
    "TRACK_TOOLTIPS",
    "TimeSlider",
    "TrackAggregationService",
    "ViewportHybrid",
    "ZonalChoropleth",
    "add_curve",
    "add_histogram",
    "time_slider",
]
