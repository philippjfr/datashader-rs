"""Datashader-compatible 2D point, line and polygon aggregation implemented in Rust.

`points_aggregate` and `points_count_cat` give the same grids as ``ds.Canvas.points`` with
explicit ranges and linear axes; `lines_aggregate`, `polygons_aggregate` and
`multipoints_aggregate` (each with `_count_cat` and `_mixing` variants) do the same for
``Canvas.line``, ``Canvas.polygons`` and ``Canvas.points(geometry=...)``, reading GeoArrow,
spatialpandas or shapely geometry; these run on the CPU. `datashader_rs.gpu` runs point
aggregation on any GPU through wgpu (Vulkan, Metal or DX12). `datashader_rs.tf` shades and
spreads aggregates like ``datashader.transfer_functions``.

`Selection` is a row bitmask with set operations and a compact wire encoding shared with
datashader-wasm; `select` builds one from a test on a column. `SpatialIndex` answers box,
polygon, radius and nearest-neighbour selection queries. `datashader_rs.server` aggregates
for clients that shade the aggregate themselves and encodes it in the aggregate wire format.
`RowOrder` reorders rows by location so that spatial selections encode compactly;
`RowOrder.hilbert` sorts along a Hilbert curve, and `HilbertIndex` over columns in that order
answers a view with a few contiguous row ranges. `partitions` gives each chunk's bounds.
`column_stats`, `category_counts`, `histogram` and `quantiles` summarize the selected rows,
`column_percentile_span` gives a robust colour span over them, and the
``selection`` argument of `points_aggregate` and `points_count_cat` aggregates only them.
`points_count_split` counts selected and unselected rows as two categories per pixel.
`mixing` and `points_mixing` reduce per-category counts to the entropy or purity of each
pixel, for checking how well batches or samples mix in an embedding; `summary` reduces them
to what the predominance and entropy shadings need, and `color_sum` to the colour sums that
datashader's default colour mixing needs.
`assign_label` writes a label into the selected rows of an int32 code column in place, for
live labeling followed by a `points_count_cat` re-render.
`cluster_label_anchors` finds where to label the categories of a coarse count grid (one anchor
per dense region, at its density peak), and `label_parents` maps fine categories to coarse
ones for two-level labels.
`datashader_rs.datashader.register()` runs datashader's own ``Canvas.points``, ``Canvas.line``
and ``Canvas.polygons`` on these kernels when it can, so existing datashader, HoloViews and
hvPlot code speeds up unchanged.
`Tracks` builds paths from points that share a track id (AIS ship positions, say), ordered
by time and broken at gaps, aggregates them (``count_tracks`` counts tracks per pixel rather
than segments) and selects whole tracks.
`zonal` counts, sums or averages points per polygon (a choropleth straight from raw points),
exactly and in one pass over the points, through `Zones`, a raster of polygon ids built once.
`read_ipc` reads Arrow IPC streams and files into numpy arrays that view the input.
`write_parquet` writes points to Parquet sorted along a Hilbert curve, and `read_parquet` maps
such a file so that a view reads only the row groups it meets; `AggregationService.from_parquet`
serves a dataset larger than memory from it.
`quantize` packs coordinates into 16 bits per axis (`Quantized`) for clients that keep 4 bytes
a point and fetch full-precision tiles on deep zoom.
"""

from ._native import (
    HilbertIndex,
    Pyramid,
    Quantized,
    RowOrder,
    Selection,
    SpatialIndex,
    __version__,
    assign_label,
    auto_strategy,
    category_counts,
    cluster_label_anchors,
    color_sum,
    column_percentile_span,
    column_stats,
    decode_aggregate,
    encode_aggregate,
    histogram,
    histogram_bins,
    label_parents,
    lnglat_to_meters,
    mixing,
    partitions,
    points_aggregate,
    points_count_cat,
    points_count_split,
    points_mixing,
    quantiles,
    quantize,
    quantize_mercator,
    query,
    select,
    summary,
)
from .arrow import ArrowTable, read_ipc
from .downsample import PreparedX, downsample, lttb, m4, minmax, minmax_lttb
from .geoarrow import Geometry, GeoParquetFile, from_arrow, read_geoparquet, write_geoparquet
from .geometry import (
    multipoints_aggregate,
    multipoints_count_cat,
    multipoints_mixing,
    polygons_aggregate,
    polygons_count_cat,
    polygons_mixing,
)
from .lines import lines_aggregate, lines_count_cat, lines_mixing
from .parquet import ParquetPoints, read_parquet, write_parquet
from .raster import raster
from .server import AggregationService
from .time import TimeColumn, time_window
from .tracks import Tracks, TrackSelection
from .zonal import Zones, zonal, zonal_frame

__all__ = [
    "AggregationService",
    "ArrowTable",
    "GeoParquetFile",
    "Geometry",
    "HilbertIndex",
    "ParquetPoints",
    "PreparedX",
    "Pyramid",
    "Quantized",
    "RowOrder",
    "Selection",
    "SpatialIndex",
    "TimeColumn",
    "TrackSelection",
    "Tracks",
    "Zones",
    "__version__",
    "assign_label",
    "auto_strategy",
    "category_counts",
    "cluster_label_anchors",
    "color_sum",
    "column_percentile_span",
    "column_stats",
    "decode_aggregate",
    "downsample",
    "encode_aggregate",
    "from_arrow",
    "histogram",
    "histogram_bins",
    "label_parents",
    "lines_aggregate",
    "lines_count_cat",
    "lines_mixing",
    "lttb",
    "m4",
    "minmax",
    "minmax_lttb",
    "mixing",
    "multipoints_aggregate",
    "multipoints_count_cat",
    "multipoints_mixing",
    "partitions",
    "points_aggregate",
    "points_count_cat",
    "points_count_split",
    "points_mixing",
    "polygons_aggregate",
    "polygons_count_cat",
    "polygons_mixing",
    "lnglat_to_meters",
    "quantize",
    "quantize_mercator",
    "quantiles",
    "query",
    "raster",
    "time_window",
    "read_geoparquet",
    "read_ipc",
    "read_parquet",
    "select",
    "summary",
    "write_geoparquet",
    "write_parquet",
    "zonal",
    "zonal_frame",
]
