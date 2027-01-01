# Changelog

datashader-rs on PyPI.

## Unreleased

- `summary` scales category counts together when a pixel total exceeds `uint32`, keeping nonzero counts at least 1.
- `tf.shade` on categorical aggregates rejects non-finite `color_baseline` values; shading with a fractional `color_baseline` (either sign) can differ by one channel LSB from 0.3.0.
- Longitude and latitude in the kernels: `lnglat_to_meters` (datashader's formula, multi-threaded), and `coordinates="lnglat"` (projected to float64 Web Mercator metres once) or `"mercator"` with `range_coordinates="lnglat"` for ranges in degrees on `points_aggregate`, `points_count_cat`, `server.aggregate`, `AggregationService` (requests may carry `"range_coordinates": "lnglat"`), `ParquetPoints`/`read_parquet`/`ParquetAggregationService` (row-group pruning on projected statistics) and `datashader_rs.gpu` (`points_aggregate`, `points_count_cat`, `points_mixing`, `Points` and `backend="gpu"` services, which always upload map coordinates with their float32 residuals). `datashader_rs.datashader.register(lnglat=("lon", "lat"))` makes `ds.Canvas.points` project that column pair, so HoloViews and hvPlot can plot longitude and latitude over Web Mercator tiles. Projected points bin in float64 and take no float32 `origin`.
- `quantize_mercator(x, y, zoom)` quantizes projected points per occupied slippy-map tile.
- `datashader_rs.gpu`: the residuals of float32 offsets are no longer dropped by Metal's fast math, so deep zooms far from the data origin bin like float64.
- `SpatialIndex.select_polygon`, `HilbertIndex.select_polygon` and `query`'s `polygon` and new `geometry` parts take GeoJSON dicts and strings (`Polygon`, `MultiPolygon`, `Feature`, `FeatureCollection`), WKT, WKB `bytes` or `bytearray` and shapely geometries (through `.wkb`, without importing shapely).
- `select_radius_meters(lon, lat, meters, coordinates="lnglat")` on both indexes and `{"radiusMeters": [lon, lat, meters]}` in `query`: a great-circle radius on lon/lat or Web Mercator (`"mercator"`) points.
- `AggregationService.select` takes the same shapes as `select_predicates`' `within` (`Box`, `Circle`, `Polygon`, `MultiPolygon`), GeoJSON features and a `Circle` with `"units": "meters"`, besides the select tools' `polygon` and `box`. On a service built with `coordinates="lnglat"`, meter circles and shapes with `"range_coordinates": "lnglat"` select the rows they would on the unprojected points; `select_polygon(..., range_coordinates="lnglat")` does the same on an index over projected points. The Parquet-backed service takes them too and reads only the row groups that meet the shape's bounds.

## 0.3.0 (2026-12-30)

- `lines_aggregate`, `lines_count_cat` and `lines_mixing` aggregate paths on the CPU. `datashader_rs.datashader.register()` now accelerates `Canvas.line` for pandas, NumPy-backed xarray and supported geometry columns. Antialiased lines and log axes stay with datashader.
- `polygons_aggregate`, `polygons_count_cat` and `polygons_mixing` fill polygons and multipolygons, and `multipoints_aggregate`, `multipoints_count_cat` and `multipoints_mixing` bin point and multipoint geometry, from GeoArrow arrays (read in place), spatialpandas arrays, GeoPandas or shapely geometry and raw offset buffers. `register()` now also accelerates `Canvas.polygons` and `Canvas.points(geometry=...)` on spatialpandas and GeoPandas frames. The fill does not depend on how rings are wound: holes stay empty, where datashader fills a hole wound like its shell ([datashader#1580](https://github.com/holoviz/datashader/issues/1580)), and pixel centres exactly on an edge are decided as for a counterclockwise shell. Registered geometry sums and means run in parallel and follow the point kernels' rules for infinities and signed zeros, as registered points and lines do.

- 1D time-series downsampling: `lttb`, `minmax`, `m4`, `minmax_lttb` and `downsample` accept numpy arrays (float32, float64, integers, datetime64/timedelta64, or `x=None` for implicit `0..n`) and return `int64` row indices (`lttb` matching HoloViews' NumPy `_lttb`, the others tsdownsample apart from two documented boundary rules), with binary-search `x_range` slicing, boundary neighbours, NaN-gap preservation and multi-threaded `parallel=True` for `minmax`, `m4` and `minmax_lttb`.
- `datashader_rs.holoviews.register()` (and `unregister()`, `is_registered()`, `accelerated()`) routes HoloViews' `downsample1d` (`lttb`, `minmax`, `m4`, `minmax-lttb`) through the Rust kernels, falling back to HoloViews' original implementations for unsupported inputs.
- `write_parquet(..., order="none")` preserves input row order (for ascending time-series Parquet files) alongside the default `"hilbert"` ordering.

## 0.2.0 (2026-12-19)

- `ParquetPoints.file_id` identifies the mapped file for sharing columns between open plots.
- `histogram_bins` returns per-bin counts and optional sums over a column or per category, without a selection mask.
- `raster` resamples a 2D float32 or float64 NumPy array or xarray `DataArray` onto a canvas like `ds.Canvas(...).raster(...)`, with the same downsampling and upsampling methods, coordinates and dtypes, returning a `DataArray` when given one.
- `encode_aggregate(..., codec="zstd")` and `decode_aggregate` handle zstd frames (codec 2); `level=None`, the new default, picks the codec's level (2 for deflate, which now uses zlib-rs, and 1 for zstd).
- `AggregationService(codec="zstd")` and `ParquetAggregationService(codec="zstd")` answer with zstd only requests whose `codecs` list includes `"zstd"`; any other request, including one without `codecs`, gets deflate. A request with `codec: "zstd"` and `"zstd"` in `codecs` gets zstd from a service of any codec; other `codec` values on a request are ignored. `level` applies only to the service's own codec.

## 0.1.0 (2026-12-10)

First release.

- `write_parquet` writes points to Parquet in Hilbert order, in row groups that follow the curve's quadtree, with each point's input row; `read_parquet` memory-maps such a file without pyarrow (`ParquetPoints`). `AggregationService.from_parquet` serves a dataset larger than memory from it, reading only the row groups a view meets and aggregating wide views in batches under `memory_budget`, with the same aggregates, previews, selections and hovers as the in-memory service. `partitions(..., aligned=True)` gives the quadtree-aligned chunks and `PyramidBuilder` builds a `Pyramid` from points that arrive in chunks.
- `AggregationService.add_columns` adds value or categorical columns to a running service, and `category_codes(name)` returns a categorical column's codes and number of categories.
- `datashader_rs.datashader.register()` (and `accelerated()` for a block) runs datashader's own `Canvas.points` on pandas DataFrames through the Rust kernels when the reduction is `count`, `any`, `sum`, `min`, `max`, `mean` or `by(cat, count())`, returning the same `DataArray`; every other call, and small `by`, `sum` and `any` calls that datashader answers as fast, falls through to datashader. HoloViews and hvPlot rasterization speed up without changes.
- `cluster_label_anchors` and `label_parents`: where to label the categories of a count grid (one anchor per dense region, at its density peak, optionally with a fine level), the same anchors as datashader-wasm's `labelAnchors`.
- `color_sum(counts, colors)` and `AggregationService` count_cat requests with `"summary": "color_sum"` and a `color_key`, answered with the colour sums of those colours (counts where datashader's default `color_baseline` may not be 0); `server.aggregate(..., reduction="color_sum", colors=)` builds them from the points on the CPU backend. `AggregationService.cell_counts` counts one pixel's categories for a hover.
- `summary(counts, kind)` and `gpu.Points.summary`, and `AggregationService` requests with `"summary": "predominance"` or `"entropy"`, answered with that summary (`CategorySummary`) instead of the count_cat counts; the GPU backend computes it on the device and reads back two or three words a pixel.
- `Pyramid` over numpy columns, and `AggregationService.pyramid` / `AggregationService.preview`: an instant aggregate from the pyramid, exact on cells at most twice a pixel, sent ahead of the exact aggregate (`pyramid_budget`, 256 MB by default).
- `read_ipc` reads Arrow IPC streams and files without pyarrow into numpy arrays that view the input; `points_aggregate`, `points_count_cat`, `points_count_split` and `auto_strategy` take float32 as well as float64 columns.
- `points_aggregate` and `points_count_cat` over numpy arrays with datashader's pixel mapping, single-threaded or parallel, with the GIL released.
- `datashader_rs.tf`: `shade`, `spread`, `dynspread` and `set_background` with the same pixels as `datashader.transfer_functions`, optionally multi-threaded.
- `datashader_rs.gpu`: aggregation and `count_cat` on any GPU through wgpu (Vulkan, Metal, DX12), on the WGSL kernels shared with datashader-js, with resident `Points`.
- abi3 wheels for CPython 3.10 and later on Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows (x64).
- `Selection`, a row bitmask with `&`, `|`, `^`, `-` and `~`, a zero-copy uint64 view of its words and the shared wire encoding (`Selection.decode(data, max_len)`), and `select` for predicates over numpy columns, including exact comparisons on int64 and uint64.
- `SpatialIndex` for box, polygon (GeoJSON-style rings and multipolygons), radius and nearest-neighbour queries over numpy coordinates. `SpatialIndex.count_box` counts the points in a box without selecting them, stopping early past a `limit`.
- `RowOrder.morton(x, y)` to reorder columns by location so spatial selections encode compactly, with `apply` for columns and `to_original`/`to_sorted` for selections.
- `RowOrder.hilbert(x, y)` and `HilbertIndex` over columns in that order, with `SpatialIndex`'s queries plus `cover_box` and `ranges_box`, which return a view's rows as `[start, end)` ranges; `partitions(x, y, rows)` gives each chunk's bounds. `AggregationService(spatial_index="hilbert")` aggregates a zoomed-in view from those slices instead of gathering scattered rows.
- `AggregationService.select` (polygon or box to a `Selection`) and `AggregationService.nearest_rows`, which answer datashader-bokeh's server-mode selection and row hover requests on the same spatial index the browser uses.
- `column_stats`, `category_counts` and `histogram` over the rows of a `Selection`, and a `selection` argument on `points_aggregate` and `points_count_cat` to aggregate only those rows.
- `origin=` on `server.aggregate` and `AggregationService` (`"min"` or an `(x, y)` pair) bins like datashader.js in the browser, so server-mode aggregates equal client-mode ones when `DatashaderRenderer.origin` is the same; `server.data_origin` gives the origin datashader.js would pick.
- `quantiles` and `column_percentile_span` over the selected rows of a column, `tf.percentile_span` over aggregate cells, and `tf.shade(percentiles=(lo, hi))` for a colour span that ignores outliers.
- `tf.shade(counts, shading="predominance" | "entropy", lightness=(lo, hi))` shades count_cat in OKLab. `AggregationService` answers `entropy` and `purity` requests, aggregating count_cat on any backend and reducing it per pixel.
