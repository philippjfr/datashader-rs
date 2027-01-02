# datashader-rs

Fast [datashader](https://datashader.org)-compatible 2D point aggregation, implemented in Rust. It produces the same grids as `ds.Canvas(...).points(df, 'x', 'y', agg)` for explicit ranges and linear axes, from plain numpy arrays, and can run the aggregation on any GPU through Vulkan, Metal or DX12.

```
pip install datashader-rs
```

## CPU

```python
import numpy as np
import datashader_rs

x, y, v = np.random.default_rng(0).random((3, 10_000_000))

counts = datashader_rs.points_aggregate(x, y, (0, 1), (0, 1), 800, 600, "count")
means = datashader_rs.points_aggregate(x, y, (0, 1), (0, 1), 800, 600, "mean", values=v, parallel=True)
```

- `points_aggregate(x, y, x_range, y_range, width, height, reduction, values=None, parallel=False, strategy="auto")` returns a `(height, width)` array. `reduction` is `count`, `sum`, `min`, `max` or `mean`. `count` returns uint32 with 0 for empty pixels; the others float64 with NaN. `count` with `values` counts only non-NaN values, like `ds.count('v')`.
- `points_count_cat(x, y, codes, ncat, x_range, y_range, width, height, parallel=False)` returns a `(height, width, ncat)` uint32 array from int32 category codes, like `ds.by('cat', ds.count())`. Codes outside `0..ncat` (pandas uses -1 for missing) are skipped.
- Inputs are contiguous float32 or float64 arrays; when x, y and values are all float32 they are aggregated without a conversion. NaN or out-of-range coordinates are dropped and NaN values skipped. The pixel mapping is datashader's, so counts, minima and maxima match exactly; parallel sums and means differ only by summation order.
- The GIL is released while aggregating. `parallel=True` uses all cores; `strategy="auto"` then picks between per-thread canvases and a tiled pass. `auto_strategy(...)` reports its choice.

## Paths on the CPU

`lines_aggregate`, `lines_count_cat` and `lines_mixing` take the same reductions, category codes and selections as their point counterparts. For example, to draw two independent segments:

```python
import datashader_rs as rs
import numpy as np

x = np.array([[0.0, 1.0], [0.0, 1.0]])
y = np.array([[0.0, 1.0], [1.0, 0.0]])
counts = rs.lines_aggregate(x, y, (0, 1), (0, 1), 800, 600, axis=1, parallel=True)
```

- With `axis=0` (default), each column is a path. Segment `i` to `i+1` takes its value and selection from row `i`. A NaN in either coordinate breaks the path.
- With `axis=1` each row is a path. A 1D array on either axis supplies coordinates shared by all rows.
- For ragged rows pass flat x and y arrays and `offsets=` with the start of each row and a final stop, in vertices. For an interleaved `(n, 2)` array pass `y=None`. Two non-null PyArrow List or LargeList arrays with matching offsets, or a GeoArrow linestring with `y=None`, supply their own offsets. GeoArrow vertices must be non-null xy pairs (fixed-size lists of two coordinates or structs with just `x` and `y` fields). Use NaN instead of null coordinates to break a path. Matching float32 or float64 buffers are borrowed without copying.

Lines use per-thread grids rather than point tiling. As with points, parallel sums and means can round differently from serial ones. Pass `parallel=False` to sum in draw order.

## Polygons and point geometry on the CPU

`polygons_aggregate`, `polygons_count_cat` and `polygons_mixing` fill polygons and multipolygons like `ds.Canvas.polygons`; `multipoints_aggregate`, `multipoints_count_cat` and `multipoints_mixing` bin point and multipoint geometry like `ds.Canvas.points(geometry=...)`. They take the same reductions, codes, selections and `parallel` flag as the line functions, with one value or code per geometry. The geometry can be:

- a GeoArrow array from PyArrow (polygon, multipolygon, point or multipoint, with interleaved or `x`/`y` struct coordinates, as an extension array such as geoarrow-pyarrow's or as its storage), read without copying. A `ChunkedArray` with several chunks is concatenated into one copy first. Null geometries, rings or coordinates in the rows read raise a `ValueError`;
- a spatialpandas `PolygonArray`, `MultiPolygonArray`, `PointArray` or `MultiPointArray`, whose null rows are skipped;
- a GeoPandas `GeoSeries` or an array of shapely geometries, copied once into ragged buffers, with missing geometries as empty rows;
- a tuple `(coords, offsets)` with an `(n, 2)` array or an `(x, y)` pair and int32 or int64 offset arrays, innermost first, as `shapely.to_ragged_array` returns them.

```python
import geopandas as gpd
import datashader_rs as rs

counties = gpd.read_file("counties.gpkg")
agg = rs.polygons_aggregate(
    counties.geometry, (-125, -66), (24, 50), 800, 600, "mean", counties["pop"].to_numpy(), parallel=True
)
```

The fill is datashader's: a pixel is inside when its centre has a nonzero winding number over the rings of one polygon, and each part of a multipolygon is filled on its own, so overlapping parts count twice. One deliberate difference: datashader only cuts out a hole wound opposite to its shell, so it fills holes in GeoPandas polygons whose rings shapely left wound the same way ([datashader#1580](https://github.com/holoviz/datashader/issues/1580)). Here every ring is filled as if the shell wound counterclockwise and its holes clockwise (by signed area), so holes stay empty, and pixel centres exactly on an edge are decided the same way, however the rings are wound, from every input and through `register()`. A ring with zero area (all its vertices on a line) keeps its direction. Polygons oriented that way, including everything spatialpandas builds from GeoPandas, fill exactly as in datashader. Polygon edges are not drawn, except that a polygon whose bounding box is one pixel wide or high fills that row or column of its box. Parts with a non-finite vertex are skipped. Shapely geometry is read as x and y; z and m coordinates are dropped. A multipoint vertex with a NaN coordinate is dropped and only a vertex exactly on the upper bound of a range moves into the previous pixel.

Reductions follow the point kernels rather than datashader's row-order loop where the two can differ: a pixel holding both infinities has a NaN sum and mean (datashader restarts the sum at the next value), and min and max rank -0.0 below 0.0 (datashader keeps whichever zero came first). With `parallel=True` each worker sums its own geometries first, so sums and means can round, or cancel, differently from a serial pass; `parallel=False` (the default) adds in row order.

## Accelerating datashader's Canvas

`datashader_rs.datashader.register()` makes datashader itself run `Canvas.points`, `Canvas.line` and `Canvas.polygons` on pandas DataFrames through these kernels, so existing code, HoloViews' `rasterize()` and `datashade()` and hvPlot's `rasterize=True` get faster without changes:

```python
import datashader as ds
import datashader_rs.datashader

datashader_rs.datashader.register()
agg = ds.Canvas(800, 600).points(df, "x", "y", ds.mean("v"))  # aggregated in Rust

with datashader_rs.datashader.accelerated():  # or only for a block
    ...
```

Rust aggregates supported calls and datashader finalizes the result, preserving the `xarray.DataArray` dimensions, coordinates, dtype and range attributes. Counts, `any` and `by` match exactly. Sums and means of points, lines and geometry run in parallel: each worker adds its own rows first, so they can round differently from datashader's row-order loop, and large values of opposite sign in one pixel can cancel differently (1e16, -1e16 and 1 can give 0 where datashader gives 1). That includes spatialpandas frames with a spatial index, whose rows datashader visits in index order. Min, max and the infinities follow the point kernels for every glyph: min and max rank -0.0 below +0.0, and a cell containing both infinities, given or reached by overflow, has a NaN sum and mean. Datashader's CPU loop keeps whichever zero came first and restarts a NaN sum at the next value, so its result for these edge cases depends on row order.

Unsupported calls go to datashader unchanged. So do small point calls that datashader's own loop answers as fast: `by(cat, count())` below 4e6 rows, and `sum` and `any` with fewer than 3 points per pixel (`BY_MIN_ROWS` and `MIN_POINTS_PER_PIXEL` in `datashader_rs.datashader`). `unregister()` restores datashader's own pipeline.

- Accelerated: `Canvas.points(df, x, y, agg)` on a pandas DataFrame with float or integer x and y, linear axes, and `count()`, `count(col)`, `any()`, `any(col)`, `sum`, `min`, `max`, `mean` or `by(cat, count())` / `count_cat(cat)` on a categorical column.
- `Canvas.line` supports the same reductions on columns, column lists, matrices with a shared x or y, paired ragged columns with matching offsets, NumPy-backed xarray datasets with a common x, and spatialpandas or GeoPandas line strings and multilines. If a spatialpandas column contains null geometries, datashader handles the call.
- `Canvas.polygons` and `Canvas.points(geometry=...)` support the same reductions on spatialpandas and GeoPandas polygons, multipolygons, points and multipoints, with null spatialpandas rows skipped. A hole wound like its shell stays empty, where datashader fills it ([datashader#1580](https://github.com/holoviz/datashader/issues/1580)), and a clockwise shell decides pixel centres exactly on an edge as a counterclockwise one does. Polygons with a non-finite vertex in a non-null row, GeoPandas geometry with z or m coordinates, empty spatialpandas polygons and GeoPandas columns without any geometry (which datashader rejects), and mixed geometry types go to datashader.
- Falls through to datashader: areas, trimeshes, rasters and quadmeshes, other geometries, log axes, antialiasing, `first`, `last`, `std`, `var`, `where`, the `_n` reductions, `summary`, `by` with any other reduction or categorizer, and dask and cuDF sources. 1-D xarray Datasets that datashader turns into a pandas DataFrame are accelerated too.

## Longitude and latitude

Points in degrees are projected to Web Mercator metres once, in float64 with datashader's `lnglat_to_meters` formula, and aggregated in metres, so they line up with map tiles and street-level zooms (zoom 18 and beyond) stay exact. Ranges are metres, or degrees with `range_coordinates="lnglat"` (latitudes clamped to the Web Mercator square):

```python
degrees = dict(coordinates="lnglat", range_coordinates="lnglat")
agg = datashader_rs.points_aggregate(lon, lat, (-74.03, -73.93), (40.70, 40.80), 800, 600, "count", **degrees)
x, y = datashader_rs.lnglat_to_meters(lon, lat)  # multi-threaded, float64
```

`points_count_cat`, `server.aggregate`, `AggregationService` (requests may carry `"range_coordinates": "lnglat"`), `read_parquet` and `ParquetAggregationService` (which prune row groups on the projected statistics) and `datashader_rs.gpu` take the same `coordinates` (`"lnglat"`, `"mercator"` for metres or the default `"cartesian"`). Projected points bin in float64 and take no `origin`. `datashader_rs.datashader.register(lnglat=("lon", "lat"))` projects that column pair inside `ds.Canvas.points`, so HoloViews can draw `hv.Points(df, ["lon", "lat"])` over `hv.Tiles` (see [examples/holoviews/tiles.py](https://github.com/philippjfr/datashader-rs/blob/main/examples/holoviews/tiles.py)). `quantize_mercator(x, y, zoom)` quantizes projected points per slippy-map tile. Latitudes beyond 85.0511 degrees land outside the map, as in datashader. [docs/notes/geo-projection.md](https://github.com/philippjfr/datashader-rs/blob/main/docs/notes/geo-projection.md) covers the precision scheme.

## Tracks

`Tracks` joins the points that share a track id into paths, for ship (AIS), vehicle or animal positions: rows are grouped by id, each track is ordered by time, and a track breaks where consecutive points are more than `max_gap` apart in time or `max_jump` apart in distance (metres for map coordinates), so a ship that goes dark is not drawn across the map.

```python
from datashader_rs import Tracks

tracks = Tracks(df.lon, df.lat, df.mmsi, df.time, max_gap=pd.Timedelta("30min"), max_jump=50_000, coordinates="lnglat")
density = tracks.aggregate(x_range, y_range, 1200, 800, "count_tracks")  # ships per pixel
picked = tracks.select_polygon(lasso, coordinates="lnglat")  # every ship with a segment in the lasso
picked.ids, picked.rows  # their track ids, and all of their rows as a Selection
highlight = tracks.aggregate(x_range, y_range, 1200, 800, "count", tracks=picked)
tracks.summaries()  # id, points, parts, start, end and length (metres on the ground) per track
```

Ids can be integers, strings or a categorical; times datetimes, integers or floats. The rows need not be grouped or sorted, but when they are (as in a Parquet file written per track) nothing is reordered and the index holds only track and part offsets; otherwise it adds 4 bytes per row. `aggregate` takes `count`, `sum`, `min`, `max`, `mean` (a segment takes the value of its first point, as in datashader's `Canvas.line`) and `count_tracks`, and `count_cat` counts segments per category. `select_box`, `select_polygon`, `select_radius`, `select_rows` (a predicate or mask widened to whole tracks) and `select_ids` return a `TrackSelection`; `nearest` finds the track under the pointer. [docs/notes/tracks.md](https://github.com/philippjfr/datashader-rs/blob/main/docs/notes/tracks.md) covers the design and memory use.

## Points in polygons

`zonal` reduces points to one value per polygon, for a choropleth straight from raw points: the `count`, `sum`, `mean`, `min` or `max` of a column, or `count_cat` per category, for thousands of polygons in one pass over the points.

```python
import datashader_rs as rs

counts = rs.zonal(pings, counties, coordinates="lnglat")  # one count per county, in county order
mean = rs.zonal(
    pings, counties, "mean", "speed", coordinates="lnglat", time="time", time_window=("2026-06-01", "2026-06-08")
)
frame = rs.zonal_frame(pings, counties, "count")  # the GeoDataFrame with a "count" column

zones = rs.Zones(counties)  # build once, aggregate many times
zones.aggregate(x, y, "sum", values, coordinates="mercator", selection=lasso)
zones.locate(x, y)  # each point's first county, or -1
```

Polygons are GeoArrow arrays, spatialpandas arrays, shapely geometries, a GeoPandas `GeoSeries` or `GeoDataFrame`, or `(coords, offsets)` buffers; points a pandas DataFrame, a PyArrow table or a dict of arrays, or x and y arrays for `Zones.aggregate`. The result is aligned with the polygons: uint64 counts, float64 values with NaN for a polygon without points, and `(polygons, categories)` for `count_cat`. Holes and multipolygons count by the even-odd rule, overlapping polygons each count a point in their overlap, and a point exactly on an edge belongs to the polygon on its right or above it, so neighbouring polygons never both count it.

`coordinates` says what the points are and `polygon_coordinates` (or `Zones(..., coordinates=)`) what the polygons are: `"cartesian"`, `"lnglat"` or `"mercator"`. A GeoPandas object in EPSG:4326 or EPSG:3857 says it itself. Points in Web Mercator metres are located in polygons given in degrees by their longitude and latitude. `selection` (a `Selection` or bool mask) and `time_window` over a `time` column limit the points.

The polygon ids are rasterized once (`Zones`), so most points are placed with one lookup and only points near a boundary are tested exactly: 1e6 points go into 3,000 county-sized polygons in about 5 ms on 12 cores, against about 800 ms for a GeoPandas `sjoin` and group-by. `AggregationService.add_zones(name, polygons)` lets a browser ask for the values of the current time window and selection with a `{"zones": name, ...}` request (`zonal`, or `handle_zonal` for a wire frame of one column per polygon). See [docs/notes/zonal.md](https://github.com/philippjfr/datashader-rs/blob/main/docs/notes/zonal.md).

## 1D downsampling and HoloViews `downsample1d`

`lttb`, `minmax`, `m4`, `minmax_lttb` and `downsample` downsample ascending 1D series (`x` may be `None` for implicit `0..n`, or float32, float64, integer or datetime64/timedelta64) and return `int64` row indices, so every other column follows the selection:

```python
import datashader_rs as dsr
import datashader_rs.holoviews as dshv

idx = dsr.minmax_lttb(x, y, 1000, x_range=(t0, t1), parallel=True)

dshv.register()  # routes holoviews.operation.downsample.downsample1d to Rust
```

When `x_range` is set, raw calls validate the full `x` array and binary search selects the visible window (plus one neighbour on each side by default); use `PreparedX(x)` to convert, shift (for 64-bit integer and datetime axes) and validate once across repeated pan/zoom calls. Passthrough (`n_out >= len`) returns every index in the selected window verbatim; when downsampling, leading and trailing NaNs are dropped, all-NaN input returns empty indices, interior NaN gaps each keep their first NaN index with the remaining budget split proportionally across runs, and when the runs do not all fit as lines, single-sample runs are dropped first and evenly spaced runs are kept at two points each so the line still draws. `lttb` matches HoloViews' NumPy `_lttb` index for index for float32 and float64 inputs (float32 uses float32 arithmetic, like NumPy); `minmax`, `m4` and `minmax_lttb` match tsdownsample 0.1.5.1 (including epoch-scale `x`) apart from two boundary rules: the last bin always runs to the end of the window, where tsdownsample's float rounding can drop trailing rows, and implicit-x `m4` emits each index once. Unsorted `x` raises `ValueError`. `datashader_rs.holoviews.register()` (and `accelerated()` / `unregister()`) patches HoloViews' `downsample1d` in place for `lttb`, `minmax`, `m4` and `minmax-lttb`, falling back to HoloViews' own implementations for unsupported inputs.

## Arrow IPC

`read_ipc(source)` reads an Arrow IPC stream or file (bytes, any buffer, or a path, which is memory-mapped) without pyarrow. Columns are numpy arrays that view the input when they are one record batch without nulls, so float32 coordinates go into `points_aggregate` with no copy at all:

```python
table = datashader_rs.read_ipc("cells.arrows")
agg = datashader_rs.points_count_cat(
    table["umap_x"],
    table["umap_y"],
    table.codes("cell_type"),
    len(table.categories("cell_type")),
    (-12, 12),
    (-12, 12),
    800,
    600,
)
```

Dictionary-encoded string columns read as int32 codes with `table.categories(name)` for the strings; nulls become NaN in float columns and -1 in codes. Other column types are listed in `table.names` but raise `TypeError` when read, and compressed IPC is not supported.

## Datasets larger than memory

`write_parquet` sorts points along a Hilbert curve and writes them to Parquet in row groups that each cover a compact patch of the plane, with each point's input row in a `row` column. `AggregationService.from_parquet` serves such a file: every request reads only the row groups whose bounds meet the view, from a memory map, and views wider than `memory_budget` are aggregated a batch of row groups at a time, so the file can be larger than RAM:

```python
datashader_rs.write_parquet("census.parquet", x, y, {"race": race})  # race: a pandas Categorical
svc = datashader_rs.AggregationService.from_parquet("census.parquet", origin="min")
payload = svc.handle(
    {
        "x_range": [x0, x1],
        "y_range": [y0, y1],
        "width": 1200,
        "height": 800,
        "reduction": "count_cat",
        "column": "race",
    }
)
```

The aggregates equal those of an `AggregationService` over the same points in memory; selections and hovers answer with input rows. The files are uncompressed Parquet that pyarrow, DuckDB or polars read too. `read_parquet` opens one as a `ParquetPoints` for reading columns or row groups directly. datashader-bokeh's `ViewportHybrid` and `DatashaderPointPlot(source=...)` take these files as well.

## GeoArrow and GeoParquet

`from_arrow` reads a geometry column from pyarrow, anything with the Arrow PyCapsule interface, or a GeoPandas `GeoSeries` or `GeoDataFrame`; `read_ipc(...).geometry()` reads one from Arrow IPC without pyarrow; `read_geoparquet` memory-maps a GeoParquet file. Native GeoArrow encodings (points, lines, polygons and their multi forms) are viewed in place, and WKB is decoded once. The result is a `Geometry` that aggregates as points, lines or polygons by its type:

```python
geom = datashader_rs.from_arrow(gdf)  # a GeoDataFrame in EPSG:4326
agg = geom.aggregate(x_range=(-1e6, 3e6), y_range=(4e6, 8e6), width=800, height=600)
```

A CRS of longitude and latitude (EPSG:4326, OGC:CRS84) is projected to Web Mercator metres once, EPSG:3857 is used as it is, and no CRS is cartesian; other CRSs raise a `ValueError` naming them, so reproject first (GeoPandas `to_crs`). `AggregationService.from_parquet` serves a GeoParquet file by its geometry type, reading only the row groups a view meets by their bbox covering or coordinate statistics: points with every reduction, tiles and selections, and multipoints, lines and polygons with the numeric and categorical reductions. `write_geoparquet(path, geometry, columns)` writes GeoParquet laid out to be read in place and pruned well, which GeoPandas reads back. See [docs/notes/geoarrow.md](../../docs/notes/geoarrow.md).

## Selections

`SpatialIndex(x, y)` answers box, polygon (lasso), radius and nearest-neighbour queries, `select(values, op, *args)` tests one column (`gt`, `ge`, `lt`, `le`, `between`, `isnan`, `notnan`, `in`), and both return or build a `Selection` bitmask. `query(expr, columns, index=None)` combines them in one expression, the same dicts datashader-js's `Points.query` takes:

```python
sel = datashader_rs.query(
    {"and": [{"polygon": lasso}, {"where": "GENE", "op": "gt", "args": [2.0]}]},
    columns,  # a dict or DataFrame of numeric columns
    index=datashader_rs.SpatialIndex(x, y),
)
```

Parts are `{"where": column, "op": op, "args": [...]}`, `{"box": [x0, x1, y0, y1]}`, `{"radius": [cx, cy, r]}`, `{"radiusMeters": [lon, lat, meters]}`, `{"polygon": coords}`, `{"geometry": shape}`, `{"rows": selection}`, `{"and": [...]}`, `{"or": [...]}` and `{"not": expr}`. The spatial parts of an `and` run first and its predicates then only test the 64-row blocks they left non-empty, which pays off when rows are stored in spatial order (`RowOrder`).

### Geographic shapes

`SpatialIndex.select_polygon` (and the `polygon` and `geometry` query parts) also takes a GeoJSON `Polygon`, `MultiPolygon`, `Feature` or `FeatureCollection` as a dict or string, WKT text, WKB `bytes` or `bytearray` (either byte order, ISO or EWKB, Z and M ordinates ignored) or any object with a `.wkb` attribute such as a shapely geometry, without importing shapely. Every ring is filled with the even-odd rule, so holes and multipolygons such as admin boundaries select what they cover. A point on an edge follows the lasso's half-open rule: it is selected when the filled area lies to its right (or, on a horizontal edge, above it), so neighbouring polygons never both claim it; `strict=True` leaves out every point on an edge, as `shapely.contains_xy` does.

`select_radius_meters(lon, lat, meters)` selects the points within a great-circle distance of a center given in degrees, on a sphere of the mean Earth radius (6,371,008.8 m), across the antimeridian and over the poles. Points stored as Web Mercator x/y in metres take `coordinates="mercator"`: the radius is still measured on the sphere, not as a circle in Mercator units, which would stretch by `1 / cos(lat)`. In `query` the same is `{"radiusMeters": [lon, lat, meters], "coordinates": "mercator"}`.

```python
idx = datashader_rs.SpatialIndex(lon, lat)
in_city = idx.select_polygon(boundary)  # GeoJSON, WKB or a shapely (Multi)Polygon
near_port = idx.select_radius_meters(4.40, 51.22, 25_000)
```

Points given with `coordinates="lnglat"` are stored as Web Mercator metres, and shapes sent to an `AggregationService` are in those metres, like aggregate ranges. Add `"range_coordinates": "lnglat"` to a box, polygon or GeoJSON shape to give it in degrees; it then selects the rows it would on the unprojected points. A `Circle` with `"units": "meters"` always takes its center in degrees and uses the service's metres. On an index over projected points, pass `select_polygon(shape, range_coordinates="lnglat")` and `select_radius_meters(..., coordinates="mercator")`.

```python
svc = datashader_rs.AggregationService(lon, lat, {"v": v}, coordinates="lnglat")
in_city = svc.select({**boundary_feature, "range_coordinates": "lnglat"})
near_port = svc.select({"type": "Circle", "coordinates": [4.40, 51.22], "radius": 25_000, "units": "meters"})
```

## Time windows

Timestamps are kept as int64 counts of `s`, `ms`, `us` or `ns` since the epoch. `datashader_rs.time.to_epoch` takes numpy `datetime64` (viewed without a copy), pandas datetime columns (tz-aware ones as UTC) and Arrow timestamp and date columns, and `time_window` selects the rows of a half-open window `[start, end)` as a `Selection`:

```python
from datashader_rs import AggregationService, points_aggregate, time_window
from datashader_rs.time import TimeColumn

rows = time_window(df["t"], "2024-03-01", "2024-03-04")  # datetimes, strings or counts of the unit
grid = points_aggregate(x, y, (0, 1), (0, 1), 800, 600, "count", selection=rows)

times = TimeColumn(df["t"])  # checks once whether it is sorted
rows = times.between(start, end) | times.before(cutoff)  # also after(start)

service = AggregationService(x, y, time=df["t"])
service.aggregate(
    {
        "x_range": (0, 1),
        "y_range": (0, 1),
        "width": 800,
        "height": 600,
        "agg": "count",
        "time_window": [1709251200000, 1709510400000],
    }
)  # ms, or "time_unit"
```

Bounds are rounded up to the column's unit with exact integer arithmetic, so `after(a)` and `before(b)` together equal `between(a, b)` and the selection is the same on every backend; NaT is in no window. A sorted column is windowed by binary search. `gpu.Points(x, y, times=df["t"])` keeps the times on the GPU and `aggregate(..., time_window=(start, end))` filters there. See [docs/notes/time-windows.md](https://github.com/philippjfr/datashader-rs/blob/main/docs/notes/time-windows.md).

## Map tiles

`datashader_rs.tiles.TileService` renders XYZ tiles of an `AggregationService` over Web Mercator points, as PNG or as aggregates in the wire format for a browser to shade, and keeps them in an LRU cache keyed by the tile, the aggregation, the time window and the colormap:

```python
from datashader_rs import AggregationService
from datashader_rs.tiles import TileService

service = AggregationService(lon, lat, {"type": kinds}, coordinates="lnglat", time=t)
tiles = TileService(service, reduction="count", how="eq_hist", cmap="fire")
png = tiles.png(12, 2102, 1346)
extra_patterns = [tiles.handler("/tiles")]  # /tiles/{z}/{x}/{y}.png for Bokeh or Panel
```

Every tile of a zoom level shades with the same span and equalized histogram (`tiles.normalization`, computed once per level, aggregation and time window), so tiles join without seams. `AggregationService.handle` also answers `{"tile": [z, x, y], "tile_size": 256}` requests and `AggregationService.normalization` the normalization of a level, which is what datashader-bokeh's and datashader-js's tile modes ask for. See [docs/notes/basemap-alignment.md](https://github.com/philippjfr/datashader-rs/blob/main/docs/notes/basemap-alignment.md).

## Shading and spreading

```python
from datashader.colors import viridis
from datashader_rs import tf

img = tf.shade(counts, cmap=viridis, how="eq_hist")  # (height, width) uint32 RGBA
img = tf.dynspread(img, threshold=0.5, max_px=3, image=True)
img = tf.set_background(img, "black")
```

- `tf.shade`, `tf.spread`, `tf.dynspread` and `tf.set_background` follow `datashader.transfer_functions` and produce the same pixels for uint32, float32 and float64 aggregates (numpy arrays or the xarray aggregates of `ds.Canvas`), including 3D `(height, width, ncat)` count aggregates mixed with a `color_key`. Images are uint32 arrays of packed RGBA like `tf.shade(...).data`.
- `cmap` is a list of colours (names, `'#rrggbb'` or `(r, g, b)`) or a single colour for an alpha ramp; matplotlib colormaps are not supported.
- `spread` and `dynspread` need `image=True` for images, since both images and counts are uint32. `parallel=True` uses all cores in `shade`, `spread` and `dynspread`, with the same result.

## GPU

```python
import datashader_rs.gpu as dg

grid = dg.points_aggregate(x, y, (0, 1), (0, 1), 800, 600, "mean", values=v)

pts = dg.Points(x, y, values=v)  # upload once
grid = pts.aggregate((0.2, 0.4), (0.1, 0.3), 800, 600, "count")  # any view, any canvas
```

`datashader_rs.gpu` runs on [wgpu](https://wgpu.rs) (Vulkan on Linux, Metal on macOS, DX12 or Vulkan on Windows) with the same WGSL kernels as datashader-js's WebGPU backend in the browser. `dg.is_available()` tells whether an adapter can be opened and `dg.device_info()` which one was picked; `VK_ICD_FILENAMES` selects a Vulkan driver, such as lavapipe for software rendering.

- `Points(x, y, values=None, codes=None)` keeps the data on the GPU; `.aggregate(x_range, y_range, width, height, reduction)` and `.count_cat(ncat, x_range, y_range, width, height)` return the same arrays as `points_aggregate` and `points_count_cat`. `dg.points_aggregate` and `dg.points_count_cat` upload and aggregate in one call.
- Inputs are contiguous arrays, all float32 or all float64. Coordinates are mapped in float32 relative to the view, after shifting to the data's minimum in float64 (with each offset's float32 residual kept, so deep zooms far from that minimum stay precise). Values are stored as float32. A point within float32 rounding of a pixel edge can land in the neighbouring pixel; counts and `count_cat` are otherwise exact, and minima and maxima are the float32-rounded values.
- Sums and means accumulate in 96-bit fixed point, so they are deterministic and exact for values quantized to `max|value| / 2^62`.
- Requests larger than `dg.memory_limit()` (2 GiB by default) raise `ValueError` before allocating anything. `timings=True` returns `(grid, dict)` with upload, aggregate, readback and kernel seconds.

`datashader_rs.metal`, the earlier Metal-only backend, has been removed: on macOS `datashader_rs.gpu` runs on Metal, and importing `datashader_rs.metal` raises an `ImportError` that says so.

## License

BSD-3-Clause
