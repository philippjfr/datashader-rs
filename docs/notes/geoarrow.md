# GeoArrow and GeoParquet input

Points, lines and polygons can come straight from GeoArrow columns and GeoParquet files,
without splitting coordinates into x and y by hand or reprojecting first. This note covers
what is read, when it is read in place, how the CRS is resolved, and how the server prunes
GeoParquet row groups.

## What is read

- Rust (datashader-core, `geoarrow` module): `Ipc::geometry` reads a GeoArrow column of
  Arrow IPC data (feature `arrow`), `parquet::read_geometry` a GeoParquet geometry column
  (feature `parquet`), and `GeoMetadata::parse` the file's `geo` metadata. Both return a
  `GeometryColumn`: x and y (or interleaved pairs), offsets innermost first, validity and
  coordinates, which draws through `glyph::aggregate` like the existing polygon, line and
  multipoint glyphs.
- Python (datashader-rs): `read_ipc(...).geometry()`, `from_arrow` (pyarrow arrays and
  tables, anything with the Arrow PyCapsule interface, GeoPandas `GeoSeries` and
  `GeoDataFrame`), `read_geoparquet` and `write_geoparquet`. `Geometry` holds the buffers and
  aggregates them (`aggregate`, `count_cat`, `mixing`).
- JavaScript (datashader-js): `ArrowTable#geometry`, `decodeWkb` and `crsCoordinates`;
  `uploadArrow` and `DatashaderLayer` take a GeoArrow point column (IPC bytes, an
  `ArrowTable` or an apache-arrow `Table`). The browser path is points only: the WebGPU and
  WASM canvases draw points, and lines and polygons are drawn on the server.

Encodings are `geoarrow.point`, `linestring`, `polygon`, `multipoint`, `multilinestring` and
`multipolygon` (separated `struct<x, y>` or interleaved `fixed_size_list<2>` coordinates,
int32 or int64 offsets) and `geoarrow.wkb` (binary or large binary). The extension name is
taken from the field metadata (`ARROW:extension:name`), so unregistered extension types work.
Z and M are dropped (interleaved xyz and xyzm are copied to xy).

## In place or decoded

A native column of one Arrow batch with float64 separated coordinates is a view on the input:
no copy is made, and the offsets are views too. Interleaved coordinates are viewed as pairs.
In one Parquet row group the x and y values are views when they are one aligned page without
nulls (as `write_geoparquet` writes them), and the offsets are decoded from the repetition and
definition levels. Several batches or row groups are concatenated once, with the offsets
rebased.

WKB is decoded once into the same layout, in parallel for point columns above 65536 rows.
Both byte orders are read per geometry, ISO type codes (1000/2000/3000 added for Z, M, ZM) and
EWKB flags (Z, M, SRID) are accepted. A column that mixes single and multi geometries of one
family (polygons and multipolygons, say) is promoted to the multi type; a column that mixes
families raises `ValueError: mixed geometry types`. An empty point is NaN in a point column
and no vertex in a multipoint; an empty linestring or polygon in a multi column is a multi
with no parts. A GeoParquet batch decodes as at least the type its `geometry_types` give, so
a row group of only nulls, or only the single type of a mixed column, has the type of the
rest of the file. Null rows are kept as rows with a false validity bit; their
offsets may span vertices (Arrow allows it), so aggregation leaves them out by selection.

## CRS

GeoParquet's `crs` (PROJJSON, missing means OGC:CRS84, null means unknown) and GeoArrow's
`crs` (PROJJSON as an object or a JSON string, `AUTHORITY:CODE`, a URN, WKT, or an SRID with
`crs_type` `"srid"`) resolve without proj, by the same rules in Rust and JavaScript (the
shared cases are `tests/fixtures/geoarrow/crs.json`):

| CRS | coordinates |
|---|---|
| EPSG:4326, OGC:CRS84, CRS:84, OGC:84 and their URNs | `lnglat`, projected to Web Mercator once at ingest |
| EPSG:3857, 900913, 3785, ESRI:102100, 102113 | `mercator` |
| none, null or an empty string | `cartesian` |
| anything else | `ValueError: unsupported CRS EPSG:27700: ...reproject the data first` |

The identifier is the PROJJSON `id` (or the first of `ids`), or the root's own `ID[...]` or
`AUTHORITY[...]` in WKT (identifiers nested in a base CRS, datum or unit do not count), or
else the CRS's name (`unsupported CRS Custom Lambert`). Bare digits are an EPSG code only
with `crs_type` `"srid"`.
There is no datum or axis-order check beyond the identifier, which is what readers without
proj generally do. `write_geoparquet` writes PROJJSON from pyproj when it is installed, and
the PROJJSON pyproj writes for OGC:CRS84, EPSG:4326 and EPSG:3857 otherwise.

## GeoParquet files

`read_geoparquet` memory-maps the file. Files whose geometry is uncompressed with PLAIN values
(as `write_geoparquet` writes them, or pyarrow with `compression="none",
use_dictionary=False`) are read without pyarrow: datashader-core's Parquet reader walks the
nested `list<list<struct<x, y>>>` columns' repetition and definition levels into GeoArrow
offsets (v1 and v2 data pages), and reads WKB as byte arrays. Other files (snappy or zstd,
dictionary pages) are read with pyarrow a row group at a time. Attribute columns the native
reader cannot read go through pyarrow too; strings become categories (the sorted distinct
values of the column).

`write_geoparquet` writes GeoParquet 1.1 with a native encoding, a `bbox` and
`geometry_types` in the metadata, the values 64-byte aligned as `write_parquet` does, and the
rows in Hilbert order of their first vertex, cut into row groups along the curve's quadtree
(see [parquet-past-ram.md](parquet-past-ram.md)). GeoPandas and pyarrow read it.

## Serving and pruning

`ParquetAggregationService` (and `AggregationService.from_parquet`, `read_parquet`) open a
GeoParquet path by its geometry type:

- points through `GeoParquetPoints`, which gives the geometry column to the existing points
  service as the columns `<geometry>.x` and `<geometry>.y`, so reductions, tiles and
  selections work as for a `write_parquet` file, and read the same row groups.
- multipoints, lines and polygons through `GeoParquetGlyphService`: count, sum, mean, min and
  max of a numeric column and count_cat, entropy and purity of a categorical one, a batch of
  row groups at a time within `memory_budget` (partial aggregates add up). Selections, hovers
  and previews of lines and polygons are not supported.

Each row group's bounds come from the bbox covering columns' statistics when the file has
them (GeoPandas `write_covering_bbox=True`), else from the statistics of the native x and y
leaves, else from the geometry, decoded once when the file is opened. Bounds of longitude and
latitude are projected to Web Mercator (both projections are monotone, so the projected
bounds bound the projected vertices). A view, tile or selection reads only the groups whose
bounds meet it; `groups_read` counts them, and the tests check that a view inside one group's
strip reads one group, as the x/y path does.

In datashader-bokeh, `hv.Points(...).opts(source=path)` serves GeoParquet points through the
hybrid (in Web Mercator metres, `GeoParquetPoints(projected=True)`, since the hybrid bins
float32 offsets from an origin), `hv.Path` and `hv.Polygons` take `source=` for lines and
polygons, and `datashader_bokeh.holoviews.from_geoparquet(path)` builds the element for the
file's geometry type.

## Benchmark

`benchmarks/geoparquet_load.py` writes 1e7 clustered points over Europe as `write_parquet`
x/y columns, `write_geoparquet` native points, GeoPandas WKB (snappy, with a bbox covering)
and geoarrow (snappy) and the WKB file rewritten uncompressed, then times opening each with
`AggregationService.from_parquet` in a fresh process, its first 800x600 count of the whole
extent, the same view panned by a tenth of its width and a zoomed view, against the
in-memory `AggregationService`.

On an Apple M5 Pro (18 cores), with the files in the page cache:

| source | engine | file MB | open s | first aggregate s | panned view s | zoomed view s | peak RSS MB |
|---|---|---:|---:|---:|---:|---:|---:|
| xy (write_parquet) | native | 280 | 0.008 | 0.032 | 0.021 | 0.001 | 451 |
| GeoParquet native (write_geoparquet) | native | 240 | 0.006 | 0.066 | 0.057 | 0.002 | 650 |
| GeoParquet WKB (GeoPandas, snappy) | pyarrow | 680 | 0.037 | 0.215 | 0.181 | 0.006 | 1177 |
| GeoParquet geoarrow (GeoPandas, snappy) | pyarrow | 299 | 0.037 | 0.050 | 0.032 | 0.002 | 630 |
| GeoParquet WKB (uncompressed) | native | 650 | 0.035 | 0.108 | 0.092 | 0.003 | 1006 |
| x/y in memory (AggregationService) | - | - | 0.011 | 0.002 | - | - | 438 |

Opening a file reads its footer and, for GeoParquet, the smallest row group's geometry to
confirm the encoding is readable (WKB files whose metadata lists no `geometry_types` read
every group once to find the type); bounds come from statistics in every file here. Every
aggregate decodes the row groups it reads again: a decoded batch is kept only until its other
coordinate has been read, not between requests. Native GeoParquet points go through the
geometry reader, which decodes the definition levels of each row group and gathers x and y
into new arrays before projecting them, about 30 ms more than the x/y path's plain columns
per read of the whole file. GeoPandas' WKB costs most, about 0.2 s per whole-file read for
pyarrow's snappy decode and the WKB decode of 1e7 points (0.1 s uncompressed, read without
pyarrow), and its peak memory holds the decoded blobs and the projected coordinates. A zoomed
view of 100 km reads a few row groups in 1 to 6 ms for every source. All six give identical
counts.

## Not covered

- Lines and polygons in the browser (WebGPU and WASM draw points); `uploadArrow` throws for
  them with the same message as Python.
- Reprojection beyond longitude and latitude to Web Mercator (no proj dependency).
- Selection, hover and tile normalization of GeoParquet lines and polygons on the server.
- Time windows on GeoParquet sources (`ParquetAggregationService` has none yet).
