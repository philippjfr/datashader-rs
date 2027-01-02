# datashader-core

[Datashader](https://datashader.org)'s 2D point aggregation in pure Rust. Points are binned onto a fixed canvas and reduced per pixel with `count`, `sum`, `mean`, `min`, `max` or a per-category count, giving the same grid as `ds.Canvas(...).points(df, 'x', 'y', agg)` with linear axes.

```rust
use datashader_core::{aggregate, Canvas, Options, Reduction};

let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 600, 400)?;
let grid = aggregate(Reduction::Mean, &x, &y, Some(&values), &canvas, &Options::parallel())?;
assert_eq!(grid.shape(), [400, 600]);
let means: &[f64] = grid.data.as_f64().unwrap(); // row-major, NaN where empty
```

- Inputs are `f32` or `f64` slices. Coordinates are mapped to pixels in `f64` exactly as datashader does (`int(v * scale + translate)`, inclusive bounds, the upper bound folded into the last bin), so counts, minima and maxima match datashader bit for bit.
- NaN or out-of-range coordinates are dropped and NaN values are skipped. `count` returns `u32` cells; the other reductions return `f64` with NaN for empty cells.
- `count_cat` counts per category from integer codes into a `(height, width, ncat)` grid, like `ds.by('cat', ds.count())`.

The `shade` and `spread` modules turn aggregates into images like datashader's `tf.shade` (linear, log, cbrt and eq_hist with colormaps or alpha ramps, and categorical colour mixing), `tf.spread`, `tf.dynspread` and `tf.set_background`, following numpy's arithmetic so the pixels match datashader's.

The `downsample` module provides 1D time-series downsampling (`lttb`, `minmax`, `m4`, `minmax_lttb`) over ascending `f32`/`f64` `x` (or implicit `0..n`) and `y`, with binary-search `x_range` slicing, NaN-gap preservation, `lttb` matching HoloViews' NumPy `_lttb` and the other three matching tsdownsample apart from two documented boundary rules, full-slice sortedness validation (`SortedSlice` to validate once across repeated zooms) and rayon parallelism for `minmax`, `m4` and `minmax_lttb`.

## Paths

Use `line::Lines` for non-antialiased paths on linear axes. For a path down a column, segment `i` to `i+1` takes its value from row `i`. A NaN in either coordinate breaks the path.

```rust
use datashader_core::{glyph, line::Lines, Canvas, Options, Reduction};

let canvas = Canvas::new((0., 3.), (0., 1.), 3, 1)?;
let lines = Lines::columns(&[0.25, 1.25, 2.25], &[0.5; 3], 3)?;
let grid = glyph::aggregate::<f64>(&lines, Reduction::Count, None, &canvas, &Options::parallel(), None)?;
assert_eq!(grid.data.as_u32().unwrap(), &[1, 1, 1]);
```

For one path per row, use `Lines::matrix(x, y, rows, cols)` with row-major slices. Either axis can be a single shared row. Use `Lines::ragged` for variable lengths or `Lines::interleaved` for xy pairs, with `Offsets::I32` or `Offsets::I64` counting vertices. All layouts accept one value or category code per input row and an optional row selection. `glyph::count_cat` returns the same categorical grid as for points.

## Polygons and point geometry

`polygon::Polygons` fills GeoArrow polygons (`Polygons::new`, ring and polygon offsets) or multipolygons (`Polygons::multi`, with a third level of offsets), and `multipoint::MultiPoints` bins point or multipoint geometry, both over a `geometry::Vertices` buffer of interleaved xy pairs or separate x and y. They go through `glyph::aggregate` and `glyph::count_cat` like paths, with one value or code per geometry.

```rust
use datashader_core::geometry::{Offsets, Vertices};
use datashader_core::{glyph, polygon::Polygons, Canvas, Options, Reduction};

let xy = [0.2, 0.2, 2.8, 0.2, 2.8, 1.8, 0.2, 1.8, 0.2, 0.2];
let polygons = Polygons::new(Vertices::interleaved(&xy)?, Offsets::I32(&[0, 5]), Offsets::I32(&[0, 1]))?;
let canvas = Canvas::new((0., 3.), (0., 2.), 3, 2)?;
let grid = glyph::aggregate::<f64>(&polygons, Reduction::Count, None, &canvas, &Options::parallel(), None)?;
assert_eq!(grid.data.as_u32().unwrap(), &[1, 1, 1, 1, 1, 1]);
```

The fill reproduces datashader's `Canvas.polygons` pixel for pixel on polygons whose shells wind counterclockwise and holes clockwise (by signed area, as spatialpandas orients them): pixel centres inside by the nonzero winding rule over all rings of one polygon, with every ring drawn as if oriented that way, so neither holes (which datashader fills when wound like their shell, [datashader#1580](https://github.com/holoviz/datashader/issues/1580)) nor pixel centres exactly on an edge depend on how the rings wind, multipolygon parts filled separately, edge coordinates rounded to `f32` as datashader stores them, and a polygon one pixel wide or high filling that row or column of its bounding box. Each scanline counts its edges once instead of testing every edge at every pixel.

## GeoArrow and GeoParquet

The `geoarrow` module reads GeoArrow geometry (points, lines, polygons and their multi forms, separate or interleaved coordinates, and WKB in either byte order) into a `GeometryColumn`: borrowed x and y (or interleaved) buffers, offsets innermost first and a validity mask, whose `glyph()` draws through `glyph::aggregate` and `glyph::count_cat` as points, lines or polygons by type. `arrow::Ipc::geometry` reads a column of Arrow IPC data (feature `arrow`) and `parquet::read_geometry` one of a GeoParquet file (feature `parquet`), viewing native single-batch or single-row-group buffers in place and decoding WKB once (`decode_wkb`). `GeoMetadata::parse` reads the file's `geo` metadata, and `crs_coordinates` resolves a CRS without proj: longitude and latitude (EPSG:4326, OGC:CRS84) and Web Mercator (EPSG:3857) are drawn, other CRSs are an error naming them.

## Longitude and latitude

`Projection::WebMercator` projects longitude and latitude to Web Mercator metres with datashader's `lnglat_to_meters` formula, in float64, once before aggregating; the kernels stay linear. `Projection::ranges` projects ranges given in degrees, clamping latitudes to the Web Mercator square.

```rust
use datashader_core::{aggregate, Canvas, Options, Projection, Reduction};

let p = Projection::WebMercator;
let (x, y) = p.project(&lng, &lat, true)?;
let (xr, yr) = p.ranges((-74.03, -73.93), (40.70, 40.80));
let grid = aggregate(Reduction::Count, &x, &y, None, &Canvas::new(xr, yr, 800, 600)?, &Options::parallel())?;
```

`quant::quantize_mercator` quantizes projected points per slippy-map tile, each with its own origin and step.


## Tracks

`tracks::Tracks` joins the points that share a track id (a ship's MMSI, a vehicle id) into paths: it groups the rows by id, orders each track by time and breaks it where consecutive points are more than `max_gap` apart in time or `max_jump` apart in distance. The index holds `u32` offsets over the borrowed columns, plus one `u32` per row only when the rows are not already grouped by id and in time order.

```rust
use datashader_core::index::Rect;
use datashader_core::tracks::{count_tracks, TrackIds, TrackOptions, TrackTimes, Tracks};
use datashader_core::{glyph, Canvas, Options, Reduction};

let options = TrackOptions { max_gap: Some(1800e9), max_jump: Some(50_000.0), parallel: true };
let tracks = Tracks::build(&x, &y, TrackIds::I64(&mmsi), Some(TrackTimes::I64(&time_ns)), &options)?;
let lines = tracks.lines(&x, &y)?;
let segments = glyph::aggregate::<f64>(&lines, Reduction::Count, None, &canvas, &Options::parallel(), None)?;
let ships = count_tracks(&lines, &canvas, &Options::parallel(), None)?;
let picked = tracks.select(&x, &y, &Rect::new(x0, y0, x1, y1), true)?;  // whole tracks
let highlight = glyph::aggregate::<f64>(&lines.only(&picked)?, Reduction::Count, None, &canvas, &Options::parallel(), None)?;
let rows = tracks.rows(&picked)?;
```

`TrackLines` is a glyph like `line::Lines`, so a track aggregates as datashader's `Canvas.line` over its ordered points with a NaN row at every break; `count_tracks` counts each track once per pixel. `select` takes a `Rect`, `Circle` or `Polygon` and returns every track with a segment in it as a selection over tracks, which `rows` widens to rows and `TrackLines::only` draws alone; `expand` turns a row selection (a predicate, say) into whole tracks. `nearest` and `summary` answer hover. See [docs/notes/tracks.md](https://github.com/philippjfr/datashader-rs/blob/main/docs/notes/tracks.md).

## Points in polygons

`zonal::Zones` reduces points to one value per polygon: the count, sum, mean, minimum or maximum of a column, or counts per category, for thousands of polygons in one pass. It rasterizes the polygon ids once, at a resolution chosen from the polygon sizes, so most points are placed by one cell lookup, and only points in cells that a boundary crosses are tested against the polygon, which keeps the result exact.

```rust
use datashader_core::geometry::{Offsets, Vertices};
use datashader_core::zonal::{ZonalPoints, ZonalValues, Zones};
use datashader_core::Reduction;

// GeoArrow polygons or multipolygons: interleaved vertices, then ring, polygon and zone offsets.
let zones = Zones::new(Vertices::interleaved(&xy)?, Offsets::I32(&rings), Offsets::I32(&polygons), Some(Offsets::I32(&multi)))?;
let points = ZonalPoints::new(&lon, &lat)?.parallel(true);
let ZonalValues::Count(per_county) = zones.aggregate(&points, Reduction::Count)? else { unreachable!() };
let mean = zones.aggregate(&points.values(&v)?.selection(&window)?, Reduction::Mean)?;
```

A point exactly on an edge belongs to the polygon on its right, or above a horizontal edge, as a point on a pixel boundary goes to the next pixel, so polygons sharing an edge never both count it; overlapping polygons each count it. `ZonalPoints` takes values, a `Selection` (a time window, predicates, a lasso), row ranges or indices from a spatial index, and the units of both sides (`units("lnglat", "mercator")` locates Web Mercator points in polygons given in degrees). `locate` gives the first polygon of each point. See [docs/notes/zonal.md](https://github.com/philippjfr/datashader-rs/blob/main/docs/notes/zonal.md) for the algorithm, the edge rule and measurements.

## Time windows

`selection::TimeColumn` wraps an int64 column of seconds, milliseconds, microseconds or nanoseconds since the epoch (`NAT`, `i64::MIN`, is a missing time) and selects the rows of a half-open `TimeWindow`:

```rust
use datashader_core::selection::{TimeColumn, TimeUnit, TimeWindow};

let col = TimeColumn::new(&times, TimeUnit::Millis);          // checks once whether it is sorted
let rows = col.select(&TimeWindow::between(t0, t1, TimeUnit::Seconds), true);
```

Bounds are rounded up to the column's unit in exact integer arithmetic, so `after(a)` and `before(b)` together equal `between(a, b)`. A sorted column is windowed by binary search. `TimeWindow::predicate` gives the window as a `Predicate` for a `Query`.

## Map tiles

The `tiles` module describes the Web Mercator pixel grid web maps draw on: level `g` has cells of `2 * HALF_WORLD / 2^(g + 8)` metres, so level `z` is XYZ zoom `z` at 256 pixels a tile. `grid_level` picks the level for a pixel size, `map_grid` widens a view outward to whole cells of it and `tile_grid` gives the canvas of one XYZ tile, optionally with a margin for spreading:

```rust
use datashader_core::{tiles, Reduction};

let grid = tiles::map_grid(x_range, y_range, 1024, 768)?;   // the view, snapped to the map's pixels
let tile = tiles::tile_grid(12, 2102, 1346, 256, 0)?;        // one whole tile of the same grid
let norm = tiles::normalization(&x, &y, None, Reduction::Count, grid.level, None, true)?;
```

A view and the tiles covering it bin every point into the same cell, so stitched tiles equal the view. `normalization` returns the span and equalized-histogram table of all non-empty cells of a level, which every tile of that level shades with so neighbouring tiles match. See [docs/notes/basemap-alignment.md](https://github.com/philippjfr/datashader-rs/blob/main/docs/notes/basemap-alignment.md).

## Features

- `parallel` (default) runs calls with `Options::parallel()` on rayon's thread pool. An automatic strategy picks between per-thread canvases and a tiled pass that bins points into stripes, based on canvas size, point count and how spread out the points are.
- `parquet` adds a dependency-free Parquet writer and reader (`parquet::Writer`, `parquet::read_layout`) for uncompressed files whose numeric values are 64-byte aligned, so a memory-mapped row group can be read in place, including native GeoArrow geometry columns (`FieldType::Geometry`, `parquet::read_geometry`).
- Without default features the crate has no dependencies and builds for `wasm32-unknown-unknown`.

The Python package [datashader-rs](https://pypi.org/project/datashader-rs/) wraps this crate for numpy arrays.

## License

BSD-3-Clause
