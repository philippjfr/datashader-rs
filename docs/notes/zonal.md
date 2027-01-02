# Points in polygons (zonal aggregation)

Zonal aggregation reduces points to one value per polygon: the count, sum, mean, minimum or
maximum of a column, or counts per category, for thousands of polygons in one pass over the
points. It draws a choropleth straight from raw points (pings per county, say) and recomputes it
as a time window or a selection changes. This page covers the algorithm, the rule for points on
an edge, coordinates, where it runs and what it costs.

| package | API |
|---|---|
| datashader-core | `zonal::Zones`, `ZonalPoints`, `Zones::aggregate`, `count_cat`, `locate` |
| datashader_rs | `Zones`, `zonal`, `zonal_frame` (GeoPandas), `AggregationService.add_zones`, `zonal`, `handle_zonal` |
| datashader-wasm | `Zones`, `Points.zonal`, `Points.zonalSelected`, `Points.locateZones` |
| datashader-js | see its README (zonal API and the deck.gl `ZonalLayer`) |
| datashader-bokeh | see its README (choropleth renderer and the HoloViews route) |

## The algorithm

`Zones` is built once from N polygons (GeoArrow offsets over borrowed vertices; holes and
multipolygons included). Each polygon becomes the polygon the spatial indexes select with
(`index::Polygon`): its edges, bucketed into horizontal strips for the point test and into a
2D grid for testing rectangles. Then a raster of polygon ids covers the union of their
bounding boxes:

1. **Resolution.** Cells are 1/32 of the median polygon's size a side (the square root of its
   bounding box area), so a typical polygon spans about 32 x 32 cells and a few percent of its
   points fall in cells its boundary crosses. The raster holds at most 2^23 cells (32 MB) by
   default; `max_cells` changes that. Resolution changes the speed, never the result.
2. **Classification.** For each polygon, in parallel, its bounding box of cells is classified
   recursively: a block of cells is tested against the polygon (`Region::classify`), blocks
   fully inside or outside are settled whole, and blocks its boundary may cross are split until
   they are single cells. Each cell is widened by more than the rounding of the point-to-cell
   mapping (10^-6 of a cell plus 64 ulps of the coordinates) before it is tested, so a point
   never lands in a cell that was settled for the wrong side.
3. **Merge.** A cell that no polygon reaches holds a sentinel, a cell that exactly one polygon
   covers entirely holds its id, and every other cell (a boundary crosses it, or several
   polygons overlap it) holds an index into a list of `(polygon, partial)` entries in polygon
   order. On the 3,000-region benchmark below, 10% of the cells have a list.

Aggregating then costs, per point: the coordinate conversion (if any), one cell lookup, and for
points in list cells the exact test against each partial entry's polygon, which reads only the
edges in the point's strip. Workers take 65,536-row chunks and accumulate into per-worker
arrays of N counts (and sums, minima or maxima), merged at the end, so parallel sums can round
differently from a serial pass, as everywhere else in the crate. Accumulators are u64 counts
and f64 values; a count of the values skips NaN values, like `ds.count('v')`, and min and max
rank -0.0 below 0.0, like the point kernels.

The result is exact in the sense that it equals testing every point against every polygon with
`index::Polygon::contains` (the test `select_polygon` uses), whatever the resolution. The
parity tests run it at 1 cell, 50 cells and the default resolution against a shapely oracle.

## The edge rule

A polygon holds the points inside its rings by the even-odd rule. A point exactly on an edge
follows the half-open rule datashader uses for pixels, where a point on a bin boundary goes to
the next bin: it belongs to the polygon on its right (larger x), or, on a horizontal edge, to
the polygon above it (larger y). A point on a vertex is treated the same way, as if it were
moved right by an infinitesimal and up by an infinitesimal of the second order. So the unit
square holds `(0, 0)` and `(0, 0.5)` but not `(1, 0.5)`, `(0.5, 1)` or `(1, 1)`.

Consequences:

- Polygons that share an edge (the same two vertices in both) never both count a point on it,
  and polygons that tile the plane put every point on a shared vertex in exactly one of them.
  The crossing test is computed from the edge's endpoints in a fixed order, so both polygons
  see the same float result for the same edge.
- The rule needs the shared edges to be identical. If one polygon splits an edge that its
  neighbour has whole (a T-junction), a point on that edge is decided by two different float
  computations and may count in both or neither when it is within rounding of the edge.
- Overlapping polygons each count a point in their overlap. Overlapping parts of one
  multipolygon cancel out under even-odd, which valid geometry never has.
- A polygon with no rings (a missing or empty geometry) counts nothing; its sum, mean, min and
  max are NaN. Points with a NaN coordinate are in no polygon.

The shapely oracle in `tests/fixtures/zonal/generate.py` applies the rule as shapely's
`contains`, and for points on a boundary, `contains` of the point moved right by 10^-5 and up by
10^-10 (vertices on a grid of quarters keep every other feature further away than that).

## Coordinates

Polygons and points may be in different units. Each side is `cartesian`, `lnglat` or
`mercator`:

- Polygons in degrees, points in Web Mercator metres (as `coordinates="lnglat"` services,
  datashader-wasm and datashader-js store them): each point is converted back to longitude and
  latitude (`projection::lnglat`) and located in degrees, so it lands where its longitude and
  latitude would, and polygon edges are straight in degrees, as shapely and GeoPandas treat
  EPSG:4326 geometry. This is the rule `index::Geographic` selects with. The raster row comes
  from a table of the rows' northings (a bucket lookup and a short scan), so only points in
  boundary cells pay for the latitude's `atan` and `exp`; a point the rounding of the two
  conversions puts in the row next to its latitude's is within the cells' widening, so its
  zones do not change. Mercator points cost about 1.2x a count of points in degrees natively,
  1.4x in WASM.
- Polygons in metres, points in degrees: each point is projected.
- Anything else, including `cartesian` on either side, is used as it is.

In datashader_rs a GeoPandas frame in EPSG:4326 is read as `lnglat` and one in EPSG:3857 as
`mercator`.

## Time windows, selections and the spatial index

The rows to aggregate are a `Selection` (the time window of a `TimeColumn`, predicates, a lasso,
or all of them combined), tested per row, and optionally a subset of rows: ranges from a
Hilbert index's cover of a box, or row indices from the grid index. `AggregationService.zonal`
takes `time_window` and `predicates` like its other requests and, once its index is built,
reads only the rows in the polygons' extent when they are at most `index_share` of the rows.

## Backends

Native CPU (rayon) and WASM (single-threaded) run the same core code. There is no WebGPU or
native GPU kernel: the exact test needs float64 (WGSL has none, and float32 misplaces points up
to a metre or so from an edge at continental extents), the polygons' edge lists are ragged, and
a whole pass over 1e7 points on the CPU already takes tens of milliseconds, less than copying
the points to the GPU. A GPU version could look up the id raster as a texture and send the
points in boundary cells back to the CPU, if it is ever needed.

The server sends a zonal result as an ordinary v1 aggregate frame (see
[aggregate-wire-format.md](../aggregate-wire-format.md)) of height 1 with one column per
polygon, carrying the request's id.

## Limits

- At most 2^31 - 1 polygons. The raster spans the union of the polygons' bounding boxes, so a
  handful of tiny polygons far apart still gets cells sized by the median polygon, with most of
  the raster empty.
- A cell that many polygons overlap lists all of them, and each of its points is tested
  against the partial ones: heavily overlapping zones cost more per point.
- Polygons very different in size share one resolution: large ones are mostly interior cells
  (cheap), small ones cover few cells and their points are mostly tested (still exact).
- Counts are u64 in Rust and Python; the wire frame carries u32 and the service refuses a zone
  with more than 2^32 - 1 points. datashader-wasm returns float64, exact to 2^53.

## Measurements

`benchmarks/zonal.py` builds two synthetic region sets over a box the size of the contiguous
US in degrees: 3,000 Voronoi regions with boundaries densified to about 720 vertices each
(county-sized), and 50,000 smaller ones of about 74 vertices. Points are half clustered around
200 centres and half uniform, in longitude and latitude. Times are the best of 5 on an Apple
M5 Pro (12 cores), in ms.

3,000 county-sized regions (raster 2123 x 936, 9.8% mixed cells, 10 MB, built in 35 ms):

| points | count | count, 1 thread | mean | count_cat | 10% time window | Mercator points | sjoin |
|---|---|---|---|---|---|---|---|
| 1e6 | 4.6 | 36 | 4.8 | 4.8 | 0.8 | 5.5 | 791 |
| 1e7 | 28.6 | 288 | 31.4 | 30.7 | 4.7 | 34.5 | |

50,000 small regions (raster 4362 x 1922, 18.8% mixed cells, 50 MB, built in 123 ms):

| points | count | count, 1 thread | mean | count_cat | 10% time window | Mercator points | sjoin |
|---|---|---|---|---|---|---|---|
| 1e6 | 9.6 | 86 | 10.1 | 11.5 | 2.0 | 11.3 | 739 |
| 1e7 | 68.1 | 732 | 77.1 | 80.2 | 11.6 | 79.9 | |

The baseline is `geopandas.sjoin(points, regions, predicate="within")` and a group-by, which
agrees with the counts exactly at 1e6 (random points never land on an edge). 1e8 points were
not run on this machine, which keeps heavy runs at 1e7; `python benchmarks/zonal.py --n 1e8`
runs them where there is room (about 5 GB).

In datashader-wasm under Node (one thread, `crates/datashader-wasm/tests/node/bench_zonal.mjs`,
a grid of 3,000 cells of 720 vertices each, raster built in 320 ms) a count of 1e6 points
takes 9.0 ms and of 1e7 86 ms; mean and count_cat cost about the same. Points stored as Web
Mercator metres, as datashader-js uploads longitude and latitude, take 13 ms and 124 ms.
