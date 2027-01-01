# Longitude and latitude: Web Mercator projection and precision at deep zoom

Points can be given as longitude and latitude in degrees on every backend and aggregated in Web
Mercator metres (EPSG:3857), the coordinates of slippy-map tiles, deck.gl's `MapView` and
HoloViews' `Tiles`. This page covers the formula, the units of ranges, how precision is kept at
street level and the limits.

## Formula

```
x = lng * HALF_WORLD / 180
y = ln(tan((90 + lat) * pi / 360)) * HALF_WORLD / pi
HALF_WORLD = pi * 6378137 = 20037508.342789244
```

This is `datashader.utils.lnglat_to_meters` with its operations in the same order, computed in
float64. There are two implementations: `datashader_core::projection` (used by the PyO3 module,
the native GPU host and datashader-wasm) and `js/datashader-js/src/projection.js` (used by the
WebGPU and JS CPU backends and `DatashaderLayer`, which do not need WebAssembly). On macOS they
give the same bits as numpy for 1e5 random points; elsewhere `tan` and `ln` may round
differently, by up to 2 nanometres on Linux x86-64, which only matters for a point within that
distance of a pixel edge. The parity fixtures keep every point at least 1e-3 pixels from any edge, so all
backends must match datashader cell for cell.

Latitudes are not clamped, as in datashader: a point north of 85.0511 degrees lands north of the
Web Mercator square and outside any view of the map, +90 far north of it and -90 at negative
infinity. NaN and infinite coordinates are dropped like any other missing point.

## Where the projection runs

Once, when the points are ingested, never in a kernel. The y mapping is nonlinear, so a kernel
cannot bin degrees with a linear scale, and WGSL has only float32 `tan` and `log`: at a latitude
of 40 degrees float32 northing is off by about a metre, several pixels at zoom 20. A float64
pre-pass keeps every kernel linear and every backend on the same metres. It costs, for 1e7
points on an Apple M5 Pro:

| where | time |
|---|---:|
| datashader-core, 18 threads (`datashader_rs.lnglat_to_meters`) | 19 ms |
| numpy, `datashader.utils.lnglat_to_meters` | 110 ms |
| datashader-wasm in Node, `setX` and `setY` with `'lnglat'` (one thread) | 130 ms |
| the same with `'mercator'` (float64 copy, no projection) | 10 ms |
| datashader-js `projectLngLat` in Node | 132 ms |

For comparison, a count over 1e7 projected points on an 800x600 canvas takes 2.2 ms in
datashader-core with 18 threads and 12 ms in datashader-wasm.

## Units

`coordinates` says what the point columns hold:

- `'cartesian'` (the default): data units, stored as before (float32 offsets from the data
  minimum in the browser and on the GPU).
- `'mercator'`: Web Mercator metres, stored at full precision as below.
- `'lnglat'`: degrees, projected to metres on ingest, then as `'mercator'`.

Ranges are metres by default, and degrees with `range_coordinates='lnglat'` (Python and
requests to `AggregationService`), `rangeCoordinates: 'lnglat'` (datashader-js `Canvas`) or
`projectRanges('lnglat', ...)` (datashader-wasm). Range latitudes are clamped to +-85.0511 degrees
first, so `(-180, 180), (-90, 90)` is the whole square. Aggregates, their coordinates and the wire
header's ranges are always metres.

Entry points:

| Package | Points | Ranges in degrees |
|---|---|---|
| datashader-core | `Projection::WebMercator.project` | `Projection::WebMercator.ranges` |
| datashader-rs | `points_aggregate(..., coordinates="lnglat")`, `points_count_cat`, `server.aggregate`, `AggregationService(..., coordinates=)`, `read_parquet(..., coordinates=)`, `gpu.Points(..., coordinates=)`, `gpu.points_aggregate`, `gpu.points_count_cat`, `gpu.points_mixing`, `register(lnglat=("lon", "lat"))` | `range_coordinates="lnglat"`, or `"range_coordinates"` in a request |
| datashader-wasm | `new Points(n, undefined, hasValues, ncat, 'lnglat')` | `projectRanges` |
| datashader-js | `upload(..., {coordinates: 'lnglat'})`, `uploadArrow` | `new Canvas({rangeCoordinates: 'lnglat'})` |
| deck.gl | `DatashaderLayer` `coordinates: 'lnglat'` (the default) | the map's view |

`register(lnglat=("lon", "lat"))` projects that column pair of a pandas frame before datashader's
`Canvas.points` (or the Rust kernels behind it) sees it, so ranges and the aggregate's coordinates
are metres; other column pairs are untouched.

## Precision at deep zoom

A pixel of a 256-pixel tile is 0.6 m at zoom 18 and 0.15 m at zoom 20 (in Web Mercator metres;
less on the ground away from the equator). Coordinates reach 2e7 m, where the float32 spacing is
2 m, so metres must not be rounded to float32 on their own, and float32 offsets from one origin
per dataset (what `'cartesian'` uploads use) do not help a dataset that spans the globe: the
geo fixtures' city and street views differ from datashader in 11 to 717 cells that way. What
each backend does instead:

- datashader-core, the PyO3 module and the server: float64 throughout. A projected service
  takes no `origin`, since there is no float32 rule to match.
- datashader-wasm, the worker pool and the JS CPU backend: float64 columns, with the core's
  float64 pixel rule (WASM) or a float64 version of the JS loop.
- WebGPU and the native wgpu host: each coordinate is stored as a float32 offset plus the float32
  residual of that rounding (the hi/lo split of `aggregate.wgsl`'s `PRECISE` mode), always
  uploaded for map coordinates, with the view bounds split the same way. The distance to a
  bound is `(hi - bound_hi) + (lo - bound_lo)`, about 48 bits, so every point is in effect
  binned against its own origin: a 2e7 m coordinate keeps about 1e-7 m. Views that do not need
  the residuals (wider than about 4096 float32 spacings per pixel) skip reading them.

So the per-chunk or per-tile origin that float32 offsets would need is the hi part of each
point. I did not add a zoom-keyed origin for server frames because nothing on the server bins
map coordinates in float32.

`aggregate.wgsl` hides each of those differences from the optimizer (`opaque()`, as
`select.wgsl` already did): Metal compiles with fast math, which rewrote `(x - lo) + (r - lo_lo)`
as `(x + r) - (lo + lo_lo)` and dropped the residuals, so on the native host a point 0.12 m
outside a zoom-18 view was counted in its edge pixel. That affected deep zooms far from the
origin of cartesian data too.

### Quantized tiles

`quantize` packs coordinates into 16 bits per axis over the data extent: 611 m steps for a
dataset spanning the globe, refined to full precision rows below 8 steps per pixel.
`quantize_mercator(x, y, zoom)` (core and Python) packs projected points per occupied slippy-map
tile at `zoom` instead (rows from the north, like tile URLs), each tile a `Quantized` with its
own origin at the tile's south-west corner and a step of the tile size / 65534: 3.7 cm at zoom
14, enough for 8 steps per pixel up to about zoom 19 without refinement. Each tile is an
ordinary `Quantized`, so a client uploads the tiles in view with `uploadQuantized`.

## Limits

- Float32 degree columns lose street-level precision before any projection: a float32 longitude
  near 180 degrees has a spacing of 1.5 m. Pass float64 degrees for views past zoom 16 or so.
- Points beyond 85.0511 degrees of latitude are outside the map (as in datashader); clamp them
  first to see them on its edge.
- The projected columns are float64, 16 bytes per point in memory (twice the float32 offsets of
  `'cartesian'`), and the WebGPU residuals add 8 bytes per point to its 8. A WebGPU device whose
  limits cannot hold the residuals refuses a map upload rather than losing precision.
- Only Web Mercator. Other projections, and projecting lines and polygons, are left out.
- datashader-bokeh's renderer does not take `coordinates` yet; use `register(lnglat=...)` with
  HoloViews, or project with `lnglat_to_meters` first.

## Parity

`tests/fixtures/parity/geo` holds three datasets in degrees that span the globe (uniform, a city
cluster around Berlin, and a street cluster around Midtown Manhattan with a 4 m core), each
viewed over slippy tiles at zooms 0 and 3, 11 and 13, and 18 and 20 and over a box given in
degrees, on a 48x40 canvas with count, sum and mean. The oracle is datashader on
`lnglat_to_meters` of the points. datashader-core (every strategy, serial and parallel), the PyO3
module (`points_aggregate`, `points_count_cat`, `AggregationService`, `ParquetAggregationService`,
`register`, `gpu`), the native wgpu host, datashader-wasm in Node and datashader-js on the CPU in
Node and on CPU, WASM, worker and WebGPU in Chromium all match it cell for cell.
