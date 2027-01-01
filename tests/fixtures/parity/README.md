# Parity fixtures

Datasets and the aggregates datashader computes for them, shared by every backend's tests.
`generate.py` writes them with datashader from conda-forge; `manifest.json` lists the
datasets, the cases (dataset, reduction, canvas size and ranges) and a sha256 for every file.

The CPU line cases live in `lines.json`, separate from the point manifest. Each case stores flattened coordinates (series first for axis 0, row first for axis 1), values, codes, optional offsets and the expected grids on a 6 by 5 canvas over [0, 6] by [0, 5]. JSON null represents NaN. Binary fractions let both coordinate precisions use the same reference. With spatialpandas installed the generator uses `LineAxis1Geometry` directly; otherwise it verifies the same paths as ragged rows. The xarray category reference uses the equivalent constant-x DataFrame.

`polygons.json` and `multipoints.json` hold geometry as GeoArrow-style buffers (interleaved vertices, then ring, polygon and multipolygon offsets for polygons, one level for multipoints, with null rows listed in `nulls` and stored empty), values, codes for three categories and the expected grid of every reduction on two canvases: 12 by 10 over [0, 12] by [0, 10], one data unit per pixel, and 17 by 13 over [-1.7, 13.1] by [-0.9, 11.3]. The polygons cover convex and concave shapes, holes, holes wound like their shell (in a counterclockwise and a clockwise shell and in one part of a multipolygon), a clockwise shell, a bowtie, an island in a hole, multipolygons with disjoint and overlapping parts, clipping at every side and corner, shapes outside the canvas, subpixel slivers and boxes, vertices on the upper bounds, empty and null geometries, and 200 random star polygons. The generator moves each polygon by a small random offset until no vertex lies within 1e-3 pixels of a pixel edge or centre and no edge crosses a row of pixel centres within 1e-3 pixels (scaled by the edge's slope) of a centre, so float32 coordinates and offsets give the same pixels. The expected grids are datashader's via GeoPandas, checked against datashader via spatialpandas on the same rings, after winding every shell counterclockwise and every hole clockwise by signed area: datashader fills a hole wound like its shell ([datashader#1580](https://github.com/holoviz/datashader/issues/1580)), which datashader-rs leaves empty, and datashader-rs fills every polygon as if oriented that way. The rows where that changes datashader's result are listed in `datashader_differs`; the generator checks that datashader fills them from GeoPandas and from an unoriented spatialpandas array. `pixel_centre_ties` holds the one deliberate exception to tie-free placement, kept out of the regular cases so a float32 GPU kernel need not match it: a triangle on a 4 by 4 canvas over [0, 4] by [0, 4] whose hypotenuse passes through pixel centres, wound clockwise and counterclockwise. Datashader counts such a centre only for an edge pointing up, so it gives the clockwise triangle 6 pixels and the counterclockwise one 10; `expected` is datashader on the oriented ring (10 both times) and `datashader` its count on the ring as given. `--check` recomputes the grids from the committed rows, since the random polygons go through libm and can differ in the last bits across platforms. Multipoints include vertices on every bound and outside them; a partly NaN multipoint is left out because the two datashader paths disagree on it (GeoPandas' spatial index drops it whole).

Each point case has two expected aggregates:

- `float64`: datashader on the float64 coordinates and ranges as given.
- `float32`: datashader on float32 offsets from the finite minimum of each coordinate, with
  the ranges shifted by the same origin and rounded to float32. The manifest records these
  shifted ranges.

They differ only for points placed one float64 ulp outside a range bound. No other point is
within 1e-3 pixels of an interior pixel edge, and values are multiples of 1/8 whose sums are
exact in float32, so every backend must match cell for cell. The one tolerance is a float32
mean, which may be one ulp from the rounded float64 mean.

The hand-placed `edge_values` dataset pins two rules every backend follows: a sum or mean
over a cell holding both +inf and -inf is NaN, and min/max rank -0.0 below 0.0, so the sign of
zero is compared for those two reductions. Both answers are independent of point order, which
the GPU backends need. Datashader's CPU path depends on order there (it restarts a NaN sum at
the next value and keeps the first of two zeros), so the cells are ordered for its answer to
agree, and the min and max cases cover different columns. The sign of a zero sum or mean is
not compared: the fixed-point GPU sum cannot produce -0.0.

Code -1 (missing) is skipped by `count_cat` on every backend, while datashader counts it in
the last category, so the expected `count_cat` aggregates leave those rows out.

`entropy` and `purity` have no datashader counterpart. Their expected aggregates come from
`mixing()` in `generate.py`, a numpy reduction of the expected `count_cat` aggregate: entropy
is `-sum(p ln p) / ln(ncat)` over the non-zero category shares `p` of a pixel (0 when
`ncat == 1`), purity is the largest share, and both are NaN for empty pixels. Backends match
them within 1e-12 in float64 and 2e-6 where the kernel computes in float32 (WebGPU, wgpu).
The JS CPU backend derives them from `count_cat`; the CUDA prototype has no mixing reductions.

| Backend | Test | Held to |
| --- | --- | --- |
| datashader-core, every strategy, serial and parallel | `crates/datashader-core/tests/parity_suite.rs` | float64 for f64 input, float32 for f32 offsets |
| PyO3 module (`datashader_rs`) | `python/datashader-rs/tests/test_parity_suite.py` | both views |
| Polygons and multipoints, core (f64 and browser f32 offsets, serial and parallel) and PyO3 (every geometry input) | `parity_suite.rs`, `python/datashader-rs/tests/test_geometry.py` | `polygons.json`, `multipoints.json` |
| CUDA prototype (`datashader_rs.cuda`, needs an NVIDIA GPU) | `test_parity_suite.py::test_cuda` | both views |
| Native wgpu host (Rust and `datashader_rs.gpu`) | `crates/datashader-wgpu/tests/parity_suite.rs`, `test_parity_suite.py` | float32, for float64 and float32 input |
| datashader-wasm in Node | `crates/datashader-wasm/tests/node/parity_suite.test.mjs` | float32 for dtype float32, float64 for dtype float64 |
| datashader.js CPU in Node | `js/datashader-js/tests/node/parity_suite.test.mjs` | float32 |
| datashader.js CPU, WASM and WebGPU in Chromium | `js/datashader-js/tests/test_parity_suite.py` | float32 |
| datashader-bokeh server vs client (WASM, JS CPU, WebGPU) | `python/datashader-bokeh/tests/test_parity.py` | cell-for-cell aggregate and pixel equality on WASM/JS CPU; WebGPU within `WEBGPU_EDGE_CELLS` / `WEBGPU_SHADE_LEVELS` |

## Longitude and latitude

`geo/manifest.json` has the layout of `manifest.json` (file paths relative to this directory), with `x` and `y` in degrees. Three datasets span the globe: uniform points (some beyond 85.0511 degrees of latitude, and the two poles), a city cluster around Berlin and a street cluster around Midtown Manhattan with a core a few metres wide. Each is viewed over the slippy tiles holding its centre (zooms 0 and 3, 11 and 13, 18 and 20) and over a box given in degrees, on a 48 by 40 canvas with count, sum and mean. A case's `x_range` and `y_range` are in `range_coordinates` (`mercator` or `lnglat`) and `mercator` holds them in metres, latitudes clamped to the Web Mercator square. The one expectation, `float64`, is datashader on `datashader.utils.lnglat_to_meters` of the points over the metre ranges. Points within 1e-3 pixels of any pixel edge of any view, the range bounds included, are dropped. `float32_offset_cells_differ` counts the cells that float32 offsets from one origin per dataset (what cartesian uploads store) get wrong; the generator requires it to be positive for every city and street view, so the cases show the precision that map coordinates keep.

| Backend | Test |
| --- | --- |
| datashader-core, every strategy, serial and parallel | `parity_suite.rs::geo_matches_datashader_lnglat_to_meters` |
| Native wgpu host | `crates/datashader-wgpu/tests/parity_suite.rs` |
| PyO3 module, server, Parquet, `register(lnglat=...)` and `datashader_rs.gpu` | `python/datashader-rs/tests/test_geo.py` |
| datashader-wasm in Node | `crates/datashader-wasm/tests/node/parity_suite.test.mjs` |
| datashader.js CPU in Node | `js/datashader-js/tests/node/parity_suite.test.mjs` |
| datashader.js CPU, WASM, worker and WebGPU in Chromium | `js/datashader-js/tests/test_parity_suite.py::test_geo_parity_suite` |

`--part geo` limits the generator and `--check` to these cases.

## Time windows

`time/manifest.json` has the layout of `manifest.json` plus an int64 time column `t` per dataset, counted in the dataset's `time_unit`: `decades` (seconds from 1960 to 2100), `days_ms` (milliseconds over three days), `hours_us` (microseconds over six hours) and `nanos` (nanoseconds, past 2^53), 3000 points each with some NaT times. Every window of a case is `{start, end, unit}`, half-open, with decimal-string bounds (null for an open side) that may be in a coarser or finer unit than the column; the generator puts rows on each bound and one unit either side. `rows` is the number of rows inside, computed with Python integers by the rule of [docs/notes/time-windows.md](../../../docs/notes/time-windows.md), and the one expectation, `float64`, is datashader's count, sum, mean or count_cat on exactly those rows over two canvases.

| Backend | Test |
| --- | --- |
| datashader-core, scan and binary search, serial and parallel | `parity_suite.rs::time_windows_match_datashader_on_the_filtered_rows` |
| Native wgpu host (`Windower`) | `crates/datashader-wgpu/tests/parity_suite.rs` |
| PyO3 module, `AggregationService` and `datashader_rs.gpu` | `python/datashader-rs/tests/test_time.py` |
| datashader-wasm in Node | `crates/datashader-wasm/tests/node/parity_suite.test.mjs` |
| datashader.js wasm and worker in Node | `js/datashader-js/tests/node/time.test.mjs` |
| datashader.js WASM, worker and WebGPU in Chromium | `js/datashader-js/tests/test_parity_suite.py::test_time_parity_suite` |

`--part time` limits the generator and `--check` to these cases.

`parity.mjs` (Node and browser) and `parity.rs` (included with `#[path]`) load the committed
fixtures and compare results; `parity.py` generates the shared Bokeh parity datasets and
checks their pinned SHA-256 digests (and `parity.mjs` checks every manifest sha256).

To change the fixtures, edit `generate.py` and run it from the repository root. The polygon
and multipoint cases need GeoPandas, shapely (2 or later) and spatialpandas, which the pixi
environment does not install:

```sh
pixi run -e rust python -m pip install pyarrow spatialpandas geopandas 'shapely>=2'
pixi run -e rust python tests/fixtures/parity/generate.py
```

`generate.py --check` recomputes datashader's aggregates of the committed datasets and
compares them, and the manifest, with the committed files; `--part points` or
`--part geometry` limits either to one part. `test_parity_suite.py::test_fixtures_match_datashader`
checks the points part wherever datashader is installed, and
`test_geometry_fixtures_match_datashader` the geometry part, skipping without the geometry
libraries unless `DATASHADER_RS_TEST_GEOMETRY=1`, as on the Linux CI job. The datasets
themselves are not regenerated there, since numpy's normal sampler and libm can differ in the
last bits across platforms.
