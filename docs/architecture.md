# Architecture

`datashader-rs` is a monorepo implementing Datashader's 2D point, line and polygon aggregation, regular-grid raster resampling, 1D time-series downsampling, shading, spreading, spatial indexing, selection, and cluster labeling for native Rust, Python, WebAssembly, and WebGPU browsers.

## Packages

Five packages are versioned and released independently:

| Package | Path | Registry | Role |
|---|---|---|---|
| `datashader-core` | `crates/datashader-core` | crates.io | Pure Rust CPU kernels (points, paths, polygons, regular-grid rasters, 1D downsampling), optional `parallel` (rayon), `wire`, `arrow`, and `parquet` features |
| `@holoviz/datashader-wasm` | `crates/datashader-wasm` | npm | `wasm-bindgen` wrapper over `datashader-core` (`publish = false` on crates.io) |
| `@holoviz/datashader-js` | `js/datashader-js` | npm | Browser/Node aggregation, 1D downsampling, shading, spreading, selection, and labeling (WebGPU, Worker/WASM, JS CPU); `@holoviz/datashader-js/deckgl` is a deck.gl layer (deck.gl as a peer dependency) |
| `datashader-rs` | `python/datashader-rs` | PyPI | PyO3 bindings to `datashader-core` (points, paths, polygons, `raster`, 1D downsampling) and `datashader-wgpu`, plus server/wire helpers and HoloViews `downsample1d` acceleration |
| `datashader-bokeh` | `python/datashader-bokeh` | PyPI | Bokeh extension (`DatashaderRenderer`, `DatashaderCurve`, `DatashaderLabels`, hybrid server/client viewport, HoloViews bridge) |

Internal workspace crates (`publish = false`):

- `crates/datashader-wgsl`: Single source of truth for the WGSL compute shaders (`aggregate`, `resolve`, `shade`, `mixing`, `spread`, `select`, `where`, `label`). Validated by `naga` in `cargo test` and exported to `js/datashader-js/src/wgsl.js` (sync enforced by `crates/datashader-wgsl/tests/validate.rs`).
- `crates/datashader-wgpu`: Native GPU host on `wgpu` (Vulkan, Metal, DX12) running the shared WGSL kernels. Exposed in Python as `datashader_rs.gpu`.
- `crates/datashader-cuda`: Opt-in, unpublished NVIDIA CUDA/NVRTC reference backend loaded dynamically via `cudarc` (used for parity and benchmarking, compiles without `nvcc`).

## Execution backends

| Backend | Runs on | Kernels | Host | Notes |
|---|---|---|---|---|
| Rust CPU | Native (Rust, Python) | `crates/datashader-core` | Rust / PyO3 | Multi-threaded via rayon; f64 and f32 coordinates for points, paths and polygons (f64 sums) and regular-grid raster resampling |
| Native GPU | Native (Vulkan, Metal, DX12) | `crates/datashader-wgsl` | `crates/datashader-wgpu` (`datashader_rs.gpu`) | Resident f32 points with residual offsets; 96-bit fixed-point sums |
| WebGPU | Browser | `crates/datashader-wgsl` (`wgsl.js`) | `js/datashader-js` | Primary browser backend; on-GPU shading, spreading, selection, labeling, device-loss recovery |
| Worker WASM | Browser | `crates/datashader-core` via `@holoviz/datashader-wasm` | `js/datashader-js/src/worker.js` | Sharded Web Worker pool with pairwise grid merge (no `SharedArrayBuffer` required); `'auto'` tries it after WebGPU |
| WASM CPU | Browser, Node, Pyodide | `crates/datashader-core` via `@holoviz/datashader-wasm` | `js/datashader-js/src/wasm_backend.js` | Single-threaded WASM fallback |
| JS CPU | Browser, Node | `js/datashader-js/src/datashader.js` | JavaScript | Frozen last-resort fallback for environments without WebGPU or WebAssembly |

## CPU glyphs

`glyph::Glyph::draw` takes a range of input rows and emits (row, cell) pairs. The reducer looks up the row's value or category and updates the same `Layout` accumulators used by the specialized point kernels. A scanline fill can emit consecutive cells with one row id. Shading, spreading and the aggregate wire format depend on the resulting grid, not the glyph.

For columns, each worker owns segments starting in its row range. It reads one vertex before the range to distinguish a join from a break and one after it to finish the last segment. For matrix and ragged inputs, a worker owns whole paths. Liang-Barsky clipping precedes integer pixel mapping. A clipped start contributes even at a join, and an unclipped segment contained in one pixel contributes once.

Polygons (`polygon.rs`) and point geometry (`multipoint.rs`) read GeoArrow-style offsets over borrowed vertices, and a worker owns whole geometries. A polygon fill scans each part's pixel bounding box one row at a time: it collects the edges spanning the row and, for each, the first pixel at which datashader's per-pixel test stops counting it, then emits the run of pixels whose nonzero winding number is nonzero. Each ring's edges count as if the shell wound counterclockwise and the holes clockwise (by signed area, computed while collecting the edges), so the fill, including datashader's direction-dependent rule for pixel centres exactly on an edge, does not depend on how the rings are wound (datashader's does, holoviz/datashader#1580), and polygons oriented that way, as spatialpandas orients them, fill as in datashader. That reproduces datashader's edge-by-pixel loop, including its float32 edge coordinates and tie rules, at a cost of the box plus the edges per row.

Zonal aggregation (`zonal.rs`) reduces points to one value per polygon rather than per pixel. It rasterizes polygon ids once at a resolution chosen from the polygon sizes, places most points with one lookup, and runs an exact point-in-polygon test only in cells that a boundary crosses ([notes/zonal.md](notes/zonal.md)).

Workers merge private grids using the point reductions. Parallel sums and means can round differently from a serial pass because each worker sums its own contributions first. A cell containing both infinities has a NaN sum and mean. Min and max order negative zero below positive zero.

## Specifications and cross-language verification

- [docs/aggregate-wire-format.md](aggregate-wire-format.md): Binary v1 wire format for sending server aggregates (`datashader_rs`) to the browser (`@holoviz/datashader-js`, `datashader-bokeh`).
- [docs/selection-format.md](selection-format.md): Cross-language bitmask and selection wire encoding.
- [docs/interactivity.md](interactivity.md): Hybrid server/client viewport, progressive previews, hover readback, and linked selections.
- [docs/benchmarks.md](benchmarks.md): Benchmark harness and target measurements.
- [docs/notes/geo-projection.md](notes/geo-projection.md): Longitude and latitude projected to Web Mercator at ingest, and how each backend keeps street-level precision.
- [docs/notes/time-windows.md](notes/time-windows.md): Timestamp columns, the half-open window rule every backend applies, and the exact int64 comparison on GPUs.
- [docs/notes/tracks.md](notes/tracks.md): Tracks built from points by id and time, drawn through the line kernels, and selected whole; memory at 1e7 to 1e8 points.
- [docs/notes/geoarrow.md](notes/geoarrow.md): GeoArrow columns and GeoParquet files as input, read in place or decoded once from WKB, CRS resolution without proj, and row-group pruning by bbox covering statistics.
- [docs/notes/zonal.md](notes/zonal.md): Points aggregated per polygon through a raster of polygon ids with exact boundary tests, the rule for points on shared edges, and measurements.
- [docs/notes/basemap-alignment.md](notes/basemap-alignment.md): The Web Mercator pixel grid frames snap to on a map, whole XYZ tiles, the one normalization every tile of a zoom level shades with, tile cache keys and pan and zoom latency.
- `tests/fixtures/`: Shared golden fixtures (`aggregate-wire`, `arrow`, `oklab`, `parity`, including longitude and latitude cases in `parity/geo`, tracks in `parity/tracks.json` and points in polygons in `zonal/zonal.json`) verified across Rust, Python, WASM, and JS test suites.

Historical design notes and experiment logs live in [docs/notes/](notes/), including the original [2026-11-29 bootstrap plan](notes/2026-11-29-bootstrap-plan.md) and the [2026-12-05 backend consolidation decision](notes/2026-12-05-backend-consolidation.md).
