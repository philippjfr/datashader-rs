# datashader-wasm: build, size and speed notes (2026-11-29)

Measured on an M-series Mac, Node 26.13 from pixi, rustc 1.94, wasm-bindgen 0.2.130, wasm-pack 0.15.0 (it downloads binaryen's wasm-opt and runs it at its default `-O`).

## Build target

One `wasm-pack build --target web` build. The alternatives:

- `--target bundler` emits `import * as wasm from './x_bg.wasm'`, i.e. the ESM integration proposal. It needs webpack's `asyncWebAssembly` or a Vite plugin and does not load in plain browser ESM or Node, so it would have to ship alongside a second build.
- `--target web` uses `new URL('x_bg.wasm', import.meta.url)` plus `fetch`, which works in browsers as is and in Vite, webpack 5 and Parcel, and its `init({ module_or_path })` / `initSync({ module })` accept bytes or a compiled module wherever the loader can't resolve the URL (Node, workers with custom loading).
- Bundlers that don't rewrite `import.meta.url` asset references (Bokeh's `bokeh build` compiler bundles its own module format, and `file_html` output must be self-contained anyway) get the `datashader-wasm/inline` entry. The postbuild script (`scripts/postbuild.mjs`) generates it from the same glue with the `new URL(...)` replaced by an embedded base64 copy of the `.wasm`. 138 KB raw / 49 KB gzipped against 24 KB glue plus 85 KB wasm for the main entry, so only consumers who need it pay for it.

## Size

`.wasm` bytes after wasm-bindgen, by Cargo opt-level (`lto = "fat"`, `codegen-units = 1` in all) and wasm-opt level. gzip is `gzip -9`. Measured before the float-formatting change below, so the absolute numbers are higher than the shipped build:

| opt-level | no wasm-opt | -O3 | -Os | -Oz |
|---|---|---|---|---|
| 3 | 136.4 KB / 47.1 gz | 106.9 / 39.5 | 106.9 / 39.6 | 106.5 / 39.5 |
| "s" | 158.3 / 52.1 | 113.2 / 41.3 | 112.8 / 41.3 | 112.5 / 41.4 |
| "z" | 173.7 / 55.9 | 116.2 / 41.2 | 115.8 / 41.3 | 114.9 / 41.5 |

opt-level 3 is the smallest once wasm-opt has run (the size levels stop inlining the generic kernels, leaving more call overhead and duplicated glue), and it is the fastest: at 1e6 points `"z"` + `-Oz` is 3 to 4x slower for sum, mean, max and count_cat (7 to 9 ms vs 2 ms), `"s"` is up to 40% slower. So the build uses the workspace `release` profile as is and wasm-pack's default wasm-opt pass.

`panic = "abort"` changes nothing: wasm32-unknown-unknown already aborts. There is no panic hook (`console_error_panic_hook` would add the formatting code removed below); every input error is a `Result` that becomes a JS `Error`, so a panic would mean a bug.

The largest single win was keeping Rust's float formatting out of the binary: datashader-core's `Error` `Display` and `{:.0}`/`{v}` in messages pulled in the `f64` formatter. Error messages now format numbers through JavaScript (`Number.prototype.toString`) and map core errors by variant. 106.9 KB -> 85.2 KB raw, 39.5 KB -> 30.2 KB gzipped.

Shipped: **85,245 bytes raw, 30,172 bytes gzipped** (`datashader_wasm_bg.wasm`), JS glue 23.9 KB.

## Speed: resident aggregation vs datashader.js's CPU loop

`pixi run -e wasm bench-wasm` (`tests/node/bench.mjs`): float32 points as offsets from the data minimum (the same storage as datashader.js), five Gaussian clusters, 800x600 canvas, median of 5 calls after a warm-up. "js cpu" is `Canvas.points` on a datashader.js `upload(..., {backend: 'cpu'})`, imported from `js/datashader-js/src/datashader.js` (it loads in Node without WebGPU). "upload" is creating the resident points from float64 arrays.

| points | agg | wasm ms | js cpu ms | js / wasm |
|---|---|---|---|---|
| 1e5 | upload | 2.0 | 1.8 | 0.88 |
| 1e5 | count | 0.6 | 0.6 | 1.04 |
| 1e5 | sum | 0.5 | 2.0 | 4.47 |
| 1e5 | mean | 0.8 | 1.8 | 2.18 |
| 1e5 | max | 0.4 | 2.9 | 6.45 |
| 1e5 | count_cat | 1.1 | 1.3 | 1.14 |
| 1e6 | upload | 5.8 | 5.5 | 0.96 |
| 1e6 | count | 1.6 | 2.8 | 1.75 |
| 1e6 | sum | 2.0 | 6.2 | 3.17 |
| 1e6 | mean | 2.4 | 5.8 | 2.42 |
| 1e6 | max | 2.2 | 5.6 | 2.53 |
| 1e6 | count_cat | 2.4 | 3.5 | 1.47 |
| 5e6 | upload | 47.7 | 66.5 | 1.39 |
| 5e6 | count | 7.6 | 13.7 | 1.82 |
| 5e6 | sum | 8.3 | 25.5 | 3.07 |
| 5e6 | mean | 9.0 | 26.2 | 2.91 |
| 5e6 | max | 9.2 | 24.7 | 2.69 |
| 5e6 | count_cat | 7.9 | 17.1 | 2.16 |

Aggregation in WASM is 1.5 to 3x faster from 1e6 points on and never slower; at 1e5 count and count_cat are a tie, and upload costs about the same. At small point counts both are dominated by per-cell work (allocating, finishing and copying out 480k cells). Since WASM is never slower, `auto` can prefer it over the JS loop whenever it has loaded. Single-threaded, no SIMD; both are follow-ups.

## Pixel mapping and datashader.js parity

datashader-core maps in float64. For float32 points the range bounds are subtracted from the origin in float64 and then rounded to float32, exactly as datashader.js does, so range inclusion is identical to the JS CPU and WebGPU backends. Without the rounding, a point exactly on the upper bound could round past the float64 bound and be dropped, which the corner points in the parity data would hit. Bins then come from core's float64 `v * scale + translate` where datashader.js computes `floor(f32(f32(v - lo) * scale))`, so a point within float32 rounding of an interior pixel edge can land one pixel apart from the JS backends. The parity suite's random data has none, and WASM and the JS CPU backend agree cell for cell on all 57 float32 cases.

Against datashader (conda-forge) the suite checks float64 points bit for bit (count, count_cat, min, max) and sum/mean to 1e-12, and float32 points against datashader run on the same float32 offsets and rounded bounds. Cases: 20k random points with 2% NaN in x, y and values, points on all corners and edges of the ranges, one float64 ulp outside and far outside; data at 1e6 from zero; no values or categories; empty input. Canvases 37x23, 200x150, 1x1.

## datashader.js integration

`datashader-js/wasm` (`js/datashader-js/src/wasm.js`) registers backend `'wasm'` with `auto: true`, so `'auto'` tries WebGPU, then WASM, then the JS loop. `WasmPoints` takes the float32 offset columns and origin that `upload()` already computes for every backend and writes them straight into the WASM views, so there is no second conversion. The loader imports and instantiates datashader-wasm on first use and caches the result, failures included: an explicit `backend: 'wasm'` rethrows, `'auto'` warns and moves on.

datashader-wasm is a regular dependency of datashader-js rather than an optional peer: the `wasm` entry imports it, and a peer would only push an install step onto every user of that entry. The core entry never imports it, so `datashader-js` and `datashader-js/bundle` stay free of it (the tarball install is 90 kB). npm workspaces list `crates/datashader-wasm` before `js/*`, so the root `npm run build` builds the wasm package (wasm-pack, which needs the Rust toolchain) before datashader-js's bundles. The npm manifest is a committed `crates/datashader-wasm/package.json` pointing into `pkg/`, and wasm-pack runs with `--no-pack`, which is what makes the crate directory a workspace that exists before anything is built; it also works with the root `.npmrc`'s `install-strategy=linked` (datashader-js gets `node_modules/datashader-wasm` linked to the crate).

`dist/datashader-wasm.mjs` aliases `datashader-wasm` to its inline build. esbuild, without code splitting, turns the dynamic `import()` into a lazy module initialiser, so the base64 is decoded and compiled only when the backend is first used and the file still has no `import()` or `import.meta`. Sizes: `dist/datashader.mjs` 95.2 kB / 28.5 kB gzipped (min 62.8 / 23.5), `dist/datashader-wasm.mjs` 232.0 / 77.3 (min 183.6 / 69.6).

`fallbackBackend()` returns the first `'auto'` backend not registered with `gpu: true` that loads; the Panel component switches to it after more than three device losses in ten seconds (it still lands on `'cpu'` there, because the Panel module inlines the src files without the wasm entry).

### Browser benchmark

`benchmarks/browser/bench_wasm.py`, headless Chromium 159 on an M-series Mac, five Gaussian clusters, resident points, median of 7 `Canvas.points` calls (results in `docs/notes/data/bench_wasm_results.json`):

| points | canvas | agg | js cpu ms | wasm ms | cpu / wasm |
|---|---|---|---|---|---|
| 1e5 | - | upload | 2.9 | 13.3 | 0.22 |
| 1e5 | 600x600 | count | 0.6 | 0.6 | 1.00 |
| 1e5 | 600x600 | sum | 1.7 | 0.4 | 4.25 |
| 1e5 | 600x600 | count_cat | 2.0 | 1.0 | 2.00 |
| 1e5 | 1600x1000 | mean | 5.1 | 3.2 | 1.59 |
| 1e5 | 1600x1000 | count_cat | 3.1 | 4.1 | 0.76 |
| 1e6 | - | upload | 5.4 | 10.3 | 0.52 |
| 1e6 | 600x600 | count | 4.5 | 1.7 | 2.65 |
| 1e6 | 600x600 | mean | 5.9 | 2.4 | 2.46 |
| 1e6 | 1600x1000 | sum | 14.8 | 5.0 | 2.96 |
| 1e6 | 1600x1000 | count_cat | 13.5 | 8.3 | 1.63 |
| 5e6 | - | upload | 23.5 | 43.4 | 0.54 |
| 5e6 | 600x600 | count | 22.2 | 7.5 | 2.96 |
| 5e6 | 600x600 | max | 34.0 | 10.2 | 3.33 |
| 5e6 | 1600x1000 | mean | 49.2 | 20.4 | 2.41 |
| 5e6 | 1600x1000 | count_cat | 39.2 | 23.5 | 1.67 |

Aggregation in WASM is 1.6 to 5x faster from 1e6 points on and at least as fast at 1e5, with one exception: count_cat at 1e5 points on a 1600x1000x5 grid (0.76x), where zeroing and copying out the 32 MB grid outweighs the 1e5 point updates. Upload is about 2x slower (it copies the float32 columns into WASM memory, which also grows), and the first upload includes compiling the module (about 10 ms). Since re-aggregation dominates interactive use, `'auto'` prefers WASM at every size; picking by size would only pay off for categorical aggregates of small data on large canvases.
