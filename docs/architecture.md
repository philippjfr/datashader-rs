# Backend architecture

This note takes stock of the aggregation backends as of 2026-12-05 (main at `933d60f`), compares the ways to consolidate them and recommends one. Philipp's decision (T48) and the tasks that follow from it are at the end. The Metal path described below has since been removed (T123); the tables are kept as the record of the comparison.

## The five paths today

| path | runs | kernel language | host code | used by |
|---|---|---|---|---|
| Rust CPU | native | Rust, `crates/datashader-core` | same | `datashader_rs` (Python) |
| WASM CPU | browser, Node, Pyodide | Rust core via `crates/datashader-wasm` | `wasm_backend.js` | datashader-js `backend: 'wasm'`, datashader-bokeh fallback |
| JS CPU | browser, Node | JavaScript in `datashader.js` | same | datashader-js `backend: 'cpu'`, last resort |
| WebGPU | browser | WGSL template strings in `datashader.js`, `gpu_shade.js`, `gpu_spread.js` | JavaScript | datashader-js, datashader-bokeh, Panel example |
| Metal | native, macOS | MSL in `crates/datashader-metal/src/kernels.metal` | Rust (objc2-metal) | `datashader_rs.metal` (Python) |

There is no native GPU path on Linux or Windows. Everything after aggregation (shading, eq_hist, colormaps, categorical colour mixing, spread, dynspread) exists only in JavaScript and WGSL; the Python package returns raw aggregates and relies on datashader's `tf.shade`.

## Feature matrix

"core" below means the semantics of `datashader-core`, which follows `ds.Canvas.points`.

| feature | Rust CPU | WASM | JS CPU | WebGPU | Metal |
|---|---|---|---|---|---|
| count, sum, min, max, mean | yes | yes | yes | yes | yes |
| `count('col')` (non-NaN values) | yes | yes | yes | yes | yes |
| sum/mean accumulator | f64 | f64 | f64 | f32 CAS loop, 64 retries, losers dropped and counted | f32 `atomic<float>` add |
| min/max | exact | exact | exact | exact on f32 inputs (u32 keys) | exact on f32 inputs |
| count_cat (`by(cat, count())`) | yes | yes | yes | yes, ncat <= 256 | no |
| coordinates | f32 or f64, float64 mapping | f32 offsets or f64 | f32 offsets from data min | f32 offsets from data min | f32, three mappings (default: offset) |
| resident points (upload once, re-aggregate per view) | no, stateless call | yes (`WasmPoints`) | yes | yes | yes (`GpuPoints`) |
| streaming / append (`Points.write`, capacity) | no | yes (#5) | yes | yes (`queue.writeBuffer`) | no |
| shade (linear, log, cbrt, eq_hist, span, colormaps) | no | no (JS shade on the result) | yes | yes, on device, no readback | no |
| categorical shade (colour mixing, alpha) | no | no (JS) | yes | yes | no |
| spread / dynspread, image space | no | no (JS) | yes | yes, px <= 16 | no |
| spread / dynspread, aggregate space | no | no (JS) | yes | no | no |
| device-loss recovery | n/a | n/a | n/a | yes: typed `DeviceLostError`, re-upload, CPU fallback after 3 losses in 10 s | no (errors raised per submission) |
| hover readback | n/a, array in hand | `Aggregate.cellAt` on the copy | same | 4 bytes (x ncat) per read, `readGpuCells` | n/a, array in hand |
| memory limit before allocating | only for explicit tiled strategies | `memoryLimit` on the aggregate | `Canvas({memoryLimit})` for count_cat | `memoryLimit` plus device `maxStorageBufferBindingSize`/`maxBufferSize` | `memory_limit()` (2 GiB) plus device limits |
| work split for the watchdog | n/a | n/a | n/a | 4M points per submission (512K for sum/mean) | 2^25 points per command buffer |
| parallel CPU strategies | rayon: per-thread grids, narrow (u8) grids, tiled; `auto` picks | single thread, no SIMD | single thread | n/a | n/a (global atomics; private/tiled count-only, never won) |

### Parity tests that exist

| path | compared against | where | in CI |
|---|---|---|---|
| Rust CPU | datashader (count/min/max exact, sum/mean rtol 1e-12) | `crates/datashader-py/tests/test_points.py`, `crates/datashader-core/tests/kernels.rs` | yes, Linux and macOS |
| WASM | datashader (float64 bit for bit) and the JS CPU backend (57 float32 cases, cell for cell) | `crates/datashader-wasm/tests/node/test_parity.py`, `tests/wasm.rs`, `js/datashader-js/tests/test_wasm.py` | yes |
| JS CPU | datashader, all five reductions, count_cat, shade, spread | `js/datashader-js/tests/test_datashader_js.py`, `test_categorical.py`, `test_spread.py` | yes (headless Chromium) |
| WebGPU | datashader and the JS CPU backend; GPU shade against CPU shade and `tf.shade`; device loss | `test_datashader_js.py`, `test_gpu_shade.py`, `test_categorical.py`, `test_spread.py`, `test_device_loss.py` | no: `-m "not gpu"` |
| Metal | datashader, strategies against each other | `crates/datashader-py/tests/test_metal.py` | collected on macOS runners, skips without a Metal device (whether GitHub's macOS runners expose one is unverified) |

Missing:

- No GPU path is tested against `datashader-core` directly; each one compares with datashader through its own harness and tolerances. A shared fixture set (lane P1) would give one definition of "correct" for every backend.
- WebGPU never runs in CI, and on the Linux desktop the suite's `GPU_ARGS` (`--use-angle=metal`) gives a SwiftShader adapter, so a local run there does not exercise the GPU either (see Measured numbers).
- No WGSL versus MSL comparison, and nothing checks that the two kernel sets agree on edge cases such as the upper-bound fold or NaN values.
- count_cat on Metal, and shading or spread on any native path, have nothing to test.
- WebGPU sum/mean drops updates under heavy contention (5e6 points in one cell dropped about 99%, `docs/notes/datashader-js.md`); the tests only assert `dropped == 0` on their data.

## Duplicated code

Lines from `wc -l` (WGSL counted inside the JS template literals).

| concern | Rust core | JS CPU | WGSL | MSL + host |
|---|---|---|---|---|
| pixel mapping and point aggregation | `kernels.rs`, `layout.rs`, `tiled.rs`, `auto.rs`, `strategy.rs`, `axis.rs`, `lib.rs`: 1,800 (most of it the parallel layouts) | `aggregateCpu`: 83 | `datashader.js` agg and resolve kernels: ~100 | `kernels.metal`: 334, `gpu.rs`: 1,118 |
| resident points, upload, append | `datashader-wasm/src/lib.rs`: 819 (bindings) | `Points`/`CpuPoints`: ~110 | host in `datashader.js` (`GpuPoints`, `GpuContext`, dispatch, readback): ~600 | in `gpu.rs` |
| shade, eq_hist, colormaps, categorical colour | none | ~400 (`normalize` to `shadeNoBackground`) | `gpu_shade.js`: 304 WGSL of 743 | none |
| spread, dynspread | none | ~185 (`spreadImage` to `dynspreadAggregate`) | `gpu_spread.js`: 181 WGSL of 416 | none |

The algorithm the five paths share is small: the pixel rule (`floor((v - lo) * scale)`, upper bound folded into the last bin, NaN and out-of-range dropped), five reductions, count_cat. It is written five times: Rust, JS, WGSL, MSL, and a sixth time as the float64 cell lookup for hover (`Aggregate.cellAt`). Shading and spread are written twice (JS and WGSL) and not at all for Python. The Rust core is larger than the rest because it holds the multi-threaded layouts that make it 2 to 3x faster than datashader at 5e6 points; none of the other paths have an equivalent, and none need one (GPUs use atomics, WASM is single-threaded).

## Measured numbers

### Already recorded (Apple M5 Pro, from the experiment notes, not re-run)

- WebGPU resident aggregate vs JS CPU, 600x600 (`docs/notes/datashader-js.md`): 1e6 count 1.7 vs 4.6 ms, 5e6 count 3.1 vs 14.4 ms, 5e6 mean 6.5 vs 24.2 ms. GPU-shaded frame 2 to 5 ms up to 5e6 points, 4 to 10 ms at 2e7, against 28 to 234 ms for the CPU backend.
- WASM vs JS CPU, headless Chromium, 600x600 (`docs/notes/datashader-wasm.md`): 1e6 count 1.7 vs 4.5 ms, 5e6 count 7.5 vs 22.2 ms, 5e6 1600x1000 mean 20.4 vs 49.2 ms; 1.6 to 5x faster from 1e6 points on, the only loss count_cat at 1e5 points on a large canvas. Upload about 2x slower (copy into WASM memory).
- Metal resident vs Rust CPU parallel, 600x600 (`docs/notes/datashader-metal.md`): 1e7 count 1.29 vs 1.48 ms, 1e7 mean 2.61 vs 6.41 ms, 2e7 mean 4.40 vs 10.80 ms; the interactive zoom loop at 1e7 clustered points 1.75 ms per frame against 5.65 for Rust and 24.6 for datashader. Stateless Metal calls lose to the Rust kernel everywhere except mean on 2000x2000, because the float64 to float32 upload dominates.

### Re-run on the desktop

AMD Ryzen 9 5900X (12 cores, 24 threads), NVIDIA TITAN RTX (driver 580.178.04), Linux 5.15, 600x600, 2026-12-05.

Rust CPU against datashader (`crates/datashader-py/manual_tests/bench_cpu.py`, uniform points, float64, best of 3):

| points | reduction | datashader | core serial | core parallel |
|---:|---|---:|---:|---:|
| 1e6 | count | 3.8 ms | 6.1 ms | 1.7 ms |
| 1e6 | mean | 9.0 ms | 10.1 ms | 12.1 ms |
| 5e6 | count | 15.1 ms | 30.5 ms | 4.6 ms |
| 5e6 | mean | 27.3 ms | 38.2 ms | 9.5 ms |

On this machine the serial core loop is slower than datashader's numba kernel (0.5 to 0.9x), unlike on the M5 Pro where it was even or faster; the parallel path is 2.3 to 3.3x faster except mean at 1e6, where it is slower than serial. Worth a look in the core (lane R4), not a backend question.

WASM against the JS CPU loop in Node (`crates/datashader-wasm/tests/node/bench.mjs`, 800x600, float32 resident points, five clusters, median of 5), ms:

| points | agg | WASM | JS CPU | JS / WASM |
|---:|---|---:|---:|---:|
| 1e5 | count | 2.3 | 2.0 | 0.87 |
| 1e5 | mean | 2.8 | 6.0 | 2.14 |
| 1e6 | upload | 14.8 | 7.7 | 0.52 |
| 1e6 | count | 4.5 | 12.0 | 2.70 |
| 1e6 | mean | 8.6 | 14.1 | 1.64 |
| 1e6 | count_cat | 7.6 | 11.0 | 1.45 |
| 5e6 | upload | 120.3 | 117.7 | 0.98 |
| 5e6 | count | 21.0 | 41.1 | 1.96 |
| 5e6 | mean | 36.3 | 93.9 | 2.59 |
| 5e6 | count_cat | 31.5 | 70.5 | 2.24 |

All three browser backends in one headless Chromium (Playwright's build) on the TITAN RTX through ANGLE/Vulkan, 600x600, eight gaussian clusters, resident points, median of 7 re-aggregations over slightly zooming views. "aggregate" is `Canvas.points` including the readback; "frame" is aggregate, eq_hist shade and present (`shadeToCanvas` on WebGPU, `shade` plus `putImageData` on the CPU backends). Upload is all columns (x, y, values, categories). Script: `js/datashader-js/manual_tests/bench_backends.py`, results in `bench_backends_results.json` next to it. ms:

| points | agg | JS CPU aggregate | WASM aggregate | WebGPU aggregate | JS CPU frame | WASM frame | WebGPU frame |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1e6 | upload | 8.6 | 24.6 | 22.7 | | | |
| 1e6 | count | 12.3 | 4.9 | 6.0 | 27.5 | 17.7 | 4.1 |
| 1e6 | mean | 14.9 | 9.9 | 11.6 | 43.5 | 37.1 | 9.1 |
| 1e6 | count_cat (8) | 18.5 | 14.6 | 16.0 | 49.1 | 43.7 | 4.8 |
| 5e6 | upload | 37.8 | 142 | 304 | | | |
| 5e6 | count | 56.0 | 21.5 | 9.2 | 70.8 | 36.2 | 7.0 |
| 5e6 | mean | 56.7 | 38.1 | 28.6 | 86.6 | 68.7 | 27.5 |
| 5e6 | count_cat (8) | 55.2 | 44.2 | 17.8 | 83.0 | 72.3 | 6.7 |

What these say:

- WebGPU in headless Chromium on Linux/NVIDIA works, but only with `--ignore-gpu-blocklist --use-angle=vulkan --enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan` on top of `--enable-unsafe-webgpu`; with the flags in AGENTS.md and the test conftest it silently gets SwiftShader (T59 fixes the test flags).
- WASM beats the JS loop from 1e6 points, by 1.5 to 2.7x for count and mean and 1.25 to 2.2x for count_cat, in line with the M5 Pro, and loses only at 1e5 count. Its upload is 2 to 4x slower in the browser.
- With GPU shading, a WebGPU frame is 4 to 7 ms for count and count_cat at 5e6 points against 36 to 87 ms on the CPU backends, where shading costs as much as aggregating.
- WebGPU mean is slow on NVIDIA: 28.6 ms at 5e6 points, three times its own count, against 6.5 ms on the M5 Pro. Part of it is fixed cost: a smoke run at 1e5 points took 10.8 ms for mean against 6.3 ms for count, from the second readback (the dropped-update counter) and the extra resolve pass. The rest grows with the point count (17 ms from 1e6 to 5e6, against 3 ms for count) and comes from the 512K-point submissions with an await between each, which exist only to keep the float32 compare-and-swap loop under the watchdog, and from the loop itself under clustered contention; this run does not separate the two. Either way the cost traces back to WGSL having no float atomics, which makes changing the sum/mean accumulation worth doing whatever the host; T61 has since replaced the loop with fixed-point sums (see Spikes). Also visible: WebGPU's aggregate with readback has a floor of about 6 ms on this adapter (6.3 ms at 1e5 points), so at 1e6 points WASM's 4.9 ms count is faster when the aggregate has to come back to JS.
- The desktop was shared with other workers' benchmarks (load average 6 to 9) during the CPU and WASM runs, so absolute CPU times are upper bounds; ratios measured in the same process are fair. The desktop has also shown random segfaults in compilers and other programs since late November (hub known failure 23), and these numbers come from a single build each, not the two independently built binaries now asked for; treat them as indicative.

### Spikes

CUDA (T47, #8, `crates/datashader-cuda`, cudarc + NVRTC, f64 atomics for sum/mean, bins bit for bit with core): on the TITAN RTX at 5e6 float64 points and 800x600, the aggregate takes 0.48 ms for count, 0.82 ms for mean and 1.64 ms for count_cat with 10 categories, plus 0.2 to 1.8 ms readback; core CPU on the same machine took 5.4, 18.6 and 80.6 ms in that run. Upload is 1.9 to 2.3 ms per 1e6 float64 points, so a stateless call is bound by the upload as on Metal, and resident data is what makes the GPU pay. That puts the browser's 9.2 ms (count) and 28.6 ms (mean) WebGPU aggregate at 5e6 points far above what the hardware can do: most of it is readback latency, submission splitting and the CAS loop, not the kernel. It also confirms the core CPU slowdown for value reductions at 1e6 points seen above (24.5 ms mean against 2.8 ms count in #8's run).

wgpu (T46, #13, `crates/datashader-wgpu` on wgpu 31, native Vulkan, sum/mean in 64-bit fixed point split over two u32 atomics, so no CAS loop and no dropped updates): GPU time around the compute pass with the output buffer reused, 800x600 / 1600x1200, five-blob data: at 1e6 points count 0.06 / 0.09 ms, mean 0.19 / 0.33 ms, count_cat (10) 0.21 / 0.4 to 2.0 ms; at 5e6 count 0.24 / 0.47, mean 0.98 / 1.65, count_cat 1.03 / 2.24; at 1e7 count 0.54 / 0.93, mean 1.93 / 3.21. Against the CUDA kernels on the same GPU at 5e6 and 800x600 that is half the time for count (0.24 vs 0.48 ms), less for count_cat (1.03 vs 1.64) and 1.2x for mean (0.98 vs 0.82), so once sums are fixed point WGSL's restrictions cost little. Fixed-point mean costs 3 to 4x count. The float32 CAS loop it replaces took 0.95 ms for mean at 1e6 points and 800x600 (dropping 26,570 updates) and 56 ms with all points in one cell, against 0.19 and 1.3 ms in fixed point; at 1600x1200, where contention is low, the two were even (0.36 vs 0.33 ms). Upload from float64 is 4.4 ms per 1e6 points (x, y, values, codes), about twice CUDA's, and end to end the readback into a new `Vec` dominates (count 0.47 / 1.26 ms, count_cat 4.0 / 69 ms at 1e6), as it does for CUDA; a read-into-buffer API would help every native backend.

The same fixed-point accumulation in datashader-js's WebGPU kernels (T61, #14, Chromium on the TITAN RTX, 800x600, aggregate kept on the GPU) took 5e6-point mean from 25 to 5.1 ms (count 4.7 ms), one-cell contention at 1e6 points from 54 ms with 998k dropped updates to 2.9 ms with none, and the relative error of the total sum against float64 from 0.998 to 1e-8. So the browser's remaining gap to native is readback, submission and ANGLE overhead, not the kernels.

## What constrains the GPU kernels

- WGSL has no float atomics and only 32-bit integer atomics. Sum and mean therefore use a compare-and-swap loop that must be bounded, so it drops updates under contention; Metal uses `atomic<float>` add and has no such loop, CUDA has float and 64-bit atomics. The fix that works everywhere is not a float atomic but a different accumulation: a workgroup-local partial sum followed by one global update per workgroup and cell, or fixed-point integer sums (scaled to the value span) which are exact and order-independent. Both are WGSL-legal and would also fix the float32 accumulation error that Metal has (relative error 1e-2 at 1e6 points per cell).
- Native wgpu exposes optional features the browser does not, such as float32 and 64-bit integer atomics on some Vulkan and Metal adapters (which ones the TITAN RTX and the M5 Pro get through wgpu is for T46 to confirm). Kernels written against the browser subset run everywhere; optional fast paths would be a second variant of the same shader, not a second language. T46 measures whether the subset costs anything.
- Browser WebGPU limits (`maxStorageBufferBindingSize` 1 to 4 GiB depending on adapter, 2 GiB on the TITAN RTX through Chromium) cap points per column and grid size; the host checks them before allocating. A native host has the same check against the adapter limits.

## Options

### (a) GPU kernels in Rust on the `wgpu` crate, one WGSL source

A `datashader-gpu` crate (the T46 spike's `datashader-wgpu`, grown up) holds the WGSL files and a Rust host on `wgpu`, running natively on Vulkan, Metal and DX12. Python gets a GPU path on Linux and Windows and, through wgpu's Metal backend, on macOS. Two ways for the browser to use it:

- (a1) Compile the Rust host to WASM and run wgpu's WebGPU backend in the page. One host, but datashader-js loses control of the device: wgpu creates its own `GPUDevice`, so device-loss recovery, the swapchain presenter, the per-frame command buffer shared by aggregate, shade and spread, and Bokeh's canvas layering would all move into Rust or need interop that wgpu does not expose cleanly. It also adds wgpu's WASM build (hundreds of KB) to a bundle whose WASM part is 85 KB today, and every frame crosses the JS/WASM boundary. The browser code that works today (device loss, GPU shade without readback, streaming writes) would be rewritten.
- (a2) Share the WGSL text, not the host. The `.wgsl` files live in the Rust crate (`include_str!` for the native host) and a build step exports them as a JS module of strings that datashader-js's existing host loads in place of its template literals. String templating (`${WORKGROUP}`) becomes WGSL `override` constants, which both hosts set at pipeline creation. Two hosts (Rust and JS, about 600 lines each), one kernel source.

Testing gets better either way: naga (wgpu's shader compiler) validates every WGSL file in `cargo test` without a GPU, and the native host runs the kernels on Mesa's lavapipe (software Vulkan, installed on the desktop and installable on GitHub's Ubuntu runners), so GPU kernels get parity tests against core in CI for the first time.

### (b) Keep JS-hosted WGSL and add native backends separately

WGSL stays in datashader-js, Metal stays, CUDA becomes the Linux/Windows GPU path. Nothing has to be rewritten now, and CUDA gives the best NVIDIA numbers and float atomics. The cost is that every kernel is written three times (WGSL, MSL, CUDA C) plus the core, and every new feature in the plan multiplies by that: selection kernels (S3), the mask binding in every reduction (S5), label passes (L1), new reductions (E1, E2, P2), projection in the kernel (G1). AMD and Intel GPUs on Linux/Windows still get nothing.

### (c) Hybrids

- (c1) = (a2) with Metal kept: the shared WGSL drives the browser and wgpu-native; `datashader-metal` stays as a macOS-only fast path where it measurably beats wgpu's Metal backend, frozen at its current feature set.
- (c2) = (a2) with CUDA behind a feature flag where T47 shows wgpu on Vulkan leaves a large factor on the table on NVIDIA.

### JS CPU vs WASM

WASM is 1.5 to 5x faster than the JS loop for aggregation from 1e6 points on, and at 1e5 points it is faster for everything but count (desktop numbers above agree), so `'auto'` already prefers it. The JS aggregation loop itself is only 83 lines; what the JS CPU path really holds is the CPU shading, eq_hist, colour mixing and spread code (about 600 lines) that every CPU backend uses, WASM included. Reasons to keep a JS fallback: a page whose Content-Security-Policy lacks `wasm-unsafe-eval` cannot compile WebAssembly, and the core-only `datashader-js` bundle (95 KB) stays free of the 114 KB base64 WASM. Reasons to stop growing it: every new reduction, the selection mask and label passes would otherwise be written in JS too.

### Where the selection kernels (S3, S5) live

| option | CPU selection (S1, S2, S4) | GPU lasso/box/radius (S3) | mask in reductions (S5) |
|---|---|---|---|
| (a1) | core, WASM in the browser | WGSL in the Rust crate, Rust host everywhere | WGSL, once |
| (a2) / (c) | core, WASM in the browser | WGSL in the Rust crate; JS host in the browser, Rust host natively | WGSL, once; JS fallback does not get it |
| (b) | core, WASM in the browser | WGSL in JS, MSL, CUDA C | three times, plus JS CPU |

## Recommendation

Option (c1): one WGSL source in Rust, shared by the browser's JS host and a native wgpu host, with Metal kept only until wgpu's Metal backend is measured on the laptop, and the JS CPU aggregation frozen as a last-resort fallback.

- Move the WGSL out of the JS template literals into `.wgsl` files in a Rust crate, with `override` constants instead of string interpolation, validated by naga in `cargo test`. datashader-js imports the generated strings and keeps its host, device-loss handling, presenter and streaming unchanged.
- Build the native wgpu host on those shaders (from the T46 spike): aggregation first, then shading and spread, so Python gets GPU aggregation on Linux, Windows and macOS, and parity tests against core run in CI on lavapipe.
- Replace the WebGPU sum/mean CAS loop with an accumulation that never drops updates. Fixed point over two u32 atomics, as both the wgpu spike and T61 now do, is exact for bounded values, independent of order, and within about 1.2x of CUDA's float atomics.
- Write S3 and S5 once in that WGSL, and the CPU side in core (WASM in the browser).
- Keep `datashader-metal` frozen (no count_cat, no masks) until wgpu-on-Metal is benchmarked on the laptop; retire it if wgpu is within about 1.5x on the resident path, otherwise keep it as a macOS fast path behind the same Python API.
- CUDA: native wgpu on Vulkan is at or within 1.2x of the CUDA kernel times on the TITAN RTX (see Spikes), so CUDA does not need to become a supported backend; it stays a reference implementation for numbers and parity.
- JS CPU: keep the 83-line aggregation as the fallback for pages that cannot run WASM, frozen at count, sum, mean, min, max and count_cat; new reductions, selection masks and labels raise "not supported on the cpu backend" there. Move shading and spread into core over time so Python and WASM get them from one implementation.

### Consolidation tasks this implies

These are the tasks the lead created from the decision below, with what they cover.

1. T61: fixed-point sum/mean in datashader-js's WGSL, no dropped updates (#14, measured above, open).
2. T66 (K5): extract the WGSL from `datashader.js`, `gpu_shade.js` and `gpu_spread.js` into naga-validated `.wgsl` files in a Rust crate, imported by datashader-js; the browser suite must pass unchanged.
3. T67 (K6): native wgpu host for Python (`datashader_rs.gpu`) on those shaders, with parity against core on lavapipe in CI.
4. T68 (K7): wgpu on Metal against `datashader-metal` on the laptop, which decides whether Metal is retired.
5. T69 (K8): freeze JS CPU aggregation as the fallback for pages without WASM.
6. T70 (K9): shading and spread in the Rust core, exposed in WASM and Python.
7. T59: Linux Chromium flags in the test fixtures, so the gpu-marked tests use the real adapter (#11).
8. Still open: shared parity fixtures (P1) run against core, WASM, JS CPU, WebGPU and wgpu-native.

## Decision (Philipp, 2026-12-05, T48)

Shared WGSL with two hosts (option c1): the browser keeps its JS host, Python gets a native wgpu host, and the kernels are written once. CUDA stays an unpublished reference implementation (`crates/datashader-cuda`, merged in #8) rather than a supported backend, which the wgpu numbers above support. JS CPU aggregation is frozen as the no-WASM fallback, and shading and spread move into the core. Metal waits for the laptop comparison in T68.

## Metal verdict (T68, K7)

Measured on the laptop (Apple M5 Pro, `docs/notes/metal-vs-wgpu.md`): on resident data the native wgpu host on wgpu's Metal backend is within 1.5x of `datashader-metal` for every reduction at 1e6, 5e6 and 1e7 points on 800x600 and 1600x1200, from Rust and from Python. Count and max run at 0.7x to 1.1x of Metal's time; sum and mean at 1.0x to 1.5x, the cost of the exact 96-bit fixed-point sum against Metal's f32 atomics. Upload is about 3x slower (residuals for deep zoom) and a single hot cell 1.9x. By the 1.5x rule, `datashader-metal` is retired in favour of `datashader_rs.gpu`. T123 removed the crate and the `datashader_rs.metal` module, which now raises an `ImportError` pointing at `datashader_rs.gpu`.
