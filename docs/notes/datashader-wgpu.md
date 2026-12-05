# datashader-wgpu experiment notes

Spike for PLAN.md K2: can the `wgpu` crate be the one GPU path (native Vulkan, Metal, DX12 and WebGPU in the browser from the same WGSL)? The crate `crates/datashader-wgpu` implements count, sum, mean, min, max and count_cat, parity-tested against datashader-core.

Machine: desktop, NVIDIA TITAN RTX (Turing, 24 GB, PCIe 3) through Vulkan with driver 580.178.04, AMD Ryzen 9 5900X (12 cores, 24 threads), wgpu 31, rustc 1.100.1. Benchmarks: `cargo run -p datashader-wgpu --release --example bench -- 1e6 5e6 1e7`.

## Shared WGSL (K5)

The kernels now live in `crates/datashader-wgsl` (`aggregate.wgsl`), the same source datashader-js runs in the browser, and this crate is one of its two hosts. Relative to the spike described below, the shared kernels sum in 96-bit fixed point (an i64 quantized to `max|v| / 2^62` over three u32 atomics, five words per cell), read the f32 residuals of the coordinate offsets for deep zooms, and drop `SumMode::CasF32`: the CAS loop loses updates under contention, so it was kept only for the comparison below, whose numbers stay here for reference.

Measured on the desktop (TITAN RTX, Vulkan), five-blob data, GPU time of the compute pass from timestamp queries, two runs each, identical to 0.01 ms between runs; `main` is the spike's 64-bit kernel:

| points | canvas | reduction | main | shared WGSL |
|---|---|---|---|---|
| 1e6 | 800x600 | count | 0.05 | 0.05 |
| 1e6 | 800x600 | sum, mean | 0.19 | 0.29 |
| 1e6 | 800x600 | mean, all in one cell | 1.27 | 2.04 |
| 5e6 | 800x600 | count | 0.30 | 0.24 |
| 5e6 | 800x600 | sum, mean | 0.98 | 1.54 |
| 5e6 | 1600x1200 | sum, mean | 1.62 | 2.17 |
| 5e6 | 800x600 | count_cat (10) | 1.05 | 1.10 |
| 5e6 | 800x600 | mean, all in one cell | 6.34 | 10.15 |

The 96-bit sum costs about 1.5x the 64-bit kernel: positive values now always touch the middle word (the 64-bit kernel quantized to 31 bits and skipped the high word for them), and a cell is five words instead of four. Counts are unchanged. A deep zoom that reads the residuals (a window 1/1600 of the data's width) ran count in 0.14 ms at 5e6 points, against 0.24 ms for the full view, so reading 8 more bytes per point costs less than the atomics it skips. In the browser (datashader-js `bench_sum.py` and `bench_backends.py`, Chromium on the same GPU) WebGPU aggregate and frame times are unchanged within noise except the all-in-one-cell sum (13.2 to 16.4 ms at 5e6), and upload grows by 10 to 30 ms at 1e6 to 5e6 points for computing and uploading the residuals.

## Kernels

The spike's `src/kernels.wgsl` was ported from the WebGPU backend in `js/datashader-js/src/datashader.js`. What changed:

- One thread per point and a 1D dispatch per chunk (at most 2^22 points, 2^19 for the CAS loop) instead of the 2D index; per-chunk params live in one uniform buffer at 256-byte dynamic offsets.
- One explicit bind group layout shared by all entry points, and one interleaved output buffer per reduction instead of `out0`/`out1`.
- NaN values and coordinates are tested on the bits. `v != v` is folded to false by NVIDIA's Vulkan driver, so NaN values were counted and summed until this changed. datashader.js uses `v != v` as well and is likely affected on NVIDIA.
- Min stores the inverted key and uses `atomicMax`, so a zeroed buffer means empty for both min and max and a single `clear_buffer` initializes every reduction.
- Sum and mean have a new fixed-point kernel (below); the CAS loop is kept as `SumMode::CasF32`.
- Decoding (key to float, fixed point to f64, mean division) happens on the host straight from the mapped staging buffer.

Every index is bounds-checked against `arrayLength`, the only loop is the CAS retry loop (bounded at 64), and buffer sizes are checked against a configurable memory limit (2 GiB) and the device's `max_buffer_size` and `max_storage_buffer_binding_size` before allocation.

## Sums without float atomics

WGSL has only 32-bit integer atomics. Two options were measured:

- **f32 CAS loop** (datashader.js): `atomicCompareExchangeWeak` on the f32 bits, at most 64 retries, then the update is dropped and counted. On the TITAN RTX this drops data on any dense dataset: about 2.5% of points in the five-blob benchmark at 800x600 (27k of 1e6, 220k of 1e7), and everything but about 2k points when all points fall in one cell. In that worst case it takes 50 ms per 1e6 points. The result is also f32-rounded and depends on the order.
- **64-bit fixed point** (`SumMode::Fixed`, default): at upload the host takes `max|v|` over the f32 values and picks a power-of-two scale `s` with `max|v| * s` in `[2^30, 2^31)`. The kernel adds `round(v * s)` as an i32 into a (lo, hi) pair of u32 atomics with a carry, plus a count; infinite values set a per-cell flag instead and resolve to inf, -inf, or NaN when both signs meet. Additions mod 2^64 commute, so the sum is exact for the quantized values and identical on every run; the error per value is at most `max|v| / 2^31`. It needs 16 bytes per cell (lo, hi, count, flags) instead of 8 and two or three atomics per point. It is never slower than the CAS loop and much faster under contention.

So the missing float atomics cost about 2x the count kernel time for sum and mean (about 4 ms at most at 1e7 points on this data), not correctness. The missing 64-bit atomics cost one extra atomic and the carry logic. Values with a huge dynamic range lose relative precision on the small ones (the step is relative to the largest value).

## Parity (tests/parity.rs)

Against `datashader_core` with three canvases (64x48 on the unit square, 300x200 at x 1000..1010, 801x599 at x -1e6..2e6), 2e5 points with NaN coordinates, NaN values, out-of-range points and a point on the upper bounds. Points within 1e-3 bins of an edge are excluded, because the GPU maps in f32.

- count, count('v') and count_cat: exact.
- min, max: bit-exact (the test values are exact in f32).
- fixed-point mean: within `max|v| / 2^30`; sum within `points per cell * max|v| / 2^30`. A 1e6-point single-cell sum with alternating signs is exact.
- CAS mean and sum: within `1e-5 * max(|result|, 100)`, with no drops at this density.
- f32 inputs: count off by at most 10 points of 1e5 (the f32 casts move points back onto edges).
- Sums and means with +inf or -inf in a cell match core in both modes. A cell with both is NaN, like numpy's nansum; core (like datashader) treats the NaN accumulator as empty and restarts at the next value, so its result there depends on point order.
- Memory limit and the device's binding limit refuse requests before allocating.
- Not covered by the tests: deep zooms. Coordinates are f32 offsets from the data minimum, so a view far from it whose bins are narrower than the f32 spacing there loses resolution. With 2e5 points evenly over x 500000..500001, one point at x = 0 and an 800-bin canvas on that window, core fills all 800 bins and the GPU 33 (f32 spacing at 5e5 is 1/32). datashader.js stores coordinates the same way. A native host serving interactive zooms needs an origin per view (re-upload, or keep the f64 data and re-offset on demand) or a hi/lo f32 pair per coordinate.

The tests skip when there is no GPU adapter, as on the CI runners.

## Benchmarks

Five gaussian blobs (sigma 0.1 to 3) on the view (-8, 8)^2, f64 inputs, median of 15 runs after warming up the GPU for 300 ms per case. "core rayon" is `datashader_core::aggregate` / `count_cat` with `Options::parallel()`. "kernel" is the GPU timestamp around the compute pass, "aggregate" adds clear, submit and wait on the host clock, "readback" is copying the grid to a mappable buffer, mapping and decoding into a new `Vec`, and "total" is the whole call. Upload converts and uploads x, y, values and codes. CPU numbers vary by up to 2x between runs because other workers were compiling on the same machine.

| points | canvas | reduction | core rayon | wgpu kernel (GPU timer) | wgpu aggregate (wall) | wgpu readback | wgpu total | speedup |
|---|---|---|---|---|---|---|---|---|
| 1e6 | | upload (f64 to f32, x y v codes) | | | | | 4.37 | |
| 1e6 | 800x600 | count | 1.43 | 0.06 | 0.14 | 0.29 | 0.47 | 3.0x |
| 1e6 | 800x600 | sum (fixed point) | 19.95 | 0.19 | 0.27 | 1.68 | 2.00 | 10.0x |
| 1e6 | 800x600 | mean (fixed point) | 19.88 | 0.19 | 0.27 | 1.78 | 2.10 | 9.5x |
| 1e6 | 800x600 | mean (f32 CAS) | 8.41 | 0.95 | 1.03 | 1.40 | 2.48 | 3.4x | dropped 26570
| 1e6 | 800x600 | count_cat (10) | 29.95 | 0.21 | 0.31 | 3.63 | 3.99 | 7.5x |
| 1e6 | 1600x1200 | count | 3.46 | 0.09 | 0.18 | 1.03 | 1.26 | 2.7x |
| 1e6 | 1600x1200 | sum (fixed point) | 24.84 | 0.33 | 0.46 | 5.50 | 6.00 | 4.1x |
| 1e6 | 1600x1200 | mean (fixed point) | 28.36 | 0.33 | 0.46 | 6.27 | 6.79 | 4.2x |
| 1e6 | 1600x1200 | mean (f32 CAS) | 29.09 | 0.36 | 0.47 | 4.69 | 5.25 | 5.5x | dropped 1
| 1e6 | 1600x1200 | count_cat (10) | 206.66 | 1.99 | 3.30 | 61.64 | 69.07 | 3.0x |
| 1e6 | 800x600 | mean, all in one cell (fixed) | 5.84 | 1.28 | 1.37 | | 2.45 | 2.4x |
| 1e6 | 800x600 | mean, all in one cell (f32 CAS) | 6.73 | 56.26 | 56.41 | | 57.24 | 0.1x | dropped 997863
| 5e6 | | upload (f64 to f32, x y v codes) | | | | | 21.69 | |
| 5e6 | 800x600 | count | 4.37 | 0.24 | 0.32 | 0.27 | 0.64 | 6.8x |
| 5e6 | 800x600 | sum (fixed point) | 13.65 | 0.98 | 1.08 | 1.79 | 2.92 | 4.7x |
| 5e6 | 800x600 | mean (fixed point) | 15.90 | 0.98 | 1.07 | 1.99 | 3.11 | 5.1x |
| 5e6 | 800x600 | mean (f32 CAS) | 16.04 | 3.99 | 4.09 | 1.62 | 5.74 | 2.8x | dropped 107182
| 5e6 | 800x600 | count_cat (10) | 54.57 | 1.03 | 1.14 | 2.48 | 3.66 | 14.9x |
| 5e6 | 1600x1200 | count | 8.91 | 0.47 | 0.56 | 1.03 | 1.65 | 5.4x |
| 5e6 | 1600x1200 | sum (fixed point) | 13.64 | 1.65 | 1.79 | 6.84 | 8.68 | 1.6x |
| 5e6 | 1600x1200 | mean (fixed point) | 26.61 | 1.65 | 1.80 | 7.21 | 9.08 | 2.9x |
| 5e6 | 1600x1200 | mean (f32 CAS) | 14.95 | 1.80 | 1.92 | 5.82 | 7.79 | 1.9x | dropped 1
| 5e6 | 1600x1200 | count_cat (10) | 343.94 | 2.24 | 2.52 | 56.40 | 64.18 | 5.4x |
| 5e6 | 800x600 | mean, all in one cell (fixed) | 9.59 | 6.35 | 6.46 | | 7.52 | 1.3x |
| 5e6 | 800x600 | mean, all in one cell (f32 CAS) | 9.99 | 281.26 | 281.46 | | 282.35 | 0.0x | dropped 4989223
| 1e7 | | upload (f64 to f32, x y v codes) | | | | | 50.38 | |
| 1e7 | 800x600 | count | 8.07 | 0.54 | 0.62 | 0.45 | 1.12 | 7.2x |
| 1e7 | 800x600 | sum (fixed point) | 22.14 | 1.93 | 2.02 | 1.72 | 3.79 | 5.8x |
| 1e7 | 800x600 | mean (fixed point) | 23.52 | 1.93 | 2.02 | 1.91 | 3.99 | 5.9x |
| 1e7 | 800x600 | mean (f32 CAS) | 22.97 | 11.78 | 11.89 | 1.63 | 13.56 | 1.7x | dropped 230587
| 1e7 | 800x600 | count_cat (10) | 75.75 | 2.07 | 2.18 | 2.43 | 4.66 | 16.2x |
| 1e7 | 1600x1200 | count | 18.82 | 0.93 | 1.03 | 1.09 | 2.17 | 8.7x |
| 1e7 | 1600x1200 | sum (fixed point) | 36.74 | 3.21 | 3.37 | 7.11 | 10.58 | 3.5x |
| 1e7 | 1600x1200 | mean (fixed point) | 33.72 | 3.21 | 3.36 | 7.04 | 10.51 | 3.2x |
| 1e7 | 1600x1200 | mean (f32 CAS) | 26.79 | 3.58 | 3.73 | 5.66 | 9.49 | 2.8x | dropped 4
| 1e7 | 1600x1200 | count_cat (10) | 381.69 | 4.51 | 4.80 | 60.47 | 69.95 | 5.5x |
| 1e7 | 800x600 | mean, all in one cell (fixed) | 14.53 | 12.68 | 12.80 | | 13.95 | 1.0x |
| 1e7 | 800x600 | mean, all in one cell (f32 CAS) | 14.86 | 562.54 | 562.74 | | 563.62 | 0.0x | dropped 9978293

Kernel times from a second, separately built binary (identical checksum) agree within 0.02 ms.

For comparison, the CUDA prototype (T47, cudarc and NVRTC on the same GPU) reported kernel times at 1e6 / 5e6 / 1e7 points: count 0.15 / 0.48 / 0.94 ms at 800x600, mean 0.21 / 0.82 ms at 800x600 and 0.61 / 2.41 ms at 1600x1200, count_cat(10) 0.38 / 1.64 / 3.5 ms at 800x600. Its numbers include allocation and initialization; mine reuse the output buffer. wgpu on Vulkan is within 20% of CUDA (fixed-point mean at 5e6, 800x600: 0.98 vs 0.82 ms) or faster (count, count_cat, mean at 1600x1200), so on this evidence CUDA does not need to become a supported backend for these reductions.

Observations:

- The GPU kernels are 10x to 100x faster than core with rayon. End to end, the readback into a new host `Vec` dominates: mapped memory reads at about 5 GB/s, and most of the remaining time is page faults on the freshly allocated output (77 MB for count_cat at 1600x1200 with 10 categories). Core pays that allocation too. A GPU-resident pipeline (shade on the GPU, read back RGBA) avoids it.
- Kernel time grows with contention: a 1e7-point single-cell mean takes 12.7 ms in fixed point, about 0.5 ns per serialized atomic. A workgroup or subgroup pre-reduction would fix that; it is not needed for realistic data.
- Uniform data spreads atomics over the whole grid and runs slower than the blobs when the grid exceeds the 6 MB L2: 5e6 points into 1600x1200 take 0.67 ms for count, 5.9 ms for fixed-point sum and 3.7 ms for count_cat.
- Upload runs at about 3.5 GB/s of f32 data (4.2 ms per 1e6 points for x, y, values and codes) after converting straight into mapped memory on all threads.
- After the CPU runs the GPU needs a few hundred milliseconds of work to return to full clocks; with only three warm-up calls some kernels measured 4x slower. The bench warms up for 300 ms per case. The first count_cat into a freshly allocated 77 MB grid (1e6, 1600x1200) still varies between 0.4 and 2 ms.

## Dependencies

wgpu 31 accepts `parking_lot` 0.13, whose `lock_api` 0.5 does not compile with `wgpu-sync` 31. The workspace lockfile pins `parking_lot` 0.12.5 and `lock_api` 0.4.14; a crate depending on wgpu 31 with a fresh lockfile hits the same build error.

## wasm32

`cargo build -p datashader-wgpu --target wasm32-unknown-unknown` builds with wgpu's WebGPU backend (no rayon, no pollster; `Context::new_async`, `aggregate_async` and `count_cat_async`, times reported as 0).

A throwaway wasm-bindgen harness (not in the repo) ran the crate in headless Chromium through `scripts/browser-lock.sh`: 2e5 points on a 97x61 canvas, compared with datashader-core in the same wasm module. With `--enable-unsafe-webgpu --ignore-gpu-blocklist --use-angle=vulkan --enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan` Chrome used the TITAN RTX (adapter vendor nvidia, architecture turing), and count, mean (fixed point) and count_cat matched core exactly. Without `--ignore-gpu-blocklist` and `DefaultANGLEVulkan` it falls back to SwiftShader; the results matched there too. The first browser run also found that Chrome's WGSL compiler (Tint) rejects a NaN in a constant expression, `bitcast<f32>(0x7fc00000u)`, which naga had accepted natively, so the kernels avoid NaN constants. No browser timings were taken.
