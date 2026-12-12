# datashader-cuda spike notes

A prototype CUDA backend (`crates/datashader-cuda`, `publish = false`), built to put a ceiling
next to the wgpu-on-Vulkan numbers on NVIDIA hardware (task K3). Kernels are CUDA C in
`src/kernels.cu`, compiled at runtime with NVRTC through `cudarc`; the driver and NVRTC are
loaded with `dlopen` on first use, so the crate builds on machines without CUDA and its tests
skip there.

Measured on the desktop: NVIDIA TITAN RTX (Turing, sm_75, 24 GB, 72 SMs, 6 MB L2, PCIe 3.0
x16), driver 580.178, CUDA 12.3 NVRTC, AMD Ryzen 9 5900X (12 cores, 24 threads), 64 GB RAM.

## Design

- Pixel mapping in `f64`, exactly like `datashader_core::Axis::pixel`, with `--fmad=false` so
  `x * scale + translate` is not contracted into an FMA. Counts, min, max and count_cat match
  the core bit for bit; sum and mean match up to summation order (native `f64` atomicAdd).
  `f32` inputs are widened on the device, as the core does.
- One kernel per reduction, global atomics, grid-stride loops of at most `chunk_size()` points
  per launch (2^24 by default), cells bounded by the mapping.
- count: `u32` atomicAdd. sum and mean: per cell an `f64` sum and a `u32` count interleaved in
  16 bytes, then a finishing pass writes sum or mean with NaN for empty cells. min and max:
  `u64` atomicMin/atomicMax on an order-preserving key of the double, decoded in place.
  count_cat: `u32` atomicAdd on `cell * ncat + code`, codes outside `0..ncat` skipped.
- Every allocation is checked against `memory_limit()` (2 GiB default) and the device's free
  memory first, and returns `Error::Memory` instead.
- Python: `datashader_rs.cuda` behind the `cuda` cargo feature of `python/datashader-rs` (off by default,
  so wheels are unchanged): `points_aggregate`, `points_count_cat`, `device_info`,
  `memory_limit`.

## Benchmark

`cargo run --release -p datashader-cuda --example bench -- 1e6 5e6 1e7 [--f32]`. Five Gaussian
blobs over [0, 1]^2 (hot cells, so atomics contend), uniform values, f64 inputs, medians of 9
runs in ms. CUDA aggregate is allocation, initialization, kernels and finishing pass, ending in a
stream synchronize; readback is the device-to-host copy into a new `Vec`. Core CPU is
`datashader_core::aggregate` with `Options::parallel()` (auto strategy) on 24 threads. Other
workers were compiling on the machine, so the CPU column is noisy by maybe 30%.

Upload of x, y and values (f64): 2.3 ms at 1e6, 9.4 ms at 5e6, 18.7 ms at 1e7 (12.8 GB/s).

| points | canvas | reduction | CUDA aggregate | readback | CUDA total | core CPU |
|---|---|---|---:|---:|---:|---:|
| 1e6 | 800x600 | count | 0.15 | 0.25 | 0.40 | 2.8 |
| 1e6 | 800x600 | sum | 0.23 | 0.47 | 0.71 | 35.5 |
| 1e6 | 800x600 | mean | 0.21 | 0.38 | 0.59 | 24.5 |
| 1e6 | 800x600 | min | 0.15 | 0.45 | 0.61 | 35.9 |
| 1e6 | 800x600 | count_cat(10) | 0.38 | 1.54 | 1.92 | 33.7 |
| 1e6 | 1600x1200 | count | 0.18 | 0.63 | 0.81 | 3.9 |
| 1e6 | 1600x1200 | mean | 0.61 | 1.20 | 1.81 | 30.7 |
| 1e6 | 1600x1200 | min | 0.38 | 1.21 | 1.59 | 27.6 |
| 1e6 | 1600x1200 | count_cat(10) | 0.74 | 30.7 | 31.5 | 204 |
| 5e6 | 800x600 | count | 0.48 | 0.19 | 0.67 | 5.4 |
| 5e6 | 800x600 | sum | 0.80 | 0.35 | 1.14 | 17.3 |
| 5e6 | 800x600 | mean | 0.82 | 0.37 | 1.20 | 18.6 |
| 5e6 | 800x600 | min | 0.49 | 0.36 | 0.85 | 20.6 |
| 5e6 | 800x600 | count_cat(10) | 1.64 | 1.78 | 3.42 | 80.6 |
| 5e6 | 1600x1200 | count | 0.72 | 0.79 | 1.51 | 17.6 |
| 5e6 | 1600x1200 | sum | 2.35 | 1.28 | 3.63 | 27.7 |
| 5e6 | 1600x1200 | mean | 2.41 | 1.45 | 3.88 | 23.7 |
| 5e6 | 1600x1200 | min | 1.54 | 1.42 | 2.95 | 33.9 |
| 5e6 | 1600x1200 | count_cat(10) | 3.04 | 34.9 | 38.0 | 395 |
| 1e7 | 800x600 | count | 0.94 | 0.20 | 1.14 | 9.4 |
| 1e7 | 800x600 | mean | 1.50 | 0.34 | 1.84 | 19.9 |
| 1e7 | 800x600 | count_cat(10) | 3.52 | 1.49 | 5.01 | 72.1 |
| 1e7 | 1600x1200 | count | 1.32 | 0.63 | 1.96 | 15.9 |
| 1e7 | 1600x1200 | mean | 4.59 | 1.20 | 5.79 | 24.3 |
| 1e7 | 1600x1200 | min | 3.03 | 1.20 | 4.23 | 22.3 |
| 1e7 | 1600x1200 | count_cat(10) | 5.99 | 29.8 | 35.8 | 369 |

max tracks min within noise. With `--f32` inputs the kernel times are the same as f64 within
about 15% (the kernels are bound by atomics, not loads), and upload halves.

## Findings

- At 800x600 the kernels take about 0.1 ns per point for count and min/max and 0.15 ns for
  sum and mean: 0.9 and 1.5 ms per 1e7 points. NVRTC compile and module load is
  70 to 150 ms once per process.
- Grid size matters more than reduction. At 1600x1200 the accumulators (7.7 MB for count, 31 MB
  for sum/mean) no longer fit in the 6 MB L2, and atomics go to DRAM: mean at 5e6 is 0.8 ms at
  800x600 and 2.4 ms at 1600x1200. Interleaving sum and count in one 16-byte cell (one sector
  per point instead of two) cut that from 3.8 to 2.4 ms. Binning points by tile before
  accumulating (as the Metal `tiled` strategy does) is the next step if this ever matters.
- Readback is the bottleneck for large outputs, but not because of PCIe. A device-to-host copy
  reaches 13.5 GB/s into pinned memory and the same into a reused pageable buffer; the 30 ms
  for the 77 MB count_cat grid at 1600x1200 is page faults on the freshly allocated `Vec`
  (5.8 ms into a reused buffer). An API that reads back into a caller's buffer would fix that
  for streaming and pan/zoom; the same applies to the core CPU path.
- The core CPU numbers for sum/min/max/mean at 1e6 (20 to 35 ms, versus 3 ms for count) look
  high for a 24-thread machine and are worth a look on the core side; at 5e6 they are lower
  than at 1e6, which suggests the auto strategy's per-thread grids and merge dominate there.

## Not done

- No shared-memory privatization or tiling: an 800x600 count grid is 1.9 MB, far above the
  64 KB of shared memory per SM, so it would need tiling first.
- No streams or overlap of upload with aggregation; upload is a plain pageable copy.
- No device-loss handling beyond returning the driver error. The TITAN RTX here drives no
  display, so the kernel watchdog does not apply; on a display GPU a launch is limited to a few
  seconds, which the chunk size keeps far away.
- Built and tested on Linux only. The crate has no CUDA link-time dependency, so it should build
  on macOS and Windows CI and skip its tests there.
