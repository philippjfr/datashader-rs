# wgpu on Metal against datashader-metal (K7)

PLAN.md K7: is the native wgpu host on the shared WGSL within about 1.5x of `datashader-metal` on resident data on the laptop? If so, Metal is retired.

Machine: laptop, Apple M5 Pro (unified memory, 48 GB), macOS, wgpu 31 on its Metal backend, rustc 1.94. Data: the five gaussian blobs of the datashader-wgpu bench example, float64 x, y and values, both sides uploading with an f64 origin offset (`Mapping::Offset` for Metal). Each call is timed wall clock from request to a decoded host grid, median of 21 after 300 ms of warm-up; GPU is kernel time (wgpu timestamp queries, Metal `GPUEndTime - GPUStartTime`); upload is the median of 5. "Cells off core" counts cells that differ from `datashader_core::aggregate` (counts exactly, floats beyond 1e-3 relative): both GPU paths bin in f32, so a point within f32 rounding of an edge lands one bin away, and the two agree with each other.

Reproduce at commit `86aaed7` (the example and datashader-metal were removed afterwards): `cargo run -p datashader-wgpu --release --example metal -- 1e6 5e6 1e7` (run `scripts/check-mem.sh 4` first).

## Rust, resident points

| points | canvas | reduction | metal wall | metal GPU | metal readback | wgpu wall | wgpu GPU | wgpu readback | wgpu / metal (wall) | cells off core (metal / wgpu) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1e6 | | upload (f64, x y v) | 1.96 | | | 5.92 | | | 3.01x | |
| 1e6 | 800x600 | count | 0.65 | 0.07 | 0.20 | 0.53 | 0.06 | 0.18 | 0.81x | 72 / 72 |
| 1e6 | 800x600 | sum | 0.86 | 0.13 | 0.31 | 1.03 | 0.18 | 0.47 | 1.20x | 71 / 70 |
| 1e6 | 800x600 | mean | 0.94 | 0.13 | 0.34 | 1.00 | 0.18 | 0.45 | 1.06x | 72 / 72 |
| 1e6 | 800x600 | max | 0.80 | 0.13 | 0.27 | 0.59 | 0.06 | 0.22 | 0.73x | 13 / 13 |
| 1e6 | 1600x1200 | count | 0.94 | 0.09 | 0.31 | 0.72 | 0.08 | 0.29 | 0.76x | 142 / 142 |
| 1e6 | 1600x1200 | sum | 1.52 | 0.16 | 0.64 | 1.65 | 0.21 | 0.95 | 1.09x | 146 / 144 |
| 1e6 | 1600x1200 | mean | 1.63 | 0.18 | 0.67 | 1.81 | 0.22 | 1.02 | 1.11x | 146 / 144 |
| 1e6 | 1600x1200 | max | 1.05 | 0.09 | 0.43 | 1.03 | 0.09 | 0.52 | 0.98x | 50 / 50 |
| 1e6 | 800x600 | count, deep zoom | 0.58 | 0.03 | 0.19 | 0.52 | 0.04 | 0.19 | 0.90x | 0 / 0 |
| 1e6 | 800x600 | mean, all in one cell | 1.36 | 0.70 | 0.27 | 2.31 | 1.38 | 0.50 | 1.70x | |
| 5e6 | | upload (f64, x y v) | 6.94 | | | 21.61 | | | 3.11x | |
| 5e6 | 800x600 | count | 0.91 | 0.30 | 0.20 | 0.89 | 0.30 | 0.21 | 0.98x | 404 / 404 |
| 5e6 | 800x600 | sum | 1.37 | 0.56 | 0.33 | 1.92 | 0.99 | 0.49 | 1.40x | 408 / 410 |
| 5e6 | 800x600 | mean | 1.30 | 0.54 | 0.31 | 1.95 | 0.99 | 0.50 | 1.50x | 408 / 410 |
| 5e6 | 800x600 | max | 0.95 | 0.30 | 0.25 | 0.90 | 0.29 | 0.26 | 0.95x | 29 / 29 |
| 5e6 | 1600x1200 | count | 1.30 | 0.37 | 0.36 | 1.07 | 0.36 | 0.29 | 0.82x | 803 / 803 |
| 5e6 | 1600x1200 | sum | 2.40 | 0.58 | 0.92 | 2.80 | 0.88 | 1.25 | 1.16x | 818 / 812 |
| 5e6 | 1600x1200 | mean | 1.99 | 0.59 | 0.65 | 2.58 | 0.87 | 1.11 | 1.29x | 815 / 808 |
| 5e6 | 1600x1200 | max | 1.39 | 0.35 | 0.46 | 1.30 | 0.36 | 0.53 | 0.94x | 148 / 148 |
| 5e6 | 800x600 | count, deep zoom | 0.77 | 0.17 | 0.20 | 0.89 | 0.31 | 0.19 | 1.15x | 0 / 0 |
| 5e6 | 800x600 | mean, all in one cell | 4.23 | 3.47 | 0.26 | 7.88 | 6.87 | 0.49 | 1.86x | |
| 1e7 | | upload (f64, x y v) | 13.16 | | | 44.94 | | | 3.42x | |
| 1e7 | 800x600 | count | 1.16 | 0.57 | 0.20 | 1.17 | 0.59 | 0.18 | 1.01x | 692 / 692 |
| 1e7 | 800x600 | sum | 1.91 | 1.13 | 0.31 | 2.80 | 1.83 | 0.51 | 1.47x | 690 / 690 |
| 1e7 | 800x600 | mean | 1.91 | 1.09 | 0.32 | 2.77 | 1.83 | 0.51 | 1.45x | 687 / 687 |
| 1e7 | 800x600 | max | 1.26 | 0.59 | 0.26 | 1.18 | 0.58 | 0.23 | 0.94x | 26 / 26 |
| 1e7 | 1600x1200 | count | 1.61 | 0.69 | 0.35 | 1.37 | 0.67 | 0.29 | 0.85x | 1380 / 1380 |
| 1e7 | 1600x1200 | sum | 2.48 | 1.07 | 0.66 | 3.65 | 1.72 | 1.23 | 1.47x | 1396 / 1393 |
| 1e7 | 1600x1200 | mean | 2.65 | 1.13 | 0.67 | 3.36 | 1.70 | 1.12 | 1.27x | 1396 / 1392 |
| 1e7 | 1600x1200 | max | 1.72 | 0.69 | 0.48 | 1.57 | 0.66 | 0.49 | 0.91x | 137 / 137 |
| 1e7 | 800x600 | count, deep zoom | 0.97 | 0.35 | 0.21 | 1.21 | 0.64 | 0.19 | 1.25x | 0 / 0 |
| 1e7 | 800x600 | mean, all in one cell | 7.70 | 6.92 | 0.27 | 14.81 | 13.77 | 0.50 | 1.92x | |

Count and max run at parity or faster on wgpu (0.73x to 1.01x). Sum and mean are 1.06x to 1.50x: Metal adds `atomic<float>`, wgpu the 96-bit fixed-point sum over three u32 atomics, five words per cell. The kernel is about 1.6x slower for that, and its readback moves 2.5x the bytes, but it is exact and order-independent where Metal's f32 accumulation is not. With every point in one cell, the worst case for atomic contention, mean is 1.7x to 1.9x. Upload is about 3x slower because wgpu also computes and uploads the f32 residuals of the coordinates (for deep zooms) and scans values for the fixed-point exponent; a parallel residual pass only saved 15 to 30% of it, so I left it alone.

## Readback decode

Before this change, decoding the fixed-point sums ran on one thread, and at 1e6 points sum and mean were 1.9x (800x600) to 3.4x (1600x1200) slower than Metal while their kernels were within 1.5x. Decoding the 38 MB of a 1600x1200 sum took 3.2 ms, more than the kernel and the copy together. `aggregate` now decodes sums over threads like the upload, which brings 1600x1200 sum and mean to 1.1x at 1e6 points. Min and max keys are one word per cell and stay on one thread, where they were faster.

## Python, resident points

`datashader_rs.metal.GpuPoints(...).aggregate` against `datashader_rs.gpu.Points(...).aggregate`, same data, wall clock per call including the numpy grid, median of 21 (ms):

| points | canvas | reduction | metal | wgpu | wgpu / metal |
|---|---|---|---|---|---|
| 1e6 | | upload | 1.86 | 5.71 | 3.07x |
| 1e6 | 800x600 | count | 1.10 | 0.78 | 0.71x |
| 1e6 | 800x600 | sum | 1.25 | 1.20 | 0.97x |
| 1e6 | 800x600 | mean | 1.33 | 1.29 | 0.97x |
| 1e6 | 800x600 | max | 1.03 | 0.94 | 0.91x |
| 1e6 | 1600x1200 | count | 1.67 | 1.37 | 0.82x |
| 1e6 | 1600x1200 | sum | 1.63 | 1.77 | 1.09x |
| 1e6 | 1600x1200 | mean | 1.55 | 1.68 | 1.08x |
| 1e6 | 1600x1200 | max | 1.04 | 1.02 | 0.99x |
| 5e6 | | upload | 7.36 | 31.77 | 4.32x |
| 5e6 | 800x600 | count | 1.05 | 1.03 | 0.99x |
| 5e6 | 800x600 | sum | 1.65 | 1.99 | 1.21x |
| 5e6 | 800x600 | mean | 1.70 | 2.13 | 1.25x |
| 5e6 | 800x600 | max | 1.14 | 1.25 | 1.10x |
| 5e6 | 1600x1200 | count | 1.90 | 1.59 | 0.84x |
| 5e6 | 1600x1200 | sum | 1.86 | 2.67 | 1.43x |
| 5e6 | 1600x1200 | mean | 1.99 | 2.67 | 1.34x |
| 5e6 | 1600x1200 | max | 1.45 | 1.31 | 0.90x |
| 1e7 | | upload | 12.22 | 34.15 | 2.79x |
| 1e7 | 800x600 | count | 1.48 | 1.47 | 0.99x |
| 1e7 | 800x600 | sum | 2.17 | 3.14 | 1.45x |
| 1e7 | 800x600 | mean | 2.15 | 3.18 | 1.48x |
| 1e7 | 800x600 | max | 1.52 | 1.41 | 0.93x |
| 1e7 | 1600x1200 | count | 2.24 | 1.81 | 0.81x |
| 1e7 | 1600x1200 | sum | 2.62 | 3.57 | 1.36x |
| 1e7 | 1600x1200 | mean | 2.52 | 3.59 | 1.42x |
| 1e7 | 1600x1200 | max | 1.76 | 1.63 | 0.93x |

## Verdict

wgpu on Metal is within 1.5x of datashader-metal on resident data for every reduction and size measured, and faster for count and max. It loses on stateless calls (upload about 3x) and under extreme contention (1.9x), and in exchange has count_cat, exact sums, deep-zoom residuals and the same kernels as the browser and Linux. By the rule in PLAN.md K7, Metal is retired.
