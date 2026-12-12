# datashader-metal experiment notes

The crate and `datashader_rs.metal` were removed after the K7 comparison (`metal-vs-wgpu.md`); the code and the scripts below are in the history up to commit `86aaed7`.

Log of the experiment that became the `datashader-metal` crate and the `datashader_rs.metal`
Python module (formerly `datashader_metal`). The scripts mentioned here now live in
`crates/datashader-py/manual_tests` (`bench_metal.py`, `precision_metal.py`, `tune_metal.py`),
the full precision tables in `datashader-metal-precision.md`. Numbers were measured before the
move and have not been re-run.

An experiment: datashader's 2D point aggregation kernel on the Apple GPU through Metal, written in Rust (objc2-metal, PyO3), verified against `ds.Canvas.points` and benchmarked against datashader and the Rust CPU kernel in `../datashader-rs`.

Measured on an Apple M5 Pro (20 GPU cores, Metal 4, 48 GB unified memory, 18 CPU cores, 16 KB pages). The offline `metal` compiler is not installed (no Xcode); the kernels in `src/kernels.metal` are compiled at runtime with `newLibraryWithSource` and the device, queue, library and pipeline states are cached in a `OnceLock`.

## API

```python
import datashader_metal as dm

grid = dm.points_aggregate(
    x,
    y,
    x_range,
    y_range,
    width,
    height,
    "mean",
    values,
    strategy="auto",
    mapping="offset",
    zero_copy=True,
    timings=False,
)

pts = dm.GpuPoints(x, y, values)  # upload once
grid = pts.aggregate(x_range, y_range, w, h, "mean")  # repeat for any view or canvas size
```

- Reductions `count` (uint32, 0 when empty), `sum`, `mean`, `min`, `max` (float64, NaN when empty). `count` with `values` skips NaN values like `ds.count('col')`.
- Inputs are 1D float32 or float64 arrays. float64 is converted on the CPU (rayon, included in all end-to-end numbers). Ranges are explicit and finite.
- Pixel mapping follows `Point._build_extend`: `int(x * s + t)` with `s = n / (hi - lo)`, inclusive bounds, the upper bound folded into the last bin, NaN and out-of-range points dropped.
- `strategy`: `global` (one global atomic per point), `private` (threadgroup-private histogram, canvas must fit 32 KB, i.e. up to about 90x90), `tiled` (pass 1 counts points per tile, scan, pass 2 bins points into per-tile buckets with one global atomic per tile and chunk, pass 3 one threadgroup histograms each tile and merges), `tg` (private if it fits, else tiled), `auto`. `auto` currently always picks `global` because it was never beaten (see below). `private` and `tiled` exist for count only; other reductions use `global`. Options: `global:groups=N`, `tiled:slices=N`.
- `timings=True` returns `(grid, dict)` with `upload`, `gpu` (command buffer GPUEndTime minus GPUStartTime, summed over submissions), `gpu_wall`, `readback`, `total`, and how each input was uploaded.
- `dm.aligned_empty(n)` returns a page-aligned float32 array for the zero-copy path. `dm.memory_limit(nbytes)` and `dm.chunk_points(n)` configure the safety limits below. `dm.pixel_indices` returns per-point cells for measuring mismatches.

Sum and mean use `atomic<float>` add (MSL 3, available on this GPU). The mean cell holds the float32 sum and a uint32 count; the division happens in float64 on readback. Min and max use the order-preserving float-to-uint key with `atomic_min` and `atomic_max`. No CAS loops exist, so no kernel has an unbounded loop.

## Safety limits

Added after a machine crash during an early large benchmark run (cause unknown).

- Any request whose Metal buffers exceed `memory_limit` (default 2 GiB), the device `maxBufferLength`, or the recommended working set raises `ValueError` before allocating.
- Points are processed in command buffers of at most 2^25 points (the 1e8 count run is 3 submissions of about 3 ms of kernel time each); status and error are checked after every submission and raised as `RuntimeError`.
- Every cell index is clamped to the canvas by the pixel mapping, tile scatter writes are bounds-checked against the bucket length, and tile histogram indices are masked.
- `bench.py` estimates its peak memory per configuration, skips anything above 40% of RAM or above half of free memory, runs one process, and appends each result to `bench_results.jsonl`, skipping recorded configurations on restart.

## Build, test, benchmark

From the repository root (pixi environment `rust`, datashader from conda-forge, Rust from `~/.cargo/bin`). The scripts were run from `crates/datashader-py/manual_tests`; keep them at small sizes and run `scripts/check-mem.sh 8` first.

```
pixi run build         # maturin develop --release
pixi run test          # pytest tests (skips when no Metal device)
pixi run lint          # cargo fmt, clippy, ruff
pixi run -e rust python bench_metal.py            # resumable; sizes 1e6 1e7 2e7 by default
pixi run -e rust python bench_metal.py --report   # markdown tables from bench_results.jsonl
pixi run -e rust python precision_metal.py        # f32 mismatch and sum error tables
```

The CPU baseline is a snapshot of `../datashader-rs` taken after its layout work (default parallel `strategy="auto"`), built from `baseline/datashader-rs` with `maturin develop --release` into the same environment. The original checkout was only copied from.

## Tests

97 tests pass in about 1.5 s. They compare count, sum, min, max and mean against `ds.Canvas.points` on random data with NaN in x, y and values, points on both range bounds, points outside the range, all-outside and empty input, and check the tiled, private and global strategies against each other, chunked against single submissions, float32 against float64 inputs, the zero-copy path, `GpuPoints` over several views for data far from the origin, and the memory guard.

A point whose float64 pixel position is within float32 rounding of a bin edge may land one bin away. The tests find those points explicitly (`ambiguous`) and allow two cell differences per such point in count grids. For data away from edges (`make_centers`) the allowed mismatch is zero and the result is exact. For sum and mean the tests remove ambiguous points and compare with a tolerance scaled by the cell's sum of absolute values (2e-6). Min and max must equal datashader's result rounded to float32.

## Precision

Full tables are in `datashader-metal-precision.md` (2e6 points) and are summarised here.

Pixel assignment, three ways of handling float64 coordinates:

- `f32`: convert x to float32, shader computes `x * s + t` in float32.
- `gpu_offset`: convert x to float32, shader computes `(x - lo) * s`.
- `offset` (default): subtract the range origin in float64 on the CPU during the conversion pass (this is part of the f64-to-f32 pass that exists anyway, not a separate pixel mapping), then the shader computes `(x - lo) * s` in float32. For `GpuPoints` the origin is the data minimum, so any later view is exact relative to it.

Mismatched points against datashader (float64 input, 2e6 points, canvas 600x600):

| data | f32 | gpu_offset | offset |
|---|---:|---:|---:|
| uniform in [0, 1] | 2.8e-05 | 2.8e-05 | 2.8e-05 |
| uniform in [1e3, 1e3+1] | 1.8e-02 | 1.8e-02 | 3.1e-05 |
| uniform in [1e5, 1e5+1] | 9.5e-01 | 9.5e-01 | 2.4e-05 |
| uniform in [1e6, 1e6+1] | 9.99e-01 | 9.99e-01 | 3.3e-05 |
| Web Mercator scale, [-2e7, 2e7] | 2.4e-05 | 1.3e-05 | 1.3e-05 |

Rates grow with canvas size, about 5e-6 at 100x100 and 7e-5 to 8.5e-5 at 2000x2000 for `offset`. In the offset case a mismatched point is always one pixel off and never flips in or out of the range. The `f32` and `gpu_offset` mappings are only usable when the range starts near zero relative to its width: once the coordinate magnitude over the range width exceeds about 1e3, float32 cannot resolve the bins at all (offsets up to 63 pixels at 2000x2000 for a 1e6 origin). `gpu_offset` is no better than `f32` because the loss happens when the input is rounded to float32, not in the arithmetic. With float32 input arrays the inputs are already rounded, and the mismatch against datashader on the same rounded values is 0 for data in [0, 1] and 6% to 12% for data in [1e3, 1e3+1] (600x600 and 2000x2000), since the rounding of the data itself moved the points. That is a property of passing float32 data, not of the kernel.

Count in the end-to-end benchmark (float64 input, `offset`): 6 to 90 points moved per 1e6 to 2e7 points at 100x100 and 28 to 546 at 600x600, up to 1716 at 2000x2000 with 2e7 points, a rate of 1e-5 to 1e-4.

Count, min and max are otherwise exact relative to the float32 inputs. Sum and mean accumulate in float32 with atomic adds in a nondeterministic order:

| points | canvas | points per cell | max error / sum of absolute values (same assignments, same f32 inputs) |
|---|---|---:|---:|
| 1e6 | 100x100 | 100 | 6e-07 (positive), 2e-07 (signed) |
| 1e7 | 100x100 | 1000 | 1.8e-06 |
| 1e7 | 600x600 | 28 | 4e-07 |

Against datashader the same quantity differs only in cells where a moved point changed the count. With cancelling (signed) values the plain relative error of a cell can be 1e-3 to 3e-2 because the exact sum is near zero; scaled by the cell's absolute sum it stays at 1e-7 to 1e-6. The error grows with the number of points per cell. In an extreme single-cell test, summing n copies of 1.1 in float32 has a relative error of 1e-5 at 1e3 points, 9e-4 at 1e5, 1e-2 at 1e6 and 7e-2 at 1e7, because adding a small value to a large float32 sum drops bits (the atomic accumulator has no compensation). Datashader's float64 sum has none of this. Use sum and mean on the GPU only when cells hold fewer than about 1e4 points or errors of a few 1e-4 are acceptable. A fixed-point or two-level (threadgroup partial, then global) accumulation would fix it and is not implemented.

## Benchmarks

float64 numpy input, best of 5 to 7 repeats (3 at 1e8), datashader called after a warm-up. Times in ms. `e2e` is the whole call: conversion to float32, upload, launch, kernel, readback. `gpu` is kernel time from the command buffer timestamps. `resident` is `GpuPoints.aggregate` with the data already on the device. `rust par` is `datashader_rs` with `parallel=True`, which in this snapshot runs its own strategy selection. 600x600 canvas, uniform data (full tables, including clustered data and 100x100 and 2000x2000, come from `bench.py --report` and are in `bench_results.jsonl`):

| points | red | datashader | rust par | metal e2e (f64 in) | metal gpu | metal resident e2e |
|---|---|---:|---:|---:|---:|---:|
| 1e6 | count | 1.20 | 0.32 | 1.46 | 0.07 | 0.56 |
| 1e6 | mean | 2.55 | 2.20 | 2.51 | 0.52 | 0.80 |
| 1e7 | count | 10.50 | 1.48 | 7.97 | 1.08 | 1.29 |
| 1e7 | mean | 18.13 | 6.41 | 12.61 | 1.97 | 2.61 |
| 2e7 | count | 20.75 | 2.43 | 15.31 | 2.09 | 3.39 |
| 2e7 | mean | 34.60 | 10.80 | 23.75 | 2.90 | 4.40 |
| 1e8 | count | 101.77 | 10.23 | 79.73 | 9.58 | 7.00 |

Large canvas (2000x2000, uniform), where datashader is slowest:

| points | red | datashader | rust par | metal e2e | metal gpu | metal resident e2e |
|---|---|---:|---:|---:|---:|---:|
| 1e7 | count | 20.85 | 5.92 | 10.60 | 2.03 | 3.19 |
| 1e7 | mean | 81.19 | 14.07 | 15.51 | 3.45 | 6.79 |
| 2e7 | count | 46.32 | 8.87 | 18.21 | 4.14 | 5.82 |
| 2e7 | mean | 154.66 | 17.65 | 29.93 | 7.21 | 10.48 |

Interactive zoom, 1e7 clustered points, 600x600 mean, mean over 20 successively tighter views:

| path | ms per frame |
|---|---:|
| datashader | 24.60 |
| rust parallel | 5.65 |
| metal, stateless (float64 in) | 13.91 |
| metal, resident `GpuPoints` | 1.75 |

### Strategies

Count kernel time in ms, resident data (from `bench.py`, 1e7 and 2e7 points, uniform | clustered):

| points | canvas | global | private | tiled |
|---|---|---|---|---|
| 1e7 | 64x64 | 0.79 \| 0.59 | 0.51 \| 0.30 | 0.92 \| 1.02 |
| 1e7 | 100x100 | 0.33 \| 0.28 | (tiled) 1.12 \| 1.10 | 1.17 \| 1.10 |
| 1e7 | 600x600 | 0.60 \| 0.44 | (tiled) 1.11 \| 2.67 | 1.18 \| 2.73 |
| 1e7 | 2000x2000 | 2.01 \| 0.62 | (tiled) 1.34 \| 2.13 | 1.28 \| 2.09 |
| 2e7 | 600x600 | 1.18 \| 0.88 | (tiled) 2.33 \| 3.12 | 2.33 \| 3.09 |
| 2e7 | 2000x2000 | 3.98 \| 1.18 | (tiled) 2.35 \| 4.21 | 2.37 \| 4.14 |

The global-atomic kernel is the right default. Threadgroup-private histograms win only for canvases that fit in 32 KB (64x64: 0.51 against 0.79 ms) and the whole 64x64 case is a fraction of a millisecond either way. Tiled binning loses until the canvas is large and the data uniform: at 2000x2000 uniform it is 1.5x to 1.7x faster than global (1.28 against 2.01 ms at 1e7, 2.37 against 3.98 at 2e7), because there the 16 MB output no longer stays in cache and global atomics scatter. On clustered data global atomics stay faster (0.62 against 2.09 ms) because the hot cells are cache resident, and tiling adds three extra passes. Contention is not the problem on this GPU: 1e7 points in a single cell take 1.6 ms with global atomics (the hardware coalesces them), against 13 ms for private and tiled at 600x600 when all points hit one tile. The gain from tiling at 2000x2000 is real but small and is lost to the upload cost end to end, so `auto` does not select it. A size-based switch to tiled for uniform large canvases is possible but clustering would need to be detected, which is not worth it here.

### Where time goes, and zero copy

600x600 count, uniform data, ms (`bench.py` memory section):

| points | path | upload | gpu | readback | rest | total |
|---|---|---:|---:|---:|---:|---:|
| 1e7 | float64 in, convert (offset) | 6.24 | 0.67 | 0.24 | 2.18 | 9.32 |
| 1e7 | float32 in, copy | 5.81 | 0.68 | 0.16 | 2.25 | 8.90 |
| 1e7 | float32, page aligned, zero copy | 0.01 | 1.43 | 0.16 | 0.80 | 2.42 |
| 1e7 | resident | 0 | 0.60 | 0.20 | 0.38 | 1.17 |
| 2e7 | float64 in, convert (offset) | 12.36 | 2.07 | 0.23 | 3.23 | 17.89 |
| 2e7 | float32 in, copy | 11.65 | 2.28 | 0.29 | 2.98 | 17.19 |
| 2e7 | float32, page aligned, zero copy | 0.02 | 1.19 | 0.23 | 1.64 | 3.08 |
| 2e7 | resident | 0 | 1.18 | 0.18 | 0.47 | 1.85 |

- Upload dominates a stateless call: 6 ms per 1e7 points, about 70% of the end-to-end time, and it is CPU memory bandwidth for the f64-to-f32 conversion or the copy into a shared buffer. The kernel is 1 to 2 ms. Converting float64 costs the same as copying float32 because both are limited by the write bandwidth of the new buffer. This is why the stateless path is no faster than datashader's numba loop at 1e6, only 1.0x to 1.3x faster at 1e7 to 1e8 for count at small and medium canvases, and slower than the multi-core CPU kernel.
- `newBufferWithBytesNoCopy` needs a page-aligned pointer and the length rounded to the page size (16 KB). Fresh numpy arrays are page aligned in practice once they are large (arrays of 1e4 elements and up were aligned in 20 of 20 trials, because malloc uses mmap for large allocations; 1e3 elements never) but their `nbytes` is almost never a multiple of the page size, so the mapping would cover memory the array does not own. The module therefore only wraps arrays from `dm.aligned_empty`, which are mmap regions rounded up to whole pages. Pandas columns and numpy arrays are not wrapped, they are copied (the call reports `copied`).
- A zero-copy float32 array removes the upload entirely (0.01 ms), and a stateless call drops from 8.9 ms to 2.4 ms at 1e7. The kernel time in that row (1.43 ms at 1e7, 1.19 at 2e7) is not consistently different from the other rows (0.67 to 2.28 ms) and varies run to run; I did not investigate it. The array stays shared with the GPU, so writes from Python are visible to later `GpuPoints.aggregate` calls (verified).
- Zero copy is incompatible with the `offset` mapping, which needs a shifted copy, so zero copy requires `mapping="f32"` and is only accurate when the data is near the origin relative to the view width (see Precision). That makes the persistent copy with the shift (`GpuPoints` default) the better design for zooming into data far from the origin: it pays 7.7 ms once at 1e7 points (14.9 ms at 2e7) and every later view costs 1.2 to 2.6 ms including readback.
- Readback is negligible (0.2 ms for a 600x600 grid) because the output is a shared buffer read in place. The rest column (0.4 to 3 ms) is output buffer allocation, encoding and launch latency, which is why the 1e6 stateless call (1.4 ms) is dominated by fixed costs.

### Where the GPU wins and loses

Ratios below are from all recorded configurations (uniform and clustered; `bench_results.jsonl`).

- Stateless calls from float64 arrays against datashader: slower at 1e6 points (1.1x to 1.8x the time), 0.8x to 1.0x at 1e7 to 2e7 on 100x100 and 600x600 canvases for count, and 0.4x to 0.5x for count at 2000x2000. Mean at 2000x2000 is the best case, 5x faster (15.5 against 81.2 ms at 1e7, 29.9 against 154.7 at 2e7), because datashader's mean is slow on a large grid. The stateless call is bound by the upload (see below), not by the kernel.
- Stateless calls against the multi-core Rust kernel: the GPU is slower in every configuration (for example 1e7 count at 600x600: 8.0 against 1.5 ms), except mean at 2000x2000 where they are close (15.5 against 14.1 ms at 1e7, 29.9 against 17.7 ms at 2e7: still slower). The CPU kernel needs no upload and the 18 CPU cores have more bandwidth to the data than the single conversion pass.
- Resident data against the Rust kernel, ratio of times (below 1 means the GPU is faster). Count: 0.4x to 0.9x on 2000x2000, 0.7x to 0.9x on most 600x600 and 100x100 cases at 1e7 and above, but 1.4x to 1.5x slower at 1e6 and 1.4x slower for 2e7 uniform at 600x600 (3.4 against 2.4 ms) and 1.1x for 1e7 uniform at 100x100. Mean: 0.3x to 0.7x on 600x600 and 2000x2000 (for example 1e7 uniform 2000x2000, 6.8 against 14.1 ms), 1.1x to 1.8x slower on 100x100. The GPU therefore wins for mean and for large canvases, loses on small canvases where the CPU kernel's grid stays in cache, and is roughly even for count. At 1e8 points count at 600x600 resident takes 7.0 ms against 10.2 ms.
- Resident data against datashader: 6x to 15x faster for count at 1e7 to 2e7 on 600x600 and 8x to 15x faster for mean at 2000x2000.
- The zoom loop is where the GPU is useful: 1.75 ms per frame resident against 5.65 ms for the Rust kernel and 24.6 ms for datashader at 1e7 clustered points, 600x600 mean. It is a mean reduction on a data set that stays on the device.
- The kernel itself is fast (1.1 ms for 1e7 points at 600x600 count, about 9 Gpoints/s, 2 ms for mean). The resident end-to-end time is 0.4 to 3 ms above the kernel time, from output buffer allocation, encoding, launch latency and readback. For count at 1e6 points that fixed cost is larger than the kernel.

## Deviations and negative results

- No tuning of the tile or group counts brought the private and tiled strategies ahead of global atomics in general; `auto` is `global`. The strategy table above is the evidence.
- The `gpu_offset` mapping is no better than plain `f32`; it is kept only so that the comparison is reproducible.
- Float32 atomic sums lose precision with many points per cell (see Precision). No fixed-point or compensated path was built.
- The persistent-buffer zoom case and the zero-copy case need float32 data and an aligned allocation respectively. Plain numpy arrays cannot be wrapped safely.
- 1e8 points were run only once, for count at 600x600 on uniform data (estimated peak 6.6 GB). Mean at 1e8 and the clustered or other canvas sizes at 1e8 were not run.
- No dask, no categorical aggregation, no `var`, `std`, `first`, `last`, `any`, no antialiasing, no non-linear axes. Output is a plain numpy array, not an `xr.DataArray`.

## What remains

Compensated or fixed-point sums for mean and sum, a two-level accumulation for contended cells, a size and data dependent `auto` that selects tiled for large uniform canvases, wrapping arbitrary page-aligned input safely, categorical count (`by`), and an xarray wrapper.
