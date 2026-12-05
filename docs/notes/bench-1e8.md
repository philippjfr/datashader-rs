# 100M points across every path

How each aggregation and selection path does at 1e8 points, and where the ones that do not
make it stop. This is a manual benchmark, outside the test suites (which stay at or below 5e6
points); the scripts are in `manual_tests/bench-1e8`.

## Setup

- Desktop: AMD Ryzen 9 5900X (12 cores, 24 threads), 64 GB, NVIDIA TITAN RTX 24 GB (Turing,
  sm_75), driver 580.178.04, CUDA 12.3, Linux Mint 21.2 (kernel 5.15). Other agents were
  building and testing at the same time (load average 7 to 11), so CPU numbers carry noise.
- rustc 1.100.1, release profile with fat LTO; rayon 1.12 (24 threads); wgpu 31 on Vulkan;
  cudarc 0.19 (NVRTC); datashader 0.19.1 with pandas 3.1.1 and numpy 2.5.5 on Python 3.13.
- Data: 1e8 points, five Gaussian blobs (90%) plus uniform noise over [-8, 8]^2 in random row
  order, x/y as f64 and f32, one f64 value column, 10 category codes. Canvas range [-8, 8]^2.
- Branches: core and CUDA from `main` (2d1b526); native wgpu from PR #13 (5916b36); spatial
  index from PR #9 (571aace); selection bitmask from PR #12 (3f965fe). Those three PRs have
  since merged; the benchmark crate still pins the commits that were measured.
- Times are the median of 5 after a warm-up, in ms. Every Rust binary was built twice
  (separate target directories) and both builds were run; the tables show the mean of the
  two. They agree within 10% except where noted.
- Memory: "extra peak" is the peak RSS a call adds on top of what is resident, measured in a
  separate pass with `MALLOC_MMAP_THRESHOLD_=65536` so freed blocks are not reused.

The desktop flips bits in RAM. The first copy of the dataset had 31 category codes and 23
x_f32 values corrupted, in clusters a few KB wide, with single high bits set (a code 3 read
back as 67). I regenerated it, `gen_data.py` now validates the columns against each other
and writes `SHA256SUMS`, and the Python and browser runs used the clean copy. The Rust runs
used the first copy; 54 wrong values out of 1e8 do not move the timings.

## Summary

| path, f64 input | 800x600 count | mean | count_cat | 1600x1200 count | mean | count_cat |
|---|---:|---:|---:|---:|---:|---:|
| Rust core, rayon | 63 | 197 | 306 | 88 | 237 | 684 |
| Rust core, serial | 626 | 780 | 904 | 645 | 785 | 1680 |
| CUDA, kernel + readback | 9.4 | 16.7 | 29.8 | 12.3 | 38.8 | 89 |
| native wgpu, aggregate + readback | 5.1 | 20.8 | 30.6 | 11.9 | 43.5 | 112 |
| Python datashader (numba), range of 2 runs | 270-590 | 550-600 | 850-1110 | 285-350 | 830-1220 | 1360-1730 |
| browser WebGPU (datashader.js, f32 in) | 63 | 435 | 94 | 69 | 443 | 143 |
| browser WASM (datashader-wasm, one thread) | 445 | 668 | 843 | 829 | 2318 | 3668 |
| browser JS CPU | 1365 | 1416 | 2015 | 871 | 2077 | 5135 |

Every path runs at 1e8 points. The only one that fails with its defaults is CUDA, whose
2 GiB memory limit refuses f64 columns; WASM in the browser stops between 2.5e8 and 3e8
points.

Moving 1e8 points to the GPU costs more than aggregating them: CUDA uploads f64 x, y and
values in about 200 ms (f32 in about 100 ms), native wgpu takes about 1 s for any input
because it converts to f32 offsets on the host through mapped staging buffers, and
datashader.js takes 2.7 s in the browser.

## Rust core on the CPU

`datashader_core::aggregate` and `count_cat` with `Options::parallel()` and `serial()`;
strategy is what `Strategy::AUTO` picked.

| canvas | reduction | f64 rayon | f64 serial | f32 rayon | f32 serial | extra peak MB | strategy |
|---|---|---:|---:|---:|---:|---:|---|
| 800x600 | count | 63 | 626 | 75 | 661 | 13 | Grid U8 |
| 800x600 | mean | 197 | 780 | 175 | 820 | 59 | Tiled Packed |
| 800x600 | count_cat(10) | 306 | 904 | 285 | 659 | 439 | |
| 1600x1200 | count | 88 | 645 | 77 | 662 | 43 | Grid U8 |
| 1600x1200 | mean | 237 | 785 | 186 | 779 | 72 | Tiled Packed |
| 1600x1200 | count_cat(10) | 684 | 1680 | 643 | 1750 | 1757 | |

count_cat is the weak spot: it scales 2.5x on 24 threads where count scales 7 to 10x, and the
parallel version holds one full `height x width x ncat` u32 grid per thread, 1.76 GB extra at
1600x1200. At 1e6 points the parallel count_cat is slower than the serial one (198 vs 45 ms
at 1600x1200), because allocating and merging 24 grids costs more than the binning.

## CUDA (`crates/datashader-cuda`, main)

| canvas | reduction | f64 kernel | readback | kernel + readback | f32 kernel + readback |
|---|---|---:|---:|---:|---:|
| 800x600 | count | 9.1 | 0.26 | 9.4 | 11.2 |
| 800x600 | mean | 16.2 | 0.44 | 16.7 | 16.3 |
| 800x600 | count_cat(10) | 28.0 | 1.8 | 29.8 | 29.6 |
| 1600x1200 | count | 11.6 | 0.75 | 12.3 | 12.3 |
| 1600x1200 | mean | 37.4 | 1.4 | 38.8 | 37.9 |
| 1600x1200 | count_cat(10) | 50.8 | 38.5 | 89 | 86 |

Upload: f64 x, y, values 190 to 230 ms (the two builds differ here, 188 and 232 ms; PCIe
copies from pageable memory vary), codes 32 ms; f32 x, y, values 95 to 110 ms. Device memory
in use with f64 columns and codes: 3.5 GB of 24 GB. Peak host RSS 2.9 GB.

Fails at the default memory limit: `the point columns needs 2400000000 bytes of device memory,
above the limit of 2147483648 bytes (see set_memory_limit)`. With the limit raised to 16 GiB
everything runs. The count_cat readback at 1600x1200 (77 MB) takes as long as the kernel.

## Native wgpu (`crates/datashader-wgpu`, PR #13)

Vulkan on the TITAN RTX, kernel time from GPU timestamp queries. Points are uploaded once as
f32 offsets with codes (1.6 GB on the device).

| canvas | reduction | kernel | aggregate (wall) | readback | aggregate + readback |
|---|---|---:|---:|---:|---:|
| 800x600 | count | 4.5 | 4.6 | 0.37 | 5.1 |
| 800x600 | mean, fixed point | 19.0 | 19.1 | 1.6 | 20.8 |
| 800x600 | mean, f32 CAS | 66.8 | 67.2 | 1.4 | 68.7 |
| 800x600 | count_cat(10) | 27.4 | 27.6 | 2.8 | 30.6 |
| 1600x1200 | count | 10.5 | 10.6 | 1.2 | 11.9 |
| 1600x1200 | mean, fixed point | 36.9 | 37.1 | 6.2 | 43.5 |
| 1600x1200 | mean, f32 CAS | 34.6 | 35.0 | 5.0 | 40.1 |
| 1600x1200 | count_cat(10) | 48.4 | 48.7 | 57 | 112 |

f32 input gives the same kernel times. Upload of x, y, values and codes: 1.02 s from f64,
0.95 s from f32. Peak host RSS 4.0 GB (the input plus mapped staging).

The f32 CAS mean, the scheme the datashader.js WebGPU backend uses, drops values that lose 64
compare-and-swap races: 1.77M of 1e8 at 800x600, where the densest blob puts about 150K points
in its central pixel, and about 10 at 1600x1200. The fixed-point mean drops nothing and is 3.5x
faster at 800x600.

## Spatial index (`GridIndex`, PR #9)

Build and every query run on one thread. The scan columns test every point, serially
(`GridIndex::select_scan`) and over rayon in 64-row blocks (in the benchmark script).

| | f64 | f32 |
|---|---:|---:|
| build | 1.2-1.5 s | 1.2-1.5 s |
| index size | 467 MB (4.7 B/point) | 467 MB |
| extra peak during build | 890 MB | 890 MB |

| query (f64) | selected | index | scan, 1 thread | scan, rayon |
|---|---:|---:|---:|---:|
| lasso 1%, 100 vertices | 1.0M | 7.1 | 642 | 41 |
| lasso 30%, 200 vertices | 30M | 136-178 | 2040 | 116 |
| box | 32M | 51 | 558 | 38 |
| kNN k=10, dense spot | 10 | 0.09-0.34 | | |
| kNN k=10, empty corner | 10 | 0.002 | | |

f32 coordinates give about the same numbers (one f32 lasso 1% run read 17 ms, the others 6 to 7.5). The 1% lasso is 6x faster than a parallel scan, but at
30% the single-threaded query loses to a parallel scan, and the box is about even.

## Selection bitmask (PR #12)

12.5 MB raw mask for 1e8 rows.

| operation | ms |
|---|---:|
| predicate value > 5 (39% selected), rayon / serial | 19 / 37 |
| predicate -1 <= value <= 1, rayon / serial | 18 / 42 |
| a & b, a \| b, !a (new mask) | 1.0-1.3 |
| a &= b in place | 0.6 |
| popcount | 0.64 |
| to_indices (16.7M rows) | 42 |

| mask | selected | encoded | encode | decode |
|---|---:|---:|---:|---:|
| lasso, ellipse (scattered rows) | 16.7M | 12.5 MB | 3.2 | 1.05 |
| small lasso (scattered, 0.19%) | 187K | 0.38 MB | 3.0 | 0.9 |
| predicate value > 5 | 39.5M | 12.5 MB | 3.2 | 1.05 |
| lasso & predicate | 7.1M | 12.5 MB | 3.2 | 0.9 |
| contiguous 30% | 30M | < 0.01 MB | 0.65 | 0.6 |

Rows are in random order, so a lasso and a predicate both give scattered masks that do not
compress; the encoding only wins on sparse masks and runs.

## Python datashader (numba)

`cvs.points(df, 'x', 'y', agg)` on a pandas frame with a categorical column. dask is not in
the pixi environments, so there is no dask row. Two runs, which differ by up to 2x under the
machine's load:

| canvas | reduction | f64 | f32 | extra peak MB |
|---|---|---:|---:|---:|
| 800x600 | count | 274-588 | 293-329 | 2 |
| 800x600 | mean | 549-600 | 497-554 | 13 |
| 800x600 | count_cat(10) | 849-1106 | 574-867 | 114 |
| 1600x1200 | count | 285-333 | 316-350 | 7 |
| 1600x1200 | mean | 832-1217 | 660-1188 | 53 |
| 1600x1200 | count_cat(10) | 1361-1731 | 1305-1495 | 169 |

## Browser (datashader.js in headless Chromium)

Chromium 159 (Playwright headless shell) with the Linux flags from PR #11 (ANGLE on Vulkan,
blocklist ignored), so WebGPU runs on the TITAN RTX: adapter `nvidia turing`,
`maxStorageBufferBindingSize` 2 GiB - 4, `maxBufferSize` 4 GiB - 4. Each backend and size gets a
fresh page that fetches the f32 x, y, values and u8 codes (1.3 GB at 1e8, about 2.2 s from
localhost), then times `ds.upload` once, `cvs.points(pts, null, {agg})` as median of 5 after a
warm-up, and a chunked upload: the first 1e7 rows with `capacity: n`, the rest through
`Points.write` in 1e7-row chunks, then one count. Single run per size, so these carry more
noise than the Rust tables.

| backend | points | upload | 800x600 count | mean | count_cat | 1600x1200 count | mean | count_cat | chunked upload + count |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WebGPU | 1e7 | 185 | 11 | 51 | 23 | 16 | 57 | 72 | 210 |
| WebGPU | 2.5e7 | 432 | 17 | 112 | 30 | 22 | 118 | 131 | 760 |
| WebGPU | 5e7 | 868 | 30 | 225 | 87 | 38 | 226 | 196 | 2052 |
| WebGPU | 1e8 | 2678 | 63 | 435 | 94 | 69 | 443 | 143 | 3348 |
| WebGPU | 2.5e8 | 4563 | 138 | 1047 | 161 | 147 | 1055 | 259 | 9247 |
| WebGPU | 3e8 | 6099 | 163 | 1270 | 178 | 166 | 1254 | 235 | 15783 |
| WASM | 1e7 | 149 | 64 | 74 | 130 | 65 | 112 | 363 | 212 |
| WASM | 2.5e7 | 739 | 122 | 191 | 286 | 142 | 308 | 503 | 332 |
| WASM | 5e7 | 724 | 223 | 334 | 327 | 275 | 385 | 831 | 580 |
| WASM | 1e8 | 1198 | 445 | 668 | 843 | 829 | 2318 | 3668 | 2878 |
| WASM | 2.5e8 | 3170 | 1198 | 1724 | 1983 | 1424 | 2038 | 6721 | 3540 |
| WASM | 3e8 | fails | | | | | | | fails |
| JS CPU | 1e7 | 110 | 241 | 256 | 263 | 199 | 637 | 405 | 156 |
| JS CPU | 2.5e7 | 267 | 292 | 361 | 466 | 232 | 404 | 702 | 628 |
| JS CPU | 5e7 | 297 | 547 | 700 | 744 | 735 | 2017 | 2140 | 1217 |
| JS CPU | 1e8 | 581 | 1365 | 1416 | 2015 | 871 | 2077 | 5135 | 3562 |

Above 1e8 the page repeats the 1e8 columns, so 2.5e8 and 3e8 are a probe of the limits, not
new data.

- WASM fails at 3e8 points, in `upload` and in the chunked upload alike:
  `Error: could not allocate 1144 MB in WASM memory for 300000000 points`. It stores 16
  bytes per point (f32 x, y, values, i32 code), so the 4 GiB wasm32 address space ends
  at about 2.6e8 points; 2.5e8 (3.7 GiB) still works. Chunked upload does not help, since it
  reserves every row up front.
- WebGPU still works at 3e8. Its limit is one 4-byte column per storage binding, so
  `maxStorageBufferBindingSize` stops it at about 5.4e8 points (the error is raised in
  `GpuPoints` before allocating). I did not run that far: the renderer
  already peaked at 18 GB of RSS at 3e8.
- WebGPU mean is the f32 compare-and-swap loop, 7x slower than count at 1e8 and lossy under
  contention (see the native wgpu section for the same scheme dropping 1.8% of values).
- The chunked upload works on every backend but is slower than one `ds.upload` on WebGPU
  (3.3 s vs 2.7 s at 1e8, 15.8 s vs 6.1 s at 3e8): each `write` converts its chunk to f32
  offsets and calls `queue.writeBuffer`, which stages another copy. It lowers neither the
  WASM ceiling nor the WebGPU per-column limit.
- Shading the aggregate with `ds.shade` on the CPU (eq_hist) takes 25 to 75 ms at 800x600 and
  80 to 300 ms at 1600x1200, longer than the WebGPU count it follows.
- Memory: the largest Chromium process (the tab's renderer; a 1e6 rerun with per-process
  readings shows it at 2.3 GB against 0.4 GB for the GPU process) peaked at 6.2 GB over the 1e7 to 1e8 sweep, 9.0 GB
  for WASM at 2.5e8, and 15.4 and 18.4 GB for WebGPU at 2.5e8 and 3e8 (the fetched columns,
  their f32 offset copies and the mapped upload buffers all live in the tab).

## What blocks the 100M-point story

Nothing stops at 1e8 points on this machine, but these are what stand between the current
code and a comfortable 1e8 demo, each a candidate follow-up task:

1. **Browser upload.** 2.7 s for `ds.upload` of 1e8 points to WebGPU, plus 2.2 s to fetch
   1.3 GB, against 63 ms for the count. Fix: let `upload` take columns that are already
   f32 offsets (skip `finiteMin` and `offsetF32` copies), and write chunks straight into
   mapped buffers instead of `writeBuffer` copies; serve the columns pre-offset from the
   server.
2. **WebGPU mean in datashader.js.** The f32 CAS mean is 435 ms and drops values in dense
   pixels at 1e8. Fix: port the fixed-point sum from datashader-wgpu (20 ms, exact), which
   the shared-WGSL decision (T48) already points at.
3. **WASM ceiling and speed.** 1e8 works, but at 445 to 3700 ms on one thread, and wasm32
   ends near 2.6e8 points. Fix: skip the values and codes columns when a reduction does not
   need them, threads through `wasm-bindgen-rayon`, and memory64 for larger data.
4. **CUDA default memory limit.** 2 GiB refuses f64 x, y, values at 1e8. Fix: default to a
   fraction of the device's total memory, or upload f32 offsets like wgpu.
5. **count_cat on the CPU.** Rayon count_cat scales only 2.5x and holds 1.76 GB extra at
   1600x1200 (one grid per thread); at 1e6 points it is slower than serial. Fix: a tiled or
   striped count_cat like the tiled mean.
6. **Index queries are single-threaded.** A 30% lasso takes 130 to 180 ms against 116 ms for
   a parallel scan, and the build takes 1.3 s on one thread. Fix: parallel build and a
   parallel walk over the top-level Morton blocks.
7. **Selection masks on the wire.** With rows in random order a lasso mask is 12.5 MB per
   update at 1e8. Fix: store points in the index's Morton order, so spatial selections
   become runs that the encoding compresses.
8. **Large count_cat readback.** The 1600x1200x10 grid (77 MB) takes 30 to 60 ms to read
   back on CUDA and wgpu, as long as the kernel. Fix: shade on the GPU (`keepOnGpu`) for
   display and read back only what is needed.

Separately, the desktop's RAM is unreliable (see Setup): benchmark numbers from it should
always come from two builds and checksummed inputs.
