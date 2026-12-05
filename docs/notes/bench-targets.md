# Target benchmarks, desktop, 2026-12-05

The first measurements from `benchmarks/targets.py` (see [../benchmarks.md](../benchmarks.md)
for what each scenario does). These are desktop numbers; the targets are defined for the
reference laptop (M-series, Chromium), which has not been measured yet.

## Setup

- Desktop: AMD Ryzen 9 5900X (12 cores), 64 GB, NVIDIA TITAN RTX (Turing), driver 580.178.04,
  Linux Mint 21.2 (kernel 5.15). Headless Chromium 159.0.8154.6 from Playwright with the
  Vulkan flags of `js/datashader-js/tests/conftest.py`; WebGPU adapter "nvidia turing".
- main at `1e190fd` plus the harness. WASM built with `cargo build --release` for
  wasm32-unknown-unknown and wasm-bindgen (no wasm-opt).
- Data: the first 1e6 and 1e7 rows of the `manual_tests/bench-1e8` dataset (five Gaussian
  blobs and uniform noise in random row order, 10 categories), verified against its
  SHA256SUMS before each run. Canvas 1200x800.
- Two invocations of the harness, each with two fresh pages per scenario (`--runs 2`): four
  pages per number. The two invocations agree within 7%, except
  WebGPU at 1e6 (256-263 fps in the first, 208-233 fps in the second). Load average 2 to 4
  from other agents' work.

## Results

The median over the four pages, with the goal where the target table sets one.

| target | points | WebGPU | WASM (main thread) | JS CPU |
|---|---:|---|---|---|
| Pan/zoom re-aggregate | 1e6 | 245 fps (goal >= 30, met) | 37 fps | 34 fps |
| Pan/zoom re-aggregate | 1e7 | 8.6 ms (goal < 100, met) | 60 ms | 112 ms |
| Lasso, bitmask ready | 1e7 | pending (T07) | 16 ms (goal < 100, met) | not planned |
| Label edit visible | 1e7 | pending (T16) | pending (T16) | pending (T16) |
| Load + 1 color column, 100 Mbit/s | 1e7 | 8.0 s (goal < 5 s, missed) | 8.0 s (missed) | 7.9 s |
| Selection reaches Python | 1e7 | pending (T18, T23) | pending (T18, T23) | pending (T18, T23) |

Every run passed its correctness checks: the first pan/zoom view counted every point on all
three backends, and the WASM lasso selected 7,703,354 rows where numpy's even-odd test finds
7,703,355 (one point within float32 rounding of an edge).

## What the numbers say

- **WebGPU pan/zoom** has a wide margin: about 4 ms per frame at 1e6 (2.3 ms of it
  aggregation) and 8.6 ms at 1e7 (7 ms aggregation), with p95 at most 5.4 and 13 ms.
- **WASM and JS CPU frames are dominated by shading at 1e6.** WASM aggregates 1e6 points in
  5.7 ms but the frame takes 27 ms, most of it CPU `eq_hist` shading of 1200x800 pixels; at
  1e7 aggregation is 37 of 60 ms. Moving shading into the Rust core (T48) should help both.
- **Lasso** on WASM takes 16 ms at 1e7 once the spatial index exists. Building the index
  takes 310-320 ms (44 MB) and happens once per dataset, so it belongs at load time rather
  than in the first lasso; the first lasso without a prebuilt index is about 330 ms.
- **The 1.25 MB bitmask barely compresses** (1,250,169 encoded bytes for 77% of the rows
  selected) because the rows are in random order. A Morton row order (#25) is what makes a
  spatial selection encode compactly.
- **Load is bandwidth-bound.** x and y as float32 plus uint8 codes are 90 MB, 7.2 s at 100
  Mbit/s before any work; the fetch took 7.5-7.6 s and upload plus first frame another 0.3-0.5
  s. Meeting 5 s needs at most about 6 bytes per point on the wire (quantized or delta-coded
  coordinates, or compression the server applies).

<details><summary>Per-run numbers (ms unless noted)</summary>

| run | target | points | backend | metric | detail |
|---|---|---:|---|---:|---|
| 1.1 | pan_zoom | 1e+06 | webgpu | 256.4 fps | frame p95 5.4, aggregate 2.3 |
| 1.2 | pan_zoom | 1e+06 | webgpu | 263.2 fps | frame p95 5.4, aggregate 2.4 |
| 1.1 | pan_zoom | 1e+06 | wasm | 36.4 fps | frame p95 35.4, aggregate 5.7 |
| 1.2 | pan_zoom | 1e+06 | wasm | 38.0 fps | frame p95 29.2, aggregate 5.6 |
| 1.1 | pan_zoom | 1e+06 | cpu | 34.5 fps | frame p95 35.5, aggregate 8.5 |
| 1.2 | pan_zoom | 1e+06 | cpu | 34.1 fps | frame p95 37.6, aggregate 8.6 |
| 1.1 | lasso | 1e+06 | wasm | 1.5 ms | index build 29, encode 1.0, 125032 B |
| 1.2 | lasso | 1e+06 | wasm | 1.6 ms | index build 33, encode 2.1, 125032 B |
| 1.1 | load | 1e+06 | webgpu | 1032.3 ms | fetch 804, upload 168, first frame 60 |
| 1.2 | load | 1e+06 | webgpu | 991.1 ms | fetch 787, upload 143, first frame 60 |
| 1.1 | load | 1e+06 | wasm | 1061.1 ms | fetch 826, upload 99, first frame 137 |
| 1.2 | load | 1e+06 | wasm | 1038.7 ms | fetch 799, upload 106, first frame 134 |
| 1.1 | load | 1e+06 | cpu | 909.6 ms | fetch 799, upload 9, first frame 101 |
| 1.2 | load | 1e+06 | cpu | 930.0 ms | fetch 820, upload 13, first frame 96 |
| 1.1 | pan_zoom | 1e+07 | webgpu | 8.8 ms | frame p95 10.5, aggregate 6.9 |
| 1.2 | pan_zoom | 1e+07 | webgpu | 9.0 ms | frame p95 13.2, aggregate 7.0 |
| 1.1 | pan_zoom | 1e+07 | wasm | 60.0 ms | frame p95 86.8, aggregate 37.1 |
| 1.2 | pan_zoom | 1e+07 | wasm | 59.8 ms | frame p95 85.9, aggregate 36.9 |
| 1.1 | pan_zoom | 1e+07 | cpu | 111.5 ms | frame p95 114.3, aggregate 88.3 |
| 1.2 | pan_zoom | 1e+07 | cpu | 112.0 ms | frame p95 115.1, aggregate 89.1 |
| 1.1 | lasso | 1e+07 | wasm | 15.8 ms | index build 322, encode 4.7, 1250169 B |
| 1.2 | lasso | 1e+07 | wasm | 15.9 ms | index build 310, encode 4.7, 1250169 B |
| 1.1 | load | 1e+07 | webgpu | 8031.1 ms | fetch 7560, upload 324, first frame 148 |
| 1.2 | load | 1e+07 | webgpu | 7999.5 ms | fetch 7523, upload 318, first frame 158 |
| 1.1 | load | 1e+07 | wasm | 7936.1 ms | fetch 7508, upload 205, first frame 222 |
| 1.2 | load | 1e+07 | wasm | 8015.9 ms | fetch 7604, upload 203, first frame 208 |
| 1.1 | load | 1e+07 | cpu | 7927.8 ms | fetch 7640, upload 61, first frame 227 |
| 1.2 | load | 1e+07 | cpu | 7887.5 ms | fetch 7607, upload 57, first frame 224 |
| 2.1 | pan_zoom | 1e+06 | webgpu | 232.6 fps | frame p95 5.0, aggregate 2.4 |
| 2.2 | pan_zoom | 1e+06 | webgpu | 208.3 fps | frame p95 6.8, aggregate 2.5 |
| 2.1 | pan_zoom | 1e+06 | wasm | 36.6 fps | frame p95 30.5, aggregate 5.7 |
| 2.2 | pan_zoom | 1e+06 | wasm | 36.0 fps | frame p95 33.4, aggregate 5.8 |
| 2.1 | pan_zoom | 1e+06 | cpu | 32.2 fps | frame p95 35.1, aggregate 10.7 |
| 2.2 | pan_zoom | 1e+06 | cpu | 34.7 fps | frame p95 34.2, aggregate 8.3 |
| 2.1 | lasso | 1e+06 | wasm | 1.5 ms | index build 28, encode 2.2, 125032 B |
| 2.2 | lasso | 1e+06 | wasm | 1.5 ms | index build 27, encode 1.2, 125032 B |
| 2.1 | load | 1e+06 | webgpu | 1081.9 ms | fetch 812, upload 177, first frame 93 |
| 2.2 | load | 1e+06 | webgpu | 1046.0 ms | fetch 831, upload 155, first frame 60 |
| 2.1 | load | 1e+06 | wasm | 1030.0 ms | fetch 799, upload 98, first frame 132 |
| 2.2 | load | 1e+06 | wasm | 1035.7 ms | fetch 819, upload 93, first frame 124 |
| 2.1 | load | 1e+06 | cpu | 896.5 ms | fetch 785, upload 8, first frame 104 |
| 2.2 | load | 1e+06 | cpu | 920.4 ms | fetch 801, upload 9, first frame 110 |
| 2.1 | pan_zoom | 1e+07 | webgpu | 8.4 ms | frame p95 8.6, aggregate 7.1 |
| 2.2 | pan_zoom | 1e+07 | webgpu | 8.3 ms | frame p95 9.0, aggregate 6.7 |
| 2.1 | pan_zoom | 1e+07 | wasm | 60.0 ms | frame p95 87.7, aggregate 36.9 |
| 2.2 | pan_zoom | 1e+07 | wasm | 57.8 ms | frame p95 85.5, aggregate 35.4 |
| 2.1 | pan_zoom | 1e+07 | cpu | 112.2 ms | frame p95 115.6, aggregate 90.1 |
| 2.2 | pan_zoom | 1e+07 | cpu | 112.1 ms | frame p95 114.4, aggregate 90.0 |
| 2.1 | lasso | 1e+07 | wasm | 16.7 ms | index build 311, encode 5.0, 1250169 B |
| 2.2 | lasso | 1e+07 | wasm | 16.6 ms | index build 317, encode 5.2, 1250169 B |
| 2.1 | load | 1e+07 | webgpu | 7952.4 ms | fetch 7522, upload 295, first frame 135 |
| 2.2 | load | 1e+07 | webgpu | 8000.2 ms | fetch 7516, upload 345, first frame 139 |
| 2.1 | load | 1e+07 | wasm | 8024.3 ms | fetch 7610, upload 206, first frame 208 |
| 2.2 | load | 1e+07 | wasm | 8006.1 ms | fetch 7576, upload 219, first frame 212 |
| 2.1 | load | 1e+07 | cpu | 7859.9 ms | fetch 7574, upload 59, first frame 227 |
| 2.2 | load | 1e+07 | cpu | 7879.3 ms | fetch 7593, upload 57, first frame 229 |

</details>
