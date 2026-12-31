# Aggregate wire format: encoding measurements

Machine: desktop, AMD Ryzen 9 5900X (12 cores / 24 threads), Linux, shared with other
benchmark runs (load average 5-7 during the runs). Data: a mixture of five Gaussians with
float32 coordinates and values and 10 categories, viewed at its full extent
(`benchmarks/cpu/bench_server.py`). Times are the best of 5. Aggregation
is the Rust core with rayon; encode and decode are `encode_aggregate`/`decode_aggregate`
from Python; JS decode is Node 24 (`benchmarks/browser/bench_aggregate_wire.mjs`).

## Default encoding (shuffle + deflate level 1), historical

This section and the next two predate the zlib-rs backend and codec 2: they were measured
with miniz_oxide on the desktop above, when deflate level 1 was the default. The current
numbers are under [zlib-rs and codec 2 (zstd)](#zlib-rs-and-codec-2-zstd).

| points | grid | reduction | aggregate ms | encode ms | Python decode ms | JS decode ms | raw | encoded | ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1e6 | 800x600 | count | 1.2 | 2.5 | 1.5 | 4.0 | 1.92 MB | 109 KB | 17.5 |
| 1e6 | 800x600 | mean f64 | 3.9 | 10.1 | 6.2 | 12.3 | 3.84 MB | 874 KB | 4.4 |
| 1e6 | 800x600 | mean f32 | 3.9 | 5.2 | 3.3 | 6.5 | 1.92 MB | 566 KB | 3.4 |
| 1e6 | 800x600 | count_cat | 30.5 | 28.3 | 13.1 | 34.3 | 19.2 MB | 414 KB | 46.4 |
| 1e6 | 1600x1200 | count | 3.3 | 8.6 | 5.3 | 14.8 | 7.68 MB | 287 KB | 26.7 |
| 1e6 | 1600x1200 | mean f64 | 6.1 | 33.3 | 20.2 | 42.1 | 15.4 MB | 2.27 MB | 6.8 |
| 1e6 | 1600x1200 | mean f32 | 6.1 | 19.5 | 11.5 | 25.4 | 7.68 MB | 1.67 MB | 4.6 |
| 1e6 | 1600x1200 | count_cat | 183 | 105 | 116 | 147 | 76.8 MB | 1.11 MB | 68.9 |
| 1e7 | 800x600 | count | 6.6 | 3.0 | 1.6 | 4.3 | 1.92 MB | 192 KB | 10.0 |
| 1e7 | 800x600 | mean f64 | 18.1 | 14.6 | 8.0 | 13.5 | 3.84 MB | 1.34 MB | 2.9 |
| 1e7 | 800x600 | mean f32 | 18.1 | 6.6 | 4.1 | 6.9 | 1.92 MB | 741 KB | 2.6 |
| 1e7 | 800x600 | count_cat | 57.4 | 17.8 | 12.1 | 36.3 | 19.2 MB | 705 KB | 27.2 |
| 1e7 | 1600x1200 | count | 10.6 | 12.7 | 6.4 | 17.5 | 7.68 MB | 535 KB | 14.4 |
| 1e7 | 1600x1200 | mean f64 | 18.9 | 43.9 | 25.2 | 52.6 | 15.4 MB | 4.18 MB | 3.7 |
| 1e7 | 1600x1200 | mean f32 | 18.9 | 21.2 | 12.9 | 27.7 | 7.68 MB | 2.51 MB | 3.1 |
| 1e7 | 1600x1200 | count_cat | 335 | 117 | 125 | 166 | 76.8 MB | 2.01 MB | 38.2 |

At 3200x2400 (1600x1200 at dpr 2) and 1e7 points: count 1.44 MB in 55 ms, mean f64
11.9 MB in 176 ms, count_cat (307 MB raw, above the service's default `max_cells`) 5.7 MB in
443 ms.

## Filters

Encoded size relative to plain deflate level 1 (no filters), 1e7 points:

| grid | reduction | shuffle (default) | delta + shuffle | deflate level 6 + shuffle |
|---|---|---:|---:|---:|
| 800x600 | count | 0.69 | 1.35 | 0.62 |
| 1600x1200 | count | 0.69 | 1.57 | 0.61 |
| 1600x1200 | count_cat | 0.62 | 1.65 | 0.42 |
| 1600x1200 | mean f64 | 1.01 | n/a | 0.96 |

Delta was the obvious choice for counts, but most cells of a point aggregate are 0 and delta
turns every edge of an empty region into two non-zero bytes, so deflate finds fewer long
runs; shuffle alone groups the mostly-zero high bytes and wins. For floats shuffle is
neutral under deflate. Level 6 saves another 10-40% on counts but encodes 4-10x slower
(1600x1200 count_cat at 1e7: 459 ms against 117 ms), so level 1 is the default and the
service takes `level=` for slow links.

zstd as a reference, measured with Python 3.14's `compression.zstd` on the same grids (1e7,
1600x1200): count_cat with shuffle 1.23 MB in 21 ms at level 1 against 1.92 MB in 110 ms for
zlib level 1; count 458 KB in 3 ms against 527 KB in 19 ms. It would be the natural codec 2,
but browsers have no native zstd `DecompressionStream`, so it needs a JS decoder such as
fzstd. Deflate keeps datashader-js free of dependencies for v1.

## Observations

- count_cat aggregation itself dominates at 10 categories (335 ms at 1e7, 1600x1200): the
  core writes a 77 MB grid. That is a core kernel matter, not the encoder's.
- JS decode time is mostly DecompressionStream; unshuffle reassembles 32-bit words from the
  planes (one store per word), which took 20% off against a byte-wise loop.

## What the smaller categorical frames preserve

For a negative baseline, shading each count with a fractional weight can change a colour
channel by one when the result falls just below an integer. The Rust and WASM shaders for
count_cat and color_sum subtract the baseline contribution from each channel sum and from
the total before rounding both to float32 for division. This gives identical pixels even
for a baseline such as -0.1, provided the sums fit in the frame. The WebGPU shader keeps
float32 per-count weights, so its pixels can still differ by one LSB for fractional
baselines.

A predominance or entropy_count frame stores one uint32 total per pixel. Clamping that
total alone can make a mixed pixel look pure. For example, two counts of 2^32 - 1 become
two counts of 2^31 - 1, preserving the equal split. Dense and sparse summaries use the
smallest common right shift that fits, keeping nonzero counts at least 1. The GPU summary
passes count the uploaded points directly, so their totals already fit.

## zlib-rs and codec 2 (zstd)

Machine: laptop, Apple M5 Pro (18 cores, 48 GB), macOS. Node 26.14, headless Chromium 159
(Playwright). Same five-Gaussian dataset with 10 categories (`benchmarks/cpu/bench_server.py
--points 1e6 1e7 --grids 800x600 1600x1200 --out DIR`, then
`benchmarks/browser/bench_aggregate_wire.mjs DIR` for Node and
`benchmarks/browser/bench_aggregate_wire_browser.py DIR` for Chromium). Everything uses byte
shuffle. Both codecs compress payloads of 4 MiB and above in pieces on the rayon pool
(1 MiB pieces for deflate, joined into one zlib stream; 2 MiB pieces for zstd, written as
separate frames), so the encode times compare like with like. Python decodes with zlib and
libzstd; Node and Chromium decode deflate with `DecompressionStream` and zstd with
datashader-wasm (ruzstd). Times are the best of 5 after a warmup decode.

### flate2 backend: miniz_oxide to zlib-rs

Encode time and size of the deflate payload from the Rust core, before (miniz_oxide) and
after (zlib-rs). zlib-rs's level 1 is zlib-ng's quick strategy, which is no faster than
miniz_oxide's level 1 here but writes 8-50% more bytes, so the default deflate level is now 2:
smaller than the old default everywhere (count_cat at 1600x1200 by 22-37%) for up to 3.5 ms
more encode time on the parallel path and up to 7 ms more on the 800x600 frames under the
4 MiB parallel threshold (mean f64 at 1e7: 14.5 ms against 7.6 ms). Level 6 is 1.5-2.9x
faster than it was, about 2x on most frames.

| points | grid | reduction | miniz_oxide L1 | zlib-rs L1 | zlib-rs L2 (new default) | miniz_oxide L6 | zlib-rs L6 |
|---|---|---|---:|---:|---:|---:|---:|
| 1e6 | 800x600 | count | 1.74 ms, 109 KB | 1.61 ms, 148 KB | 2.03 ms, 97 KB | 8.86 ms, 95 KB | 3.66 ms, 92 KB |
| 1e6 | 800x600 | mean f64 | 6.12 ms, 874 KB | 5.79 ms, 1.01 MB | 9.76 ms, 821 KB | 52.56 ms, 812 KB | 18.25 ms, 793 KB |
| 1e6 | 800x600 | mean f32 | 3.62 ms, 566 KB | 3.77 ms, 621 KB | 6.24 ms, 538 KB | |  |
| 1e6 | 800x600 | count_cat | 2.99 ms, 412 KB | 2.44 ms, 581 KB | 3.08 ms, 302 KB | 18.06 ms, 256 KB | 9.99 ms, 255 KB |
| 1e6 | 800x600 | color_sum | 3.42 ms, 745 KB | 3.28 ms, 925 KB | 4.26 ms, 676 KB | 16.02 ms, 661 KB | 7.07 ms, 644 KB |
| 1e6 | 1600x1200 | count | 3.22 ms, 287 KB | 2.48 ms, 421 KB | 3.05 ms, 250 KB | 17.15 ms, 228 KB | 7.12 ms, 225 KB |
| 1e6 | 1600x1200 | mean f64 | 4.80 ms, 2.27 MB | 4.99 ms, 2.75 MB | 6.92 ms, 2.10 MB | 30.98 ms, 2.04 MB | 11.58 ms, 2.00 MB |
| 1e6 | 1600x1200 | mean f32 | 4.03 ms, 1.67 MB | 3.97 ms, 1.94 MB | 5.50 ms, 1.58 MB | |  |
| 1e6 | 1600x1200 | count_cat | 9.45 ms, 1.12 MB | 8.75 ms, 1.68 MB | 9.47 ms, 711 KB | 21.75 ms, 582 KB | 14.10 ms, 579 KB |
| 1e6 | 1600x1200 | color_sum | 6.30 ms, 1.84 MB | 5.29 ms, 2.43 MB | 7.29 ms, 1.59 MB | 25.26 ms, 1.49 MB | 12.11 ms, 1.47 MB |
| 1e7 | 800x600 | count | 1.83 ms, 192 KB | 1.99 ms, 222 KB | 3.07 ms, 176 KB | 9.10 ms, 172 KB | 4.58 ms, 169 KB |
| 1e7 | 800x600 | mean f64 | 7.59 ms, 1.34 MB | 8.36 ms, 1.49 MB | 14.48 ms, 1.29 MB | 60.21 ms, 1.28 MB | 21.82 ms, 1.26 MB |
| 1e7 | 800x600 | mean f32 | 3.97 ms, 741 KB | 4.77 ms, 803 KB | 8.04 ms, 716 KB | |  |
| 1e7 | 800x600 | count_cat | 4.93 ms, 704 KB | 3.80 ms, 911 KB | 5.36 ms, 580 KB | 25.42 ms, 518 KB | 11.28 ms, 519 KB |
| 1e7 | 800x600 | color_sum | 3.74 ms, 1.28 MB | 3.97 ms, 1.43 MB | 5.55 ms, 1.18 MB | 18.42 ms, 1.17 MB | 8.53 ms, 1.15 MB |
| 1e7 | 1600x1200 | count | 3.77 ms, 533 KB | 3.41 ms, 702 KB | 4.25 ms, 483 KB | 17.62 ms, 471 KB | 8.22 ms, 459 KB |
| 1e7 | 1600x1200 | mean f64 | 5.21 ms, 4.18 MB | 5.97 ms, 4.85 MB | 8.63 ms, 4.00 MB | 25.44 ms, 3.95 MB | 12.98 ms, 3.90 MB |
| 1e7 | 1600x1200 | mean f32 | 4.34 ms, 2.51 MB | 5.11 ms, 2.77 MB | 7.67 ms, 2.43 MB | |  |
| 1e7 | 1600x1200 | count_cat | 10.10 ms, 2.01 MB | 11.23 ms, 2.78 MB | 12.25 ms, 1.56 MB | 35.50 ms, 1.35 MB | 17.51 ms, 1.36 MB |
| 1e7 | 1600x1200 | color_sum | 8.99 ms, 3.65 MB | 7.39 ms, 4.46 MB | 10.41 ms, 3.38 MB | 24.32 ms, 3.30 MB | 13.42 ms, 3.25 MB |

### zstd against deflate

Defaults on both sides: deflate level 2 (zlib-rs), zstd level 1.

| points | grid | reduction | raw | deflate | zstd | zstd/deflate | enc deflate ms | enc zstd ms | Python dec deflate / zstd ms | Node dec deflate / zstd ms | Chromium dec deflate / zstd ms (worker) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e6 | 800x600 | count | 1.92 MB | 97 KB | 89 KB | 0.91 | 2.03 | 1.23 | 0.95 / 0.69 | 3.18 / 2.25 | 1.40 / 2.30 (1.40 / 2.40) |
| 1e6 | 800x600 | mean f64 | 3.84 MB | 821 KB | 766 KB | 0.93 | 9.76 | 3.43 | 3.77 / 2.45 | 10.56 / 9.21 | 4.80 / 9.40 (5.00 / 9.50) |
| 1e6 | 800x600 | mean f32 | 1.92 MB | 538 KB | 518 KB | 0.96 | 6.24 | 2.17 | 2.11 / 1.13 | 5.41 / 5.81 | 2.70 / 5.70 (2.80 / 5.80) |
| 1e6 | 800x600 | count_cat | 19.20 MB | 302 KB | 227 KB | 0.75 | 3.08 | 3.07 | 4.96 / 4.52 | 30.17 / 26.57 | 11.30 / 28.30 (12.10 / 28.30) |
| 1e6 | 800x600 | color_sum | 7.68 MB | 676 KB | 631 KB | 0.93 | 4.26 | 2.89 | 4.43 / 3.34 | 15.04 / 12.70 | 6.40 / 12.70 (6.50 / 12.80) |
| 1e6 | 1600x1200 | count | 7.68 MB | 250 KB | 217 KB | 0.87 | 3.05 | 2.62 | 2.98 / 2.53 | 13.80 / 10.26 | 5.10 / 10.40 (5.20 / 10.30) |
| 1e6 | 1600x1200 | mean f64 | 15.36 MB | 2.10 MB | 1.93 MB | 0.92 | 6.92 | 4.00 | 11.70 / 8.95 | 36.36 / 37.71 | 16.40 / 37.10 (16.20 / 37.00) |
| 1e6 | 1600x1200 | mean f32 | 7.68 MB | 1.58 MB | 1.47 MB | 0.93 | 5.50 | 3.08 | 7.25 / 4.62 | 20.03 / 23.28 | 9.60 / 23.10 (10.00 / 23.20) |
| 1e6 | 1600x1200 | count_cat | 76.80 MB | 711 KB | 522 KB | 0.73 | 9.47 | 8.56 | 29.46 / 28.23 | 113.47 / 98.68 | 41.70 / 99.50 (41.90 / 99.70) |
| 1e6 | 1600x1200 | color_sum | 30.72 MB | 1.59 MB | 1.43 MB | 0.90 | 7.29 | 5.25 | 14.83 / 12.57 | 55.64 / 40.60 | 21.30 / 41.90 (22.40 / 42.00) |
| 1e7 | 800x600 | count | 1.92 MB | 176 KB | 173 KB | 0.98 | 3.07 | 1.39 | 1.30 / 0.84 | 3.49 / 2.70 | 1.60 / 2.50 (1.60 / 2.70) |
| 1e7 | 800x600 | mean f64 | 3.84 MB | 1.29 MB | 1.25 MB | 0.97 | 14.48 | 4.02 | 4.88 / 2.87 | 11.50 / 10.86 | 6.30 / 10.80 (6.30 / 10.80) |
| 1e7 | 800x600 | mean f32 | 1.92 MB | 716 KB | 699 KB | 0.98 | 8.04 | 2.44 | 2.54 / 1.38 | 5.81 / 6.15 | 3.20 / 6.10 (3.30 / 6.10) |
| 1e7 | 800x600 | count_cat | 19.20 MB | 580 KB | 469 KB | 0.81 | 5.36 | 4.75 | 8.51 / 5.59 | 30.80 / 27.69 | 11.80 / 27.60 (11.80 / 28.00) |
| 1e7 | 800x600 | color_sum | 7.68 MB | 1.18 MB | 1.17 MB | 0.99 | 5.55 | 3.18 | 5.91 / 3.85 | 16.54 / 14.49 | 7.50 / 13.90 (7.40 / 14.00) |
| 1e7 | 1600x1200 | count | 7.68 MB | 483 KB | 458 KB | 0.95 | 4.25 | 3.21 | 4.02 / 2.74 | 13.63 / 10.38 | 5.40 / 10.40 (5.40 / 10.50) |
| 1e7 | 1600x1200 | mean f64 | 15.36 MB | 4.00 MB | 3.81 MB | 0.95 | 8.63 | 5.15 | 16.59 / 10.40 | 42.24 / 40.19 | 20.40 / 40.20 (20.40 / 40.30) |
| 1e7 | 1600x1200 | mean f32 | 7.68 MB | 2.43 MB | 2.35 MB | 0.97 | 7.67 | 3.83 | 9.05 / 5.86 | 22.18 / 22.46 | 11.20 / 22.40 (11.10 / 22.50) |
| 1e7 | 1600x1200 | count_cat | 76.80 MB | 1.56 MB | 1.23 MB | 0.79 | 12.25 | 11.33 | 30.62 / 26.80 | 115.07 / 103.65 | 44.50 / 103.00 (43.50 / 103.30) |
| 1e7 | 1600x1200 | color_sum | 30.72 MB | 3.38 MB | 3.23 MB | 0.96 | 10.41 | 6.20 | 20.06 / 14.18 | 61.34 / 45.43 | 26.00 / 46.30 (27.30 / 47.00) |

zstd is 0.73-0.99 of deflate's size: 0.73-0.81 for count_cat, 0.87-0.98 for count, 0.92-0.98
for mean and 0.90-0.99 for color_sum. Against the old default (miniz_oxide level 1) it was
0.47-0.94, close to what NYC taxi frames gave (63-89% for count, 43-73% for count_cat); most
of zstd's lead over level 1 is what deflate level 2 now recovers. It encodes up to 3.6x faster
(about even on count_cat) and decodes 1.0-1.9x faster in Python. In Node the two are close. In Chromium the WASM
decoder takes 1.6-2.4x as long as the browser's native inflate (103 ms against 44 ms on
the 76.8 MB count_cat frame); running it in the decode Worker costs nothing extra.

### End to end

Encode, transfer at the given bandwidth, and decode in Chromium's decode Worker, computed
from the table above. Positive differences mean zstd is slower. The break-even column is the
bandwidth at which the two take the same time (the difference is linear in 1/bandwidth);
zstd wins below it.

| case (1600x1200) | 100 Mbit/s deflate | 100 Mbit/s zstd | 25 Mbit/s zstd - deflate | 100 Mbit/s zstd - deflate | 1 Gbit/s zstd - deflate | break-even |
|---|---:|---:|---:|---:|---:|---:|
| 1e6 count | 28.2 ms | 30.3 ms | -5.9 ms | +2.0 ms | +4.4 ms | 57 Mbit/s |
| 1e6 mean f64 | 191.3 ms | 195.5 ms | -36.8 ms | +4.2 ms | +16.5 ms | 77 Mbit/s |
| 1e6 mean f32 | 141.6 ms | 144.0 ms | -22.8 ms | +2.4 ms | +9.9 ms | 78 Mbit/s |
| 1e6 count_cat | 108.2 ms | 150.1 ms | -3.4 ms | +41.8 ms | +55.4 ms | 27 Mbit/s |
| 1e6 color_sum | 157.2 ms | 161.6 ms | -35.3 ms | +4.3 ms | +16.2 ms | 75 Mbit/s |
| 1e7 count | 48.3 ms | 50.4 ms | -3.7 ms | +2.1 ms | +3.9 ms | 48 Mbit/s |
| 1e7 mean f64 | 349.4 ms | 350.4 ms | -45.5 ms | +0.9 ms | +14.9 ms | 95 Mbit/s |
| 1e7 mean f32 | 213.1 ms | 214.1 ms | -18.7 ms | +1.0 ms | +6.9 ms | 87 Mbit/s |
| 1e7 count_cat | 180.9 ms | 213.4 ms | -46.9 ms | +32.4 ms | +56.2 ms | 45 Mbit/s |
| 1e7 color_sum | 308.1 ms | 311.6 ms | -32.4 ms | +3.5 ms | +14.3 ms | 77 Mbit/s |

At 1600x1200 zstd wins on slow links only. It breaks even at about 27-57 Mbit/s for
count_cat and count and 75-95 Mbit/s for mean and color_sum. On a 100 Mbit/s link it is
1-4 ms behind on most frames and 32-42 ms behind on count_cat, and further behind on faster
links, because the browser decode time it adds outweighs the bytes it saves.

| case (800x600) | 100 Mbit/s deflate | 100 Mbit/s zstd | 25 Mbit/s zstd - deflate | 100 Mbit/s zstd - deflate | 1 Gbit/s zstd - deflate | break-even |
|---|---:|---:|---:|---:|---:|---:|
| 1e6 count | 11.2 ms | 10.8 ms | -2.4 ms | -0.4 ms | +0.1 ms | 320 Mbit/s |
| 1e6 mean f64 | 80.4 ms | 74.2 ms | -19.4 ms | -6.2 ms | -2.3 ms | none, zstd always wins |
| 1e6 mean f32 | 52.1 ms | 49.4 ms | -7.5 ms | -2.7 ms | -1.2 ms | none, zstd always wins |
| 1e6 count_cat | 39.3 ms | 49.5 ms | -7.8 ms | +10.2 ms | +15.6 ms | 37 Mbit/s |
| 1e6 color_sum | 64.8 ms | 66.2 ms | -9.5 ms | +1.3 ms | +4.6 ms | 73 Mbit/s |
| 1e7 count | 18.8 ms | 17.9 ms | -1.5 ms | -0.8 ms | -0.6 ms | none, zstd always wins |
| 1e7 mean f64 | 124.0 ms | 114.8 ms | -18.8 ms | -9.2 ms | -6.3 ms | none, zstd always wins |
| 1e7 mean f32 | 68.6 ms | 64.5 ms | -8.2 ms | -4.2 ms | -2.9 ms | none, zstd always wins |
| 1e7 count_cat | 63.6 ms | 70.3 ms | -19.9 ms | +6.7 ms | +14.7 ms | 57 Mbit/s |
| 1e7 color_sum | 107.4 ms | 110.8 ms | +1.0 ms | +3.4 ms | +4.2 ms | below 25 Mbit/s |

At 800x600 the payloads are under the 4 MiB parallel threshold, so both codecs encode on one
thread, where deflate level 2 is slowest relative to zstd. zstd then wins six of the ten
frames at 100 Mbit/s: count and both means at both point counts, by 0.4-9.2 ms, and all but
1e6 count at any bandwidth, because the encode time it saves exceeds the decode time it adds.
It loses on count_cat (by 6.7-10.2 ms) and color_sum (1.3-3.4 ms). The byte counts in this
table are the rounded sizes of the table above, which moves each transfer by at most 0.8 ms
at 100 Mbit/s; only the 1e7 color_sum break-even is within that rounding.

So whether zstd pays off in the browser depends on the frame: it helps small mean and count
frames and costs count_cat and color_sum frames and every large frame on fast links.
`DatashaderRenderer.server_codec` and `AggregationService(codec=)` therefore default to
deflate and zstd is opt-in, for slow links, small float frames or Python clients (where it
is faster to both encode and decode).

### Artifact sizes

ruzstd's decoder adds 78 KB to datashader-wasm (29 KB gzipped). datashader-bokeh's bundle
inlines the .wasm as base64, so its min.js grows by 107 KB (42 KB gzipped). Both columns come
from clean exports of main at dd02640 (before) and of this change (after), built the same way
on the same machine: `npm ci`, `npm run build --workspace datashader-wasm` (wasm-pack release
build) and `python python/datashader-bokeh/hatch_build.py --force`. Gzip sizes are
`gzip -9`.

| artifact | before (raw / gzip -9) | after (raw / gzip -9) | change (raw / gzip -9) |
|---|---:|---:|---:|
| `datashader-wasm` `datashader_wasm_bg.wasm` | 410,456 / 144,347 B | 488,401 / 173,083 B | +77,945 / +28,736 B |
| `datashader-bokeh` `datashader_bokeh.min.js` | 855,457 / 315,521 B | 962,833 / 357,460 B | +107,376 / +41,939 B |
