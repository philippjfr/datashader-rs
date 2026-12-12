# Aggregate wire format: encoding measurements

Machine: desktop, AMD Ryzen 9 5900X (12 cores / 24 threads), Linux, shared with other
benchmark runs (load average 5-7 during the runs). Data: a mixture of five Gaussians with
float32 coordinates and values and 10 categories, viewed at its full extent
(`crates/datashader-py/manual_tests/bench_server.py`). Times are the best of 5. Aggregation
is the Rust core with rayon; encode and decode are `encode_aggregate`/`decode_aggregate`
from Python; JS decode is Node 24 (`js/datashader-js/manual_tests/bench_aggregate_wire.mjs`).

## Default encoding (shuffle + deflate level 1)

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
