# Histogram zoom latency

Median milliseconds per zoom step on an Apple M5 Pro, macOS, headless Chromium
159.0.8154.6 (Metal), with 200 count bins:

| Rows | WebGPU | WASM | Bokeh server (localhost) |
| ---: | ---: | ---: | ---: |
| 1,000,000 | 0.70 | 3.50 | 4.35 |
| 10,000,000 | 1.40 | 36.00 | 8.90 |

[The benchmark](../../benchmarks/bokeh/bench_histogram.py) starts at [0, 1]
and shrinks the x range by 4% about its center each step. It discards five warmup
steps and takes the median of the next 20. All three paths use the same uniform
float64 column from NumPy's `default_rng(42)`. The script compares every bin at
each step and checks that the live GPU buffer count returns to baseline.

Client time covers `rebin` through readback after the column is resident. Server
time comes from the renderer's `exact_ms` trace, from sending the request to
receiving and decoding the matching bins. This includes the parallel Rust scan,
deflate and the Bokeh WebSocket round trip but excludes the 50 ms debounce.
Neither timing includes painting. These are in-memory counts, not a census
Parquet measurement.

From the repository root with the [development environment](../../CONTRIBUTING.md#setup):

~~~sh
pixi run build
pixi run build-npm
pixi run build-js
scripts/check-mem.sh 8 && scripts/browser-lock.sh --exclusive scripts/to.sh 180 \
    pixi run python benchmarks/bokeh/bench_histogram.py
~~~
