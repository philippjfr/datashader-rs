# Performance targets and the benchmark harness

`benchmarks/targets.py` measures the interactive targets below in headless Chromium, for the
WebGPU, WASM and JS CPU backends of datashader.js, and writes one JSON file per run. It only
calls public APIs (`upload`, `Canvas.points`, `shade`, `shadeToCanvas`, `Selection`, and the
datashader-wasm `Points.buildIndex`/`selectPolygon`), so backend rewrites do not break it.

## Targets

| target | points | WebGPU | WASM and worker |
|---|---:|---|---|
| Pan/zoom re-aggregate | 1e6 | >= 30 fps | report |
| Pan/zoom re-aggregate | 1e7 | < 100 ms per frame | report |
| Lasso, bitmask ready | 1e7 | < 100 ms | < 100 ms |
| Label edit visible | 1e7 | < 100 ms | < 100 ms |
| Load points + 1 color column at 100 Mbit/s | 1e7 | < 5 s | < 5 s |
| Selection reaches Python | 1e7 | < 1 s | < 1 s |

The JS CPU backend is reported alongside, without goals. A target whose feature does not
exist yet is reported as `pending` with the task that adds it: WebGPU lasso (T07), label
editing (T16) and selections reaching Python (T18, T23). `wasm` runs datashader-wasm on the
page's main thread, `worker` the same code in a pool of Web Workers with the rows split
between them (`datashader-js/worker`).

## What each scenario measures

- **Pan/zoom**: the points are uploaded once, then 30 views are rendered along a scripted
  path (a pan by a quarter of the width, then a 4x zoom in and back out) at 1200x800, after
  three warm-up frames. A frame is everything up to visible pixels: on WebGPU, `Canvas.points`
  with `keepOnGpu` and `shadeToCanvas` (resolved after the GPU finishes); on the CPU backends,
  `Canvas.points`, `shade` and `putImageData`. The metric is the median frame time (shown as
  fps at 1e6); the JSON also has the p95, the aggregation time alone and the sustained rate.
  The first view's count total is checked against the number of finite points.
- **Lasso**: a 12-vertex star over the middle of the data. The spatial index is built once per
  dataset (timed separately as `index_build_ms`), then the median of 10 `selectPolygon` calls
  is the metric. The selected count is checked against an even-odd point-in-polygon test in
  numpy, and the time and size of the compressed wire encoding (`Selection.encode`) are
  recorded.
- **Predicate**: the rows whose category is one of three codes (`selectWhere`), then the same
  predicate and the lasso as one `query`. Both medians of 10 calls are recorded, with the first
  call of each on its own; the predicate count must match numpy exactly. There is no target
  for it in the table.
- **Load**: a fresh page with its network throttled through the DevTools protocol (100 Mbit/s
  down and up, 20 ms latency) fetches x and y as float32 and the category codes as uint8 (9
  bytes per point), uploads them and draws the first `count_cat` frame. `wire_floor_ms` is the
  transfer time of those bytes at the nominal bandwidth: at 1e7 points it is 7.2 s, so the 5 s
  target needs a smaller encoding than raw float32.

Pan/zoom and load also record `main_stall_ms`, the longest stretch in which the page's main
thread ran no timer: how long the page would have been frozen. Load counts it from the upload
on, so the throttled fetch is not part of it.

Each scenario runs in `--runs` fresh pages (default 2); the metric is the median over runs and
every run's numbers are kept.

## Running

Build the WASM package first (`pixi run -e wasm build-wasm`). Benchmarks above 1e6 points need
8 GB of free memory, which the harness checks, and on a shared machine the GPU lock.

```
scripts/browser-lock.sh --exclusive scripts/to.sh 3600 pixi run --frozen -e js \
    python benchmarks/targets.py --sizes 1e6 1e7
```

Without `--data`, the harness generates the synthetic dataset of `manual_tests/bench-1e8`
(five Gaussian blobs and uniform noise, 10 categories) into `~/scratch/bench-targets`. With
`--data DIR` it reads `x_f32.npy`, `y_f32.npy` and `cat_u8.npy` from DIR and uses the first N
rows, so a real dataset (a CELLxGENE Census subset, say) only needs converting to those three
files. Columns listed in a `SHA256SUMS` file in that directory are verified before each run.
`--backends`, `--targets`, `--width`/`--height`, `--frames`, `--mbits` and `--runs` change the
setup, and `--workers N` sets the worker backend's pool size (default: the core count, at most 8); `--markdown FILE` prints the table for an earlier results file.

`pixi run -e js test-bench` runs the harness at 2e4 points as a test (CI does this without
WebGPU).

## Results JSON

```
{
  "schema": "datashader-rs/bench-targets", "version": 1, "created": "...",
  "git": {"commit": "...", "dirty": false},
  "machine": {"hostname", "os", "arch", "cpus", "cpu", "ram_gb", "gpu"},
  "browser": {"name": "chromium", "version", "args"},
  "adapter": {"vendor", "architecture", "device", "description", "fallback"} | null,
  "data": {"path", "rows", "sha256": {"x_f32.npy": "..."}},
  "config": {"sizes", "backends", "targets", "canvas", "frames", "runs", ...},
  "results": [
    {"target": "pan_zoom", "backend": "webgpu", "n": 1000000,
     "status": "ok" | "wrong" | "error" | "skipped" | "pending" | "unsupported",
     "metric": {"name": "fps_median", "value": 120.5, "unit": "fps", "runs": [...]},
     "goal": {"op": ">=", "value": 30, "unit": "fps", "met": true} | null,
     "runs": [{...every number the scenario measured...}],
     "error": "...", "blocked_by": "T07", "wall_s": 3.1}
  ]
}
```

`wrong` means the scenario ran but its correctness check failed; `skipped` means WebGPU had no
hardware adapter; `unsupported` marks a scenario a backend will not get (lasso on JS CPU). `goal` is null where the target table has none (other sizes, the JS CPU
backend). New fields may be added within a version; renaming or removing one bumps it.

## Latest numbers

See [notes/bench-targets.md](notes/bench-targets.md) for the measured table, the machine and
the caveats of each run.
