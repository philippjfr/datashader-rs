# datashader-rs experiment notes

Log of the experiment that became the `datashader-core` crate and the `datashader_rs` Python
package. The kernels now live in `crates/datashader-core` and the scripts mentioned here in
`crates/datashader-py/manual_tests` (`bench.py` is now `bench_cpu.py`). Numbers were measured
before the move and have not been re-run.

An experiment: a Rust (PyO3) implementation of datashader's 2D point aggregation kernel, checked against datashader and benchmarked against its numba path.

## What is here

`datashader_rs.points_aggregate(x, y, x_range, y_range, width, height, reduction, values=None, parallel=False)` aggregates float64 points onto a `(height, width)` grid, like `ds.Canvas(...).points(df, 'x', 'y', agg=...)` with explicit ranges and linear axes.

- Reductions: `count`, `sum`, `min`, `max`, `mean`. `count` returns uint32 with 0 for empty bins, as datashader does. The others return float64 with NaN for empty bins. `count` with `values` behaves like `ds.count('col')` and skips NaN values.
- Pixel mapping follows `Point._build_extend` and `LinearAxis.compute_scale_and_translate`: `s = n / (hi - lo)`, `t = -lo * s`, `int(v * s + t)`, inclusive bounds, upper-bound points folded into the last bin, and NaN or out-of-range coordinates dropped.
- `datashader_rs.points_count_cat(x, y, codes, ncat, x_range, y_range, width, height, parallel=False)` returns a `(height, width, ncat)` uint32 grid from int32 category codes, matching `ds.by('cat', ds.count())`.
- The GIL is released during aggregation. With `parallel=True`, `strategy="auto"` picks between per-thread grids and tiled aggregation (see Memory layout). The serial path is a single loop over one grid.
- `points_aggregate(..., strategy="auto")` also accepts explicit strategies for experiments, for example `grid`, `grid_u8`, `grid_packed`, `tiled`, or `tiled:stripes=64,round=1048576`. `datashader_rs.auto_strategy(...)` returns the strategy that `auto` would run.

## Build, test, benchmark

From the repository root (pixi environment `rust`, datashader from conda-forge, Rust from `~/.cargo/bin`):

```
pixi run build        # maturin develop --release
pixi run test         # pytest crates/datashader-py/tests (builds first)
pixi run cargo-test   # Rust tests of the workspace crates
pixi run lint         # cargo fmt, clippy, ruff
pixi run -e rust python crates/datashader-py/manual_tests/bench_cpu.py [--sizes 1e6 1e7]
pixi run -e rust python crates/datashader-py/manual_tests/bench_layout.py   # see below
```

Run `scripts/check-mem.sh 8` first; the larger sizes used for the tables below are beyond what
the repository's safety rules allow for routine runs.

The pytest suite compares against datashader on random data with NaNs in x, y and values, points on bin edges and on both range bounds, points just outside the range, all-outside input, and empty input. Count, min and max are compared exactly. Serial sum and mean are also exact. Parallel sum and mean use `allclose` with `rtol=1e-12` because the summation order differs.

## Benchmark

Apple M-series, 18 cores, 600x600 canvas, uniform random points in the range, best of 3, datashader called after a warm-up. Times are for the aggregation call only; datashader's includes its Python and DataFrame overhead.

| points | reduction | datashader | rust serial | rust parallel | serial speedup | parallel speedup |
|--------|-----------|-----------:|------------:|--------------:|---------------:|-----------------:|
| 1e6 | count | 1.8 ms | 1.1 ms | 0.9 ms | 1.54x | 1.88x |
| 1e6 | mean | 3.2 ms | 2.9 ms | 4.0 ms | 1.10x | 0.81x |
| 1e7 | count | 11.5 ms | 10.7 ms | 2.2 ms | 1.07x | 5.18x |
| 1e7 | mean | 19.5 ms | 20.7 ms | 14.8 ms | 0.95x | 1.32x |
| 1e8 | count | 109.6 ms | 107.8 ms | 17.9 ms | 1.02x | 6.10x |
| 1e8 | mean | 186.7 ms | 191.5 ms | 104.4 ms | 0.97x | 1.79x |

Serial Rust is on par with datashader's numba kernel: the loop is memory bound and numba already compiles it well. The gain comes from the parallel path, which helps most for count. Parallel mean scales poorly at 600x600 because each thread's local grid (sum and count, about 4 MB) no longer stays in cache. A side run at 100x100 with 1e8 points took 15.5 ms for parallel mean against 104 ms at 600x600. Merging grids is cheap by comparison at that size. The tiled strategy and the compact layouts described under Memory layout address this: parallel mean at 600x600 improves about 2x and at 2000x2000 about 3x, with count at 2000x2000 up to 4x.

## Memory layout

`bench_layout.py` times every strategy side by side on uniform, gaussian blobs (`blobs`), two very tight blobs (`hot`, most points on a few pixels), and blob data sorted by x or by y. It appends each result to `bench_layout_results.jsonl`, skips configurations already recorded, generates data in chunks, and refuses to run when the estimated peak memory exceeds half of the available memory. `--report` prints the recorded table.

Apple M5 Pro, 6 performance and 12 efficiency cores, 600x600 and 2000x2000 canvases, `parallel=True`, minimum of 3 to 7 interleaved repeats. `grid` is the previous implementation (one u32 count or f64 sum plus u32 count array per thread). `auto` is the new default. Times in ms.

| points | data | canvas | reduction | grid | auto | auto picks | speedup |
|-------:|------|-------:|-----------|-----:|-----:|------------|--------:|
| 2e7 | uniform | 100 | mean | 2.8 | 2.8 | grid_packed | 1.0x |
| 2e7 | uniform | 600 | count | 3.7 | 2.4 | grid_u8 | 1.5x |
| 2e7 | uniform | 600 | mean | 25.6 | 12.2 | tiled_packed | 2.1x |
| 2e7 | uniform | 2000 | count | 28.3 | 9.5 | tiled_separate | 3.0x |
| 2e7 | uniform | 2000 | mean | 68.1 | 22.1 | tiled_packed | 3.1x |
| 2e7 | blobs | 600 | count | 4.1 | 2.5 | grid_u8 | 1.6x |
| 2e7 | blobs | 600 | mean | 11.3 | 9.1 | grid_u8 | 1.2x |
| 2e7 | blobs | 2000 | mean | 56.4 | 21.5 | tiled_packed | 2.6x |
| 2e7 | hot | 600 | mean | 6.6 | 5.9 | grid_u8 | 1.1x |
| 2e7 | hot | 2000 | mean | 24.6 | 23.8 | grid_u8 | 1.0x |
| 2e7 | sorted_x | 600 | mean | 6.0 | 5.0 | grid_u8 | 1.2x |
| 2e7 | sorted_x | 2000 | count | 9.0 | 5.9 | grid_u8 | 1.5x |
| 1e8 | uniform | 600 | count | 16.9 | 11.0 | grid_u8 | 1.5x |
| 1e8 | uniform | 2000 | count | 117.9 | 29.6 | tiled_separate | 4.0x |

The 1e8 rows are from a single count-only run. Before a machine restart I also ran 1e8 points on uniform data: 600x600 mean gave 105 ms for `grid` and 45 to 48 ms for `tiled` (2.2x), and 2000x2000 mean 265 ms against 65 ms (4.1x). Figures below marked "pre-restart" come from those earlier runs, which are not in the results file; they were consistent with the recorded runs.

Across the 94 recorded configurations (1e6 and 2e7 points, 5 distributions, 4 canvas sizes, count, mean and sum), `auto` is within 1.03x of the best strategy at the median, and slower than `grid` by more than 15% in 17 cases, almost all of them 2 to 4 ms calls where the difference is timer noise between identical kernels.

### What mattered

- **The per-thread footprint, not the number of cache lines per point.** Parallel mean at 600x600 loses because 18 threads each own 4 MB of random-access cells. Shrinking cells helps (below), and removing the per-thread copies helps most.
- **Tiling.** Points are binned into horizontal stripes (about 256 KB of cells each) in rounds of 1M to 4M points; each stripe is then drained by one thread straight into its slice of the output. There is no merge and no atomics. The binning pass costs about 1 ns per point and writes 4 bytes (count) or 12 bytes (mean) per point, so it only pays when grids miss cache: 2 to 4x faster for mean at 600x600 and up, and for count at 2000x2000 and up, on uniform and blob data. Pre-restart, at 1e8 uniform mean 600x600, overlapping the binning of round r+1 with the draining of round r (`rayon::join`) took the call from about 55 to 45 ms, and pre-sizing the bucket vectors cut system time roughly in half. Serial (single thread) tiling only wins at 2000x2000 mean (65 against 207 ms on 2e7 uniform points).
- **u8 counters with a sparse carry.** A 1-byte count per cell (a wrap is recorded in a sorted list of cell indexes and added back at the end) is exact for any input, and cuts count grids 4x. On 2e7 uniform points, count at 1000x1000 goes from 15.2 to 4.2 ms and at 2000x2000 from 28.3 to 16.4 ms. A dense carry array would cost as much as the u32 grid; the sparse list costs nothing unless a cell exceeds 255 points, and even a heavily clustered input only records one entry per 256 points. u16 was never better than u8 in the pre-restart runs, so it is selectable (`grid_u16`) but not used by `auto`.
- **Packed 12 byte sum+count cells for mean** (`f64` plus `u32`, unpadded) beat separate arrays by 5 to 20% on grids at 600x600 and above. 16-byte aligned interleaving was not better than packed, and was worse at 2000x2000 (pre-restart, 1e7 points: 67 against 55 ms for packed) because of the bigger footprint. On the recorded 2e7 uniform 2000x2000 run, packed beats separate (51.4 against 68.1 ms) and u8 counters improve it further (46.0 ms). The u8-count variant (9 bytes) is the best grid layout for mean once the canvas is large.

### What did not matter

- **Interleaving at small canvases.** At 100x100 everything is in L1 or L2 and all layouts are within noise.
- **Merge cost.** Pre-restart, on 1e7 points: the parallel merge of per-thread grids took 2 ms at 600x600 mean and 15 ms at 2000x2000 mean (about 45% of the call); a serial merge took 8 ms and 80 ms. The merge is therefore split across threads, but it is still a large share of the large-canvas case and is part of why tiling wins there.
- **Input bandwidth.** Pre-restart, summing three 1e8-point arrays from 6 to 18 threads moved 170 to 220 GB/s on this machine. Recorded parallel count at 600x600 on 1e8 points takes 10 to 11 ms with u8 counters, about 150 GB/s over the two input arrays, close to that limit, so there is little left to gain from chunk size or prefetch.
- **Float to int conversion and bounds checks.** Pre-restart, in a throwaway kernel on 1e7 points, I compared the loop against a single combined range test, branch-free index computation in batches, unchecked indexing, and clamping in the float domain. The scalar variants were within 10% of each other (0.75 to 1.1 ns per point, with the differences flipping sign between canvas sizes), and the batched branch-free variants were 30 to 40% slower. The loop does not vectorize because of the scatter. No `unsafe` was added.
- **Tile shape and size.** Pre-restart, at 1e8 uniform points, 600x600 mean: stripe counts from 32 to 128 and rounds from 2M to 8M points were within 5 to 10%; rounds of 256K points were 2.7x slower than 4M, and 600 one-row stripes were 2x slower than 150 stripes. 256 KB per stripe is the default.
- **Data distribution.** Sorted input (by x or by y) and clustered input do not produce slow paths: the store-to-load stall on repeated pixels is invisible (the `hot` case is as fast per point as uniform), and false sharing does not occur because each thread owns its grid or stripe. They do make grids cheaper, because few cache lines are touched, which is why `auto` keeps grids for clustered data on mid-size canvases. Tiling is the worst choice there: 2 to 8x slower than grids at 100x100 and 600x600 on `hot` and sorted data, because the binning pass writes every point even when the grid is already in cache. At 2000x2000 mean, tiling still wins on blobs (2.6x) and is about even on `hot` and sorted data.

### Heuristic (`src/auto.rs`)

For `parallel=True`, `strategy="auto"` chooses as follows, where `bytes` is the size of one grid in the narrowest layout that applies:

1. Layout for grids: count and mean use u8 counters once the canvas has at least 65536 cells (count only with at least as many points as cells: a sparse u32 grid is mostly untouched zero pages, while widening u8 counters writes all of it); smaller canvases use u32 counts and packed cells for mean. Sum, min and max use one f64 array.
2. Fewer than 2097152 points (524288 for `count_cat`): grids. Tiling has a fixed cost of a few ms at 2000x1500 (binning buffers, the second pass), and at 1e6 points it lost to grids in every case measured on the M5 Pro.
3. A grid pass gives each grid at least as many points as it has cells (and at least 65536), spread evenly so there is no small remainder grid, so `grids` is at most the thread count and often fewer; a pass with a single grid runs serially. If `grids * bytes` exceeds 48 bytes per input point, the cost of allocating and merging the grids outweighs binning: tiled.
4. If `bytes` fits in 3 MB: grids.
5. Otherwise estimate the cache lines one grid touches in its share of the input, from a 262144 point sample taken from the middle of the input (sorted data then looks like one thread's slice, scaled to the full per-thread count with a coupon-collector model). If that working set is over 3 MB: tiled. Otherwise grids. The estimate costs about 0.25 ms.

Serial calls use the same layouts with a larger cache budget (8 MB) and never allocate more than one grid. Tiled uses packed cells for mean. Count and sum, min and max tile with the plain layouts.

### Memory use

Tiled needs two sets of bucket buffers (one being filled, one being drained) holding at most one round of 4 to 12 byte records, so at most about 200 MB with the automatic round size; an explicit `round` above `max_buffer_bytes` (default 2 GB) is a `ValueError`. Measured extra memory over the input for 2e7 points at 2000x2000: tiled count 54 MB, tiled mean 147 MB, grid count 290 MB and grid mean 900 MB (18 threads). Grids' footprint grows with the thread count and canvas area, tiled's does not.

### Not done

- 2D tiles instead of stripes. Stripes already keep each tile within L2 and keep the output slice contiguous; 2D tiles would only add more buckets with shorter sequential runs, so they were not built.
- Layouts for `count_cat`, which still uses one u32 grid per thread.
- Min and max with tiling pays the same binning price as sum; they behave like sum in the tables and use the same heuristic.

## Differences and caveats

- Ranges must be given and finite with `lo < hi`; datashader infers them from the data when omitted, and degenerate ranges are expanded. Here they raise `ValueError`.
- Inputs must be contiguous 1D float64 arrays (int32 codes for categories); there is no dtype conversion.
- Linear axes only. No dask, no `var`/`std`/`first`/`last`/`any`/`count_distinct`, no antialiasing, no other glyphs.
- Missing category codes (negative) are skipped. Datashader currently counts them in the last category through negative indexing in numba, so the test compares against datashader on the rows that have a category.
- Parallel sum and mean can differ from serial in the last bits. Parallel memory use is one grid per thread for the `grid` strategies (for `count_cat`, `height * width * ncat * 4` bytes each) and bounded buffers for `tiled`.
- Results are returned as plain numpy arrays, not `xr.DataArray`s with coordinates.
