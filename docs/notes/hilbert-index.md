# Hilbert row order and range index on the census (2026-12-06)

`RowOrder::hilbert` sorts rows by their distance along an order-16 Hilbert curve over the
extent of the finite points (65536 cells per axis; ties in row order, non-finite rows last).
Every aligned quadtree cell at every level is then one run of rows, so `HilbertIndex` keeps no
permutation, only one `u32` row offset per cell of a `2^level` grid (level 12 at most, about 8
points per cell). It checks the order once at build. A box query walks the quadtree and
returns row ranges in row order: `cover` merges every adjacent range and tests no point (for
aggregation, which bins out the points outside its view), `ranges` keeps the inside and
boundary ranges apart, and `rows`, `count`, `select` and `nearest` test only boundary rows.

This is spatialpandas' `pack_partitions` without Dask: one sort, then `partitions` gives each
chunk's bounds, and `prepare.py --parquet` writes row groups whose statistics hold them.

## Benchmark

`python examples/bokeh/census_hybrid/bench_order.py ~/data/census/npy`

Desktop, Ryzen 9 5900X (12 cores, 24 threads), 64 GB, Linux, CPU only. 306,675,004 points
(x and y float32, race int8), files checked against their SHA-256 sums. Views centred on
Manhattan, 1200x800, `count_cat` through `AggregationService.aggregate` with the browser's
origin and `index_share=0.1`, so every view takes the index path. The box is the view widened
by its own size on every side, as `ViewportHybrid` ships it. Medians of 5; two runs. Every
variant's aggregates equal the original order's exactly.

| | original + GridIndex | Morton + GridIndex | Hilbert + HilbertIndex |
|---|---|---|---|
| sort (order + apply columns) | | 1.3-1.5 s + 0.3 s | 2.8-3.8 s + 0.3 s |
| index build | 2.7-6.6 s | 2.1-4.6 s | 3.5-3.9 s |
| index size | 1294 MB | 1294 MB | 67 MB |

Server aggregate (ms, run 1 / run 2):

| view | rows | original | Morton | Hilbert |
|---|---|---|---|---|
| block (1 km) | 9,115 | 3.1 / 3.3 | 1.1 / 1.2 | 1.0 / 1.3 |
| neighbourhood (8 km) | 403,988 | 6.8 / 8.0 | 7.0 / 6.1 | 3.5 / 4.3 |
| city (60 km) | 9,263,686 | 110 / 95 | 186 / 113 | 46 / 44 |

Box rows (find the rows, then gather x, y and race; ms, run 1 / run 2):

| box | rows | MB | original find | Hilbert find | original gather | Hilbert gather |
|---|---|---|---|---|---|---|
| block x3 | 93,359 | 0.8 | 23 / 24 | 0.2 / 0.3 | 0.3 / 0.4 | 0.3 / 0.5 |
| neighbourhood x3 | 2,543,310 | 22.9 | 32 / 31 | 0.8 / 2.1 | 11 / 10 | 9 / 11 |
| city x3 | 16,815,601 | 151 | 132 / 93 | 25 / 27 | 146 / 77 | 72 / 79 |

The grid finds box rows through a bitmask over all 306.7M rows (38 MB to clear and scan),
the Hilbert index straight from its ranges. Gathering sorted rows costs about the same in
both orders; slicing the inside ranges instead of gathering would cut it further.

Ranges per query (city view): the index covers the view with 57 ranges (113 when inside and
boundary ranges are kept apart, 6 and 14 at neighbourhood zoom, 1 at block zoom). The exact
rows in the view form 2,939 runs in Hilbert order, 4,885 in Morton order and 7,060 in the
original order; within a curve cell (about 100 m) rows keep their original order, so the
boundary cells interleave.

## In the app

`prepare.py ~/data/census/npy ~/data/census/npy-hilbert --hilbert` writes the sorted columns
(3.1 s to sort, 0.4 s to reorder) and an `ORDER` file; `census_data.py` then builds the service
with `spatial_index="hilbert"`. A scripted trace (`trace.py --no-webgpu`, `CENSUS_BACKEND=cpu`)
ran without errors and shipped boxes from the Hilbert index; with the app's 3M-row
`CENSUS_INDEX_ROWS` its index-path frames took 20-38 ms in both orders, and the trace is
dominated by full CPU scans of wider views (110-570 ms), which the order does not change.
Since a 9.3M-row city view aggregates in 45 ms from Hilbert ranges, the index threshold can be
raised for Hilbert-sorted data.

The first `prepare.py --hilbert` run on the desktop wrote 120 corrupted values (known failure
24, bad RAM): the written arrays no longer held the same multiset of values and
`HilbertIndex` refused them as unsorted. The second run matched an independent sort in memory
and on disk.
