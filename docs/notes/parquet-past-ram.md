# Serving points from Parquet past RAM

`AggregationService` holds every column in memory: the census (306.7M points) takes 8.3 GB of
server RSS, and nothing larger fits a smaller machine. `write_parquet` and
`AggregationService.from_parquet` keep the points on disk in Hilbert order instead and read
only the row groups a view meets.

## Layout

- Rows are sorted with `RowOrder.hilbert` and cut into row groups along the curve's quadtree
  (`partitions(..., aligned=True)`, datashader-core `index::aligned_partitions`): a cell with
  more than `row_group_rows` points is split among its four children and consecutive children
  are merged while they fit. Fixed-size groups (`partitions`) cross from dense cells into
  sparse ones where density changes, and then their bounds span both: at 1e6 synthetic points
  the 800 m view read 197k rows with fixed 64k groups and 103k with aligned ones.
- Each group's x and y min/max are the Parquet column statistics; nothing else is needed to
  prune. The footer's key-value metadata (`datashader`) names the coordinate and row id
  columns and the order.
- The input row of every point is a `row` column (uint32), so selections, hovers and
  `row_column` answer with the rows the data had before sorting. It is a third of the file for
  the census columns; `row_ids=None` leaves it out.
- Pages are uncompressed and PLAIN, one per column chunk, with the values 64-byte aligned in
  the file (padding between chunks), so a row group of a memory-mapped file is a numpy view.
  Categories are dictionary-encoded strings (RLE/bit-packed codes, 3 bits for 5 categories).
  pyarrow reads the files with their statistics and schema.

The writer and reader are datashader-core's `parquet` module (feature `parquet`, no
dependencies) rather than pyarrow or the `parquet` crate: the pixi environments have no
pyarrow, which decodes pages into its own buffers rather than letting a row group be viewed
in place, and the
`parquet` crate would pull arrow, thrift and compression crates into a core that builds for
wasm32 without dependencies. The reader only reads what the writer writes (uncompressed,
one data page per chunk) and says why for other columns, like `read_ipc` does for Arrow.

## Serving

`ParquetAggregationService` (via `AggregationService.from_parquet`) reads the groups whose
bounds meet the view widened by a pixel, gathers x and y as float32 offsets from the origin in
one parallel pass (`_parquet_floats`) and aggregates them with the same kernels and backends.
A view holding more than `memory_budget` bytes (1 GiB by default) is aggregated a batch of
groups at a time and the partial grids added (count, count_cat and its summaries, sum, min,
max; mean as sum and count). Aggregates equal the in-memory service's bit for bit for counts,
count_cat, summaries, min and max (tested at every zoom level, with and without an origin, in
one batch and in many), and up to summation order for sum and mean.

Selections, hovers and pixel counts read only the groups near the query: groups inside a box
count whole, groups on its edge are scanned, nearest rows read groups from the closest bounds
out until no farther group can hold a nearer point.

The pyramid of a dataset that does not fit is built the same way: `PyramidBuilder` bins one
batch of groups at a time into the base grid and pools the levels at the end, so it needs the
pyramid's own memory (`pyramid_budget`) and one pass over the coordinate and code columns. As
for the in-memory service it is built in the background on first use; it is not stored with
the file. For the census that pass reads about 2.5 GB (x, y and codes), a few seconds from a
fast SSD; storing the base grid next to the file would save it at the cost of a second file
that goes stale with the data.

## Measurements

MacBook (Apple M5 Pro, 48 GB), `benchmarks/parquet_views.py --n 1e7`: 1e7 synthetic
census-like points (`server_frames/bench_data.census_like`, float32 Web Mercator, 5 categories),
count_cat at 1200x800 with the data minimum as origin, centred on the densest cluster. Memory is
`AggregationService(spatial_index="hilbert")` over the sorted columns with the index built and
`index_share` for 3M rows. The page cache holds the file (it was just written), so these are
warm reads; cold reads are not measured. Medians of 5.

| zoom | rows in view | memory | Parquet 16k | Parquet 64k | Parquet 256k | Parquet 64k, 64 MB budget |
|---|---|---|---|---|---|---|
| US | 7,431,772 | 6.9 ms | 14.4 ms | 14.0 ms | 15.8 ms | 19.9 ms |
| state | 1,055,308 | 2.9 ms | 3.5 ms | 4.0 ms | 4.8 ms | 4.2 ms |
| metro | 811,154 | 2.1 ms | 3.1 ms | 3.2 ms | 4.0 ms | 3.3 ms |
| neighbourhood | 100,644 | 0.9 ms | 1.6 ms | 2.0 ms | 3.4 ms | 2.2 ms |
| block | 1,068 | 0.1 ms | 0.2 ms | 0.4 ms | 1.9 ms | 0.8 ms |

Rows and bytes read per frame, by the most rows a row group holds:

| zoom | 16k | 64k | 256k |
|---|---|---|---|
| US | 7,519,906 rows, 63.1 MB | 7,630,147, 63.9 MB | 8,036,907, 67.3 MB |
| state | 1,116,398, 9.4 MB | 1,249,077, 10.5 MB | 1,551,800, 13.0 MB |
| metro | 819,032, 6.9 MB | 860,618, 7.2 MB | 1,071,100, 9.0 MB |
| neighbourhood | 208,925, 1.8 MB | 413,835, 3.5 MB | 980,732, 8.2 MB |
| block | 15,199, 0.1 MB | 56,439, 0.5 MB | 519,334, 4.4 MB |

| | memory | Parquet 64k |
|---|---|---|
| files | 90 MB of .npy (x, y float32, race int8) | 124 MB (84 MB without row ids), 294 row groups |
| write / load | load 8 ms, sort and index 97 ms | `write_parquet` 0.16 s, open 7 ms |
| count_cat pyramid (256 MB budget) | 28 ms | 38 ms (35 ms in 64 MB batches) |
| peak RSS after the frames | 661 MB | 358 MB (392 MB with the 64 MB budget) |
| peak RSS with the pyramid | 767 MB | 569 MB (508 MB) |

The process holds 81 MB after its imports. RSS on macOS counts the mapped file's resident
pages, which the system can drop under pressure, so the Parquet figures overstate what it needs;
the wide view's gathered offsets and codes (about 90 MB at 1e7) and the 256 MB pyramid are
the rest.

Wide views cost twice the in-memory scan: the in-memory service keeps the float32 offsets
ready, while every Parquet frame gathers and offsets them again (7 ms of the 14). Those are the
views the pyramid preview answers first. Smaller groups help deep zooms and cost footer size
and open time (1232 groups open in 11 ms; the census at 16k rows would have 19k groups); 64k
stays the default.

## Not measured here

- The census itself and anything past the laptop's 1e7 cap. A desktop run should write the
  306.7M census from its .npy columns (`write_parquet` needs x and y in memory for the sort,
  with the sort's keys, the order and the sorted copies roughly 30 bytes a point, 9 GB; the
  race codes are gathered a row group at a time) and measure, per zoom level of the census-hybrid table: frame time and
  bytes read with a warm page cache and after dropping it (`echo 3 >
  /proc/sys/vm/drop_caches`), server RSS with `memory_budget` at 1 GB and 256 MB against the
  8.3 GB of the in-memory service, the pyramid build from the file, and `trace.py` against a
  census_hybrid app on `from_parquet` for the first-frame and settle times.
- Cold reads on the laptop (purging the page cache needs root).
- The GPU backend over Parquet: `backend="gpu"` gives the same count_cat frames as the CPU
  (checked at 3e5 points on Metal), but it uploads each request's rows, which is unlikely to
  beat the CPU for wide views, and is not benchmarked.
