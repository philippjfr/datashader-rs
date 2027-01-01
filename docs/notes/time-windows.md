# Time windows: timestamp columns, the window rule and the GPU encoding

Points can carry a timestamp per row, and every backend can aggregate only the rows inside a
time window without copying a column. This page covers the column type, the rule that decides
which rows a window holds, how WebGPU and native GPUs compare 64-bit times with 32-bit words,
and what moving a window costs.

## The column

A timestamp column is int64: a count of seconds, milliseconds, microseconds or nanoseconds since
the Unix epoch, with the unit recorded next to it. `i64::MIN` (numpy's NaT) is a missing time and
is in no window. The ingest paths keep the values as they come:

| input | column |
|---|---|
| numpy `datetime64[s/ms/us/ns]` | viewed as int64 in its unit, no copy (D, h, m and W become seconds) |
| pandas datetime Series/Index, tz-aware or not | UTC int64 in its unit |
| Arrow `timestamp[unit]` (any timezone), `date32`, `date64` | int64 in its unit, seconds for date32, ms for date64, nulls as NaT |
| Python integers or an int64 array | as given, with an explicit unit |
| JS `BigInt64Array` | as given |
| JS numbers or `Date`s (and Bokeh's datetime columns, float ms) | floored to whole units |

In Python `datashader_rs.time.to_epoch` does the conversion, in datashader-js `toTimes`, and
`ArrowTable.times` reads Arrow columns. Flooring JS numbers keeps every window whose bounds are
whole units exact, which is what Bokeh's datetime sliders produce.

## The rule

A window is half-open, `[start, end)`, either side optional. A row with time `v` (in the column's
unit) is inside when

```
ceil(start in the column's unit) <= v < ceil(end in the column's unit)
```

computed exactly with integers (i128 in Rust, BigInt in JS, Python ints). Bounds may be given in
any unit (datetimes, ISO strings, counts of a unit, fractional numbers down to the nanosecond);
a window with bounds in two units is expressed in the finer one first. So `after(a)` and
`before(b)` together select exactly what `between(a, b)` selects, a nanosecond bound on a column
of seconds behaves as the instant it names, and a window narrower than the column's unit can be
empty. Bounds outside int64 clamp to `[i64::MIN + 1, i64::MAX]`.

Every backend turns the window into inclusive bounds `[lo, hi]` in the column's unit with the same
arithmetic (`TimeWindow::bounds` in datashader-core, `windowBounds` in datashader-js) and then
compares integers, so CPU, WASM, worker, WebGPU and native GPU select the same rows bit for bit.
A time-sorted column is windowed by binary search and the selection is written as a run; an
unsorted one is scanned.

## GPU encoding

WGSL has no 64-bit integers. The column goes to the GPU as two `u32` planes, the low and high words
of each value, 4 bytes per row each, so they fit wherever a coordinate column fits. `window.wgsl`
compares the key `(hi ^ 0x80000000, lo)` lexicographically, high word first, which orders keys as
the signed int64 values order. The test is therefore exact over the whole int64 range: to the
nanosecond across the full range of `datetime64[ns]` (1677 to 2262), and trivially to the second
across decades or to the millisecond within days. There is no float anywhere between the column
and the comparison, so there is no precision budget to document beyond the column's own unit.

One thread handles 32 rows and writes one mask word. With a selection, the window's word is
ANDed with the selection's word (or with its complement for `selectionMode: 'unselected'`) in the
same pass, so the aggregation kernels read one mask holding exactly the rows to aggregate. Moving
the window moves 32 bytes of parameters to the GPU and nothing back. datashader-wgpu (native)
uses the same shader through `Windower`.

The exactness tests cover values on both sides of every edge of the encoding (the sign, 2^31 and
2^32 in the low word, 2^53, the ends of int64 and NaT) in every unit, with bounds in seconds and
in nanoseconds, against the integer rule, on WebGPU in Chromium
(`test_webgpu_time_windows_are_exact_at_the_edges`) and on native wgpu (`datashader-wgpu` `tests/window.rs`).

## Where windows apply

- datashader-core: `TimeColumn::select` and `TimeWindow`, combined with other predicates through
  `Query` (`Predicate::IntBetween`).
- datashader_rs: `time_window(times, start, end)`, `TimeColumn`, `AggregationService(time=...)`
  with `"time_window"` requests (and hover `cell_counts`), `gpu.Points(times=...)` with
  `aggregate(time_window=...)`. Request bounds are JSON numbers of `"time_unit"`, or strings of
  decimal digits for counts past 2^53 (nanoseconds after April 1970), which datashader-js sends
  so that no bound is rounded on the way.
- datashader-wasm: `Points.setTimes` and `selectTime`, then `aggregateSelected`.
- datashader-js: `upload(..., {times, timeUnit})`, `uploadArrow({times})`, `Points.setTimes`,
  `selectTime`, `{time: window}` in `query`, and `Canvas.points({timeWindow})` on the webgpu,
  wasm and worker backends. The JS CPU backend is frozen and throws `NotSupportedError`.
- deck.gl: `DatashaderLayer` `time`, `timeUnit` and `timeWindow` props.
- datashader-bokeh: `DatashaderRenderer` `time` and `time_window`, `time_slider`, and in HoloViews
  the `time` and `time_window` plot options, `time_slider(...).hook` and `time_window_hook(stream)`.

## Moving-window re-aggregation

`benchmarks/time_windows.py` steps a 3-day window a day at a time over 30 days of events
and re-aggregates an 800x600 count each time, against the same aggregate
without a window. Medians, Apple M5 Pro, 1e7 points:

| Backend | No window | Window | Select | Window, sorted times | Select, sorted |
|---|---:|---:|---:|---:|---:|
| CPU, `AggregationService` | 2.4 ms | 2.5 ms | 0.5 ms | 1.9 ms | <0.1 ms |
| native wgpu (Metal), `gpu.Points` | 4.1 ms | 3.3 ms | n/a | 1.7 ms | n/a |
| WASM, datashader-js | 11.3 ms | 6.4 ms | 3.9 ms | 1.8 ms | 0.1 ms |
| WebGPU, datashader-js | 4.7 ms | 3.8 ms | 1.3 ms | 3.3 ms | 1.3 ms |

"Window" is the windowed aggregate and "Select" only finding the window's rows
(`TimeColumn.select`, `Points.selectTime`). Times are in random order except in the sorted
columns (`--sorted`), where the CPU and WASM backends find the window by binary search; the GPU
kernels still test every row and gain only from the window's rows being contiguous.

The WASM and WebGPU rows are datashader-js in headless Chromium and include reading the
aggregate back. 1e8 points were not run on this machine, which keeps heavy runs at 1e7;
`python benchmarks/time_windows.py --n 1e8` runs them where there is room (about 6 GB for the
Python backends, more for a browser tab).
