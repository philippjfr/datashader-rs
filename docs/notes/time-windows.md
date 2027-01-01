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
  with `"time_window"` requests, `gpu.Points(times=...)` with `aggregate(time_window=...)`.
- datashader-wasm: `Points.setTimes` and `selectTime`, then `aggregateSelected`.
- datashader-js: `upload(..., {times, timeUnit})`, `uploadArrow({times})`, `Points.setTimes`,
  `selectTime`, `{time: window}` in `query`, and `Canvas.points({timeWindow})` on the webgpu,
  wasm and worker backends. The JS CPU backend is frozen and throws `NotSupportedError`.
- deck.gl: `DatashaderLayer` `time`, `timeUnit` and `timeWindow` props.
- datashader-bokeh: `DatashaderRenderer` `time` and `time_window`, `time_slider`, and in HoloViews
  the `time` and `time_window` plot options, `time_slider(...).hook` and `time_window_hook(stream)`.

## Moving-window re-aggregation

`benchmarks/time_windows.py` steps a 3-day window a day at a time over 30 days of events
(random time order) and re-aggregates an 800x600 count each time, against the same aggregate
without a window. Medians, Apple M5 Pro, 1e7 points:

BENCH_TABLE

The WASM and WebGPU rows are datashader-js in headless Chromium and include reading the
aggregate back. 1e8 points were not run on this machine, which keeps heavy runs at 1e7;
`python benchmarks/time_windows.py --n 1e8` runs them where there is room (about 6 GB for the
Python backends, more for a browser tab).
