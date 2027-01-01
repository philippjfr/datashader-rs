//! Timestamp columns and time windows.
//!
//! A timestamp is an `i64` count of [`TimeUnit`]s since the Unix epoch, the layout of numpy's
//! `datetime64`, Arrow's `Timestamp` and pandas. `i64::MIN` is a missing time (numpy's and
//! pandas' `NaT`) and is outside every window.
//!
//! A [`TimeWindow`] is half-open, `[start, end)`, with either bound optional, in a unit of its
//! own. Its bounds become bounds in the column's unit by one rule, rounding up: a row `v` is
//! in the window iff `start <= v < end` as instants, so it needs `v >= ceil(start)` and
//! `v < ceil(end)` in the column's unit. Every backend (the CPU kernels here, datashader-wasm,
//! WebGPU and the native GPU host) applies the same integer rule and compares the 64-bit values
//! exactly, so they select the same rows.
//!
//! ```
//! use datashader_core::selection::{TimeColumn, TimeUnit, TimeWindow};
//!
//! // Seconds since the epoch; a window given in milliseconds.
//! let t = [0_i64, 59, 60, 61, 119, 120];
//! let w = TimeWindow::between(59_500, 120_000, TimeUnit::Millis);
//! let col = TimeColumn::new(&t, TimeUnit::Seconds);
//! assert_eq!(col.select(&w, false).to_indices(), [2, 3, 4]);
//! ```

use super::{select, select_within, Predicate, Selection};
use crate::Error;

/// The missing timestamp, outside every window.
pub const NAT: i64 = i64::MIN;

/// The unit of a timestamp column or window bound.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TimeUnit {
    Seconds,
    #[default]
    Millis,
    Micros,
    Nanos,
}

impl TimeUnit {
    pub const ALL: [TimeUnit; 4] = [Self::Seconds, Self::Millis, Self::Micros, Self::Nanos];

    /// `"s"`, `"ms"`, `"us"` (or `"μs"`) or `"ns"`.
    pub fn parse(name: &str) -> Result<Self, Error> {
        Ok(match name {
            "s" => Self::Seconds,
            "ms" => Self::Millis,
            "us" | "μs" => Self::Micros,
            "ns" => Self::Nanos,
            _ => {
                return Err(Error::InvalidSelection(format!(
                    "unknown time unit {name:?}, expected one of s, ms, us, ns"
                )))
            }
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Seconds => "s",
            Self::Millis => "ms",
            Self::Micros => "us",
            Self::Nanos => "ns",
        }
    }

    /// Nanoseconds in one unit.
    pub fn nanos(self) -> i128 {
        match self {
            Self::Seconds => 1_000_000_000,
            Self::Millis => 1_000_000,
            Self::Micros => 1_000,
            Self::Nanos => 1,
        }
    }

    /// The instant `t` (a count of `from` units) as a count of this unit, rounded up: the
    /// first value of this unit at or after `t`. Exact for every `i64` input.
    pub fn ceil_from(self, t: i128, from: TimeUnit) -> i128 {
        let (f, c) = (from.nanos(), self.nanos());
        if f >= c {
            t * (f / c)
        } else {
            ceil_div(t, c / f)
        }
    }
}

impl std::fmt::Display for TimeUnit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

fn ceil_div(a: i128, b: i128) -> i128 {
    let q = a.div_euclid(b);
    if a.rem_euclid(b) == 0 {
        q
    } else {
        q + 1
    }
}

/// A half-open time window `[start, end)` in `unit`; a missing bound leaves that side open.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TimeWindow {
    pub start: Option<i64>,
    pub end: Option<i64>,
    pub unit: TimeUnit,
}

impl TimeWindow {
    /// `start <= t < end`.
    pub fn between(start: i64, end: i64, unit: TimeUnit) -> Self {
        Self {
            start: Some(start),
            end: Some(end),
            unit,
        }
    }

    /// `t < end`.
    pub fn before(end: i64, unit: TimeUnit) -> Self {
        Self {
            start: None,
            end: Some(end),
            unit,
        }
    }

    /// `t >= start`, so `after(a) & before(b)` is `between(a, b)`.
    pub fn after(start: i64, unit: TimeUnit) -> Self {
        Self {
            start: Some(start),
            end: None,
            unit,
        }
    }

    /// Every time but `NaT`.
    pub fn all(unit: TimeUnit) -> Self {
        Self {
            start: None,
            end: None,
            unit,
        }
    }

    /// The window moved by `delta` of its unit, for stepping a player; an open side stays open.
    pub fn shifted(self, delta: i64) -> Self {
        Self {
            start: self.start.map(|s| s.saturating_add(delta)),
            end: self.end.map(|e| e.saturating_add(delta)),
            unit: self.unit,
        }
    }

    /// The inclusive bounds `lo..=hi` of the values of a column in `unit` inside the window,
    /// or `None` when none can be. `NaT` is always outside, and so are both ends of `i64`.
    pub fn bounds(&self, unit: TimeUnit) -> Option<(i64, i64)> {
        let lo = self
            .start
            .map_or(i128::MIN, |s| unit.ceil_from(s as i128, self.unit))
            .max(NAT as i128 + 1);
        let hi = self
            .end
            .map_or(i128::MAX, |e| unit.ceil_from(e as i128, self.unit) - 1)
            .min(i64::MAX as i128);
        (lo <= hi).then_some((lo as i64, hi as i64))
    }

    /// The window as a predicate on a column in `unit`, for [`Query`](super::Query)s and the
    /// hosts that test integer columns themselves. An empty window is `In([])`.
    pub fn predicate(&self, unit: TimeUnit) -> Predicate {
        match self.bounds(unit) {
            Some((lo, hi)) => Predicate::IntBetween(lo as i128, hi as i128),
            None => Predicate::In(Vec::new()),
        }
    }
}

/// A borrowed timestamp column: `i64` counts of `unit` since the epoch, `NaT` for missing.
///
/// [`new`](Self::new) checks once whether the values are sorted (non-decreasing, as event
/// logs often are). Windows on a sorted column are found by binary search and set as one run
/// of rows, in O(log n) plus the words of the run, rather than by testing every row.
#[derive(Clone, Copy, Debug)]
pub struct TimeColumn<'a> {
    values: &'a [i64],
    unit: TimeUnit,
    sorted: bool,
}

impl<'a> TimeColumn<'a> {
    pub fn new(values: &'a [i64], unit: TimeUnit) -> Self {
        let sorted = values.windows(2).all(|w| w[0] <= w[1]);
        Self {
            values,
            unit,
            sorted,
        }
    }

    /// Without the sortedness check, for a column known to be sorted (`sorted = true`) or
    /// that should be scanned anyway. A column claimed sorted that is not selects the wrong
    /// rows.
    pub fn with_sorted(values: &'a [i64], unit: TimeUnit, sorted: bool) -> Self {
        Self {
            values,
            unit,
            sorted,
        }
    }

    pub fn values(&self) -> &'a [i64] {
        self.values
    }

    pub fn unit(&self) -> TimeUnit {
        self.unit
    }

    pub fn is_sorted(&self) -> bool {
        self.sorted
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The smallest and largest time that is not `NaT`, or `None` when every row is `NaT`.
    pub fn range(&self) -> Option<(i64, i64)> {
        if self.sorted {
            let first = self.values.partition_point(|&v| v == NAT);
            return (first < self.values.len())
                .then(|| (self.values[first], *self.values.last().unwrap()));
        }
        let mut out: Option<(i64, i64)> = None;
        for &v in self.values {
            if v != NAT {
                out = Some(out.map_or((v, v), |(lo, hi)| (lo.min(v), hi.max(v))));
            }
        }
        out
    }

    /// The rows of a sorted column in `lo..=hi`, as a row range.
    fn run(&self, lo: i64, hi: i64) -> std::ops::Range<usize> {
        let a = self.values.partition_point(|&v| v < lo);
        let b = self.values.partition_point(|&v| v <= hi);
        a..b.max(a)
    }

    /// The rows inside `window`. With `parallel` (and the `parallel` feature) an unsorted
    /// column is tested on the rayon pool.
    ///
    /// # Panics
    /// If the column is longer than [`MAX_LEN`](super::MAX_LEN).
    pub fn select(&self, window: &TimeWindow, parallel: bool) -> Selection {
        let Some((lo, hi)) = window.bounds(self.unit) else {
            return Selection::new(self.values.len());
        };
        if self.sorted {
            let mut sel = Selection::new(self.values.len());
            sel.set_range(self.run(lo, hi), true);
            return sel;
        }
        select(
            self.values,
            &Predicate::IntBetween(lo as i128, hi as i128),
            parallel,
        )
    }

    /// The rows of `within` inside `window`: `select(window) & within`, testing only the
    /// 64-row words where `within` has a row.
    ///
    /// # Panics
    /// If `within.len() != self.len()`.
    pub fn select_within(
        &self,
        window: &TimeWindow,
        within: &Selection,
        parallel: bool,
    ) -> Selection {
        assert_eq!(
            within.len(),
            self.values.len(),
            "within must have one row per time"
        );
        let Some((lo, hi)) = window.bounds(self.unit) else {
            return Selection::new(self.values.len());
        };
        if self.sorted {
            let mut sel = within.clone();
            let run = self.run(lo, hi);
            sel.set_range(0..run.start, false);
            sel.set_range(run.end..self.values.len(), false);
            return sel;
        }
        select_within(
            self.values,
            &Predicate::IntBetween(lo as i128, hi as i128),
            within,
            parallel,
        )
    }

    /// The number of rows inside `window`, without building a selection when the column is
    /// sorted.
    pub fn count(&self, window: &TimeWindow) -> usize {
        match window.bounds(self.unit) {
            None => 0,
            Some((lo, hi)) if self.sorted => self.run(lo, hi).len(),
            Some((lo, hi)) => self.values.iter().filter(|&&v| lo <= v && v <= hi).count(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const UNITS: [TimeUnit; 4] = TimeUnit::ALL;

    fn brute(values: &[i64], unit: TimeUnit, w: &TimeWindow) -> Vec<u32> {
        // As instants in nanoseconds (i128), no rounding anywhere.
        let wn = w.unit.nanos();
        let cn = unit.nanos();
        values
            .iter()
            .enumerate()
            .filter(|&(_, &v)| {
                v != NAT
                    && w.start.is_none_or(|s| v as i128 * cn >= s as i128 * wn)
                    && w.end.is_none_or(|e| (v as i128) * cn < e as i128 * wn)
            })
            .map(|(i, _)| i as u32)
            .collect()
    }

    #[test]
    fn parse_units() {
        for u in UNITS {
            assert_eq!(TimeUnit::parse(u.name()).unwrap(), u);
        }
        assert_eq!(TimeUnit::parse("μs").unwrap(), TimeUnit::Micros);
        assert!(TimeUnit::parse("D").is_err());
    }

    #[test]
    fn ceil_from_rounds_up() {
        use TimeUnit::*;
        assert_eq!(Seconds.ceil_from(1_000, Millis), 1);
        assert_eq!(Seconds.ceil_from(1_001, Millis), 2);
        assert_eq!(Seconds.ceil_from(-1_001, Millis), -1);
        assert_eq!(Seconds.ceil_from(-1_000, Millis), -1);
        assert_eq!(Seconds.ceil_from(-999, Millis), 0);
        assert_eq!(Nanos.ceil_from(3, Seconds), 3_000_000_000);
        assert_eq!(
            Nanos.ceil_from(i64::MAX as i128, Seconds),
            i64::MAX as i128 * 1_000_000_000
        );
        assert_eq!(Millis.ceil_from(7, Millis), 7);
    }

    #[test]
    fn windows_in_every_unit_pair() {
        // Values around zero, the second, millisecond and microsecond boundaries, the extremes
        // and NaT.
        let mut values = vec![NAT, NAT + 1, i64::MAX, i64::MAX - 1, 0, -1, 1];
        for base in [1_000_i64, 1_000_000, 1_000_000_000, 1_700_000_000_000] {
            for d in [-2, -1, 0, 1, 2] {
                values.push(base + d);
                values.push(-base + d);
            }
        }
        let bounds = [
            -1_000_000_001,
            -1_000_001,
            -1_000,
            -1,
            0,
            1,
            999,
            1_000,
            1_001,
            999_999,
            1_000_000,
            1_000_000_001,
            1_700_000_000_000,
        ];
        for cu in UNITS {
            for wu in UNITS {
                let col = TimeColumn::new(&values, cu);
                assert!(!col.is_sorted());
                for &a in &bounds {
                    for &b in &bounds {
                        for w in [
                            TimeWindow::between(a, b, wu),
                            TimeWindow::before(b, wu),
                            TimeWindow::after(a, wu),
                        ] {
                            let got = col.select(&w, false).to_indices();
                            assert_eq!(got, brute(&values, cu, &w), "{cu} {w:?}");
                            assert_eq!(col.count(&w), got.len());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn nat_is_outside_every_window() {
        let v = [NAT, 0, NAT];
        let col = TimeColumn::new(&v, TimeUnit::Nanos);
        assert_eq!(
            col.select(&TimeWindow::all(TimeUnit::Nanos), false)
                .to_indices(),
            [1]
        );
        assert_eq!(
            col.select(&TimeWindow::before(1, TimeUnit::Nanos), false)
                .to_indices(),
            [1]
        );
        assert_eq!(
            TimeWindow::before(i64::MIN, TimeUnit::Nanos).bounds(TimeUnit::Nanos),
            None
        );
    }

    #[test]
    fn sorted_column_matches_scan() {
        let mut v: Vec<i64> = (0..10_000).map(|i| (i * 7919) % 5000 - 2500).collect();
        v.push(NAT);
        v.sort_unstable();
        let sorted = TimeColumn::new(&v, TimeUnit::Millis);
        assert!(sorted.is_sorted());
        let scan = TimeColumn::with_sorted(&v, TimeUnit::Millis, false);
        let within =
            Selection::from_indices(v.len(), &(0..v.len() as u32).step_by(3).collect::<Vec<_>>())
                .unwrap();
        for (a, b) in [(-3000, 3000), (-10, 10), (0, 1), (5, 5), (2499, 2600)] {
            for wu in [TimeUnit::Millis, TimeUnit::Micros, TimeUnit::Seconds] {
                let w = TimeWindow::between(a, b, wu);
                assert_eq!(sorted.select(&w, false), scan.select(&w, false));
                assert_eq!(
                    sorted.select_within(&w, &within, false),
                    scan.select_within(&w, &within, false)
                );
                assert_eq!(sorted.count(&w), scan.count(&w));
            }
        }
        assert_eq!(sorted.range(), Some((-2500, 2499)));
        assert_eq!(scan.range(), Some((-2500, 2499)));
    }

    #[test]
    fn predicate_and_query() {
        use crate::selection::{ColumnRef, Query, Table};
        let t = [10_i64, 20, 30, 40];
        let w = TimeWindow::between(20, 40, TimeUnit::Seconds);
        assert_eq!(
            w.predicate(TimeUnit::Seconds),
            Predicate::IntBetween(20, 39)
        );
        let table = Table::new(4).column("t", ColumnRef::I64(&t)).unwrap();
        let q = Query::Where {
            column: "t".into(),
            predicate: w.predicate(TimeUnit::Seconds),
        };
        assert_eq!(q.evaluate(&table, false).unwrap().to_indices(), [1, 2]);
        let empty = TimeWindow::between(5, 5, TimeUnit::Seconds);
        assert!(select(&t, &empty.predicate(TimeUnit::Seconds), false).none());
        assert_eq!(
            TimeWindow::between(1, 2, TimeUnit::Seconds).shifted(3),
            TimeWindow::between(4, 5, TimeUnit::Seconds)
        );
    }
}
