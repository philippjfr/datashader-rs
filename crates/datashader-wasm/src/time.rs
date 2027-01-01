//! Timestamp columns on resident points and time windows over them.
//!
//! `setTimes` stores int64 times (a `BigInt64Array` of counts of `s`, `ms`, `us` or `ns` since
//! the epoch) next to the points; rows without a time hold NaT and are outside every window.
//! `selectTime` returns the rows of a half-open window `[start, end)` as a `Selection`, which
//! `aggregateSelected` aggregates without copying a column. A time-sorted column is windowed by
//! binary search.

use datashader_core::selection::{TimeColumn, TimeUnit, TimeWindow, NAT};
use wasm_bindgen::prelude::*;

use crate::selection::Selection;
use crate::{core_err, js_err, to_usize, Points};

/// The time column of [`Points`].
pub(crate) struct Times {
    values: Vec<i64>,
    unit: TimeUnit,
    /// Whether `values` is non-decreasing, computed on first use after a write.
    sorted: Option<bool>,
}

fn unit(name: &str) -> Result<TimeUnit, JsError> {
    TimeUnit::parse(name).map_err(|e| js_err(core_err(e)))
}

#[wasm_bindgen]
impl Points {
    /// Writes `src` (int64 counts of `unit` since the epoch, `-2^63` for a missing time) into
    /// the time column from row `start` (default 0). The first call allocates the column, with
    /// every row missing; later calls must use the same unit.
    #[wasm_bindgen(js_name = setTimes)]
    pub fn set_times(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "BigInt64Array")] src: &[i64],
        #[wasm_bindgen(unchecked_param_type = "'s' | 'ms' | 'us' | 'ns'")] unit_name: &str,
        start: Option<f64>,
    ) -> Result<(), JsError> {
        let u = unit(unit_name)?;
        let start = to_usize("start", start.unwrap_or(0.0))?;
        crate::check_write("times", start, src.len(), self.len).map_err(js_err)?;
        let len = self.len;
        let times = self.times.get_or_insert_with(|| Times {
            values: vec![NAT; len],
            unit: u,
            sorted: None,
        });
        if times.unit != u {
            return Err(js_err(format!(
                "these points hold times in {}, not {}",
                times.unit, u
            )));
        }
        times.values[start..start + src.len()].copy_from_slice(src);
        times.sorted = None;
        Ok(())
    }

    /// The unit of the time column (`'s'`, `'ms'`, `'us'` or `'ns'`), undefined without one.
    #[wasm_bindgen(getter, js_name = timeUnit)]
    pub fn time_unit(&self) -> Option<String> {
        self.times.as_ref().map(|t| t.unit.name().to_owned())
    }

    /// The first and last time that is not missing, as `[first, last]` bigints, or undefined.
    #[wasm_bindgen(js_name = timeRange, unchecked_return_type = "[bigint, bigint] | undefined")]
    pub fn time_range(&mut self) -> JsValue {
        let Some(col) = self.time_column() else {
            return JsValue::UNDEFINED;
        };
        match col.range() {
            Some((a, b)) => js_sys::Array::of2(&JsValue::from(a), &JsValue::from(b)).into(),
            None => JsValue::UNDEFINED,
        }
    }

    /// The rows with `start <= t < end`, `start` and `end` (bigints, undefined for an open
    /// side) counted in `unit` since the epoch. Bounds become bounds in the column's unit by
    /// rounding up, exactly, as in datashader-core.
    #[wasm_bindgen(js_name = selectTime)]
    pub fn select_time(
        &mut self,
        start: Option<i64>,
        end: Option<i64>,
        #[wasm_bindgen(unchecked_param_type = "'s' | 'ms' | 'us' | 'ns'")] unit_name: &str,
    ) -> Result<Selection, JsError> {
        let window = TimeWindow {
            start,
            end,
            unit: unit(unit_name)?,
        };
        let col = self
            .time_column()
            .ok_or_else(|| js_err("these points have no times (setTimes)".into()))?;
        Ok(Selection(col.select(&window, false)))
    }
}

impl Points {
    /// The time column, with its sortedness computed once after each write.
    fn time_column(&mut self) -> Option<TimeColumn<'_>> {
        let times = self.times.as_mut()?;
        let sorted = *times
            .sorted
            .get_or_insert_with(|| times.values.windows(2).all(|w| w[0] <= w[1]));
        Some(TimeColumn::with_sorted(&times.values, times.unit, sorted))
    }
}
