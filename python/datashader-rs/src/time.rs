//! Time windows on int64 timestamp columns: the native half of `datashader_rs.time`.

use datashader_core::selection::{TimeColumn, TimeUnit, TimeWindow};
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::selection::Selection;
use crate::value_error;

fn parse_unit(name: &str) -> PyResult<TimeUnit> {
    TimeUnit::parse(name).map_err(value_error)
}

/// Whether ``values`` is non-decreasing (a time-sorted column is windowed by binary search).
#[pyfunction]
fn _time_sorted(py: Python<'_>, values: PyReadonlyArray1<'_, i64>) -> PyResult<bool> {
    let v = values.as_slice()?;
    Ok(py.detach(|| v.windows(2).all(|w| w[0] <= w[1])))
}

/// The smallest and largest time that is not NaT, or None.
#[pyfunction]
fn _time_range(
    py: Python<'_>,
    values: PyReadonlyArray1<'_, i64>,
    sorted: bool,
) -> PyResult<Option<(i64, i64)>> {
    let v = values.as_slice()?;
    Ok(py.detach(|| TimeColumn::with_sorted(v, TimeUnit::Nanos, sorted).range()))
}

/// The inclusive bounds in ``unit`` of the half-open window ``[start, end)`` given in
/// ``window_unit``, or None when it is empty.
#[pyfunction]
#[pyo3(signature = (unit, start, end, window_unit))]
fn _time_bounds(
    unit: &str,
    start: Option<i64>,
    end: Option<i64>,
    window_unit: &str,
) -> PyResult<Option<(i64, i64)>> {
    let w = TimeWindow {
        start,
        end,
        unit: parse_unit(window_unit)?,
    };
    Ok(w.bounds(parse_unit(unit)?))
}

/// The rows of ``values`` (int64 counts of ``unit``) in ``[start, end)`` (counts of
/// ``window_unit``, None for an open side), limited to ``within`` when given.
#[pyfunction]
#[pyo3(signature = (values, unit, start, end, window_unit, sorted, within=None, parallel=true))]
#[allow(clippy::too_many_arguments)]
fn _time_select(
    py: Python<'_>,
    values: PyReadonlyArray1<'_, i64>,
    unit: &str,
    start: Option<i64>,
    end: Option<i64>,
    window_unit: &str,
    sorted: bool,
    within: Option<PyRef<'_, Selection>>,
    parallel: bool,
) -> PyResult<Selection> {
    let v = values.as_slice()?;
    if v.len() > datashader_core::selection::MAX_LEN {
        return Err(PyValueError::new_err(format!(
            "a selection holds at most {} rows, got {}",
            datashader_core::selection::MAX_LEN,
            v.len()
        )));
    }
    let col = TimeColumn::with_sorted(v, parse_unit(unit)?, sorted);
    let w = TimeWindow {
        start,
        end,
        unit: parse_unit(window_unit)?,
    };
    if let Some(within) = &within {
        if within.0.len() != v.len() {
            return Err(PyValueError::new_err(format!(
                "within has {} rows, the times {}",
                within.0.len(),
                v.len()
            )));
        }
    }
    let within = within.map(|w| w.0.clone());
    Ok(Selection(py.detach(|| match &within {
        Some(s) => col.select_within(&w, s, parallel),
        None => col.select(&w, parallel),
    })))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_time_sorted, m)?)?;
    m.add_function(wrap_pyfunction!(_time_range, m)?)?;
    m.add_function(wrap_pyfunction!(_time_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(_time_select, m)?)?;
    Ok(())
}
