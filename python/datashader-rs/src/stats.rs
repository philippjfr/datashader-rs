//! Statistics over the rows of a `Selection`: `column_stats`, `category_counts`,
//! `histogram`, `quantiles` and `column_percentile_span`, plus `histogram_bins` (unselected
//! column binning). The per-pixel aggregates are the `selection` argument of `points_aggregate`
//! and `points_count_cat`.

use datashader_core::selection as core;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::selection::Selection;
use crate::value_error;

pub(crate) const DTYPES: &str = "a 1D array of float32, float64, int8, int16, int32, int64, \
                                 uint8, uint16, uint32 or uint64";

/// Evaluates `$body` with `$v` bound to the contiguous slice of `$values` for its dtype,
/// or with `readonly` binds the `PyReadonlyArray1` before calling `as_slice()`.
macro_rules! with_column {
    (readonly $name:literal, $values:expr, |$ro:ident| $body:expr) => {
        (|| {
            $crate::stats::with_column!(@try $values, $ro, $body, f32, f64, i8, i16, i32, i64, u8, u16, u32, u64);
            Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "{} must be {}",
                $name,
                $crate::stats::DTYPES
            )))
        })()
    };
    ($name:literal, $values:expr, |$v:ident| $body:expr) => {
        $crate::stats::with_column!(readonly $name, $values, |ro| {
            let $v = ro.as_slice()?;
            $body
        })
    };
    (@try $values:expr, $ro:ident, $body:expr, $($t:ty),*) => {$(
        if let Ok(a) = $values.cast::<numpy::PyArray1<$t>>() {
            let $ro = numpy::PyArrayMethods::readonly(a);
            return $body;
        }
    )*};
}
pub(crate) use with_column;

/// Summary of ``values`` over the selected rows: a dict with ``count`` (selected non-NaN
/// values), ``nan_count``, ``sum``, ``mean``, ``min`` and ``max``. Mean, min and max are NaN
/// when no selected value is non-NaN. Values are summed in float64, so integers past 2**53
/// round.
#[pyfunction]
#[pyo3(signature = (values, selection, parallel=true))]
pub fn column_stats<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    selection: &Selection,
    parallel: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let s: PyResult<core::ColumnStats> = with_column!("values", values, |v| py
        .detach(|| core::column_stats(v, &selection.0, parallel))
        .map_err(value_error));
    let s = s?;
    let d = PyDict::new(py);
    d.set_item("count", s.count)?;
    d.set_item("nan_count", s.nan_count)?;
    d.set_item("sum", s.sum)?;
    d.set_item("mean", s.mean())?;
    d.set_item("min", s.min)?;
    d.set_item("max", s.max)?;
    Ok(d)
}

/// The number of selected rows per category as a uint64 array of length ``ncat``. Codes
/// outside ``0..ncat`` (pandas uses -1 for missing) are not counted; float codes count only
/// when they are whole numbers.
#[pyfunction]
#[pyo3(signature = (codes, ncat, selection, parallel=true))]
pub fn category_counts<'py>(
    py: Python<'py>,
    codes: &Bound<'py, PyAny>,
    ncat: usize,
    selection: &Selection,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let counts: PyResult<Vec<u64>> = with_column!("codes", codes, |v| py
        .detach(|| core::category_counts(v, ncat, &selection.0, parallel))
        .map_err(value_error));
    Ok(PyArray1::from_vec(py, counts?))
}

/// Counts of the selected values in ``bins`` equal-width bins over ``range``, like
/// ``numpy.histogram(values[mask], bins, range)[0]`` for float64 values: the last bin
/// includes ``range[1]``, and NaN and values outside the range are not counted.
#[pyfunction]
#[pyo3(signature = (values, selection, bins, range, parallel=true))]
pub fn histogram<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    selection: &Selection,
    bins: usize,
    range: (f64, f64),
    parallel: bool,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let counts: PyResult<Vec<u64>> = with_column!("values", values, |v| py
        .detach(|| core::histogram(v, &selection.0, bins, range, parallel))
        .map_err(value_error));
    Ok(PyArray1::from_vec(py, counts?))
}

/// Return (uint32 counts, float64 sums or None) in bin-major order. Divide
/// sums by counts for means. Skip invalid codes and non-finite weights.
#[pyfunction]
#[pyo3(signature = (values, bins, range, *, categories=None, ncat=1, weights=None, parallel=true))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn histogram_bins<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    bins: usize,
    range: (f64, f64),
    categories: Option<PyReadonlyArray1<'py, i32>>,
    ncat: usize,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    parallel: bool,
) -> PyResult<(Bound<'py, PyArray1<u32>>, Option<Bound<'py, PyArray1<f64>>>)> {
    let codes = categories
        .as_ref()
        .map(|c| c.as_slice())
        .transpose()?
        .map(|c| (c, ncat));
    let w = weights.as_ref().map(|w| w.as_slice()).transpose()?;
    let h: PyResult<core::Histogram> = with_column!("values", values, |v| py
        .detach(|| core::histogram_bins(v, bins, range, codes, w, parallel))
        .map_err(value_error));
    let h = h?;
    Ok((
        PyArray1::from_vec(py, h.counts),
        h.sums.map(|s| PyArray1::from_vec(py, s)),
    ))
}

/// The quantiles ``q`` (each in [0, 1]) of the selected non-NaN values as a float64 array,
/// like ``numpy.nanquantile(values[mask], q)`` for float64 values. NaN when no selected
/// value is non-NaN. Exact, without sorting or copying the column.
#[pyfunction]
#[pyo3(signature = (values, selection, q, parallel=true))]
pub fn quantiles<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    selection: &Selection,
    q: Vec<f64>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out: PyResult<Vec<f64>> = with_column!("values", values, |v| py
        .detach(|| core::quantiles(v, &selection.0, &q, parallel))
        .map_err(value_error));
    Ok(PyArray1::from_vec(py, out?))
}

/// A robust colour span ``(lo, hi)`` for ``shade(span=...)``: the ``percentiles`` (0 to 100)
/// of the selected values of a column, so the colormap covers the selected population
/// without a few outliers washing it out. Use it with mean, min or max aggregates of the same
/// column. None when no selected value is non-NaN.
#[pyfunction]
#[pyo3(signature = (values, selection, percentiles=(1.0, 99.0), parallel=true))]
pub fn column_percentile_span(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    selection: &Selection,
    percentiles: (f64, f64),
    parallel: bool,
) -> PyResult<Option<(f64, f64)>> {
    with_column!("values", values, |v| py
        .detach(|| core::percentile_span(v, &selection.0, percentiles, parallel))
        .map_err(value_error))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(column_stats, m)?)?;
    m.add_function(wrap_pyfunction!(category_counts, m)?)?;
    m.add_function(wrap_pyfunction!(histogram, m)?)?;
    m.add_function(wrap_pyfunction!(histogram_bins, m)?)?;
    m.add_function(wrap_pyfunction!(quantiles, m)?)?;
    m.add_function(wrap_pyfunction!(column_percentile_span, m)?)?;
    Ok(())
}
