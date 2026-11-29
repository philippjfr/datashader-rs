//! PyO3 bindings for the aggregation kernels in `core`.

mod auto;
mod core;
mod layout;
mod tiled;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::auto::choose;
use crate::core::{aggregate, aggregate_count_cat, Axis, Output, Reduction, Strategy};

fn axes(
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
) -> PyResult<(Axis, Axis)> {
    let build = |(lo, hi), n| Axis::new(lo, hi, n).map_err(PyValueError::new_err);
    Ok((build(x_range, width)?, build(y_range, height)?))
}

fn check_len(name: &str, n: usize, expected: usize) -> PyResult<()> {
    if n == expected {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "{name} has length {n}, expected {expected}"
        )))
    }
}

/// Aggregate 2D points onto a `(height, width)` grid like `ds.Canvas.points`.
///
/// `reduction` is one of count, sum, min, max, mean. `count` returns uint32 and the
/// others float64 with NaN for empty bins. Arrays must be contiguous float64.
#[pyfunction]
#[pyo3(signature = (x, y, x_range, y_range, width, height, reduction, values=None, parallel=false, strategy="auto"))]
#[allow(clippy::too_many_arguments)]
fn points_aggregate<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
    reduction: &str,
    values: Option<PyReadonlyArray1<'py, f64>>,
    parallel: bool,
    strategy: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let red = Reduction::parse(reduction)
        .ok_or_else(|| PyValueError::new_err(format!("unknown reduction {reduction:?}")))?;
    let strategy = Strategy::parse(strategy).map_err(PyValueError::new_err)?;
    let (ax, ay) = axes(x_range, y_range, width, height)?;
    let (xs, ys) = (x.as_slice()?, y.as_slice()?);
    check_len("y", ys.len(), xs.len())?;
    let vs = values.as_ref().map(|v| v.as_slice()).transpose()?;
    match vs {
        Some(vs) => check_len("values", vs.len(), xs.len())?,
        None if red != Reduction::Count => {
            return Err(PyValueError::new_err(format!(
                "{reduction} requires values"
            )));
        }
        None => {}
    }

    let out = py
        .detach(|| aggregate(red, xs, ys, vs, &ax, &ay, parallel, &strategy))
        .map_err(PyValueError::new_err)?;
    Ok(match out {
        Output::U32(v) => PyArray1::from_vec(py, v)
            .reshape([height, width])?
            .into_any(),
        Output::F64(v) => PyArray1::from_vec(py, v)
            .reshape([height, width])?
            .into_any(),
    })
}

/// Per-category count into a `(height, width, ncat)` uint32 grid.
///
/// `codes` are int32 category codes; negative or `>= ncat` codes are skipped.
#[pyfunction]
#[pyo3(signature = (x, y, codes, ncat, x_range, y_range, width, height, parallel=false))]
#[allow(clippy::too_many_arguments)]
fn points_count_cat<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    codes: PyReadonlyArray1<'py, i32>,
    ncat: usize,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
    parallel: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let (ax, ay) = axes(x_range, y_range, width, height)?;
    let (xs, ys, cs) = (x.as_slice()?, y.as_slice()?, codes.as_slice()?);
    check_len("y", ys.len(), xs.len())?;
    check_len("codes", cs.len(), xs.len())?;

    let out = py.detach(|| aggregate_count_cat(xs, ys, cs, ncat, &ax, &ay, parallel));
    Ok(PyArray1::from_vec(py, out)
        .reshape([height, width, ncat])?
        .into_any())
}

/// The explicit strategy that `strategy="auto"` would run, e.g. `"tiled_packed"`.
#[pyfunction]
#[pyo3(signature = (x, y, x_range, y_range, width, height, reduction, parallel=true))]
#[allow(clippy::too_many_arguments)]
fn auto_strategy(
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
    reduction: &str,
    parallel: bool,
) -> PyResult<String> {
    let red = Reduction::parse(reduction)
        .ok_or_else(|| PyValueError::new_err(format!("unknown reduction {reduction:?}")))?;
    let (ax, ay) = axes(x_range, y_range, width, height)?;
    let (xs, ys) = (x.as_slice()?, y.as_slice()?);
    check_len("y", ys.len(), xs.len())?;
    Ok(choose(red, (xs, ys), (&ax, &ay), parallel).name())
}

#[pymodule]
fn datashader_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(points_aggregate, m)?)?;
    m.add_function(wrap_pyfunction!(points_count_cat, m)?)?;
    m.add_function(wrap_pyfunction!(auto_strategy, m)?)?;
    Ok(())
}
