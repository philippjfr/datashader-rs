//! Bindings for the datashader-cuda prototype, exposed as `datashader_rs._native._cuda`.

use datashader_core::{Canvas, Error as CoreError};
use datashader_cuda::{Error, Float, Gpu, Timings};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::grid_to_numpy;

fn py_err(e: Error) -> PyErr {
    match &e {
        Error::Memory(_) | Error::TooLarge(_) | Error::Core(_) => {
            PyValueError::new_err(e.to_string())
        }
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

fn gpu() -> PyResult<&'static Gpu> {
    Gpu::get().map_err(py_err)
}

fn canvas(x_range: (f64, f64), y_range: (f64, f64), w: usize, h: usize) -> PyResult<Canvas> {
    Canvas::new(x_range, y_range, w, h).map_err(|e: CoreError| PyValueError::new_err(e.to_string()))
}

fn timings_dict<'py>(py: Python<'py>, upload: f64, t: &Timings) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("upload", upload)?;
    d.set_item("aggregate", t.aggregate.as_secs_f64())?;
    d.set_item("readback", t.readback.as_secs_f64())?;
    Ok(d)
}

fn with_timings<'py>(
    py: Python<'py>,
    grid: Bound<'py, PyAny>,
    timings: Option<(f64, Timings)>,
) -> PyResult<Bound<'py, PyAny>> {
    match timings {
        Some((upload, t)) => Ok((grid, timings_dict(py, upload, &t)?)
            .into_pyobject(py)?
            .into_any()),
        None => Ok(grid),
    }
}

fn aggregate<'py, T: Float + numpy::Element>(
    py: Python<'py>,
    cols: (
        &Bound<'py, PyAny>,
        &Bound<'py, PyAny>,
        Option<&Bound<'py, PyAny>>,
    ),
    canvas: &Canvas,
    reduction: &str,
    timings: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let red = reduction
        .parse()
        .map_err(|e: CoreError| PyValueError::new_err(e.to_string()))?;
    let x = cols.0.extract::<PyReadonlyArray1<'py, T>>()?;
    let y = cols.1.extract::<PyReadonlyArray1<'py, T>>()?;
    let v = cols
        .2
        .map(|v| v.extract::<PyReadonlyArray1<'py, T>>())
        .transpose()?;
    let (xs, ys) = (x.as_slice()?, y.as_slice()?);
    let vs = v.as_ref().map(|v| v.as_slice()).transpose()?;
    let gpu = gpu()?;
    let (grid, upload, t) = py
        .detach(|| {
            let points = gpu.upload(xs, ys, vs)?;
            let (grid, t) = gpu.aggregate(red, &points, canvas)?;
            Ok((grid, points.upload_time.as_secs_f64(), t))
        })
        .map_err(py_err)?;
    let shape = grid.shape();
    let out = grid_to_numpy(py, grid.data, shape)?;
    with_timings(py, out, timings.then_some((upload, t)))
}

/// Aggregate points on the GPU onto a `(height, width)` grid, like `points_aggregate`.
///
/// `x`, `y` and `values` are contiguous 1D arrays, all float32 or all float64. With
/// `timings` returns `(grid, dict)` with upload, aggregate and readback seconds.
#[pyfunction]
#[pyo3(signature = (x, y, x_range, y_range, width, height, reduction, values=None, timings=false))]
#[allow(clippy::too_many_arguments)]
fn points_aggregate<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
    reduction: &str,
    values: Option<&Bound<'py, PyAny>>,
    timings: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let canvas = canvas(x_range, y_range, width, height)?;
    let cols = (x, y, values);
    if x.extract::<PyReadonlyArray1<'py, f32>>().is_ok() {
        aggregate::<f32>(py, cols, &canvas, reduction, timings)
    } else if x.extract::<PyReadonlyArray1<'py, f64>>().is_ok() {
        aggregate::<f64>(py, cols, &canvas, reduction, timings)
    } else {
        Err(PyTypeError::new_err(
            "x must be a 1D float32 or float64 array",
        ))
    }
}

/// Per-category count on the GPU into a `(height, width, ncat)` uint32 grid.
#[pyfunction]
#[pyo3(signature = (x, y, codes, ncat, x_range, y_range, width, height))]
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
) -> PyResult<Bound<'py, PyAny>> {
    let canvas = canvas(x_range, y_range, width, height)?;
    let (xs, ys, cs) = (x.as_slice()?, y.as_slice()?, codes.as_slice()?);
    let grid = py
        .detach(|| datashader_cuda::count_cat(xs, ys, cs, ncat, &canvas))
        .map_err(py_err)?;
    let shape = grid.shape();
    Ok(PyArray1::from_vec(py, grid.data).reshape(shape)?.into_any())
}

/// Name, compute capability, memory and the configured memory limit of the CUDA device.
#[pyfunction]
fn device_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let g = gpu()?;
    let (total, free) = g.memory().map_err(py_err)?;
    let d = PyDict::new(py);
    d.set_item("name", &g.name)?;
    d.set_item("compute_capability", g.compute_capability)?;
    d.set_item("total_memory", total)?;
    d.set_item("free_memory", free)?;
    d.set_item("memory_limit", datashader_cuda::memory_limit())?;
    d.set_item("compile_seconds", g.compile_time.as_secs_f64())?;
    Ok(d)
}

/// Get, or with `nbytes` set, the device memory limit checked before every allocation.
#[pyfunction]
#[pyo3(signature = (nbytes=None))]
fn memory_limit(nbytes: Option<usize>) -> usize {
    if let Some(n) = nbytes {
        datashader_cuda::set_memory_limit(n);
    }
    datashader_cuda::memory_limit()
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(points_aggregate, m)?)?;
    m.add_function(wrap_pyfunction!(points_count_cat, m)?)?;
    m.add_function(wrap_pyfunction!(device_info, m)?)?;
    m.add_function(wrap_pyfunction!(memory_limit, m)?)?;
    Ok(())
}
