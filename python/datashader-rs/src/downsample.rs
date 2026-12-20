//! PyO3 bindings for `datashader_core::downsample`.

use datashader_core::downsample::{self as core, Algorithm, Options};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::value_error;

enum FloatSlice<'py> {
    F32(PyReadonlyArray1<'py, f32>),
    F64(PyReadonlyArray1<'py, f64>),
}

impl<'py> FloatSlice<'py> {
    fn extract(name: &str, a: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(arr) = a.extract::<PyReadonlyArray1<'py, f64>>() {
            Ok(Self::F64(arr))
        } else if let Ok(arr) = a.extract::<PyReadonlyArray1<'py, f32>>() {
            Ok(Self::F32(arr))
        } else {
            Err(PyTypeError::new_err(format!(
                "{name} must be a 1D float32 or float64 array"
            )))
        }
    }
}

fn to_i64_array<'py>(py: Python<'py>, idx: Vec<usize>) -> Bound<'py, PyArray1<i64>> {
    let out: Vec<i64> = idx.into_iter().map(|i| i as i64).collect();
    PyArray1::from_vec(py, out)
}

/// Native 1D downsampling returning int64 row indices.
#[pyfunction]
#[pyo3(signature = (algorithm, x, y, n_out, x_range=None, neighbors=true, minmax_ratio=4, parallel=false))]
#[allow(clippy::too_many_arguments)]
pub fn _downsample<'py>(
    py: Python<'py>,
    algorithm: &str,
    x: Option<&Bound<'py, PyAny>>,
    y: &Bound<'py, PyAny>,
    n_out: usize,
    x_range: Option<(f64, f64)>,
    neighbors: bool,
    minmax_ratio: usize,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let alg: Algorithm = algorithm.parse().map_err(value_error)?;
    let opts = Options {
        x_range,
        neighbors,
        minmax_ratio,
        parallel,
    };
    let cx = x.map(|a| FloatSlice::extract("x", a)).transpose()?;
    let cy = FloatSlice::extract("y", y)?;

    let indices = match (cx, cy) {
        (None, FloatSlice::F64(ya)) => {
            let ys = ya.as_slice()?;
            py.detach(|| core::downsample::<f64, f64>(alg, None, ys, n_out, &opts))
        }
        (None, FloatSlice::F32(ya)) => {
            let ys = ya.as_slice()?;
            py.detach(|| core::downsample::<f32, f32>(alg, None, ys, n_out, &opts))
        }
        (Some(FloatSlice::F64(xa)), FloatSlice::F64(ya)) => {
            let (xs, ys) = (xa.as_slice()?, ya.as_slice()?);
            py.detach(|| core::downsample(alg, Some(xs), ys, n_out, &opts))
        }
        (Some(FloatSlice::F32(xa)), FloatSlice::F32(ya)) => {
            let (xs, ys) = (xa.as_slice()?, ya.as_slice()?);
            py.detach(|| core::downsample(alg, Some(xs), ys, n_out, &opts))
        }
        (Some(FloatSlice::F64(xa)), FloatSlice::F32(ya)) => {
            let (xs, ys) = (xa.as_slice()?, ya.as_slice()?);
            py.detach(|| core::downsample(alg, Some(xs), ys, n_out, &opts))
        }
        (Some(FloatSlice::F32(xa)), FloatSlice::F64(ya)) => {
            let (xs, ys) = (xa.as_slice()?, ya.as_slice()?);
            py.detach(|| core::downsample(alg, Some(xs), ys, n_out, &opts))
        }
    }
    .map_err(value_error)?;

    Ok(to_i64_array(py, indices))
}
