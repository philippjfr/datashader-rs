//! PyO3 bindings for `datashader_core::downsample`.

use datashader_core::downsample::{self as core, Algorithm, Options, SortedSlice};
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

/// Validates that a 1D float32/float64 array is sorted in ascending order without NaN.
#[pyfunction]
#[pyo3(signature = (x, parallel=false))]
pub fn _validate_sorted(py: Python<'_>, x: &Bound<'_, PyAny>, parallel: bool) -> PyResult<()> {
    match FloatSlice::extract("x", x)? {
        FloatSlice::F64(xa) => {
            let xs = xa.as_slice()?;
            py.detach(|| core::check_sorted(xs, parallel))
        }
        FloatSlice::F32(xa) => {
            let xs = xa.as_slice()?;
            py.detach(|| core::check_sorted(xs, parallel))
        }
    }
    .map_err(value_error)
}

/// Finds the `(start, end)` row range covering `x_range` (with optional neighbours).
#[pyfunction]
#[pyo3(signature = (x, length, x_range, neighbors=true, x_validated=false))]
pub fn _visible_range(
    py: Python<'_>,
    x: Option<&Bound<'_, PyAny>>,
    length: usize,
    x_range: (f64, f64),
    neighbors: bool,
    x_validated: bool,
) -> PyResult<(usize, usize)> {
    let cx = x.map(|a| FloatSlice::extract("x", a)).transpose()?;
    let range = match (cx, x_validated) {
        (None, _) => py.detach(|| core::visible_range::<f64>(None, length, x_range, neighbors)),
        (Some(FloatSlice::F64(xa)), false) => {
            let xs = xa.as_slice()?;
            py.detach(|| core::visible_range(Some(xs), length, x_range, neighbors))
        }
        (Some(FloatSlice::F32(xa)), false) => {
            let xs = xa.as_slice()?;
            py.detach(|| core::visible_range(Some(xs), length, x_range, neighbors))
        }
        (Some(FloatSlice::F64(xa)), true) => {
            let xs = xa.as_slice()?;
            py.detach(|| {
                core::visible_range_sorted(
                    Some(SortedSlice::from_validated_unchecked(xs)),
                    length,
                    x_range,
                    neighbors,
                )
            })
        }
        (Some(FloatSlice::F32(xa)), true) => {
            let xs = xa.as_slice()?;
            py.detach(|| {
                core::visible_range_sorted(
                    Some(SortedSlice::from_validated_unchecked(xs)),
                    length,
                    x_range,
                    neighbors,
                )
            })
        }
    }
    .map_err(value_error)?;
    Ok((range.start, range.end))
}

/// Native 1D downsampling returning int64 row indices.
#[pyfunction]
#[pyo3(signature = (algorithm, x, y, n_out, x_range=None, neighbors=true, minmax_ratio=4, parallel=false, x_validated=false))]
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
    x_validated: bool,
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

    let indices = match (cx, cy, x_validated) {
        (None, FloatSlice::F64(ya), _) => {
            let ys = ya.as_slice()?;
            py.detach(|| core::downsample::<f64, f64>(alg, None, ys, n_out, &opts))
        }
        (None, FloatSlice::F32(ya), _) => {
            let ys = ya.as_slice()?;
            py.detach(|| core::downsample::<f32, f32>(alg, None, ys, n_out, &opts))
        }
        (Some(FloatSlice::F64(xa)), FloatSlice::F64(ya), false) => {
            let (xs, ys) = (xa.as_slice()?, ya.as_slice()?);
            py.detach(|| core::downsample(alg, Some(xs), ys, n_out, &opts))
        }
        (Some(FloatSlice::F32(xa)), FloatSlice::F32(ya), false) => {
            let (xs, ys) = (xa.as_slice()?, ya.as_slice()?);
            py.detach(|| core::downsample(alg, Some(xs), ys, n_out, &opts))
        }
        (Some(FloatSlice::F64(xa)), FloatSlice::F32(ya), false) => {
            let (xs, ys) = (xa.as_slice()?, ya.as_slice()?);
            py.detach(|| core::downsample(alg, Some(xs), ys, n_out, &opts))
        }
        (Some(FloatSlice::F32(xa)), FloatSlice::F64(ya), false) => {
            let (xs, ys) = (xa.as_slice()?, ya.as_slice()?);
            py.detach(|| core::downsample(alg, Some(xs), ys, n_out, &opts))
        }
        (Some(FloatSlice::F64(xa)), FloatSlice::F64(ya), true) => {
            let (xs, ys) = (xa.as_slice()?, ya.as_slice()?);
            py.detach(|| {
                core::downsample_sorted(
                    alg,
                    Some(SortedSlice::from_validated_unchecked(xs)),
                    ys,
                    n_out,
                    &opts,
                )
            })
        }
        (Some(FloatSlice::F32(xa)), FloatSlice::F32(ya), true) => {
            let (xs, ys) = (xa.as_slice()?, ya.as_slice()?);
            py.detach(|| {
                core::downsample_sorted(
                    alg,
                    Some(SortedSlice::from_validated_unchecked(xs)),
                    ys,
                    n_out,
                    &opts,
                )
            })
        }
        (Some(FloatSlice::F64(xa)), FloatSlice::F32(ya), true) => {
            let (xs, ys) = (xa.as_slice()?, ya.as_slice()?);
            py.detach(|| {
                core::downsample_sorted(
                    alg,
                    Some(SortedSlice::from_validated_unchecked(xs)),
                    ys,
                    n_out,
                    &opts,
                )
            })
        }
        (Some(FloatSlice::F32(xa)), FloatSlice::F64(ya), true) => {
            let (xs, ys) = (xa.as_slice()?, ya.as_slice()?);
            py.detach(|| {
                core::downsample_sorted(
                    alg,
                    Some(SortedSlice::from_validated_unchecked(xs)),
                    ys,
                    n_out,
                    &opts,
                )
            })
        }
    }
    .map_err(value_error)?;

    Ok(to_i64_array(py, indices))
}

/// Accumulate 4-lane sequential float64 sums matching `datashader_core::downsample::sum_f64`.
#[pyfunction]
pub fn _sum4_lanes(
    arr: &Bound<'_, PyAny>,
    s0: f64,
    s1: f64,
    s2: f64,
    s3: f64,
) -> PyResult<(f64, f64, f64, f64)> {
    let mut a0 = s0;
    let mut a1 = s1;
    let mut a2 = s2;
    let mut a3 = s3;
    match FloatSlice::extract("arr", arr)? {
        FloatSlice::F64(xa) => {
            let xs = xa.as_slice()?;
            for c in xs.chunks_exact(4) {
                a0 += c[0];
                a1 += c[1];
                a2 += c[2];
                a3 += c[3];
            }
        }
        FloatSlice::F32(xa) => {
            let xs = xa.as_slice()?;
            for c in xs.chunks_exact(4) {
                a0 += c[0] as f64;
                a1 += c[1] as f64;
                a2 += c[2] as f64;
                a3 += c[3] as f64;
            }
        }
    }
    Ok((a0, a1, a2, a3))
}
