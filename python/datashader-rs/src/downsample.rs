//! PyO3 bindings for `datashader_core::downsample`.

use datashader_core::downsample::{self as core, Algorithm, Options, SortedSlice};
use datashader_core::Float;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

use crate::columns::Column;
use crate::value_error;

fn check_sorted<X: Float + numpy::Element>(
    py: Python<'_>,
    xa: PyReadonlyArray1<'_, X>,
    parallel: bool,
) -> PyResult<()> {
    let xs = xa.as_slice()?;
    py.detach(|| core::check_sorted(xs, parallel))
        .map_err(value_error)
}

/// Validates that a 1D float32/float64 array is sorted in ascending order without NaN.
#[pyfunction]
#[pyo3(signature = (x, parallel=false))]
pub fn _validate_sorted(py: Python<'_>, x: &Bound<'_, PyAny>, parallel: bool) -> PyResult<()> {
    match Column::extract("x", x)? {
        Column::F64(xa) => check_sorted(py, xa, parallel),
        Column::F32(xa) => check_sorted(py, xa, parallel),
    }
}

fn run_visible_range<X: Float>(
    py: Python<'_>,
    xs: Option<&[X]>,
    length: usize,
    x_range: (f64, f64),
    neighbors: bool,
    validated: bool,
) -> PyResult<(usize, usize)> {
    let range = py
        .detach(|| match (xs, validated) {
            (Some(xs), true) => core::visible_range_sorted(
                Some(SortedSlice::from_validated_unchecked(xs)),
                length,
                x_range,
                neighbors,
            ),
            _ => core::visible_range(xs, length, x_range, neighbors),
        })
        .map_err(value_error)?;
    Ok((range.start, range.end))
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
    match x.map(|a| Column::extract("x", a)).transpose()? {
        None => run_visible_range::<f64>(py, None, length, x_range, neighbors, false),
        Some(Column::F64(xa)) => run_visible_range(
            py,
            Some(xa.as_slice()?),
            length,
            x_range,
            neighbors,
            x_validated,
        ),
        Some(Column::F32(xa)) => run_visible_range(
            py,
            Some(xa.as_slice()?),
            length,
            x_range,
            neighbors,
            x_validated,
        ),
    }
}

fn run_downsample<X: Float, Y: Float>(
    py: Python<'_>,
    alg: Algorithm,
    xs: Option<&[X]>,
    ys: &[Y],
    n_out: usize,
    opts: &Options,
    validated: bool,
) -> PyResult<Vec<usize>> {
    py.detach(|| match (xs, validated) {
        (Some(xs), true) => core::downsample_sorted(
            alg,
            Some(SortedSlice::from_validated_unchecked(xs)),
            ys,
            n_out,
            opts,
        ),
        _ => core::downsample(alg, xs, ys, n_out, opts),
    })
    .map_err(value_error)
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
    let cx = x.map(|a| Column::extract("x", a)).transpose()?;
    let cy = Column::extract("y", y)?;

    let indices = match (cx, cy) {
        (None, Column::F64(ya)) => {
            run_downsample::<f64, f64>(py, alg, None, ya.as_slice()?, n_out, &opts, false)?
        }
        (None, Column::F32(ya)) => {
            run_downsample::<f32, f32>(py, alg, None, ya.as_slice()?, n_out, &opts, false)?
        }
        (Some(Column::F64(xa)), Column::F64(ya)) => run_downsample(
            py,
            alg,
            Some(xa.as_slice()?),
            ya.as_slice()?,
            n_out,
            &opts,
            x_validated,
        )?,
        (Some(Column::F32(xa)), Column::F32(ya)) => run_downsample(
            py,
            alg,
            Some(xa.as_slice()?),
            ya.as_slice()?,
            n_out,
            &opts,
            x_validated,
        )?,
        (Some(Column::F64(xa)), Column::F32(ya)) => run_downsample(
            py,
            alg,
            Some(xa.as_slice()?),
            ya.as_slice()?,
            n_out,
            &opts,
            x_validated,
        )?,
        (Some(Column::F32(xa)), Column::F64(ya)) => run_downsample(
            py,
            alg,
            Some(xa.as_slice()?),
            ya.as_slice()?,
            n_out,
            &opts,
            x_validated,
        )?,
    };

    Ok(PyArray1::from_vec(
        py,
        indices.into_iter().map(|i| i as i64).collect(),
    ))
}

fn sum4<T: Copy + Into<f64>>(
    xs: &[T],
    mut s0: f64,
    mut s1: f64,
    mut s2: f64,
    mut s3: f64,
) -> (f64, f64, f64, f64) {
    for c in xs.chunks_exact(4) {
        s0 += c[0].into();
        s1 += c[1].into();
        s2 += c[2].into();
        s3 += c[3].into();
    }
    (s0, s1, s2, s3)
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
    match Column::extract("arr", arr)? {
        Column::F64(xa) => Ok(sum4(xa.as_slice()?, s0, s1, s2, s3)),
        Column::F32(xa) => Ok(sum4(xa.as_slice()?, s0, s1, s2, s3)),
    }
}
