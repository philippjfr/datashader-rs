//! PyO3 bindings for regular-grid raster resampling (`datashader_core::raster`).

use datashader_core::raster::{Downsample, RasterOptions, Upsample};
use datashader_core::Canvas;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::value_error;

/// Low-level regular-grid raster resampling onto a `(height, width)` canvas.
///
/// Expects a C-contiguous 2D float32 or float64 NumPy array. `src_x_range` and `src_y_range`
/// may be descending (`lo > hi`) to indicate flipped source axes; `x_range` and `y_range` are
/// the ascending canvas view bounds. Like `ds.Canvas.raster`, `var` and `std` of a float64
/// grid are computed on the float32-cast window and returned as float32.
#[pyfunction]
#[pyo3(signature = (
    src,
    src_x_range,
    src_y_range,
    x_range,
    y_range,
    width,
    height,
    agg="mean",
    interpolate="linear",
    nodata=None,
    parallel=true,
))]
#[allow(clippy::too_many_arguments)]
pub fn _raster<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    src_x_range: (f64, f64),
    src_y_range: (f64, f64),
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
    agg: &str,
    interpolate: &str,
    nodata: Option<f64>,
    parallel: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let downsample: Downsample = agg.parse().map_err(value_error)?;
    let upsample: Upsample = interpolate.parse().map_err(value_error)?;
    let canvas = Canvas::new(x_range, y_range, width, height).map_err(value_error)?;
    let options = RasterOptions {
        downsample,
        upsample,
        nodata,
        parallel,
    };

    if let Ok(arr) = src.extract::<PyReadonlyArray2<'py, f32>>() {
        let [src_h, src_w] = <[usize; 2]>::try_from(arr.shape()).expect("2-d array");
        let slice = arr
            .as_slice()
            .map_err(|_| PyValueError::new_err("src must be C-contiguous"))?;
        let grid = py
            .detach(|| {
                datashader_core::raster::resample(
                    slice,
                    src_w,
                    src_h,
                    src_x_range,
                    src_y_range,
                    &canvas,
                    &options,
                )
            })
            .map_err(value_error)?;
        let shape = grid.shape();
        return Ok(PyArray1::from_vec(py, grid.data).reshape(shape)?.into_any());
    }

    if let Ok(arr) = src.extract::<PyReadonlyArray2<'py, f64>>() {
        let [src_h, src_w] = <[usize; 2]>::try_from(arr.shape()).expect("2-d array");
        let slice = arr
            .as_slice()
            .map_err(|_| PyValueError::new_err("src must be C-contiguous"))?;
        if matches!(downsample, Downsample::Var | Downsample::Std) {
            // datashader computes var/std of a float64 raster in float32 and returns float32.
            let grid = py
                .detach(|| {
                    datashader_core::raster::resample_f64_as_f32(
                        slice,
                        src_w,
                        src_h,
                        src_x_range,
                        src_y_range,
                        &canvas,
                        &options,
                    )
                })
                .map_err(value_error)?;
            let shape = grid.shape();
            return Ok(PyArray1::from_vec(py, grid.data).reshape(shape)?.into_any());
        }
        let grid = py
            .detach(|| {
                datashader_core::raster::resample(
                    slice,
                    src_w,
                    src_h,
                    src_x_range,
                    src_y_range,
                    &canvas,
                    &options,
                )
            })
            .map_err(value_error)?;
        let shape = grid.shape();
        return Ok(PyArray1::from_vec(py, grid.data).reshape(shape)?.into_any());
    }

    Err(PyTypeError::new_err(
        "src must be a 2D float32 or float64 numpy array",
    ))
}
