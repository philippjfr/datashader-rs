use datashader_core::{Float, Projection};
use numpy::PyArray1;
use pyo3::prelude::*;

use crate::{columns::Column, value_error};

pub(crate) type Range = (f64, f64);

/// `x_range` and `y_range` in metres from ranges given in `coordinates` ('lnglat' degrees,
/// latitudes clamped to the Web Mercator square, or 'mercator'/'cartesian' as they are).
#[pyfunction]
pub fn _project_ranges(x: Range, y: Range, coordinates: &str) -> PyResult<(Range, Range)> {
    Ok(parse(coordinates)?.ranges(x, y))
}

pub(crate) fn parse(coordinates: &str) -> PyResult<Projection> {
    coordinates.parse().map_err(value_error)
}

/// One float32 or float64 column in degrees as float64 Web Mercator metres: the easting of
/// longitudes, or the northing of latitudes when `latitude`.
#[pyfunction]
pub fn _project_axis<'py>(
    py: Python<'py>,
    column: &Bound<'py, PyAny>,
    latitude: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    fn project<T: Float>(src: &[T], latitude: bool) -> Vec<f64> {
        let mut out = vec![0.0; src.len()];
        Projection::WebMercator.project_into(src, latitude, &mut out, true);
        out
    }
    let out = match Column::extract("coordinate", column)? {
        Column::F32(col) => {
            let s = col.as_slice()?;
            py.detach(|| project(s, latitude))
        }
        Column::F64(col) => {
            let s = col.as_slice()?;
            py.detach(|| project(s, latitude))
        }
    };
    Ok(PyArray1::from_vec(py, out))
}

/// `x` and `y` as the kernels take them: projected to float64 metres for 'lnglat', as given
/// otherwise.
pub(crate) fn columns<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    coordinates: &str,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    match parse(coordinates)? {
        Projection::None => Ok((x.clone(), y.clone())),
        Projection::WebMercator if x.len()? != y.len()? => {
            Err(pyo3::exceptions::PyValueError::new_err(
                "longitude and latitude must have the same length",
            ))
        }
        Projection::WebMercator => Ok((
            _project_axis(py, x, false)?.into_any(),
            _project_axis(py, y, true)?.into_any(),
        )),
    }
}

/// Longitude and latitude in degrees (contiguous float32 or float64 arrays) to float64 Web
/// Mercator metres, by the formula of ``datashader.utils.lnglat_to_meters``, multi-threaded.
#[pyfunction]
pub fn lnglat_to_meters<'py>(
    py: Python<'py>,
    longitude: &Bound<'py, PyAny>,
    latitude: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    columns(py, longitude, latitude, "lnglat")
}
