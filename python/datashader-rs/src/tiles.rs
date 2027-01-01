//! The Web Mercator tile grid and the shared tile normalization (`datashader_rs.tiles`).

use datashader_core::tiles;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::columns::{with_floats, Column};
use crate::selection::Selection;
use crate::{reduction, value_error};

type Range = (f64, f64);

/// Ranges in metres of XYZ tile `z/x/y`, rows counted from the north.
#[pyfunction]
fn tile_bounds(z: u32, x: u32, y: u32) -> PyResult<(Range, Range)> {
    tiles::tile_bounds(z, x, y).map_err(value_error)
}

/// `(level, x_range, y_range, width, height)` of the cells of grid `level` covering the ranges
/// (metres), snapped outward to cell edges.
#[pyfunction]
fn snap_to_level(
    x_range: Range,
    y_range: Range,
    level: u32,
) -> PyResult<(u32, Range, Range, usize, usize)> {
    let g = tiles::snap(x_range, y_range, level).map_err(value_error)?;
    Ok((g.level, g.x_range(), g.y_range(), g.width(), g.height()))
}

/// `(level, x_range, y_range, width, height)` of the map's pixel grid for a view of
/// `width` by `height` device pixels.
#[pyfunction]
fn map_grid(
    x_range: Range,
    y_range: Range,
    width: usize,
    height: usize,
) -> PyResult<(u32, Range, Range, usize, usize)> {
    let g = tiles::map_grid(x_range, y_range, width, height).map_err(value_error)?;
    Ok((g.level, g.x_range(), g.y_range(), g.width(), g.height()))
}

/// The grid level closest to `metres_per_pixel`.
#[pyfunction]
fn grid_level(metres_per_pixel: f64) -> PyResult<u32> {
    tiles::grid_level(metres_per_pixel).map_err(value_error)
}

/// Inclusive tile column and row ranges at zoom `z` meeting the view, or None.
#[pyfunction]
fn tiles_covering(x_range: Range, y_range: Range, z: u32) -> Option<((u32, u32), (u32, u32))> {
    tiles::tiles_covering(x_range, y_range, z)
}

/// `(level, x_range, y_range, width, height)` of a `tile_size`-pixel tile widened by `margin`
/// cells on every side.
#[pyfunction]
#[pyo3(signature = (z, x, y, tile_size=256, margin=0))]
fn tile_grid(
    z: u32,
    x: u32,
    y: u32,
    tile_size: u32,
    margin: u32,
) -> PyResult<(u32, Range, Range, usize, usize)> {
    let g = tiles::tile_grid(z, x, y, tile_size, margin).map_err(value_error)?;
    Ok((g.level, g.x_range(), g.y_range(), g.width(), g.height()))
}

#[pyfunction]
fn tile_id(z: u32, x: u32, y: u32) -> PyResult<u64> {
    tiles::tile_id(z, x, y).map_err(value_error)
}

#[pyfunction]
fn tile_of_id(id: u64) -> PyResult<(u32, u32, u32)> {
    tiles::tile_of_id(id).map_err(value_error)
}

/// The shared normalization of `reduction` at grid `level` as a dict: `level`, `cells`, `span`
/// (or None) and `eq` (`{"step", "x", "y"}` or None).
#[pyfunction]
#[pyo3(signature = (x, y, values, reduction, level, mask=None, parallel=true))]
#[allow(clippy::too_many_arguments)]
fn _normalization<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    values: Option<&Bound<'py, PyAny>>,
    reduction: &str,
    level: u32,
    mask: Option<PyRef<'py, Selection>>,
    parallel: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let red = self::reduction(reduction)?;
    let (cx, cy) = (Column::extract("x", x)?, Column::extract("y", y)?);
    let cv = values.map(|v| Column::extract("values", v)).transpose()?;
    let mask = mask.as_ref().map(|m| &m.0);
    let norm = with_floats!((&cx, &cy, cv.as_ref()), |xs, ys, vs| {
        py.detach(|| tiles::normalization(xs, ys, vs, red, level, mask, parallel))
    })
    .map_err(value_error)?;
    let out = PyDict::new(py);
    out.set_item("level", norm.level)?;
    out.set_item("cells", norm.cells)?;
    out.set_item("span", norm.span)?;
    match norm.eq {
        Some(eq) => {
            let d = PyDict::new(py);
            d.set_item("step", eq.step)?;
            d.set_item("x", eq.x)?;
            d.set_item("y", eq.y)?;
            out.set_item("eq", d)?;
        }
        None => out.set_item("eq", py.None())?,
    }
    Ok(out)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tile_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(snap_to_level, m)?)?;
    m.add_function(wrap_pyfunction!(map_grid, m)?)?;
    m.add_function(wrap_pyfunction!(grid_level, m)?)?;
    m.add_function(wrap_pyfunction!(tiles_covering, m)?)?;
    m.add_function(wrap_pyfunction!(tile_grid, m)?)?;
    m.add_function(wrap_pyfunction!(tile_id, m)?)?;
    m.add_function(wrap_pyfunction!(tile_of_id, m)?)?;
    m.add_function(wrap_pyfunction!(_normalization, m)?)?;
    Ok(())
}
