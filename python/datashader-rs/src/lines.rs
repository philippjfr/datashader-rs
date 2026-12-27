use datashader_core::line::{Lines, Offsets};
use datashader_core::{glyph, Options, Output, Strategy};
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

use crate::columns::{with_floats, Column};
use crate::{canvas, grid_to_numpy, reduction, selection, value_error};

#[derive(FromPyObject)]
pub(crate) enum OffsetArray<'py> {
    I32(PyReadonlyArray1<'py, i32>),
    I64(PyReadonlyArray1<'py, i64>),
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (x, y, x_range, y_range, width, height, shape, axis, offsets, starts, op, values, codes, ncat, parallel, strategy, selection))]
pub(crate) fn _lines<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
    shape: (usize, usize),
    axis: usize,
    offsets: Option<OffsetArray<'py>>,
    starts: Option<PyReadonlyArray1<'py, bool>>,
    op: &str,
    values: Option<PyReadonlyArray1<'py, f64>>,
    codes: Option<PyReadonlyArray1<'py, i32>>,
    ncat: usize,
    parallel: bool,
    strategy: &str,
    selection: Option<PyRef<'py, selection::Selection>>,
) -> PyResult<Bound<'py, PyAny>> {
    let canvas = canvas(x_range, y_range, width, height)?;
    let options = Options {
        parallel,
        strategy: Strategy::parse(strategy).map_err(value_error)?,
    };
    let red = reduction(op)?;
    let (cx, cy) = (Column::extract("x", x)?, Column::extract("y", y)?);
    let values = values.as_ref().map(|a| a.as_slice()).transpose()?;
    let codes = codes.as_ref().map(|a| a.as_slice()).transpose()?;
    let starts = starts.as_ref().map(|a| a.as_slice()).transpose()?;
    let offsets = match &offsets {
        Some(OffsetArray::I32(v)) => Some(Offsets::I32(v.as_slice()?)),
        Some(OffsetArray::I64(v)) => Some(Offsets::I64(v.as_slice()?)),
        None => None,
    };
    let sel = selection.as_deref().map(|s| &s.0);
    let (rows, cols) = shape;
    let data = with_floats!((&cx, &cy, None), |xs, ys, _vs| py.detach(|| {
        let lines = match offsets {
            Some(o) if axis == 2 => Lines::interleaved(xs, o, starts),
            Some(o) => Lines::ragged(xs, ys, o),
            None if axis == 0 => Lines::columns(xs, ys, rows),
            None => Lines::matrix(xs, ys, rows, cols),
        }?;
        match codes {
            Some(c) => glyph::count_cat(&lines, c, ncat, &canvas, &options, sel)
                .map(|g| Output::U32(g.data)),
            None => glyph::aggregate(&lines, red, values, &canvas, &options, sel).map(|g| g.data),
        }
    }))
    .map_err(value_error)?;
    if codes.is_some() {
        grid_to_numpy(py, data, [height, width, ncat])
    } else {
        grid_to_numpy(py, data, [height, width])
    }
}
