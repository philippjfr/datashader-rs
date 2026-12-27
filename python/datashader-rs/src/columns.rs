//! Float column arguments that may be float32 or float64, and the Arrow IPC layout reader.

use std::borrow::Cow;

use datashader_core::arrow::{read_ipc, DataType};
use numpy::{
    ndarray::Dimension, PyReadonlyArray, PyReadonlyArray1, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::value_error;

/// Borrows the array's raw slice when `as_slice()` succeeds (any aligned contiguous layout,
/// including Fortran order), or copies its elements in logical order otherwise.
pub(crate) fn slice<'a, T: numpy::Element + Copy, D: Dimension>(
    a: &'a PyReadonlyArray<'_, T, D>,
) -> Cow<'a, [T]> {
    match a.as_slice() {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(a.as_array().iter().copied().collect()),
    }
}

pub(crate) fn grid3<'a>(counts: &'a PyReadonlyArray3<'_, u32>) -> ([usize; 3], Cow<'a, [u32]>) {
    let shape = <[usize; 3]>::try_from(counts.shape()).expect("3-d array");
    (shape, slice(counts))
}

pub(crate) enum Column<'py> {
    F32(PyReadonlyArray1<'py, f32>),
    F64(PyReadonlyArray1<'py, f64>),
}

impl<'py> Column<'py> {
    pub(crate) fn extract(name: &str, a: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(a) = a.extract::<PyReadonlyArray1<'py, f32>>() {
            Ok(Self::F32(a))
        } else if let Ok(a) = a.extract::<PyReadonlyArray1<'py, f64>>() {
            Ok(Self::F64(a))
        } else {
            Err(PyTypeError::new_err(format!(
                "{name} must be a 1D float32 or float64 array"
            )))
        }
    }

    fn contiguous(&self) -> bool {
        match self {
            Self::F32(a) => a.is_contiguous(),
            Self::F64(a) => a.is_contiguous(),
        }
    }
}

/// Float columns as slices of one type: float32 when every column is float32, so float32
/// data (an Arrow column, say) is aggregated in place, and float64 otherwise, converting
/// only the float32 columns.
pub(crate) enum Floats<'a> {
    F32(Vec<&'a [f32]>),
    F64(Vec<Cow<'a, [f64]>>),
}

pub(crate) fn floats<'a>(cols: &'a [Option<&'a Column<'_>>]) -> PyResult<Floats<'a>> {
    for c in cols.iter().flatten() {
        if !c.contiguous() {
            return Err(PyTypeError::new_err("arrays must be contiguous"));
        }
    }
    let all_f32 = cols.iter().flatten().all(|c| matches!(c, Column::F32(_)));
    Ok(if all_f32 {
        Floats::F32(
            cols.iter()
                .flatten()
                .map(|c| match c {
                    Column::F32(a) => a.as_slice().map_err(Into::into),
                    Column::F64(_) => unreachable!(),
                })
                .collect::<PyResult<_>>()?,
        )
    } else {
        Floats::F64(
            cols.iter()
                .flatten()
                .map(|c| -> PyResult<_> {
                    Ok(match c {
                        Column::F64(a) => Cow::Borrowed(a.as_slice()?),
                        Column::F32(a) => {
                            Cow::Owned(a.as_slice()?.iter().map(|&v| v as f64).collect())
                        }
                    })
                })
                .collect::<PyResult<_>>()?,
        )
    })
}

/// Runs `$body` with `$x`, `$y` and `$v` (an `Option` of values) bound to slices of one
/// float type, from the `Column` arguments `$cx`, `$cy` and `$cv`.
macro_rules! with_floats {
    (($cx:expr, $cy:expr, $cv:expr), |$x:ident, $y:ident, $v:ident| $body:expr) => {{
        let cols = [Some($cx), Some($cy), $cv];
        let has_values = cols[2].is_some();
        match $crate::columns::floats(&cols)? {
            $crate::columns::Floats::F32(s) => {
                let ($x, $y) = (s[0], s[1]);
                let $v = has_values.then(|| s[2]);
                $body
            }
            $crate::columns::Floats::F64(s) => {
                let ($x, $y) = (&*s[0], &*s[1]);
                let $v = has_values.then(|| &*s[2]);
                $body
            }
        }
    }};
}
pub(crate) use with_floats;

/// Where the columns of an Arrow IPC buffer live in it; `datashader_rs.arrow` builds numpy
/// views from this.
#[pyfunction]
pub(crate) fn _ipc_layout<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, u8>,
) -> PyResult<Bound<'py, PyDict>> {
    let bytes = data.as_slice()?;
    let ipc = py.detach(|| read_ipc(bytes)).map_err(value_error)?;
    let out = PyDict::new(py);
    out.set_item("num_rows", ipc.num_rows)?;
    let fields = PyList::empty(py);
    for (c, field) in ipc.fields.iter().enumerate() {
        let f = PyDict::new(py);
        f.set_item("name", &field.name)?;
        f.set_item("type", field.data_type.name())?;
        match &field.dictionary {
            Some(d) => {
                f.set_item("index", d.index.name())?;
                match field.data_type {
                    DataType::Utf8 { .. } => f.set_item(
                        "categories",
                        ipc.dictionary(bytes, d.id).map_err(value_error)?,
                    )?,
                    _ => f.set_item("categories", py.None())?,
                }
            }
            None => {
                f.set_item("index", py.None())?;
                f.set_item("categories", py.None())?;
            }
        }
        let chunks = PyList::empty(py);
        for ch in &ipc.chunks[c] {
            chunks.append((
                ch.len,
                ch.null_count,
                ch.validity.map(|v| v.offset),
                ch.data.offset,
            ))?;
        }
        f.set_item("chunks", chunks)?;
        fields.append(f)?;
    }
    out.set_item("fields", fields)?;
    Ok(out)
}
