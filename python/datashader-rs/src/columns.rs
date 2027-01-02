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

/// The array's data, copied only when it is not C-contiguous.
pub(crate) fn slice<'a, T: numpy::Element + Copy, D: Dimension>(
    a: &'a PyReadonlyArray<'_, T, D>,
) -> Cow<'a, [T]> {
    match a.is_c_contiguous().then(|| a.as_slice().ok()).flatten() {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(a.as_array().iter().copied().collect()),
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

    pub(crate) fn borrow_slice(&self) -> PyResult<FloatSlice<'_>> {
        match self {
            Self::F32(a) => a.as_slice().map(FloatSlice::F32),
            Self::F64(a) => a.as_slice().map(FloatSlice::F64),
        }
        .map_err(|_| PyTypeError::new_err("arrays must be contiguous"))
    }
}

pub(crate) enum FloatSlice<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> FloatSlice<'a> {
    pub(crate) fn widen(self) -> Cow<'a, [f64]> {
        match self {
            Self::F32(s) => Cow::Owned(s.iter().map(|&v| f64::from(v)).collect()),
            Self::F64(s) => Cow::Borrowed(s),
        }
    }
}

/// Runs `$body` with `$x`, `$y` and `$v` (an `Option` of values) bound to slices of one
/// float type, from the `Column` arguments `$cx`, `$cy` and `$cv`.
macro_rules! with_floats {
    (($cx:expr, $cy:expr, $cv:expr), |$x:ident, $y:ident, $v:ident| $body:expr) => {{
        use $crate::columns::{Column, FloatSlice};
        // Reject a strided column before widening any of the others.
        let x = Column::borrow_slice($cx)?;
        let y = Column::borrow_slice($cy)?;
        let v = $cv.map(Column::borrow_slice).transpose()?;
        match (x, y, v) {
            (FloatSlice::F32($x), FloatSlice::F32($y), Some(FloatSlice::F32(v))) => {
                let $v = Some(v);
                $body
            }
            (FloatSlice::F32($x), FloatSlice::F32($y), None) => {
                let $v: Option<&[f32]> = None;
                $body
            }
            (x, y, v) => {
                let (x, y, v) = (x.widen(), y.widen(), v.map(FloatSlice::widen));
                let ($x, $y, $v) = (&*x, &*y, v.as_deref());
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
        let meta = PyDict::new(py);
        for (k, v) in &field.metadata {
            meta.set_item(k, v)?;
        }
        f.set_item("metadata", meta)?;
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
