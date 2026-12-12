//! `datashader_rs.Selection` and `datashader_rs.select`: the datashader-core row bitmask and
//! predicate selections.

use datashader_core::selection::{self as core, Predicate};
use numpy::ndarray::ArrayView1;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::value_error;

/// A set of rows ``0..len`` as a bitmask: bit ``i % 64`` of uint64 word ``i // 64`` is
/// row ``i``. Supports ``&``, ``|``, ``^``, ``-`` (difference) and ``~`` with selections of
/// the same length, in place too.
#[pyclass(module = "datashader_rs", name = "Selection", eq)]
#[derive(Clone, PartialEq)]
pub struct Selection(pub(crate) core::Selection);

fn check_len(len: usize) -> PyResult<usize> {
    if len > core::MAX_LEN {
        return Err(PyValueError::new_err(format!(
            "a selection holds at most {} rows, got {len}",
            core::MAX_LEN
        )));
    }
    Ok(len)
}

impl Selection {
    fn same_len(&self, other: &Selection) -> PyResult<()> {
        if self.0.len() != other.0.len() {
            return Err(PyValueError::new_err(format!(
                "selections of {} and {} rows cannot be combined",
                self.0.len(),
                other.0.len()
            )));
        }
        Ok(())
    }

    fn row(&self, i: isize) -> PyResult<usize> {
        let n = self.0.len() as isize;
        let j = if i < 0 { i + n } else { i };
        if !(0..n).contains(&j) {
            return Err(PyIndexError::new_err(format!(
                "row {i} is out of range for {n} rows"
            )));
        }
        Ok(j as usize)
    }

    fn combine(
        &self,
        other: &Selection,
        op: fn(&mut core::Selection, &core::Selection),
    ) -> PyResult<Selection> {
        self.same_len(other)?;
        let mut s = self.0.clone();
        op(&mut s, &other.0);
        Ok(Selection(s))
    }

    fn combine_assign(
        &mut self,
        other: &Selection,
        op: fn(&mut core::Selection, &core::Selection),
    ) -> PyResult<()> {
        self.same_len(other)?;
        op(&mut self.0, &other.0);
        Ok(())
    }
}

#[pymethods]
impl Selection {
    /// No rows selected out of ``length``.
    #[new]
    fn new(length: usize) -> PyResult<Self> {
        Ok(Self(core::Selection::new(check_len(length)?)))
    }

    /// All ``length`` rows selected.
    #[staticmethod]
    fn full(length: usize) -> PyResult<Self> {
        Ok(Self(core::Selection::full(check_len(length)?)))
    }

    /// The rows in ``indices`` (an int64 array, any order).
    #[staticmethod]
    fn from_indices(
        py: Python<'_>,
        length: usize,
        indices: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<Self> {
        let len = check_len(length)?;
        let idx = indices.as_slice()?;
        py.detach(|| {
            let mut s = core::Selection::new(len);
            for &i in idx {
                if i < 0 || i as u64 >= len as u64 {
                    return Err(format!("row {i} is out of range for {len} rows"));
                }
                s.insert(i as usize);
            }
            Ok(Self(s))
        })
        .map_err(PyIndexError::new_err)
    }

    /// The rows where a boolean array is true.
    #[staticmethod]
    fn from_bools(flags: PyReadonlyArray1<'_, bool>) -> PyResult<Self> {
        check_len(flags.len())?;
        Ok(Self(core::Selection::from_bools(flags.as_slice()?)))
    }

    /// A selection from ``ceil(length / 64)`` uint64 words with the bits past ``length``
    /// clear.
    #[staticmethod]
    fn from_words(length: usize, words: PyReadonlyArray1<'_, u64>) -> PyResult<Self> {
        core::Selection::from_words(check_len(length)?, words.as_slice()?.to_vec())
            .map(Self)
            .map_err(value_error)
    }

    /// Reads the bytes of ``encode()``, from this or any other implementation. Raises
    /// ``ValueError``, before allocating, if they describe more than ``max_len`` rows: pass the
    /// row count of the data the selection applies to, since a few bytes can describe
    /// billions of rows.
    #[staticmethod]
    fn decode(data: &[u8], max_len: usize) -> PyResult<Self> {
        core::Selection::decode(data, max_len)
            .map(Self)
            .map_err(value_error)
    }

    /// The compressed wire format, byte for byte the same as datashader-core and
    /// datashader-wasm produce.
    fn encode<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.0.encode())
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// The number of selected rows.
    fn count(&self) -> usize {
        self.0.count()
    }

    fn any(&self) -> bool {
        self.0.any()
    }

    fn none(&self) -> bool {
        self.0.none()
    }

    fn all(&self) -> bool {
        self.0.all()
    }

    fn __getitem__(&self, row: isize) -> PyResult<bool> {
        Ok(self.0.get(self.row(row)?))
    }

    fn __setitem__(&mut self, row: isize, selected: bool) -> PyResult<()> {
        let i = self.row(row)?;
        self.0.set(i, selected);
        Ok(())
    }

    /// Selects (default) or deselects the rows ``start <= i < end``.
    #[pyo3(signature = (start, end, selected=true))]
    fn set_range(&mut self, start: usize, end: usize, selected: bool) -> PyResult<()> {
        if end > self.0.len() {
            return Err(PyIndexError::new_err(format!(
                "range end {end} is out of range for {} rows",
                self.0.len()
            )));
        }
        self.0.set_range(start..end, selected);
        Ok(())
    }

    /// The selected rows, ascending, as uint32.
    fn to_indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_vec(py, py.detach(|| self.0.to_indices()))
    }

    /// One bool per row.
    fn to_bools<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        let mut v = vec![false; self.0.len()];
        for i in self.0.iter() {
            v[i as usize] = true;
        }
        PyArray1::from_vec(py, v)
    }

    /// A read-only uint64 view of the words, without copying; it stays valid (and follows
    /// in-place operations) while the selection lives.
    #[getter]
    fn words<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let (ptr, n) = {
            let s = slf.borrow();
            let w = s.0.words();
            (w.as_ptr(), w.len())
        };
        // SAFETY: the words belong to `slf`, which the array keeps alive as its base; they
        // are never reallocated because a selection's length is fixed.
        let arr = unsafe {
            let view = ArrayView1::from_shape_ptr(n, ptr);
            PyArray1::borrow_from_array(&view, slf.into_any())
        };
        let kwargs = PyDict::new(arr.py());
        kwargs.set_item("write", false)?;
        arr.call_method("setflags", (), Some(&kwargs))?;
        Ok(arr)
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    fn __and__(&self, other: &Selection) -> PyResult<Selection> {
        self.combine(other, core::Selection::and_assign)
    }

    fn __or__(&self, other: &Selection) -> PyResult<Selection> {
        self.combine(other, core::Selection::or_assign)
    }

    fn __xor__(&self, other: &Selection) -> PyResult<Selection> {
        self.combine(other, core::Selection::xor_assign)
    }

    fn __sub__(&self, other: &Selection) -> PyResult<Selection> {
        self.combine(other, core::Selection::andnot_assign)
    }

    fn __invert__(&self) -> Selection {
        Selection(self.0.not())
    }

    fn __iand__(&mut self, other: &Selection) -> PyResult<()> {
        self.combine_assign(other, core::Selection::and_assign)
    }

    fn __ior__(&mut self, other: &Selection) -> PyResult<()> {
        self.combine_assign(other, core::Selection::or_assign)
    }

    fn __ixor__(&mut self, other: &Selection) -> PyResult<()> {
        self.combine_assign(other, core::Selection::xor_assign)
    }

    fn __isub__(&mut self, other: &Selection) -> PyResult<()> {
        self.combine_assign(other, core::Selection::andnot_assign)
    }

    fn __repr__(&self) -> String {
        format!("Selection({} of {} rows)", self.0.count(), self.0.len())
    }
}

/// A predicate argument: Python and NumPy integers stay exact, anything else is a float.
#[derive(Clone, Copy)]
pub(crate) enum Arg {
    Int(i128),
    Float(f64),
}

impl Arg {
    pub(crate) fn extract(a: &Bound<'_, PyAny>) -> PyResult<Self> {
        if a.is_instance_of::<pyo3::types::PyFloat>() {
            return Ok(Arg::Float(a.extract()?));
        }
        // `__index__` accepts int, bool and NumPy integer scalars but not floats; ints beyond
        // i128 are past every column's range, so their float value compares the same.
        match a.extract::<i128>() {
            Ok(i) => Ok(Arg::Int(i)),
            Err(_) => Ok(Arg::Float(a.extract()?)),
        }
    }

    fn to_f64(self) -> f64 {
        match self {
            Arg::Int(i) => i as f64,
            Arg::Float(f) => f,
        }
    }
}

/// The predicate for ``op`` and its arguments. On integer columns, integer arguments make
/// exact integer comparisons and members, without rounding through float64.
pub(crate) fn predicate(op: &str, args: &[Arg], integer_column: bool) -> PyResult<Predicate> {
    let ints: Option<Vec<i128>> = args
        .iter()
        .map(|a| match *a {
            Arg::Int(i) => Some(i),
            Arg::Float(_) => None,
        })
        .collect();
    if let Some(ints) = ints {
        let one = |p: fn(i128) -> Predicate| match ints[..] {
            [t] => Some(p(t)),
            _ => None,
        };
        let exact = match op {
            "in" => {
                let members = ints
                    .iter()
                    .map(|&m| i64::try_from(m))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| PyValueError::new_err("predicate \"in\" takes int64 members"))?;
                Some(Predicate::In(members))
            }
            _ if !integer_column => None,
            "gt" => one(|t| Predicate::IntBetween(t.saturating_add(1), i128::MAX)),
            "ge" => one(|t| Predicate::IntBetween(t, i128::MAX)),
            "lt" => one(|t| Predicate::IntBetween(i128::MIN, t.saturating_sub(1))),
            "le" => one(|t| Predicate::IntBetween(i128::MIN, t)),
            "between" => match ints[..] {
                [a, b] => Some(Predicate::IntBetween(a, b)),
                _ => None,
            },
            _ => None,
        };
        if let Some(p) = exact {
            return Ok(p);
        }
    }
    let floats: Vec<f64> = args.iter().map(|a| a.to_f64()).collect();
    Predicate::from_op(op, &floats).map_err(value_error)
}

/// The rows of ``values`` where a test holds. ``values`` is a contiguous 1D array of float32,
/// float64, int8, int16, int32, int64, uint8, uint16, uint32 or uint64; ``op`` one of gt, ge,
/// lt, le, between (inclusive), isnan, notnan or in, followed by its arguments (one
/// threshold, ``lo, hi``, none, or the integer members). Integer columns compare exactly,
/// also past 2**53. NaN fails every test but isnan.
#[pyfunction]
#[pyo3(signature = (values, op, *args, parallel=true))]
pub fn select(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    op: &str,
    args: Vec<Bound<'_, PyAny>>,
    parallel: bool,
) -> PyResult<Selection> {
    let args = args
        .iter()
        .map(Arg::extract)
        .collect::<PyResult<Vec<_>>>()?;
    macro_rules! try_dtype {
        ($($t:ty),*) => {$(
            if let Ok(a) = values.cast::<PyArray1<$t>>() {
                let p = predicate(op, &args, <$t as core::Column>::INTEGER)?;
                let ro = a.readonly();
                check_len(ro.len())?;
                let v = ro.as_slice()?;
                return Ok(Selection(py.detach(|| core::select(v, &p, parallel))));
            }
        )*};
    }
    try_dtype!(f32, f64, i8, i16, i32, i64, u8, u16, u32, u64);
    Err(PyTypeError::new_err(
        "values must be a 1D array of float32, float64, int8, int16, int32, int64, uint8, \
         uint16, uint32 or uint64",
    ))
}
