//! The Parquet writer and layout reader of datashader-core for `datashader_rs.parquet`, and
//! the chunked pyramid build it uses for files larger than memory.

use std::fs::File;
use std::io::BufWriter;

use datashader_core::geoarrow::GeometryType;
use datashader_core::parquet::{
    read_codes, read_key_value, read_layout, Chunk, ColumnData, FieldKind, FieldType, Writer,
};
use datashader_core::pyramid::{Pyramid as CorePyramid, PyramidBuilder as CoreBuilder};
use numpy::{PyArray1, PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::columns::{with_floats, Column};
use crate::pyramid::{kind, Pyramid};
use crate::value_error;

/// Writes the columns of a Parquet file one row group at a time (see
/// ``datashader_rs.parquet.write_parquet``, which sorts and groups the rows first).
///
/// ``fields`` is a list of ``(name, type, categories)``: ``type`` one of float32, float64,
/// int32, int64, uint32 or dictionary (with the list of ``categories``, and int32 codes
/// with -1 for nulls as its data).
#[pyclass(module = "datashader_rs._native")]
pub struct ParquetWriter {
    inner: Option<Writer<BufWriter<File>>>,
    types: Vec<FieldType>,
}

#[pymethods]
impl ParquetWriter {
    #[new]
    #[pyo3(signature = (path, fields, key_value=None))]
    fn new(
        path: std::path::PathBuf,
        fields: Vec<(String, String, Option<Vec<String>>)>,
        key_value: Option<Vec<(String, String)>>,
    ) -> PyResult<Self> {
        let fields: Vec<(String, FieldType)> = fields
            .into_iter()
            .map(|(name, ty, cats)| {
                let ty = match (ty.as_str(), cats) {
                    ("float32", None) => FieldType::F32,
                    ("float64", None) => FieldType::F64,
                    ("int32", None) => FieldType::I32,
                    ("int64", None) => FieldType::I64,
                    ("uint32", None) => FieldType::U32,
                    ("dictionary", Some(c)) => FieldType::Dictionary(c),
                    (t, None) if t.starts_with("geometry:") => FieldType::Geometry(
                        GeometryType::parse(&t["geometry:".len()..]).ok_or_else(|| {
                            PyValueError::new_err(format!("unknown geometry type {t:?}"))
                        })?,
                    ),
                    (t, _) => {
                        return Err(PyValueError::new_err(format!(
                            "field {name:?}: unsupported type {t:?} (or categories given with a \
                             numeric type)"
                        )))
                    }
                };
                Ok((name, ty))
            })
            .collect::<PyResult<_>>()?;
        let types = fields.iter().map(|(_, t)| t.clone()).collect();
        let file = File::create(&path)?;
        let inner = Writer::new(
            BufWriter::with_capacity(1 << 20, file),
            fields,
            key_value.unwrap_or_default(),
        )
        .map_err(value_error)?;
        Ok(Self {
            inner: Some(inner),
            types,
        })
    }

    /// Writes one row group: a contiguous 1D array per field, in field order.
    fn write_row_group(&mut self, py: Python<'_>, columns: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
        let w = self
            .inner
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("the writer is closed"))?;
        if columns.len() != self.types.len() {
            return Err(PyValueError::new_err(format!(
                "expected {} columns, got {}",
                self.types.len(),
                columns.len()
            )));
        }
        enum Held<'py> {
            F32(PyReadonlyArray1<'py, f32>),
            F64(PyReadonlyArray1<'py, f64>),
            I32(PyReadonlyArray1<'py, i32>),
            I64(PyReadonlyArray1<'py, i64>),
            U32(PyReadonlyArray1<'py, u32>),
            Geometry(
                PyReadonlyArray1<'py, f64>,
                PyReadonlyArray1<'py, f64>,
                Vec<PyReadonlyArray1<'py, i64>>,
            ),
        }
        let mut held = Vec::with_capacity(columns.len());
        for (c, ty) in columns.iter().zip(&self.types) {
            let bad = || PyTypeError::new_err(format!("column of type {ty:?} has the wrong dtype"));
            held.push(match ty {
                FieldType::F32 => Held::F32(c.extract().map_err(|_| bad())?),
                FieldType::F64 => Held::F64(c.extract().map_err(|_| bad())?),
                FieldType::I32 | FieldType::Dictionary(_) => {
                    Held::I32(c.extract().map_err(|_| bad())?)
                }
                FieldType::I64 => Held::I64(c.extract().map_err(|_| bad())?),
                FieldType::U32 => Held::U32(c.extract().map_err(|_| bad())?),
                FieldType::Geometry(_) => {
                    let (x, y, o) = c.extract().map_err(|_| {
                        PyTypeError::new_err(
                            "a geometry column is (x, y, offsets): float64 x and y and a list \
                             of int64 offsets, innermost first",
                        )
                    })?;
                    Held::Geometry(x, y, o)
                }
            });
        }
        let offsets: Vec<Vec<&[i64]>> = held
            .iter()
            .map(|h| match h {
                Held::Geometry(_, _, o) => o.iter().map(|a| a.as_slice()).collect(),
                _ => Ok(Vec::new()),
            })
            .collect::<Result<_, _>>()?;
        let data = held
            .iter()
            .zip(&self.types)
            .zip(&offsets)
            .map(|((h, ty), offsets)| {
                Ok(match h {
                    Held::F32(a) => ColumnData::F32(a.as_slice()?),
                    Held::F64(a) => ColumnData::F64(a.as_slice()?),
                    Held::I32(a) if matches!(ty, FieldType::Dictionary(_)) => {
                        ColumnData::Codes(a.as_slice()?)
                    }
                    Held::I32(a) => ColumnData::I32(a.as_slice()?),
                    Held::I64(a) => ColumnData::I64(a.as_slice()?),
                    Held::U32(a) => ColumnData::U32(a.as_slice()?),
                    Held::Geometry(x, y, _) => ColumnData::Geometry {
                        x: x.as_slice()?,
                        y: y.as_slice()?,
                        offsets,
                    },
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| w.write_row_group(&data)).map_err(value_error)
    }

    /// Writes the footer and closes the file.
    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(w) = self.inner.take() {
            py.detach(|| w.finish()).map_err(value_error)?;
        }
        Ok(())
    }
}

/// The key-value metadata of a Parquet footer (the bytes before the footer length).
#[pyfunction]
pub(crate) fn _parquet_key_value(footer: &[u8]) -> PyResult<Vec<(String, String)>> {
    read_key_value(footer).map_err(value_error)
}

/// Where the row groups and chunks of a Parquet file live in it, as numpy arrays per field
/// (one entry per row group), for `datashader_rs.parquet` to view them in place.
#[pyfunction]
pub(crate) fn _parquet_layout<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, u8>,
) -> PyResult<Bound<'py, PyDict>> {
    let bytes = data.as_slice()?;
    let layout = py.detach(|| read_layout(bytes)).map_err(value_error)?;
    let out = PyDict::new(py);
    out.set_item("num_rows", layout.num_rows)?;
    let groups = &layout.row_groups;
    let col = |f: &dyn Fn(&datashader_core::parquet::RowGroup) -> u64| {
        PyArray1::from_iter(py, groups.iter().map(f))
    };
    out.set_item("group_rows", col(&|g| g.num_rows as u64))?;
    out.set_item("group_first_row", col(&|g| g.first_row as u64))?;
    let fields = PyList::empty(py);
    for (i, (name, kind)) in layout.fields.iter().enumerate() {
        let f = PyDict::new(py);
        f.set_item("name", name)?;
        f.set_item("type", kind.name())?;
        match kind {
            FieldKind::Dictionary(c) => f.set_item("categories", c)?,
            _ => f.set_item("categories", py.None())?,
        }
        match kind {
            FieldKind::Other(why) => f.set_item("reason", why)?,
            _ => f.set_item("reason", py.None())?,
        }
        let chunks: Vec<&Chunk> = groups.iter().map(|g| &g.chunks[i]).collect();
        let ints = |g: &dyn Fn(&Chunk) -> i64| PyArray1::from_iter(py, chunks.iter().map(|c| g(c)));
        let floats = |g: &dyn Fn(&Chunk) -> Option<f64>| {
            PyArray1::from_iter(py, chunks.iter().map(|c| g(c).unwrap_or(f64::NAN)))
        };
        f.set_item("values", ints(&|c| c.values as i64))?;
        f.set_item("values_len", ints(&|c| c.values_len as i64))?;
        f.set_item("levels", ints(&|c| c.levels.map_or(-1, |l| l as i64)))?;
        f.set_item(
            "null_count",
            ints(&|c| c.null_count.map_or(-1, |n| n as i64)),
        )?;
        f.set_item("size", ints(&|c| c.size as i64))?;
        f.set_item("min", floats(&|c| c.min))?;
        f.set_item("max", floats(&|c| c.max))?;
        let leaf = &layout.leaves[i];
        f.set_item("path", &leaf.path)?;
        f.set_item("max_rep", leaf.max_rep)?;
        // Statistics whether or not the chunks are readable here, e.g. of the bbox covering
        // columns of a compressed GeoParquet file.
        let raw = |g: &dyn Fn(&datashader_core::parquet::RawChunk) -> Option<f64>| {
            PyArray1::from_iter(
                py,
                groups.iter().map(|rg| g(&rg.raw[i]).unwrap_or(f64::NAN)),
            )
        };
        f.set_item("stat_min", raw(&|c| c.min))?;
        f.set_item("stat_max", raw(&|c| c.max))?;
        fields.append(f)?;
    }
    out.set_item("fields", fields)?;
    let kv = PyDict::new(py);
    for (k, v) in &layout.key_value {
        kv.set_item(k, v)?;
    }
    out.set_item("key_value", kv)?;
    Ok(out)
}

/// Decodes dictionary-encoded chunks into consecutive slices of ``out`` (int32, -1 for
/// nulls). ``chunks`` is an ``(n, 4)`` int64 array of each chunk's values offset, values
/// length, levels offset (-1 for none) and number of values, as `_parquet_layout` gives them.
#[pyfunction]
pub(crate) fn _parquet_codes(
    py: Python<'_>,
    data: PyReadonlyArray1<'_, u8>,
    chunks: numpy::PyReadonlyArray2<'_, i64>,
    mut out: PyReadwriteArray1<'_, i32>,
) -> PyResult<()> {
    let bytes = data.as_slice()?;
    let chunks = chunks.as_array();
    let out = out.as_slice_mut()?;
    if chunks.ncols() != 4 {
        return Err(PyValueError::new_err("chunks do not match the output"));
    }
    let total = chunks.column(3).iter().try_fold(0usize, |acc, &n| {
        usize::try_from(n).ok().and_then(|n| acc.checked_add(n))
    });
    if total != Some(out.len()) {
        return Err(PyValueError::new_err("chunks do not match the output"));
    }
    let list: Vec<Chunk> = chunks
        .rows()
        .into_iter()
        .map(|r| {
            let values = usize::try_from(r[0])
                .map_err(|_| PyValueError::new_err("chunks do not match the output"))?;
            let values_len = usize::try_from(r[1])
                .map_err(|_| PyValueError::new_err("chunks do not match the output"))?;
            let num_values = usize::try_from(r[3])
                .map_err(|_| PyValueError::new_err("chunks do not match the output"))?;
            Ok(Chunk {
                values,
                values_len,
                levels: (r[2] >= 0).then_some(r[2] as usize),
                num_values,
                ..Chunk::default()
            })
        })
        .collect::<PyResult<_>>()?;
    py.detach(|| {
        use rayon::prelude::*;
        let mut parts = Vec::with_capacity(list.len());
        let mut rest = out;
        for c in &list {
            let (a, b) = rest.split_at_mut(c.num_values);
            parts.push((c, a));
            rest = b;
        }
        parts
            .into_par_iter()
            .try_for_each(|(c, part)| read_codes(bytes, c, part))
    })
    .map_err(value_error)
}

/// Builds a `Pyramid` from points that arrive in chunks (datashader-core's
/// ``PyramidBuilder``): ``add`` bins each chunk into the base, ``finish`` pools the levels.
/// The base takes `Pyramid.nbytes_for`'s bytes from the start.
#[pyclass(module = "datashader_rs._native")]
pub struct PyramidBuilder {
    inner: Option<CoreBuilder>,
}

#[pymethods]
impl PyramidBuilder {
    /// The base has ``2**bits`` cells a side over ``square=(x0, y0, side)``; without
    /// ``bits``, the finest whose pyramid fits ``budget`` bytes, as `Pyramid` picks it.
    #[new]
    #[pyo3(signature = (reduction, square, bits=None, ncat=None, budget=256 << 20))]
    fn new(
        reduction: &str,
        square: (f64, f64, f64),
        bits: Option<u32>,
        ncat: Option<usize>,
        budget: usize,
    ) -> PyResult<Self> {
        let kind = kind(reduction, ncat)?;
        let bits = bits.unwrap_or_else(|| CorePyramid::bits_for_budget(kind, budget));
        let inner = CoreBuilder::new(kind, square, bits).map_err(value_error)?;
        Ok(Self { inner: Some(inner) })
    }

    #[pyo3(signature = (x, y, values=None, codes=None))]
    fn add(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        values: Option<&Bound<'_, PyAny>>,
        codes: Option<PyReadonlyArray1<'_, i32>>,
    ) -> PyResult<()> {
        let b = self
            .inner
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("the pyramid is finished"))?;
        let (cx, cy) = (Column::extract("x", x)?, Column::extract("y", y)?);
        let cv = values.map(|v| Column::extract("values", v)).transpose()?;
        let cs = codes.as_ref().map(|c| c.as_slice()).transpose()?;
        with_floats!((&cx, &cy, cv.as_ref()), |xs, ys, vs| py
            .detach(|| b.add(xs, ys, vs, cs)))
        .map_err(value_error)
    }

    fn finish(&mut self) -> PyResult<Pyramid> {
        let b = self
            .inner
            .take()
            .ok_or_else(|| PyValueError::new_err("the pyramid is finished"))?;
        Ok(Pyramid(b.finish()))
    }
}

/// Concatenates fixed-width float chunks of a Parquet buffer (``offsets`` and ``counts`` of
/// their values, float64 when ``f64`` is true, float32 otherwise) into a new array, in
/// parallel. With ``origin`` the values become float32 offsets from it, subtracted in float64
/// as ``datashader_rs.server`` makes them; without, they keep their type.
#[pyfunction]
#[pyo3(signature = (data, offsets, counts, f64, origin=None))]
pub(crate) fn _parquet_floats<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, u8>,
    offsets: PyReadonlyArray1<'py, i64>,
    counts: PyReadonlyArray1<'py, i64>,
    f64: bool,
    origin: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    use rayon::prelude::*;
    let bytes = data.as_slice()?;
    let (offsets, counts) = (offsets.as_slice()?, counts.as_slice()?);
    if offsets.len() != counts.len() {
        return Err(PyValueError::new_err("offsets and counts differ in length"));
    }
    let width = if f64 { 8 } else { 4 };
    let mut chunks = Vec::with_capacity(offsets.len());
    for (&o, &n) in offsets.iter().zip(counts) {
        let (o, n) = (o as usize, n as usize);
        let src = bytes
            .get(o..o + n * width)
            .ok_or_else(|| PyValueError::new_err("chunk out of bounds"))?;
        chunks.push(src);
    }
    let total: usize = counts.iter().map(|&n| n as usize).sum();
    fn fill<T: Copy + Send + Default>(
        chunks: &[&[u8]],
        width: usize,
        total: usize,
        f: impl Fn(&[u8]) -> T + Sync,
    ) -> Vec<T> {
        let mut out = vec![T::default(); total];
        let mut parts = Vec::with_capacity(chunks.len());
        let mut rest = out.as_mut_slice();
        for c in chunks {
            let (a, b) = rest.split_at_mut(c.len() / width);
            parts.push((*c, a));
            rest = b;
        }
        parts.into_par_iter().for_each(|(src, dst)| {
            for (d, s) in dst.iter_mut().zip(src.chunks_exact(width)) {
                *d = f(s);
            }
        });
        out
    }
    let value = |s: &[u8]| -> f64 {
        if s.len() == 8 {
            f64::from_le_bytes(s.try_into().unwrap())
        } else {
            f32::from_le_bytes(s.try_into().unwrap()) as f64
        }
    };
    Ok(py
        .detach(|| match (origin, f64) {
            (Some(o), _) => Out::F32(fill(&chunks, width, total, |s| (value(s) - o) as f32)),
            (None, true) => Out::F64(fill(&chunks, width, total, value)),
            (None, false) => Out::F32(fill(&chunks, width, total, |s| {
                f32::from_le_bytes(s.try_into().unwrap())
            })),
        })
        .into_py(py))
}

enum Out {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl Out {
    fn into_py(self, py: Python<'_>) -> Bound<'_, PyAny> {
        match self {
            Out::F32(v) => PyArray1::from_vec(py, v).into_any(),
            Out::F64(v) => PyArray1::from_vec(py, v).into_any(),
        }
    }
}
