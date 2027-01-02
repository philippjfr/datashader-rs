//! GeoArrow and GeoParquet geometry for `datashader_rs.geoarrow`: metadata, CRSs, WKB and
//! the geometry columns of Arrow IPC and Parquet buffers.

use std::borrow::Cow;

use datashader_core::arrow::read_ipc;
use datashader_core::geoarrow::{
    crs_coordinates, decode_wkb_as, extension, Coordinates, Encoding, GeoMetadata, GeometryColumn,
    GeometryType, Json, OffsetBuffer,
};
use datashader_core::parquet::{check_geometry, read_geometry, read_layout, Layout};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::value_error;

/// A buffer of the result: where it starts in the input (for a numpy view) or its values.
// Whether the Cow borrows is what decides between a view and a copy.
#[allow(clippy::ptr_arg)]
fn buffer<'py, T: numpy::Element + Copy>(
    py: Python<'py>,
    data: &Cow<'_, [T]>,
    base: &[u8],
) -> PyResult<Bound<'py, PyAny>> {
    match data {
        Cow::Borrowed(s) => {
            let at = (s.as_ptr() as usize).wrapping_sub(base.as_ptr() as usize);
            if at <= base.len() {
                return Ok((at, s.len()).into_pyobject(py)?.into_any());
            }
            Ok(PyArray1::from_slice(py, s).into_any())
        }
        Cow::Owned(v) => Ok(PyArray1::from_slice(py, v).into_any()),
    }
}

/// The dict `datashader_rs.geoarrow` builds a `Geometry` from. Buffers borrowed from `base`
/// are `(byte offset, length)` pairs; the others are arrays.
fn geometry_dict<'py>(
    py: Python<'py>,
    g: &GeometryColumn<'_>,
    base: &[u8],
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("type", g.geometry_type.name())?;
    out.set_item("coordinates", g.coordinates.name())?;
    out.set_item("interleaved", g.interleaved)?;
    out.set_item("x", buffer(py, &g.x, base)?)?;
    out.set_item(
        "y",
        if g.interleaved {
            py.None().into_bound(py)
        } else {
            buffer(py, &g.y, base)?
        },
    )?;
    let offsets = PyList::empty(py);
    for o in &g.offsets {
        match o {
            OffsetBuffer::I32(v) => offsets.append(("int32", buffer(py, v, base)?))?,
            OffsetBuffer::I64(v) => offsets.append(("int64", buffer(py, v, base)?))?,
        }
    }
    out.set_item("offsets", offsets)?;
    match &g.valid {
        Some(v) => out.set_item("valid", PyArray1::from_slice(py, v))?,
        None => out.set_item("valid", py.None())?,
    }
    Ok(out)
}

/// The GeoArrow geometry of an Arrow IPC column (see `datashader_core::arrow::Ipc::geometry`).
#[pyfunction]
pub(crate) fn _ipc_geometry<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, u8>,
    name: &str,
    parallel: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let bytes = data.as_slice()?;
    let g = py
        .detach(|| read_ipc(bytes).and_then(|ipc| ipc.geometry(bytes, name, parallel)))
        .map_err(value_error)?;
    geometry_dict(py, &g, bytes)
}

/// Decodes WKB held as Arrow binary buffers: ``offsets`` (int32 or int64, one more than the
/// rows, indexing ``data``) and ``valid`` (bool per row, or None).
#[pyfunction]
#[pyo3(signature = (offsets, data, valid, parallel, coordinates="cartesian", geometry_type=None))]
pub(crate) fn _decode_wkb<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    data: PyReadonlyArray1<'py, u8>,
    valid: Option<PyReadonlyArray1<'py, bool>>,
    parallel: bool,
    coordinates: &str,
    geometry_type: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let column_type = geometry_type.map(parse_type).transpose()?;
    let bytes = data.as_slice()?;
    let valid = valid.as_ref().map(|v| v.as_slice()).transpose()?;
    let coordinates = match coordinates {
        "lnglat" => Coordinates::LngLat,
        "mercator" => Coordinates::Mercator,
        _ => Coordinates::Cartesian,
    };
    let o64: Vec<i64> = if let Ok(o) = offsets.extract::<PyReadonlyArray1<'py, i32>>() {
        o.as_slice()?.iter().map(|&v| v as i64).collect()
    } else {
        offsets
            .extract::<PyReadonlyArray1<'py, i64>>()?
            .as_slice()?
            .to_vec()
    };
    let n = o64.len().saturating_sub(1);
    if valid.is_some_and(|v| v.len() != n) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "valid must have one entry per row",
        ));
    }
    let blob = |i: usize| -> Option<&[u8]> {
        if valid.is_some_and(|v| !v[i]) {
            return None;
        }
        // Negative or out-of-bounds offsets read as an empty blob, which decoding reports as
        // truncated.
        Some(
            match (usize::try_from(o64[i]), usize::try_from(o64[i + 1])) {
                (Ok(a), Ok(b)) if a <= b && b <= bytes.len() => &bytes[a..b],
                _ => &[],
            },
        )
    };
    let decoded = py
        .detach(|| decode_wkb_as(n, blob, parallel, column_type))
        .map_err(value_error)?;
    let g = GeometryColumn::from_buffers(decoded, coordinates);
    geometry_dict(py, &g, &[])
}

fn coordinates_dict<'py>(
    py: Python<'py>,
    out: &Bound<'py, PyDict>,
    c: &Result<Coordinates, datashader_core::Error>,
) -> PyResult<()> {
    match c {
        Ok(c) => {
            out.set_item("coordinates", c.name())?;
            out.set_item("crs_error", py.None())
        }
        Err(e) => {
            out.set_item("coordinates", py.None())?;
            out.set_item("crs_error", e.to_string())
        }
    }
}

/// GeoParquet `geo` metadata as a dict.
#[pyfunction]
pub(crate) fn _geo_metadata<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let m = GeoMetadata::parse(text).map_err(value_error)?;
    let out = PyDict::new(py);
    out.set_item("version", &m.version)?;
    out.set_item("primary_column", &m.primary_column)?;
    let cols = PyDict::new(py);
    for c in &m.columns {
        let d = PyDict::new(py);
        d.set_item(
            "encoding",
            match c.encoding {
                Encoding::Wkb => "wkb",
                Encoding::Native(t) => t.name(),
            },
        )?;
        match c.geometry_type() {
            Ok(t) => d.set_item("geometry_type", t.map(|t| t.name()))?,
            Err(e) => return Err(value_error(e)),
        }
        d.set_item("geometry_types", &c.geometry_types)?;
        coordinates_dict(py, &d, &c.coordinates)?;
        d.set_item("bbox", c.bbox.map(|b| b.to_vec()))?;
        match &c.covering {
            Some(cv) => d.set_item(
                "covering",
                (&cv.xmin, &cv.ymin, &cv.xmax, &cv.ymax).into_pyobject(py)?,
            )?,
            None => d.set_item("covering", py.None())?,
        }
        cols.set_item(&c.name, d)?;
    }
    out.set_item("columns", cols)?;
    Ok(out)
}

/// A GeoArrow extension (name and metadata JSON) as a dict, or None for other extensions.
#[pyfunction]
#[pyo3(signature = (name, metadata=None))]
pub(crate) fn _geoarrow_extension<'py>(
    py: Python<'py>,
    name: &str,
    metadata: Option<&str>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(ext) = extension(name, metadata).map_err(value_error)? else {
        return Ok(None);
    };
    let d = PyDict::new(py);
    d.set_item(
        "encoding",
        match ext.encoding {
            Encoding::Wkb => "wkb",
            Encoding::Native(t) => t.name(),
        },
    )?;
    coordinates_dict(py, &d, &ext.coordinates)?;
    Ok(Some(d))
}

/// The coordinates a CRS (as JSON text) resolves to; raises ValueError naming an unsupported
/// CRS. ``None`` is an unknown CRS.
#[pyfunction]
#[pyo3(signature = (crs, crs_type=None))]
pub(crate) fn _crs_coordinates(
    crs: Option<&str>,
    crs_type: Option<&str>,
) -> PyResult<&'static str> {
    let json = crs.map(Json::parse).transpose().map_err(value_error)?;
    crs_coordinates(json.as_ref(), crs_type)
        .map(Coordinates::name)
        .map_err(value_error)
}

/// The layout and GeoParquet metadata of a Parquet file, parsed once, to read its geometry a
/// batch of row groups at a time.
#[pyclass(module = "datashader_rs._native", frozen)]
pub(crate) struct GeoParquetLayout {
    layout: Layout,
    meta: GeoMetadata,
}

#[pymethods]
impl GeoParquetLayout {
    #[new]
    fn new(py: Python<'_>, data: PyReadonlyArray1<'_, u8>) -> PyResult<Self> {
        let bytes = data.as_slice()?;
        let layout = py.detach(|| read_layout(bytes)).map_err(value_error)?;
        let geo = layout
            .key_value
            .iter()
            .find(|(k, _)| k == "geo")
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("not a GeoParquet file"))?;
        let meta = GeoMetadata::parse(&geo.1).map_err(value_error)?;
        Ok(Self { layout, meta })
    }

    /// Raises ``ValueError`` when ``geometry`` cannot read ``column`` in some row group, from
    /// the chunk metadata and page headers alone.
    fn check(&self, py: Python<'_>, data: PyReadonlyArray1<'_, u8>, column: &str) -> PyResult<()> {
        let bytes = data.as_slice()?;
        py.detach(|| check_geometry(bytes, &self.layout, column))
            .map_err(value_error)
    }

    /// The geometry of ``column`` over row groups ``groups`` (in order), WKB decoded as at
    /// least ``geometry_type`` when given (for a column whose metadata lists no types).
    #[pyo3(signature = (data, column, groups, parallel, geometry_type=None))]
    fn geometry<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray1<'py, u8>,
        column: &str,
        groups: Vec<usize>,
        parallel: bool,
        geometry_type: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let bytes = data.as_slice()?;
        let mut meta = self
            .meta
            .column(Some(column))
            .ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(format!("no geometry column {column:?}"))
            })?
            .clone();
        if let Some(t) = geometry_type {
            meta.geometry_types = vec![parse_type(t)?.name().to_string()];
        }
        let g = py
            .detach(|| read_geometry(bytes, &self.layout, &meta, &groups, parallel))
            .map_err(value_error)?;
        geometry_dict(py, &g, bytes)
    }
}

fn parse_type(name: &str) -> PyResult<GeometryType> {
    GeometryType::parse(name).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!("unknown geometry type {name:?}"))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_ipc_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(_decode_wkb, m)?)?;
    m.add_function(wrap_pyfunction!(_geo_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(_geoarrow_extension, m)?)?;
    m.add_function(wrap_pyfunction!(_crs_coordinates, m)?)?;
    m.add_class::<GeoParquetLayout>()?;
    Ok(())
}
