//! `datashader_rs.query`: datashader-core's selection expressions over NumPy columns and a
//! `SpatialIndex`, in the dict shape datashader-js's `Points.query` takes.

use std::collections::BTreeMap;

use datashader_core::index::{Circle, Coordinates, Geographic, Haversine, Polygon, Rect};
use datashader_core::selection::{ColumnRef, Query, Shape, Table};
use datashader_core::Projection;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::index::{parse_polygon, Coords, SpatialIndex};
use crate::selection::{predicate, Arg, Selection};
use crate::value_error;

/// A borrowed contiguous NumPy column of any type `select` takes.
enum Column<'py> {
    F32(PyReadonlyArray1<'py, f32>),
    F64(PyReadonlyArray1<'py, f64>),
    I8(PyReadonlyArray1<'py, i8>),
    I16(PyReadonlyArray1<'py, i16>),
    I32(PyReadonlyArray1<'py, i32>),
    I64(PyReadonlyArray1<'py, i64>),
    U8(PyReadonlyArray1<'py, u8>),
    U16(PyReadonlyArray1<'py, u16>),
    U32(PyReadonlyArray1<'py, u32>),
    U64(PyReadonlyArray1<'py, u64>),
}

macro_rules! columns {
    ($($t:ty => $var:ident),*) => {
        impl<'py> Column<'py> {
            fn from_array(name: &str, a: &Bound<'py, PyAny>) -> PyResult<Self> {
                $(
                    if let Ok(arr) = a.cast::<PyArray1<$t>>() {
                        if !arr.is_contiguous() {
                            return Err(PyValueError::new_err(format!(
                                "column {name:?} must be contiguous"
                            )));
                        }
                        return Ok(Self::$var(arr.readonly()));
                    }
                )*
                Err(PyTypeError::new_err(format!(
                    "column {name:?} must be {}",
                    crate::stats::DTYPES
                )))
            }

            fn as_ref(&self) -> PyResult<ColumnRef<'_>> {
                Ok(match self {
                    $(Self::$var(a) => ColumnRef::$var(a.as_slice()?),)*
                })
            }

            fn integer(&self) -> bool {
                !matches!(self, Self::F32(_) | Self::F64(_))
            }
        }
    };
}

columns!(f32 => F32, f64 => F64, i8 => I8, i16 => I16, i32 => I32, i64 => I64, u8 => U8,
         u16 => U16, u32 => U32, u64 => U64);

fn part<'py>(q: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    q.cast::<PyDict>()
        .cloned()
        .map_err(|_| PyTypeError::new_err("a query part must be a dict"))
}

fn items<'py>(v: &Bound<'py, PyAny>, key: &str) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if !(v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>()) {
        return Err(PyTypeError::new_err(format!(
            "{key:?} takes a list of query parts"
        )));
    }
    v.try_iter()?.collect()
}

/// The names of the columns the query's `where` parts test.
fn column_names(q: &Bound<'_, PyAny>, out: &mut Vec<String>, depth: usize) -> PyResult<()> {
    if depth > 64 {
        return Err(PyValueError::new_err("query nesting is too deep"));
    }
    let d = part(q)?;
    for key in ["and", "or"] {
        if let Some(v) = d.get_item(key)? {
            for p in items(&v, key)? {
                column_names(&p, out, depth + 1)?;
            }
        }
    }
    if let Some(v) = d.get_item("not")? {
        column_names(&v, out, depth + 1)?;
    }
    if let Some(v) = d.get_item("where")? {
        out.push(v.extract()?);
    }
    Ok(())
}

fn polygon(d: &Bound<'_, PyDict>, v: &Bound<'_, PyAny>) -> PyResult<Polygon> {
    // A flat list of interleaved coordinates with optional ring offsets, as datashader-js
    // takes it, or the nested rings SpatialIndex.select_polygon takes.
    if v.is_instance_of::<pyo3::types::PyBytes>() || v.is_instance_of::<pyo3::types::PyByteArray>()
    {
        return parse_polygon(v);
    }
    if let Ok(coords) = v.extract::<Vec<f64>>() {
        let offsets = match d.get_item("ringOffsets")?.or(d.get_item("ring_offsets")?) {
            Some(o) if !o.is_none() => o.extract::<Vec<u32>>()?,
            _ => Vec::new(),
        };
        return Polygon::from_interleaved(&coords, &offsets).map_err(value_error);
    }
    parse_polygon(v)
}

fn parse(q: &Bound<'_, PyAny>, cols: &BTreeMap<String, Column<'_>>) -> PyResult<Query> {
    let d = part(q)?;
    if let Some(v) = d.get_item("and")? {
        let parts = items(&v, "and")?;
        return Ok(Query::And(
            parts
                .iter()
                .map(|p| parse(p, cols))
                .collect::<PyResult<_>>()?,
        ));
    }
    if let Some(v) = d.get_item("or")? {
        let parts = items(&v, "or")?;
        return Ok(Query::Or(
            parts
                .iter()
                .map(|p| parse(p, cols))
                .collect::<PyResult<_>>()?,
        ));
    }
    if let Some(v) = d.get_item("not")? {
        return Ok(Query::Not(Box::new(parse(&v, cols)?)));
    }
    if let Some(v) = d.get_item("rows")? {
        let rows = v
            .extract::<PyRef<'_, Selection>>()
            .map_err(|_| PyTypeError::new_err("\"rows\" takes a datashader_rs.Selection"))?;
        return Ok(Query::Rows(rows.0.clone()));
    }
    if let Some(v) = d.get_item("box")? {
        let [x0, x1, y0, y1] = v
            .extract::<[f64; 4]>()
            .map_err(|_| PyValueError::new_err("\"box\" takes [x_min, x_max, y_min, y_max]"))?;
        return Ok(Query::Within(Shape::Box(Rect::new(x0, y0, x1, y1))));
    }
    if let Some(v) = d.get_item("radius")? {
        let [cx, cy, r] = v
            .extract::<[f64; 3]>()
            .map_err(|_| PyValueError::new_err("\"radius\" takes [cx, cy, r]"))?;
        let c = Circle::new(cx, cy, r).map_err(value_error)?;
        return Ok(Query::Within(Shape::Radius(c)));
    }
    if let Some(v) = d.get_item("radiusMeters")?.or(d.get_item("radius_meters")?) {
        let [lon, lat, r] = v
            .extract::<[f64; 3]>()
            .map_err(|_| PyValueError::new_err("\"radiusMeters\" takes [lon, lat, meters]"))?;
        let cap = Haversine::new(lon, lat, r, coordinates(&d)?).map_err(value_error)?;
        return Ok(Query::Within(Shape::Haversine(cap)));
    }
    if let Some(v) = d.get_item("geometry")? {
        let poly = parse_polygon(&v)?;
        let range = d
            .get_item("range_coordinates")?
            .or(d.get_item("rangeCoordinates")?);
        let projection = match range {
            Some(c) if !c.is_none() => c.extract::<String>()?.parse().map_err(value_error)?,
            _ => Projection::None,
        };
        return Ok(Query::Within(match projection {
            Projection::None => Shape::Polygon(Box::new(poly)),
            Projection::WebMercator => {
                Shape::GeoPolygon(Box::new(Geographic::new(poly, Coordinates::WebMercator)))
            }
        }));
    }
    if let Some(v) = d.get_item("polygon")? {
        return Ok(Query::Within(Shape::Polygon(Box::new(polygon(&d, &v)?))));
    }
    if let Some(v) = d.get_item("where")? {
        let column: String = v.extract()?;
        let op: String = d
            .get_item("op")?
            .ok_or_else(|| PyValueError::new_err("a \"where\" part needs an \"op\""))?
            .extract()?;
        let args = match d.get_item("args")? {
            Some(a) if !a.is_none() => a
                .try_iter()?
                .map(|a| Arg::extract(&a?))
                .collect::<PyResult<Vec<_>>>()?,
            _ => Vec::new(),
        };
        let integer = cols.get(&column).is_some_and(Column::integer);
        return Ok(Query::r#where(column, predicate(&op, &args, integer)?));
    }
    let keys: Vec<String> = d.keys().extract()?;
    Err(PyValueError::new_err(format!(
        "unknown query part with keys {keys:?}, expected one of and, or, not, rows, box, \
         radius, radiusMeters, geometry, polygon or where"
    )))
}

/// The rows a selection expression picks, as a ``Selection``.
///
/// ``expr`` is a dict, the same shape ``Points.query`` takes in datashader-js:
///
/// - ``{"where": column, "op": op, "args": [...]}``: a predicate as in ``select`` on
///   ``columns[column]``; ``"x"`` and ``"y"`` default to the coordinates of ``index``.
/// - ``{"box": [x_min, x_max, y_min, y_max]}``, ``{"radius": [cx, cy, r]}`` and
///   ``{"polygon": coords}``, where ``coords`` is either interleaved ``[x0, y0, x1, ...]``
///   with optional ``"ringOffsets"`` or the rings ``SpatialIndex.select_polygon`` takes.
///   Shapes need ``index``. Use ``{"radiusMeters": [lon, lat, meters]}`` for a great-circle
///   distance, adding ``"coordinates": "mercator"`` for projected data.
/// - ``{"rows": selection}``: given rows, such as an earlier selection.
/// - ``{"and": [...]}``, ``{"or": [...]}``, ``{"not": expr}``. ``{"and": []}`` is every row,
///   ``{"or": []}`` none, and ``not`` the complement within all rows (NaN values included).
///
/// ``columns`` maps names to contiguous 1D arrays (a dict, or anything indexable by name
/// whose values ``numpy.asarray`` accepts without copying, such as a DataFrame of numeric
/// columns). Spatial and given-row parts of an ``and`` run first, and later predicates only
/// test the 64-row blocks they left non-empty, so "this lasso and GENE above X" reads a
/// fraction of the column.
#[pyfunction]
#[pyo3(signature = (expr, columns=None, index=None, parallel=true))]
pub fn query(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    columns: Option<&Bound<'_, PyAny>>,
    index: Option<PyRef<'_, SpatialIndex>>,
    parallel: bool,
) -> PyResult<Selection> {
    let mut names = Vec::new();
    column_names(expr, &mut names, 0)?;
    names.sort();
    names.dedup();
    let np = py.import("numpy")?;
    enum BoundCoords<'py> {
        F32(PyReadonlyArray1<'py, f32>, PyReadonlyArray1<'py, f32>),
        F64(PyReadonlyArray1<'py, f64>, PyReadonlyArray1<'py, f64>),
    }
    let coords = index.as_ref().map(|ix| match &ix.coords {
        Coords::F32(x, y) => BoundCoords::F32(x.bind(py).readonly(), y.bind(py).readonly()),
        Coords::F64(x, y) => BoundCoords::F64(x.bind(py).readonly(), y.bind(py).readonly()),
    });
    let (mut need_x, mut need_y) = (false, false);
    let mut cols = BTreeMap::new();
    for name in names {
        let found = match columns {
            Some(c) => match c.get_item(&name) {
                Ok(v) => Some(np.call_method1("asarray", (v,))?),
                Err(e) if e.is_instance_of::<PyKeyError>(py) => None,
                Err(e) => return Err(e),
            },
            None => None,
        };
        match (found, &coords, name.as_str()) {
            (Some(a), _, _) => {
                cols.insert(name.clone(), Column::from_array(&name, &a)?);
            }
            (None, Some(_), "x") => need_x = true,
            (None, Some(_), "y") => need_y = true,
            _ => return Err(PyKeyError::new_err(format!("no column {name:?} to test"))),
        }
    }

    let len = match (&index, cols.values().next()) {
        (Some(ix), _) => ix.index.len(),
        (None, Some(c)) => c.as_ref()?.len(),
        (None, None) => {
            return Err(PyValueError::new_err(
                "query needs an index or at least one column to know the number of rows",
            ))
        }
    };
    let q = parse(expr, &cols)?;

    let mut table = Table::new(len);
    for (name, col) in &cols {
        table = table.column(name, col.as_ref()?).map_err(value_error)?;
    }
    if let (Some(ix), Some(c)) = (&index, &coords) {
        let (rx, ry) = match c {
            BoundCoords::F32(x, y) => {
                let (xs, ys) = (x.as_slice()?, y.as_slice()?);
                table = table.coords(xs, ys, &ix.index).map_err(value_error)?;
                (ColumnRef::F32(xs), ColumnRef::F32(ys))
            }
            BoundCoords::F64(x, y) => {
                let (xs, ys) = (x.as_slice()?, y.as_slice()?);
                table = table.coords(xs, ys, &ix.index).map_err(value_error)?;
                (ColumnRef::F64(xs), ColumnRef::F64(ys))
            }
        };
        if need_x {
            table = table.column("x", rx).map_err(value_error)?;
        }
        if need_y {
            table = table.column("y", ry).map_err(value_error)?;
        }
    }
    let sel = py
        .detach(|| q.evaluate(&table, parallel))
        .map_err(value_error)?;
    Ok(Selection(sel))
}

/// A part's `"coordinates"`: what the indexed points hold for shapes given in degrees,
/// `"lnglat"` (the default) or Web Mercator metres (`"mercator"`).
fn coordinates(d: &Bound<'_, PyDict>) -> PyResult<Coordinates> {
    match d.get_item("coordinates")? {
        Some(c) if !c.is_none() => c.extract::<String>()?.parse().map_err(value_error),
        _ => Ok(Coordinates::LngLat),
    }
}
