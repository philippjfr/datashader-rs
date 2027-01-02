use datashader_core::geometry::{Offsets, Vertices};
use datashader_core::glyph::{self, Glyph};
use datashader_core::line::Lines;
use datashader_core::multipoint::MultiPoints;
use datashader_core::polygon::Polygons;
use datashader_core::selection::Selection;
use datashader_core::{Canvas, Error, Options, Output, Reduction, Strategy};
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

use crate::columns::{with_floats, Column};
use crate::lines::OffsetArray;
use crate::{canvas, grid_to_numpy, reduction, selection, value_error};

// Object-safe wrapper so one closure can run any of the glyph types.
trait DynRun {
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        red: Reduction,
        values: Option<&[f64]>,
        codes: Option<&[i32]>,
        ncat: usize,
        canvas: &Canvas,
        options: &Options,
        sel: Option<&Selection>,
    ) -> Result<Output, Error>;
}

impl<G: Glyph> DynRun for G {
    fn run(
        &self,
        red: Reduction,
        values: Option<&[f64]>,
        codes: Option<&[i32]>,
        ncat: usize,
        canvas: &Canvas,
        options: &Options,
        sel: Option<&Selection>,
    ) -> Result<Output, Error> {
        match codes {
            Some(c) => {
                glyph::count_cat(self, c, ncat, canvas, options, sel).map(|g| Output::U32(g.data))
            }
            None => glyph::aggregate(self, red, values, canvas, options, sel).map(|g| g.data),
        }
    }
}

/// Polygons (two or three offset levels: rings, polygons, multipolygons), lines (one or two:
/// linestrings, multilinestrings) or multipoints (zero or one level) over interleaved or
/// separate coordinates.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (kind, x, y, offsets, x_range, y_range, width, height, op, values, codes, ncat, parallel, strategy, selection))]
pub(crate) fn _geometry<'py>(
    py: Python<'py>,
    kind: &str,
    x: &Bound<'py, PyAny>,
    y: Option<&Bound<'py, PyAny>>,
    offsets: Vec<OffsetArray<'py>>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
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
    let cx = Column::extract("x", x)?;
    let cy = y.map(|y| Column::extract("y", y)).transpose()?;
    let values = values.as_ref().map(|a| a.as_slice()).transpose()?;
    let codes = codes.as_ref().map(|a| a.as_slice()).transpose()?;
    let offsets = offsets
        .iter()
        .map(|o| {
            Ok(match o {
                OffsetArray::I32(v) => Offsets::I32(v.as_slice()?),
                OffsetArray::I64(v) => Offsets::I64(v.as_slice()?),
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let sel = selection.as_deref().map(|s| &s.0);
    let interleaved = cy.is_none();
    let data = with_floats!((&cx, cy.as_ref().unwrap_or(&cx), None), |xs, ys, _vs| py
        .detach(|| {
            let vertices = if interleaved {
                Vertices::interleaved(xs)
            } else {
                Vertices::separate(xs, ys)
            }?;
            let run = |g: &dyn DynRun| g.run(red, values, codes, ncat, &canvas, &options, sel);
            match (kind, offsets.as_slice()) {
                ("polygon", &[rings, polygons]) => run(&Polygons::new(vertices, rings, polygons)?),
                ("polygon", &[rings, polygons, multi]) => {
                    run(&Polygons::multi(vertices, rings, polygons, multi)?)
                }
                ("line", &[o]) => run(&Lines::geometry(vertices, o, None)?),
                ("line", &[o, parts]) => run(&Lines::geometry(vertices, o, Some(parts))?),
                ("multipoint", &[]) => run(&MultiPoints::points(vertices)),
                ("multipoint", &[o]) => run(&MultiPoints::multi(vertices, o)?),
                _ => Err(Error::Invalid(format!(
                    "unsupported {kind} layout with {} offset levels",
                    offsets.len()
                ))),
            }
        }))
    .map_err(value_error)?;
    if codes.is_some() {
        grid_to_numpy(py, data, [height, width, ncat])
    } else {
        grid_to_numpy(py, data, [height, width])
    }
}
