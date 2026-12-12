//! Cluster label anchors from per-category count grids (`cluster_label_anchors`) and the
//! coarse parent of each fine category (`label_parents`), from datashader-core's
//! `cluster_labels`. Placement needs measured text and stays in the browser.

use std::borrow::Cow;

use datashader_core::cluster_labels::{self as core, CategoryCounts, LabelOptions, PreviousAnchor};
use numpy::{
    PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::value_error;

fn grid<'a>(counts: &'a PyReadonlyArray3<'_, u32>) -> ([usize; 3], Cow<'a, [u32]>) {
    let shape = <[usize; 3]>::try_from(counts.shape()).expect("3-d array");
    let data = match counts.as_slice() {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(counts.as_array().iter().copied().collect()),
    };
    (shape, data)
}

/// Anchors for labelling the categories of a ``(height, width, ncat)`` uint32 count grid (a
/// coarse ``points_count_cat`` of the view), most rows first, as a dict of 1D arrays:
/// ``level`` (0, or 1 for a category of ``fine``), ``category``, ``x`` and ``y`` in grid
/// coordinates (cell ``(col, row)`` spans ``col..col+1``; row 0 is the bottom of the y
/// range), ``count`` (rows in the anchor's dense region), ``cells`` and ``previous`` (the row
/// of ``previous`` whose position was kept, or -1).
///
/// Each category's counts are smoothed, cut at ``threshold`` of its peak and split into
/// connected regions; a region with at least ``min_share`` of the category's rows,
/// ``min_count`` rows and a share ``min_purity`` of all rows in its cells gets an anchor at its
/// density peak. With ``fine`` (a count grid of a finer column, same height and width) and
/// ``parents`` (int32, the coarse category of each fine one; see ``label_parents``), a coarse
/// category whose regions cover ``fine_coverage`` of the grid is replaced by its fine ones.
/// ``previous`` is an ``(n, 4)`` float64 array of the last anchors (level, category, x, y) in
/// this grid's coordinates; an anchor keeps such a position while it stays on its region.
#[pyfunction]
#[pyo3(signature = (counts, fine=None, parents=None, *, smooth=1, threshold=0.15, min_share=0.1,
                    min_count=10, min_purity=0.2, fine_coverage=0.2, previous=None))]
#[allow(clippy::too_many_arguments)]
pub fn cluster_label_anchors<'py>(
    py: Python<'py>,
    counts: PyReadonlyArray3<'py, u32>,
    fine: Option<PyReadonlyArray3<'py, u32>>,
    parents: Option<PyReadonlyArray1<'py, i32>>,
    smooth: usize,
    threshold: f64,
    min_share: f64,
    min_count: u64,
    min_purity: f64,
    fine_coverage: f64,
    previous: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = LabelOptions {
        smooth,
        threshold,
        min_share,
        min_count,
        min_purity,
        fine_coverage,
    };
    let ([h, w, k], data) = grid(&counts);
    let coarse = CategoryCounts::new(&data, w, h, k).map_err(value_error)?;
    let prev: Vec<PreviousAnchor> = match &previous {
        None => Vec::new(),
        Some(p) => {
            if p.shape()[1] != 4 {
                return Err(PyValueError::new_err(
                    "previous must have 4 columns: level, category, x, y",
                ));
            }
            p.as_array()
                .rows()
                .into_iter()
                .map(|r| PreviousAnchor {
                    level: r[0] as u8,
                    category: r[1] as u32,
                    x: r[2],
                    y: r[3],
                })
                .collect()
        }
    };
    let anchors = match (&fine, &parents) {
        (None, None) => py.detach(|| core::anchors(coarse, &options, &prev)),
        (Some(fine), Some(parents)) => {
            let ([fh, fw, fk], fdata) = grid(fine);
            let fine = CategoryCounts::new(&fdata, fw, fh, fk).map_err(value_error)?;
            let parents = parents.as_slice()?;
            py.detach(|| core::hierarchical_anchors(coarse, fine, parents, &options, &prev))
        }
        _ => return Err(PyValueError::new_err("fine and parents go together")),
    }
    .map_err(value_error)?;
    let d = PyDict::new(py);
    d.set_item(
        "level",
        PyArray1::from_iter(py, anchors.iter().map(|a| a.level)),
    )?;
    d.set_item(
        "category",
        PyArray1::from_iter(py, anchors.iter().map(|a| a.category)),
    )?;
    d.set_item("x", PyArray1::from_iter(py, anchors.iter().map(|a| a.x)))?;
    d.set_item("y", PyArray1::from_iter(py, anchors.iter().map(|a| a.y)))?;
    d.set_item(
        "count",
        PyArray1::from_iter(py, anchors.iter().map(|a| a.count)),
    )?;
    d.set_item(
        "cells",
        PyArray1::from_iter(py, anchors.iter().map(|a| a.cells)),
    )?;
    d.set_item(
        "previous",
        PyArray1::from_iter(
            py,
            anchors.iter().map(|a| a.previous.map_or(-1, |i| i as i64)),
        ),
    )?;
    Ok(d)
}

/// The coarse category of each of ``nfine`` fine categories, as int32: the coarse code most of
/// its rows have (the lowest on ties), -1 for a fine category without rows. ``coarse`` and
/// ``fine`` are int32 code columns of the same length; codes out of range are skipped.
#[pyfunction]
pub fn label_parents<'py>(
    py: Python<'py>,
    coarse: PyReadonlyArray1<'py, i32>,
    fine: PyReadonlyArray1<'py, i32>,
    ncoarse: usize,
    nfine: usize,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let (c, f) = (coarse.as_slice()?, fine.as_slice()?);
    let p = py
        .detach(|| core::parents(c, f, ncoarse, nfine))
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, p))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cluster_label_anchors, m)?)?;
    m.add_function(wrap_pyfunction!(label_parents, m)?)?;
    Ok(())
}
