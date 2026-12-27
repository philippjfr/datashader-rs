//! CPU rasterization into the same cell accumulators as points.

use std::ops::Range;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::layout::{CountU32, Element, Layout, MeanSeparate, Op, Values};
use crate::selection::Selection;
use crate::{check_len, Canvas, CategoricalGrid, Error, Float, Grid, Options, Reduction};

/// A glyph owns the mapping from input rows to pixels, not the reduction.
/// A scanline fill can emit consecutive cells for one row; a path can emit
/// the same cell several times as it crosses itself.
pub trait Glyph: Sync {
    /// Number of rows in the value or category column.
    fn rows(&self) -> usize;

    /// Upper bound on contributions to any single cell. Also used to size chunks.
    fn work(&self) -> usize;

    /// Call `emit(row, row_major_cell)` in draw order for the requested input rows.
    fn draw(&self, canvas: &Canvas, rows: Range<usize>, emit: impl FnMut(usize, usize));
}

fn grids<L: Layout>(
    glyph: &impl Glyph,
    canvas: &Canvas,
    cells: usize,
    parallel: bool,
    add: impl Fn(&mut L, usize, usize) + Sync,
) -> Vec<L::Out> {
    let rows = glyph.rows();
    let accumulate = |range| {
        let mut grid = L::new(cells);
        glyph.draw(canvas, range, |row, cell| add(&mut grid, row, cell));
        grid
    };
    #[cfg(feature = "parallel")]
    if parallel {
        let n = crate::kernels::grid_count(glyph.work(), cells).min(rows);
        if n > 1 {
            let size = rows.div_ceil(n);
            let grids = (0..rows)
                .into_par_iter()
                .step_by(size)
                .map(|start| accumulate(start..(start + size).min(rows)))
                .collect();
            return L::finish(grids, cells, true);
        }
    }
    let _ = parallel;
    L::finish(vec![accumulate(0..rows)], cells, false)
}

// The CPU reference restarts a NaN sum at the next value and keeps the
// first of two equal zeros. The point/GPU ops intentionally do neither.
struct CpuSum;
impl Op for CpuSum {
    fn apply(acc: f64, v: f64) -> f64 {
        if acc.is_nan() {
            v
        } else {
            acc + v
        }
    }
}

struct Extremum<const MIN: bool>;
impl<const MIN: bool> Op for Extremum<MIN> {
    fn apply(acc: f64, v: f64) -> f64 {
        if acc.is_nan() || (if MIN { v < acc } else { v > acc }) {
            v
        } else {
            acc
        }
    }
}

// Only regroup sums if every partial sum is exact in f64. In units of the
// smallest significant bit in the column, even work copies of the largest
// value must fit in the significand. Otherwise preserve datashader's order.
fn exact_sums<T: Float>(values: &[T], work: usize) -> bool {
    let growth = (usize::BITS - work.saturating_sub(1).leading_zeros()) as i32;
    let mut low = i32::MAX;
    let mut high = i32::MIN;
    for &value in values {
        let v = value.to_f64();
        if v == 0.0 || v.is_nan() {
            continue;
        }
        if !v.is_normal() {
            return false;
        }
        let bits = v.abs().to_bits();
        let exponent = (bits >> 52) as i32;
        high = high.max(exponent);
        low = low.min(exponent - 52 + bits.trailing_zeros().min(52) as i32);
        if high - low + growth >= 53 || high + growth >= 2047 {
            return false;
        }
    }
    true
}

/// Reduce a glyph into a scalar grid. Selection and values refer to input
/// rows, not individual pixels. Glyphs use grids regardless of point strategy.
pub fn aggregate<T: Float>(
    glyph: &impl Glyph,
    reduction: Reduction,
    values: Option<&[T]>,
    canvas: &Canvas,
    options: &Options,
    selection: Option<&Selection>,
) -> Result<Grid, Error> {
    if let Some(s) = selection {
        check_len("selection", s.len(), glyph.rows())?;
    }
    let mut parallel = options.parallel && cfg!(feature = "parallel");
    if let Some(v) = values {
        check_len("values", v.len(), glyph.rows())?;
        if parallel {
            parallel = match reduction {
                Reduction::Sum | Reduction::Mean => exact_sums(v, glyph.work()),
                // A row split can interleave the columns of a multi-path.
                Reduction::Min | Reduction::Max => !v
                    .iter()
                    .any(|a| a.to_f64().to_bits() == (-0.0f64).to_bits()),
                Reduction::Count => true,
            };
        }
    } else if reduction.needs_values() {
        return Err(Error::MissingValues(reduction));
    }
    fn run<L: Layout, T: Float>(
        glyph: &impl Glyph,
        canvas: &Canvas,
        parallel: bool,
        values: Option<&[T]>,
        selection: Option<&Selection>,
    ) -> crate::Output {
        let out = grids::<L>(
            glyph,
            canvas,
            canvas.cells(),
            parallel,
            |grid, row, cell| {
                if selection.is_some_and(|s| !s.get(row)) {
                    return;
                }
                let v = values.map_or(0.0, |v| v[row].to_f64());
                if !v.is_nan() {
                    grid.add(cell, v);
                }
            },
        );
        L::Out::wrap(out)
    }
    let data = match reduction {
        Reduction::Count => run::<CountU32, _>(glyph, canvas, parallel, values, selection),
        Reduction::Sum => run::<Values<CpuSum>, _>(glyph, canvas, parallel, values, selection),
        Reduction::Min => {
            run::<Values<Extremum<true>>, _>(glyph, canvas, parallel, values, selection)
        }
        Reduction::Max => {
            run::<Values<Extremum<false>>, _>(glyph, canvas, parallel, values, selection)
        }
        Reduction::Mean => run::<MeanSeparate, _>(glyph, canvas, parallel, values, selection),
    };
    Ok(Grid {
        data,
        height: canvas.height(),
        width: canvas.width(),
    })
}

/// Count contributions by category. As for points, skip codes outside `0..ncat`.
pub fn count_cat(
    glyph: &impl Glyph,
    codes: &[i32],
    ncat: usize,
    canvas: &Canvas,
    options: &Options,
    selection: Option<&Selection>,
) -> Result<CategoricalGrid, Error> {
    check_len("codes", codes.len(), glyph.rows())?;
    if let Some(s) = selection {
        check_len("selection", s.len(), glyph.rows())?;
    }
    let cells = canvas
        .cells()
        .checked_mul(ncat)
        .ok_or_else(|| Error::Invalid("category grid too large".into()))?;
    let data = grids::<CountU32>(glyph, canvas, cells, options.parallel, |grid, row, cell| {
        let k = codes[row] as usize;
        if k < ncat && selection.is_none_or(|s| s.get(row)) {
            grid.add(cell * ncat + k, 0.0);
        }
    });
    Ok(CategoricalGrid {
        data,
        height: canvas.height(),
        width: canvas.width(),
        ncat,
    })
}
