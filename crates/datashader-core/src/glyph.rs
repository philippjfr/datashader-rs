//! CPU rasterization into the same cell accumulators as points.

use std::ops::Range;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::layout::{CountU32, Element, Layout, MaxOp, MeanSeparate, MinOp, SumOp, Values};
use crate::selection::Selection;
use crate::{check_len, Canvas, CategoricalGrid, Error, Float, Grid, Options, Reduction};

/// A glyph owns the mapping from input rows to pixels, not the reduction.
/// A scanline fill can emit consecutive cells for one row; a path can emit
/// the same cell several times as it crosses itself.
pub trait Glyph: Sync {
    /// Number of rows in the value or category column.
    fn rows(&self) -> usize;

    /// Work estimate for sizing parallel chunks, e.g. the number of vertices.
    fn work(&self) -> usize;

    /// Number of units of work that `draw` takes ranges of. The input rows by default; a
    /// glyph whose rows do not split into independent pieces (tracks, whose segments run
    /// between rows in any order) draws whole groups instead.
    fn units(&self) -> usize {
        self.rows()
    }

    /// Call `emit(row, row_major_cell)` in draw order for the requested units (input rows
    /// unless [`units`](Self::units) says otherwise).
    fn draw(&self, canvas: &Canvas, units: Range<usize>, emit: impl FnMut(usize, usize));
}

fn grids<L: Layout>(
    glyph: &impl Glyph,
    canvas: &Canvas,
    cells: usize,
    parallel: bool,
    add: impl Fn(&mut L, usize, usize) + Sync,
) -> Vec<L::Out> {
    let rows = glyph.units();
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
    if let Some(v) = values {
        check_len("values", v.len(), glyph.rows())?;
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
    let parallel = options.parallel;
    let data = match reduction {
        Reduction::Count => run::<CountU32, _>(glyph, canvas, parallel, values, selection),
        Reduction::Sum => run::<Values<SumOp>, _>(glyph, canvas, parallel, values, selection),
        Reduction::Min => run::<Values<MinOp>, _>(glyph, canvas, parallel, values, selection),
        Reduction::Max => run::<Values<MaxOp>, _>(glyph, canvas, parallel, values, selection),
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
