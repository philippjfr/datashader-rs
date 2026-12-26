//! Statistics over the selected rows: column summaries, category counts, histograms and
//! per-pixel aggregates, so that linked views and the agent read the same numbers as the
//! picture.
//!
//! Except for the full-column histogram, every function walks the selection's words, skipping empty words and running a tight loop
//! over full ones, so the cost follows the selected rows rather than the dataset for sparse
//! selections. Rows are visited in ascending order; serial results are exactly those of the
//! same computation over the selected rows gathered into new columns.

#[cfg(feature = "parallel")]
use std::ops::Range;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::{tail_mask, Column, Selection};
use crate::layout::{CountU32, Element, Layout, MaxOp, MeanSeparate, MinOp, SumOp, Values};
use crate::{Axis, Canvas, CategoricalGrid, Error, Float, Grid, Options, Reduction};

/// Words per rayon task for the column reductions (262144 rows).
#[cfg(feature = "parallel")]
const BLOCK_WORDS: usize = 4096;

/// Upper bound on the bytes of the per-thread grids of a parallel per-pixel aggregate, and of
/// the per-thread counts of a parallel histogram or category count; past it fewer threads
/// accumulate.
#[cfg(feature = "parallel")]
const GRID_BUDGET: usize = 256 << 20;

/// Calls `f(i)` for every selected row whose word index is in `words`, ascending. The last
/// word of the selection is masked to its valid bits, so every `i` is below `sel.len()`.
#[inline(always)]
fn for_each_row(sel: &Selection, words: std::ops::Range<usize>, mut f: impl FnMut(usize)) {
    let all = sel.words();
    let last = all.len().wrapping_sub(1);
    let tail = tail_mask(sel.len());
    for k in words {
        let w = if k == last { all[k] & tail } else { all[k] };
        let base = k * 64;
        if w == !0 {
            for i in base..base + 64 {
                f(i);
            }
        } else {
            let mut w = w;
            while w != 0 {
                f(base + w.trailing_zeros() as usize);
                w &= w - 1;
            }
        }
    }
}

/// Folds the selected rows into one accumulator per block of words and combines them, on the
/// rayon pool when `parallel` and the accumulators of all threads (about two each while
/// reducing) fit in [`GRID_BUDGET`]; `acc_bytes` is the size of one.
fn fold_rows<A: Send>(
    sel: &Selection,
    parallel: bool,
    acc_bytes: usize,
    new: impl Fn() -> A + Send + Sync,
    row: impl Fn(&mut A, usize) + Send + Sync,
    merge: impl Fn(A, A) -> A + Send + Sync,
) -> A {
    let n = sel.words().len();
    #[cfg(feature = "parallel")]
    if parallel
        && n > BLOCK_WORDS
        && acc_bytes.saturating_mul(2 * crate::kernels::threads()) <= GRID_BUDGET
    {
        return (0..n.div_ceil(BLOCK_WORDS))
            .into_par_iter()
            .map(|b| {
                let mut acc = new();
                let words = b * BLOCK_WORDS..((b + 1) * BLOCK_WORDS).min(n);
                for_each_row(sel, words, |i| row(&mut acc, i));
                acc
            })
            .reduce(&new, &merge);
    }
    let _ = (parallel, acc_bytes, &merge);
    let mut acc = new();
    for_each_row(sel, 0..n, |i| row(&mut acc, i));
    acc
}

/// Folds the selected rows into one accumulator per block of words and combines them, on the
/// rayon pool when `parallel` and the accumulators of all threads (about two each while
/// reducing) fit in [`GRID_BUDGET`]; `acc_bytes` is the size of one. Propagates allocation
/// errors from `new` without aborting.
fn try_fold_rows<A: Send>(
    sel: &Selection,
    parallel: bool,
    acc_bytes: usize,
    new: impl Fn() -> Result<A, Error> + Send + Sync,
    row: impl Fn(&mut A, usize) + Send + Sync,
    merge: impl Fn(A, A) -> A + Send + Sync,
) -> Result<A, Error> {
    let n = sel.words().len();
    #[cfg(feature = "parallel")]
    if parallel
        && n > BLOCK_WORDS
        && acc_bytes.saturating_mul(2 * crate::kernels::threads()) <= GRID_BUDGET
    {
        let out = (0..n.div_ceil(BLOCK_WORDS))
            .into_par_iter()
            .map(|b| {
                let mut acc = new()?;
                let words = b * BLOCK_WORDS..((b + 1) * BLOCK_WORDS).min(n);
                for_each_row(sel, words, |i| row(&mut acc, i));
                Ok(Some(acc))
            })
            .try_reduce(
                || None,
                |a, b| match (a, b) {
                    (Some(a), Some(b)) => Ok(Some(merge(a, b))),
                    (a, None) => Ok(a),
                    (None, b) => Ok(b),
                },
            )?;
        return match out {
            Some(acc) => Ok(acc),
            None => new(),
        };
    }
    let _ = (parallel, acc_bytes, &merge);
    let mut acc = new()?;
    for_each_row(sel, 0..n, |i| row(&mut acc, i));
    Ok(acc)
}

fn try_zeroed_u64(len: usize, what: &str) -> Result<Vec<u64>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| Error::Invalid(format!("could not allocate {len} {what}")))?;
    v.resize(len, 0);
    Ok(v)
}

fn check_rows(name: &'static str, len: usize, sel: &Selection) -> Result<(), Error> {
    crate::check_len(name, len, sel.len())
}

/// Summary of the selected values of one column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColumnStats {
    /// Selected rows with a non-NaN value.
    pub count: u64,
    /// Selected rows whose value is NaN (always 0 for integer columns).
    pub nan_count: u64,
    /// Sum of the non-NaN values in `f64`, 0 when there are none.
    pub sum: f64,
    /// Smallest non-NaN value, NaN when there are none.
    pub min: f64,
    /// Largest non-NaN value, NaN when there are none.
    pub max: f64,
}

impl ColumnStats {
    const EMPTY: Self = Self {
        count: 0,
        nan_count: 0,
        sum: 0.0,
        min: f64::NAN,
        max: f64::NAN,
    };

    /// `sum / count`, NaN when no selected value is non-NaN.
    pub fn mean(&self) -> f64 {
        if self.count > 0 {
            self.sum / self.count as f64
        } else {
            f64::NAN
        }
    }

    #[inline(always)]
    fn add(&mut self, v: f64) {
        if v.is_nan() {
            self.nan_count += 1;
            return;
        }
        self.count += 1;
        self.sum += v;
        // f64::min and f64::max ignore a NaN operand, so the first value replaces the NaN
        // start.
        self.min = self.min.min(v);
        self.max = self.max.max(v);
    }

    fn merge(mut self, other: Self) -> Self {
        self.sum += other.sum;
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
        self.count += other.count;
        self.nan_count += other.nan_count;
        self
    }
}

/// Count, sum, mean, min and max of `values` over the selected rows, NaN skipped. Values are
/// converted to `f64`, so integers past 2^53 round.
///
/// Fails if `values` and the selection differ in length.
pub fn column_stats<T: Column>(
    values: &[T],
    selection: &Selection,
    parallel: bool,
) -> Result<ColumnStats, Error> {
    check_rows("values", values.len(), selection)?;
    Ok(fold_rows(
        selection,
        parallel,
        std::mem::size_of::<ColumnStats>(),
        || ColumnStats::EMPTY,
        |s, i| s.add(values[i].to_f64()),
        ColumnStats::merge,
    ))
}

/// The number of selected rows per category: entry `k` counts the selected rows whose code is
/// `k`. Codes outside `0..ncat` (pandas uses -1 for missing) are not counted.
///
/// Fails if `codes` and the selection differ in length or the counter buffer cannot be allocated.
pub fn category_counts<C: Column>(
    codes: &[C],
    ncat: usize,
    selection: &Selection,
    parallel: bool,
) -> Result<Vec<u64>, Error> {
    check_rows("codes", codes.len(), selection)?;
    let ncat_i = ncat as i128;
    try_fold_rows(
        selection,
        parallel,
        ncat.saturating_mul(8),
        || try_zeroed_u64(ncat, "category counters"),
        |counts, i| {
            let c = if C::INTEGER {
                codes[i].to_i128()
            } else {
                let v = codes[i].to_f64();
                if v.fract() != 0.0 {
                    return;
                }
                v.clamp(-1.0, ncat as f64) as i128
            };
            if (0..ncat_i).contains(&c) {
                counts[c as usize] += 1;
            }
        },
        |mut a, b| {
            a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
            a
        },
    )
}

struct Selected<'a, T> {
    values: &'a [T],
    selection: &'a Selection,
    parallel: bool,
}

impl<T: Column> crate::quantile::Source for Selected<'_, T> {
    fn fold<A: Send>(
        &self,
        acc_bytes: usize,
        new: impl Fn() -> A + Send + Sync,
        add: impl Fn(&mut A, f64) + Send + Sync,
        merge: impl Fn(A, A) -> A + Send + Sync,
    ) -> A {
        let values = self.values;
        fold_rows(
            self.selection,
            self.parallel,
            acc_bytes,
            new,
            |a, i| {
                let v = values[i].to_f64();
                if !v.is_nan() {
                    add(a, v);
                }
            },
            merge,
        )
    }
}

/// The quantiles `qs` (each in `[0, 1]`) of the selected non-NaN values of a column, as
/// `numpy.nanquantile(values[mask], qs)` computes them for float64 data (integers are
/// converted to `f64`). NaN for every quantile when no selected value is non-NaN. Exact,
/// without sorting or copying the column: a few passes over the selected rows.
///
/// Fails if the lengths differ or a quantile is outside `[0, 1]`.
pub fn quantiles<T: Column>(
    values: &[T],
    selection: &Selection,
    qs: &[f64],
    parallel: bool,
) -> Result<Vec<f64>, Error> {
    check_rows("values", values.len(), selection)?;
    crate::quantile::quantiles(
        &Selected {
            values,
            selection,
            parallel,
        },
        qs,
    )
}

/// A robust colour span for [`ShadeOptions::span`](crate::shade::ShadeOptions::span) from
/// the points rather than the cells: the `lo` and `hi` percentiles (0 to 100) of the selected
/// values of a column. With a full selection it clips the outliers of the whole column; with
/// the current selection the colormap stretches over the selected population, so an
/// expression map stays readable inside it. Valid for aggregates in the column's units
/// (mean, min, max), not for count or sum. `None` when no selected value is non-NaN or a
/// percentile is infinite.
pub fn percentile_span<T: Column>(
    values: &[T],
    selection: &Selection,
    percentiles: (f64, f64),
    parallel: bool,
) -> Result<Option<(f64, f64)>, Error> {
    let qs = crate::shade::percentile_quantiles(percentiles)?;
    Ok(crate::shade::finite_span(&quantiles(
        values, selection, &qs, parallel,
    )?))
}

/// `bins` equal-width bins over `lo..=hi`: the bin of each value matches
/// `numpy.histogram(values, bins, range=(lo, hi))` for float64 data, including values on an
/// edge.
struct Bins {
    lo: f64,
    hi: f64,
    norm: f64,
    edges: Vec<f64>,
}

impl Bins {
    fn new(bins: usize, lo: f64, hi: f64) -> Result<Self, Error> {
        if bins == 0 {
            return Err(Error::NoBins);
        }
        if !(lo.is_finite() && hi.is_finite() && lo < hi) {
            return Err(Error::InvalidRange { lo, hi });
        }
        // numpy.linspace: k * step + lo, with the last edge set to hi.
        let step = (hi - lo) / bins as f64;
        let edge_count = bins
            .checked_add(1)
            .ok_or_else(|| Error::Invalid(format!("could not allocate {bins} histogram bins")))?;
        let mut edges = Vec::new();
        edges
            .try_reserve_exact(edge_count)
            .map_err(|_| Error::Invalid(format!("could not allocate {bins} histogram bins")))?;
        for k in 0..=bins {
            edges.push(k as f64 * step + lo);
        }
        edges[bins] = hi;
        Ok(Self {
            lo,
            hi,
            norm: bins as f64 / (hi - lo),
            edges,
        })
    }

    #[inline(always)]
    fn bin(&self, v: f64) -> Option<usize> {
        if !(self.lo <= v && v <= self.hi) {
            return None;
        }
        let n = self.edges.len() - 1;
        let mut k = (((v - self.lo) * self.norm) as usize).min(n - 1);
        // numpy's correction for rounding near an edge.
        if v < self.edges[k] {
            k = k.saturating_sub(1);
        } else if k + 1 < n && v >= self.edges[k + 1] {
            k += 1;
        }
        Some(k)
    }
}

/// Counts the selected values of a column in `bins` equal-width bins over `range`, like
/// `numpy.histogram(values[mask], bins, range)`: the last bin includes `range.1`, and NaN
/// and values outside the range are not counted. Values compare as `f64`.
///
/// Fails if the lengths differ, `bins` is 0, the range is not finite with `lo < hi`, or the
/// bin buffers cannot be allocated.
pub fn histogram<T: Column>(
    values: &[T],
    selection: &Selection,
    bins: usize,
    range: (f64, f64),
    parallel: bool,
) -> Result<Vec<u64>, Error> {
    check_rows("values", values.len(), selection)?;
    let b = Bins::new(bins, range.0, range.1)?;
    try_fold_rows(
        selection,
        parallel,
        bins.saturating_mul(8),
        || try_zeroed_u64(bins, "histogram bins"),
        |counts, i| {
            if let Some(k) = b.bin(values[i].to_f64()) {
                counts[k] += 1;
            }
        },
        |mut a, b| {
            a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
            a
        },
    )
}

/// Bin-major counts and optional sums. Divide sums by counts for the per-bin means.
#[derive(Debug, PartialEq)]
pub struct Histogram {
    pub counts: Vec<u32>,
    pub sums: Option<Vec<f64>>,
}

/// Bin a resident column without constructing a selection. As in [histogram],
/// only the last bin includes its right edge. Skip missing weights and invalid
/// category codes. Categories vary fastest within a bin.
pub fn histogram_bins<T: Column>(
    values: &[T],
    bins: usize,
    range: (f64, f64),
    categories: Option<(&[i32], usize)>,
    weights: Option<&[f64]>,
    parallel: bool,
) -> Result<Histogram, Error> {
    let ncat = if let Some((codes, n)) = categories {
        crate::check_len("categories", codes.len(), values.len())?;
        n
    } else {
        1
    };
    if let Some(w) = weights {
        crate::check_len("weights", w.len(), values.len())?;
    }
    let cells = bins.saturating_mul(ncat);
    if values.len() > u32::MAX as usize || ncat == 0 || cells > (1 << 24) {
        return Err(Error::Invalid(
            "histogram needs <= 2^32-1 rows, positive categories and <= 2^24 cells".into(),
        ));
    }
    let axis = Bins::new(bins, range.0, range.1)?;
    let scan = |start: usize, rows: &[T]| {
        let mut counts = vec![0u32; cells];
        let mut sums = weights.map(|_| vec![0.; cells]);
        for (i, &v) in rows.iter().enumerate() {
            let Some(bin) = axis.bin(v.to_f64()) else {
                continue;
            };
            let cat = categories.map_or(0, |(c, _)| c[start + i] as usize);
            if cat >= ncat {
                continue;
            }
            let k = bin * ncat + cat;
            if let (Some(w), Some(s)) = (weights, &mut sums) {
                let weight = w[start + i];
                if !weight.is_finite() {
                    continue;
                }
                s[k] += weight;
            }
            counts[k] += 1;
        }
        Histogram { counts, sums }
    };
    #[cfg(feature = "parallel")]
    if parallel
        && values.len() > BLOCK_WORDS * 64
        && cells.saturating_mul(24 * crate::kernels::threads()) <= GRID_BUDGET
    {
        let chunk = (BLOCK_WORDS * 64).max(cells);
        return Ok(values
            .par_chunks(chunk)
            .enumerate()
            .map(|(i, rows)| scan(i * chunk, rows))
            .reduce_with(|mut a, b| {
                a.counts.iter_mut().zip(b.counts).for_each(|(a, b)| *a += b);
                if let (Some(x), Some(y)) = (&mut a.sums, b.sums) {
                    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
                }
                a
            })
            .unwrap());
    }
    let _ = parallel;
    Ok(scan(0, values))
}

/// Ranges of whole words, one per accumulating thread. Each extra thread costs a grid to
/// clear and merge, so a thread is only added for at least as many selected rows as the grid
/// has cells (and [`MIN_CHUNK`](crate::kernels::MIN_CHUNK)), and only while the grids fit in
/// [`GRID_BUDGET`].
#[cfg(feature = "parallel")]
fn word_chunks(sel: &Selection, grid_cells: usize, cell_bytes: usize) -> Vec<Range<usize>> {
    let nwords = sel.words().len();
    let by_rows = sel.count() / grid_cells.max(crate::kernels::MIN_CHUNK);
    let by_memory = GRID_BUDGET / grid_cells.saturating_mul(cell_bytes).max(1);
    let n = crate::kernels::threads().min(by_rows).min(by_memory).max(1);
    let size = nwords.div_ceil(n).max(1);
    // At least one range, empty for an empty selection, so the caller still builds a grid.
    (0..nwords.max(1))
        .step_by(size)
        .map(|s| s..(s + size).min(nwords))
        .collect()
}

/// Accumulates the selected rows of `words` that land on the canvas into `L`.
fn accumulate<L: Layout, T: Float>(
    (xs, ys, vs): (&[T], &[T], Option<&[T]>),
    sel: &Selection,
    words: std::ops::Range<usize>,
    (ax, ay): (&Axis, &Axis),
) -> L {
    let mut g = L::new(ax.n * ay.n);
    let cell = |i: usize| match (ax.pixel(xs[i].to_f64()), ay.pixel(ys[i].to_f64())) {
        (Some(px), Some(py)) => Some(py * ax.n + px),
        _ => None,
    };
    match vs {
        None => for_each_row(sel, words, |i| {
            if let Some(c) = cell(i) {
                g.add(c, 0.0);
            }
        }),
        Some(vs) => for_each_row(sel, words, |i| {
            if let Some(c) = cell(i) {
                let v = vs[i].to_f64();
                if !v.is_nan() {
                    g.add(c, v);
                }
            }
        }),
    }
    g
}

fn grid_selected<L: Layout, T: Float>(
    data: (&[T], &[T], Option<&[T]>),
    sel: &Selection,
    axes: (&Axis, &Axis),
    parallel: bool,
) -> crate::Output {
    let cells = axes.0.n * axes.1.n;
    let nwords = sel.words().len();
    #[cfg(feature = "parallel")]
    let grids: Vec<L> = if parallel {
        word_chunks(sel, cells, L::CELL_BYTES)
            .into_par_iter()
            .map(|w| accumulate(data, sel, w, axes))
            .collect()
    } else {
        vec![accumulate(data, sel, 0..nwords, axes)]
    };
    #[cfg(not(feature = "parallel"))]
    let grids: Vec<L> = vec![accumulate(data, sel, 0..nwords, axes)];
    <L::Out as Element>::wrap(L::finish(grids, cells, parallel))
}

/// [`aggregate`](crate::aggregate) over the selected rows only: the same grid as aggregating
/// columns that hold just those rows. Serial results match that exactly; parallel sums and
/// means match up to summation order. [`Options::strategy`] is ignored: each thread
/// accumulates into its own grid, with fewer threads when the grids would pass 256 MB.
///
/// Fails if a slice and the selection differ in length or values are missing.
pub fn aggregate_selected<T: Float>(
    reduction: Reduction,
    x: &[T],
    y: &[T],
    values: Option<&[T]>,
    selection: &Selection,
    canvas: &Canvas,
    options: &Options,
) -> Result<Grid, Error> {
    check_rows("x", x.len(), selection)?;
    check_rows("y", y.len(), selection)?;
    match values {
        Some(v) => check_rows("values", v.len(), selection)?,
        None if reduction.needs_values() => return Err(Error::MissingValues(reduction)),
        None => {}
    }
    let parallel = options.parallel && cfg!(feature = "parallel");
    let data = (x, y, values);
    let axes = (canvas.x(), canvas.y());
    let out = match reduction {
        Reduction::Count => grid_selected::<CountU32, T>(data, selection, axes, parallel),
        Reduction::Sum => grid_selected::<Values<SumOp>, T>(data, selection, axes, parallel),
        Reduction::Min => grid_selected::<Values<MinOp>, T>(data, selection, axes, parallel),
        Reduction::Max => grid_selected::<Values<MaxOp>, T>(data, selection, axes, parallel),
        Reduction::Mean => grid_selected::<MeanSeparate, T>(data, selection, axes, parallel),
    };
    Ok(Grid {
        data: out,
        height: canvas.height(),
        width: canvas.width(),
    })
}

fn accumulate_cat<T: Float>(
    (xs, ys, codes): (&[T], &[T], &[i32]),
    ncat: usize,
    sel: &Selection,
    words: std::ops::Range<usize>,
    (ax, ay): (&Axis, &Axis),
) -> Vec<u32> {
    let mut counts = vec![0u32; ax.n * ay.n * ncat];
    for_each_row(sel, words, |i| {
        if let (Some(px), Some(py)) = (ax.pixel(xs[i].to_f64()), ay.pixel(ys[i].to_f64())) {
            if let Ok(k) = usize::try_from(codes[i]) {
                if k < ncat {
                    counts[(py * ax.n + px) * ncat + k] += 1;
                }
            }
        }
    });
    counts
}

/// [`count_cat`](crate::count_cat) over the selected rows only. Fails if a slice and the
/// selection differ in length.
pub fn count_cat_selected<T: Float>(
    x: &[T],
    y: &[T],
    codes: &[i32],
    ncat: usize,
    selection: &Selection,
    canvas: &Canvas,
    options: &Options,
) -> Result<CategoricalGrid, Error> {
    check_rows("x", x.len(), selection)?;
    check_rows("y", y.len(), selection)?;
    check_rows("codes", codes.len(), selection)?;
    let data = (x, y, codes);
    let axes = (canvas.x(), canvas.y());
    let nwords = selection.words().len();
    #[cfg(feature = "parallel")]
    let counts = if options.parallel {
        // Scaled by pixels rather than pixels * ncat: adding up counts is cheap next to
        // the scattered writes of the points.
        word_chunks(selection, canvas.cells(), ncat * 4)
            .into_par_iter()
            .map(|w| accumulate_cat(data, ncat, selection, w, axes))
            .reduce_with(|mut a, b| {
                a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                a
            })
            .unwrap_or_else(|| vec![0; canvas.cells() * ncat])
    } else {
        accumulate_cat(data, ncat, selection, 0..nwords, axes)
    };
    #[cfg(not(feature = "parallel"))]
    let counts = {
        let _ = options;
        accumulate_cat(data, ncat, selection, 0..nwords, axes)
    };
    Ok(CategoricalGrid {
        data: counts,
        height: canvas.height(),
        width: canvas.width(),
        ncat,
    })
}

/// [`color_sum`](crate::color_sum::color_sum) over the selected rows only. Fails if a slice
/// and the selection differ in length or `colors` has fewer than `ncat` entries.
#[allow(clippy::too_many_arguments)]
pub fn color_sum_selected<T: Float>(
    x: &[T],
    y: &[T],
    codes: &[i32],
    ncat: usize,
    colors: &[crate::shade::Rgb],
    selection: &Selection,
    canvas: &Canvas,
    options: &Options,
) -> Result<crate::color_sum::ColorSumGrid, Error> {
    #[cfg(feature = "parallel")]
    use crate::color_sum::COLOR_SUM_PLANES;
    use crate::color_sum::{Accumulator, ColorSumGrid};
    check_rows("x", x.len(), selection)?;
    check_rows("y", y.len(), selection)?;
    check_rows("codes", codes.len(), selection)?;
    if colors.len() < ncat {
        return Err(Error::Invalid(format!(
            "Insufficient colors provided ({}) for the categorical fields available ({ncat})",
            colors.len()
        )));
    }
    let (ax, ay) = (canvas.x(), canvas.y());
    let cells = canvas.cells();
    let nwords = selection.words().len();
    let run = |words: std::ops::Range<usize>| {
        let mut acc = Accumulator::new(cells, colors, ncat);
        for_each_row(selection, words, |i| {
            if let (Some(px), Some(py)) = (ax.pixel(x[i].to_f64()), ay.pixel(y[i].to_f64())) {
                acc.add(py * ax.n + px, codes[i]);
            }
        });
        acc
    };
    #[cfg(feature = "parallel")]
    let acc = if options.parallel {
        word_chunks(selection, cells, COLOR_SUM_PLANES * 4)
            .into_par_iter()
            .map(run)
            .reduce_with(Accumulator::merge)
            .unwrap_or_else(|| Accumulator::new(cells, colors, ncat))
    } else {
        run(0..nwords)
    };
    #[cfg(not(feature = "parallel"))]
    let acc = {
        let _ = options;
        run(0..nwords)
    };
    Ok(ColorSumGrid {
        data: acc.out,
        height: canvas.height(),
        width: canvas.width(),
    })
}

/// Counts every row by whether it is selected: a [`count_cat`](crate::count_cat) with two
/// categories, `[unselected, selected]` per pixel, so a view can draw the selection over a
/// dimmed base from one aggregate. Fails if a slice and the selection differ in length.
pub fn count_split<T: Float>(
    x: &[T],
    y: &[T],
    selection: &Selection,
    canvas: &Canvas,
    options: &Options,
) -> Result<CategoricalGrid, Error> {
    check_rows("x", x.len(), selection)?;
    check_rows("y", y.len(), selection)?;
    let codes: Vec<i32> = (0..selection.len())
        .map(|i| selection.get(i) as i32)
        .collect();
    crate::count_cat(x, y, &codes, 2, canvas, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_and_percentile_span_over_a_selection() {
        let n = 200_000usize;
        let v: Vec<f32> = (0..n)
            .map(|i| {
                if i % 1000 == 0 {
                    f32::NAN
                } else {
                    ((i * 7919) % n) as f32
                }
            })
            .collect();
        let flags: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
        let sel = Selection::from_bools(&flags);
        let mut picked: Vec<f64> = v
            .iter()
            .zip(&flags)
            .filter(|(x, &f)| f && !x.is_nan())
            .map(|(x, _)| *x as f64)
            .collect();
        picked.sort_unstable_by(f64::total_cmp);
        let at = |q: f64| {
            let last = (picked.len() - 1) as f64;
            let virt = last * q;
            let p = virt.floor() as usize;
            let t = virt - p as f64;
            let (a, b) = (picked[p], picked[(p + 1).min(picked.len() - 1)]);
            let d = b - a;
            if t >= 0.5 {
                b - d * (1.0 - t)
            } else {
                a + d * t
            }
        };
        for parallel in [false, true] {
            let q = quantiles(&v, &sel, &[0.01, 0.5, 0.99], parallel).unwrap();
            assert_eq!(q, vec![at(0.01), at(0.5), at(0.99)]);
            let span = percentile_span(&v, &sel, (1.0, 99.0), parallel).unwrap();
            assert_eq!(span, Some((at(0.01), at(0.99))));
        }
        let ints: Vec<i32> = (0..10).collect();
        let q = quantiles(&ints, &Selection::full(10), &[0.25], false).unwrap();
        assert_eq!(q, vec![2.25]);
        assert_eq!(
            percentile_span(
                &v,
                &Selection::from_indices(n, &[0]).unwrap(),
                (1.0, 99.0),
                false
            ),
            Ok(None)
        );
        assert!(percentile_span(&v, &sel, (99.0, 1.0), false).is_err());
        assert!(quantiles(&v[..10], &sel, &[0.5], false).is_err());
    }

    #[test]
    fn full_histogram() {
        let x = [-1., 0., 0.5, 1., 1.1, f64::NAN, 0.2, 0.2];
        let c = [0, 0, 1, 0, 1, 0, -1, 0];
        let w = [1., 2., 3., 4., 5., 6., 7., f64::NAN];
        let h = histogram_bins(&x, 2, (0., 1.), Some((&c, 2)), Some(&w), true).unwrap();
        assert_eq!(h.counts, [1, 0, 1, 1]);
        assert_eq!(h.sums.unwrap(), [2., 0., 4., 3.]);
        for (xs, want) in [
            (&x[..], [3, 2]),
            (&x[3..4], [0, 1]),
            (&x[0..1], [0, 0]),
            (&x[0..0], [0, 0]),
        ] {
            assert_eq!(
                histogram_bins(xs, 2, (0., 1.), None, None, false)
                    .unwrap()
                    .counts,
                want
            );
        }
        assert!(histogram_bins(&x, 2, (0., 0.), None, None, true).is_err());
    }

    #[test]
    fn bins_match_numpy_edges() {
        let b = Bins::new(10, 0.0, 1.0).unwrap();
        assert_eq!(b.bin(0.0), Some(0));
        assert_eq!(b.bin(1.0), Some(9));
        // The edges 3 * 0.1 and 7 * 0.1 round above 0.3 and 0.7, as in numpy.
        assert_eq!(b.bin(0.3), Some(2));
        assert_eq!(b.bin(0.7), Some(6));
        assert_eq!(b.bin(-0.0), Some(0));
        assert_eq!(b.bin(1.0000001), None);
        assert_eq!(b.bin(f64::NAN), None);
        for k in 0..10 {
            assert_eq!(b.bin(b.edges[k]), Some(k), "edge {k}");
        }
        assert!(Bins::new(0, 0.0, 1.0).is_err());
        assert!(Bins::new(3, 1.0, 1.0).is_err());
        assert!(Bins::new(3, 0.0, f64::INFINITY).is_err());
    }

    #[test]
    fn huge_bins_and_ncat_are_rejected_without_aborting() {
        let sel = Selection::full(1);
        for huge in [usize::MAX, usize::MAX / 8] {
            assert!(histogram(&[0.0f64], &sel, huge, (0.0, 1.0), false).is_err());
            assert!(category_counts(&[0i32], huge, &sel, false).is_err());
        }
    }
}
