//! The predominance and entropy summaries of [`mixing::summary`](crate::mixing::summary)
//! built from the points without the `(height, width, ncat)` count cube.
//!
//! The rows are ordered by category once ([`CategoryOrder`], a counting sort). The summary is
//! then built one category at a time: the points of category `k` are counted into a single
//! scratch plane, and every pixel they touched folds its count into running planes (the
//! total, the largest count and its category for predominance; the entropy sum for entropy)
//! and clears its scratch cell. Categories are folded in order, so ties go to the first
//! category and the entropy adds its terms in the order [`Mixing::Entropy`] does: the result
//! is the same, word for word, as [`summary`](crate::mixing::summary) of the
//! [`count_cat`](crate::count_cat) aggregate. Memory is a few planes whatever `ncat`, and
//! every point is visited once (twice for entropy, whose terms need each pixel's total first).
//!
//! Row shards (datashader-js's worker pool) cannot fold their partial counts into partial
//! summaries, which do not merge. They send [`CategoryCells`] instead, the non-zero counts of
//! each category as `(cell, count)` pairs, at most one pair per point; these merge by
//! concatenation, and [`summary_of_cells`] folds them as above.

use crate::mixing::{quantize_unit, SummaryKind, SUMMARY_MAX_CATEGORIES};
use crate::selection::Selection;
use crate::{Canvas, Error, Float};

/// The rows of a category code column grouped by category: the rows of category `k` are
/// `rows[starts[k]..starts[k + 1]]`, in increasing order. Rows whose code is outside
/// `0..ncat` are left out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CategoryOrder {
    rows: Vec<u32>,
    starts: Vec<u32>,
    len: usize,
}

impl CategoryOrder {
    /// Groups the rows of `codes` by category with a counting sort. Fails for more than
    /// `u32::MAX` rows.
    pub fn new(codes: &[i32], ncat: usize) -> Result<Self, Error> {
        if codes.len() > u32::MAX as usize {
            return Err(Error::Invalid(format!(
                "{} rows are more than a u32 row index holds",
                codes.len()
            )));
        }
        let valid = |c: i32| usize::try_from(c).ok().filter(|&k| k < ncat);
        let mut starts = vec![0u32; ncat + 1];
        for &c in codes {
            if let Some(k) = valid(c) {
                starts[k + 1] += 1;
            }
        }
        for k in 0..ncat {
            starts[k + 1] += starts[k];
        }
        let mut next = starts.clone();
        let mut rows = vec![0u32; starts[ncat] as usize];
        for (i, &c) in codes.iter().enumerate() {
            if let Some(k) = valid(c) {
                rows[next[k] as usize] = i as u32;
                next[k] += 1;
            }
        }
        Ok(Self {
            rows,
            starts,
            len: codes.len(),
        })
    }

    pub fn ncat(&self) -> usize {
        self.starts.len() - 1
    }

    /// Rows of the code column the order was built from.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Every row with a valid code, category by category.
    pub fn rows(&self) -> &[u32] {
        &self.rows
    }

    /// `ncat + 1` offsets into [`rows`](Self::rows).
    pub fn starts(&self) -> &[u32] {
        &self.starts
    }

    /// The rows of category `k`.
    pub fn category(&self, k: usize) -> &[u32] {
        &self.rows[self.starts[k] as usize..self.starts[k + 1] as usize]
    }
}

fn check_ncat(ncat: usize) -> Result<(), Error> {
    if ncat == 0 || ncat > SUMMARY_MAX_CATEGORIES {
        return Err(Error::Invalid(format!(
            "a summary needs ncat in 1..={SUMMARY_MAX_CATEGORIES}, got {ncat}"
        )));
    }
    Ok(())
}

fn alloc<T: Copy>(len: usize, fill: T) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        Error::Invalid(format!(
            "could not allocate {len} cells for a category summary"
        ))
    })?;
    v.resize(len, fill);
    Ok(v)
}

/// The running summary planes, the scratch plane of the current category and the cells it
/// touched.
struct Fold {
    kind: SummaryKind,
    n: usize,
    ncat: usize,
    /// Predominance: totals, largest counts, dominant categories. Entropy: totals, then the
    /// quantized entropies once finished.
    out: Vec<u32>,
    /// Entropy only: `-sum p ln p` so far.
    h: Vec<f64>,
    scratch: Vec<u32>,
    touched: Vec<u32>,
}

impl Fold {
    fn new(kind: SummaryKind, n: usize, ncat: usize) -> Result<Self, Error> {
        let entropy = kind == SummaryKind::Entropy;
        Ok(Self {
            kind,
            n,
            ncat,
            out: alloc(kind.planes() * n, 0)?,
            h: alloc(if entropy { n } else { 0 }, 0.0)?,
            scratch: alloc(n, 0)?,
            touched: Vec::new(),
        })
    }

    #[inline(always)]
    fn add(&mut self, cell: usize, count: u32) {
        if count == 0 {
            return;
        }
        let s = &mut self.scratch[cell];
        if *s == 0 {
            self.touched.push(cell as u32);
        }
        *s += count;
    }

    /// Folds the counts of category `k` gathered in the scratch plane and clears it.
    fn close(&mut self, k: usize) {
        let n = self.n;
        for &c in &self.touched {
            let c = c as usize;
            let v = std::mem::take(&mut self.scratch[c]);
            match self.kind {
                SummaryKind::Predominance => {
                    self.out[c] += v;
                    if v > self.out[n + c] {
                        self.out[n + c] = v;
                        self.out[2 * n + c] = k as u32;
                    }
                }
                SummaryKind::Entropy => {
                    // As Mixing::Entropy: shares of the total, in category order.
                    let p = f64::from(v) / f64::from(self.out[c]);
                    self.h[c] -= p * p.ln();
                }
            }
        }
        self.touched.clear();
    }

    fn finish(mut self) -> Vec<u32> {
        let n = self.n;
        match self.kind {
            SummaryKind::Predominance => {
                for c in 0..n {
                    self.out[n + c] = self.out[c] - self.out[n + c];
                }
            }
            SummaryKind::Entropy => {
                let ln = (self.ncat as f64).ln();
                for c in 0..n {
                    self.out[n + c] = if self.out[c] == 0 || self.ncat < 2 {
                        0
                    } else {
                        quantize_unit((self.h[c] / ln).clamp(0.0, 1.0))
                    };
                }
            }
        }
        self.out
    }
}

fn check_points<T>(
    x: &[T],
    y: &[T],
    order: &CategoryOrder,
    selection: Option<&Selection>,
) -> Result<(), Error> {
    crate::check_len("y", y.len(), x.len())?;
    crate::check_len("order", order.len(), x.len())?;
    if let Some(s) = selection {
        crate::check_len("selection", s.len(), x.len())?;
    }
    check_ncat(order.ncat())
}

/// Calls `f(cell)` for each row of `rows` that lands on the canvas (and is selected).
#[inline(always)]
fn for_each_cell<T: Float>(
    x: &[T],
    y: &[T],
    rows: &[u32],
    canvas: &Canvas,
    selection: Option<&Selection>,
    mut f: impl FnMut(usize),
) {
    for &r in rows {
        let r = r as usize;
        if selection.is_some_and(|s| !s.get(r)) {
            continue;
        }
        if let Some(c) = canvas.cell(x[r].to_f64(), y[r].to_f64()) {
            f(c);
        }
    }
}

/// The [`SummaryKind`] planes of the points' categories, as
/// [`summary`](crate::mixing::summary) of their [`count_cat`](crate::count_cat) aggregate
/// (with the same binning), without building that aggregate: see the module docs.
///
/// `order` is the [`CategoryOrder`] of the points' codes. With a `selection`, only its rows
/// count. Fails if the lengths differ or `order.ncat()` is not in `1..=256`.
pub fn summary_by_category<T: Float>(
    x: &[T],
    y: &[T],
    order: &CategoryOrder,
    kind: SummaryKind,
    canvas: &Canvas,
    selection: Option<&Selection>,
) -> Result<Vec<u32>, Error> {
    check_points(x, y, order, selection)?;
    let ncat = order.ncat();
    let mut fold = Fold::new(kind, canvas.cells(), ncat)?;
    if kind == SummaryKind::Entropy {
        let totals = &mut fold.out;
        for_each_cell(x, y, order.rows(), canvas, selection, |c| totals[c] += 1);
    }
    for k in 0..ncat {
        for_each_cell(x, y, order.category(k), canvas, selection, |c| {
            fold.add(c, 1)
        });
        fold.close(k);
    }
    Ok(fold.finish())
}

/// The non-zero per-category counts of some rows: the pairs of category `k` are
/// `(cells[j], counts[j])` for `j` in `starts[k]..starts[k + 1]`. A cell appears at most once
/// per category in what [`category_cells`] builds and may repeat after [`merge`](Self::merge),
/// whose counts add up.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CategoryCells {
    pub starts: Vec<u32>,
    pub cells: Vec<u32>,
    pub counts: Vec<u32>,
}

impl CategoryCells {
    pub fn ncat(&self) -> usize {
        self.starts.len().saturating_sub(1)
    }

    /// The pairs of both, category by category.
    pub fn merge(&self, other: &Self) -> Result<Self, Error> {
        crate::check_len("starts", other.starts.len(), self.starts.len())?;
        let len = self.cells.len() + other.cells.len();
        let mut out = Self {
            starts: Vec::with_capacity(self.starts.len()),
            cells: Vec::with_capacity(len),
            counts: Vec::with_capacity(len),
        };
        out.starts.push(0);
        for k in 0..self.ncat() {
            for part in [self, other] {
                let (a, b) = (part.starts[k] as usize, part.starts[k + 1] as usize);
                out.cells.extend_from_slice(&part.cells[a..b]);
                out.counts.extend_from_slice(&part.counts[a..b]);
            }
            out.starts.push(out.cells.len() as u32);
        }
        Ok(out)
    }

    fn check(&self, cells: usize) -> Result<(), Error> {
        let ok = self.starts.first() == Some(&0)
            && self.starts.windows(2).all(|w| w[0] <= w[1])
            && *self.starts.last().unwrap() as usize == self.cells.len()
            && self.counts.len() == self.cells.len()
            && self.cells.iter().all(|&c| (c as usize) < cells);
        if ok {
            Ok(())
        } else {
            Err(Error::Invalid(
                "category cells are inconsistent with their starts or the canvas".into(),
            ))
        }
    }
}

/// The [`CategoryCells`] of the points on `canvas`, for [`summary_of_cells`] after merging
/// with those of other rows. Arguments as in [`summary_by_category`].
pub fn category_cells<T: Float>(
    x: &[T],
    y: &[T],
    order: &CategoryOrder,
    canvas: &Canvas,
    selection: Option<&Selection>,
) -> Result<CategoryCells, Error> {
    check_points(x, y, order, selection)?;
    let ncat = order.ncat();
    let mut scratch = alloc(canvas.cells(), 0u32)?;
    let mut out = CategoryCells {
        starts: vec![0],
        ..Default::default()
    };
    for k in 0..ncat {
        let first = out.cells.len();
        for_each_cell(x, y, order.category(k), canvas, selection, |c| {
            if scratch[c] == 0 {
                out.cells.push(c as u32);
            }
            scratch[c] += 1;
        });
        for &c in &out.cells[first..] {
            out.counts.push(std::mem::take(&mut scratch[c as usize]));
        }
        out.starts.push(out.cells.len() as u32);
    }
    Ok(out)
}

/// [`summary_by_category`] of the rows whose (merged) [`CategoryCells`] these are, on a canvas
/// of `cells` cells.
pub fn summary_of_cells(
    parts: &CategoryCells,
    cells: usize,
    kind: SummaryKind,
) -> Result<Vec<u32>, Error> {
    let ncat = parts.ncat();
    check_ncat(ncat)?;
    parts.check(cells)?;
    let mut fold = Fold::new(kind, cells, ncat)?;
    let mut overflow = Vec::new();
    // Entropy needs the totals up front. Predominance only needs to check
    // for overflow when the shards together represent more than u32::MAX rows.
    if kind == SummaryKind::Entropy
        || parts.counts.iter().copied().map(u64::from).sum::<u64>() > u64::from(u32::MAX)
    {
        for (&c, &v) in parts.cells.iter().zip(&parts.counts) {
            let total = &mut fold.out[c as usize];
            if let Some(sum) = total.checked_add(v) {
                *total = sum;
            } else {
                if overflow.is_empty() {
                    overflow.resize(cells, false);
                }
                overflow[c as usize] = true;
            }
        }
        if kind == SummaryKind::Predominance {
            fold.out[..cells].fill(0);
        }
    }
    let mut entries = Vec::new();
    for (k, range) in parts.starts.windows(2).enumerate() {
        for j in range[0] as usize..range[1] as usize {
            let cell = parts.cells[j] as usize;
            if !overflow.is_empty() && overflow[cell] {
                entries.push((cell, k, parts.counts[j]));
            } else {
                fold.add(cell, parts.counts[j]);
            }
        }
        fold.close(k);
    }
    let mut out = fold.finish();
    if entries.is_empty() {
        return Ok(out);
    }
    // Merge shards in u64 before shifting, only for the overflowing pixels.
    entries.sort_unstable_by_key(|&(cell, _, _)| cell);
    let mut counts = vec![0u64; parts.ncat()];
    for pixel in entries.chunk_by(|a, b| a.0 == b.0) {
        counts.fill(0);
        for &(_, k, v) in pixel {
            counts[k] += u64::from(v);
        }
        let values = kind.scaled_cell(&mut counts);
        for p in 0..kind.planes() {
            out[p * cells + pixel[0].0] = values[p];
        }
    }
    Ok(out)
}
