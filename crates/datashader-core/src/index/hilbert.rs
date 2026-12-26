//! Hilbert-curve ordering of points, and an index over columns stored in that order.
//!
//! [`HilbertCurve`] maps each point to its distance along a Hilbert curve of order 16 (a
//! 65536 by 65536 grid over the extent of the finite points). [`RowOrder::hilbert`] sorts the
//! rows by it, and [`RowOrder::apply`] reorders the columns once. Hilbert order keeps every
//! aligned quadtree cell at every level a single run of rows, and unlike Morton order the
//! curve never jumps between distant cells, so a rectangle covers far fewer runs.
//!
//! [`HilbertIndex`] is built over the reordered columns. It holds no permutation, only one
//! row offset per cell of a coarser Hilbert grid, and answers a query with the row ranges
//! that hold its points: [`HilbertIndex::cover`] lists ranges holding every point in a region
//! without testing any point (the input of an aggregation, which bins out the points outside
//! its view anyway), [`HilbertIndex::ranges`] says which ranges lie fully inside, and
//! `rows`, `count` and `select` test only the points of the boundary ranges.
//!
//! [`partitions`] gives the bounding box of every chunk of rows, which is what spatialpandas
//! kept per partition and Parquet keeps per row group.
//!
//! [`RowOrder::hilbert`]: super::RowOrder::hilbert
//! [`RowOrder::apply`]: super::RowOrder::apply
//!
//! ```
//! use datashader_core::index::{HilbertIndex, Rect, RowOrder};
//!
//! let x: Vec<f64> = (0..1000).map(|i| (i * 37 % 1000) as f64).collect();
//! let y: Vec<f64> = (0..1000).map(|i| (i * 91 % 1000) as f64).collect();
//! let order = RowOrder::hilbert(&x, &y)?;
//! let (xs, ys) = (order.apply(&x)?, order.apply(&y)?);
//! let index = HilbertIndex::new(&xs, &ys)?;
//! let rect = Rect::new(100.0, 100.0, 300.0, 250.0);
//! let rows = index.rows(&xs, &ys, &rect)?;
//! assert_eq!(rows.len(), index.count(&xs, &ys, &rect, None)?);
//! assert!(index.cover(&rect).iter().map(|r| r.len()).sum::<usize>() >= rows.len());
//! # Ok::<(), datashader_core::Error>(())
//! ```

use std::collections::BinaryHeap;

use super::region::rect_dist2;
use super::{extent_of, set_bit, words_for, Circle, Coverage, Polygon, Rect, Region};
use crate::{check_len, Error, Float};

/// Bits per axis of the curve points are sorted by.
pub const HILBERT_BITS: u32 = 16;

/// Most bits per axis of a [`HilbertIndex`] grid: 4^12 cells, 64 MB of offsets.
const MAX_LEVEL: u32 = 12;

/// Cells of a boundary node with this many points or fewer are tested rather than split.
const LEAF_POINTS: u32 = 64;

/// Fewest rows for which the curve and the order are computed on rayon's pool.
#[cfg(feature = "parallel")]
const PAR_MIN: usize = 1 << 16;

/// Distance of cell `(x, y)` along the Hilbert curve over a `2^order` by `2^order` grid.
///
/// The curve starts at cell `(0, 0)` and ends at `(2^order - 1, 0)` at every order, so the
/// distance at a lower order is the distance at a higher one shifted right by two bits per
/// level: the cells of a quadtree node are one contiguous range of distances.
#[inline]
pub fn hilbert_distance(order: u32, mut x: u32, mut y: u32) -> u64 {
    debug_assert!(order <= 32);
    let mut d = 0u64;
    let mut s = if order == 0 { 0 } else { 1u32 << (order - 1) };
    while s > 0 {
        let rx = (x & s != 0) as u32;
        let ry = (y & s != 0) as u32;
        d += (s as u64) * (s as u64) * ((3 * rx) ^ ry) as u64;
        // Rotate the quadrant so that the sub-curve starts at its origin. Only the bits
        // below `s` are read from here on, so flipping every bit is the same as `s - 1 - x`.
        if ry == 0 {
            if rx == 1 {
                x = !x;
                y = !y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        s >>= 1;
    }
    d
}

/// Maps points to their distance along a Hilbert curve of order [`HILBERT_BITS`] over an
/// extent: each axis of the extent is split into 65536 equal cells.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HilbertCurve {
    extent: Rect,
    sx: f64,
    sy: f64,
}

impl HilbertCurve {
    /// The curve over `extent`; a zero-width axis puts every point in its first cell.
    pub fn new(extent: Rect) -> Self {
        let scale = |lo: f64, hi: f64| {
            let size = hi - lo;
            if size > 0.0 && size.is_finite() {
                (1u64 << HILBERT_BITS) as f64 / size
            } else {
                0.0
            }
        };
        Self {
            extent,
            sx: scale(extent.x0, extent.x1),
            sy: scale(extent.y0, extent.y1),
        }
    }

    /// The curve over the extent of the finite points, the one [`HilbertIndex`] expects.
    pub fn of<T: Float>(x: &[T], y: &[T]) -> Result<Self, Error> {
        check_len("y", y.len(), x.len())?;
        Ok(Self::new(extent_of(x, y)))
    }

    pub fn extent(&self) -> Rect {
        self.extent
    }

    /// The order-16 cell of a point, or `None` if a coordinate is NaN or infinite.
    #[inline]
    pub fn cell(&self, x: f64, y: f64) -> Option<(u32, u32)> {
        if !(x.is_finite() && y.is_finite()) {
            return None;
        }
        let max = (1u32 << HILBERT_BITS) - 1;
        // `as u32` saturates: points below the extent go to cell 0.
        let c = |v: f64, lo: f64, s: f64| (((v - lo) * s) as u32).min(max);
        Some((c(x, self.extent.x0, self.sx), c(y, self.extent.y0, self.sy)))
    }

    /// Distance of a point along the curve, or `None` if a coordinate is NaN or infinite.
    #[inline]
    pub fn distance(&self, x: f64, y: f64) -> Option<u32> {
        self.cell(x, y)
            .map(|(cx, cy)| hilbert_distance(HILBERT_BITS, cx, cy) as u32)
    }

    /// Distance of every point, `u64::MAX` for the points with a NaN or infinite coordinate.
    pub fn distances<T: Float>(&self, x: &[T], y: &[T]) -> Result<Vec<u64>, Error> {
        check_len("y", y.len(), x.len())?;
        let d = |(xi, yi): (&T, &T)| {
            self.distance(xi.to_f64(), yi.to_f64())
                .map_or(u64::MAX, u64::from)
        };
        #[cfg(feature = "parallel")]
        if x.len() >= PAR_MIN {
            use rayon::prelude::*;
            return Ok(x.par_iter().zip(y.par_iter()).map(d).collect());
        }
        Ok(x.iter().zip(y).map(d).collect())
    }
}

/// Rows sorted by Hilbert distance, ties in row order, then the rows with a NaN or infinite
/// coordinate in row order.
pub(super) fn sort_rows<T: Float>(x: &[T], y: &[T]) -> Result<Vec<u32>, Error> {
    check_len("y", y.len(), x.len())?;
    if x.len() >= u32::MAX as usize {
        return Err(Error::InvalidQuery(format!(
            "a row order holds fewer than 2^32 - 1 rows, got {}",
            x.len()
        )));
    }
    let curve = HilbertCurve::of(x, y)?;
    // Distance in the high half and row in the low half: one sort of plain integers, and
    // equal distances stay in row order without a stable sort.
    let key = |(i, (xi, yi)): (usize, (&T, &T))| {
        curve
            .distance(xi.to_f64(), yi.to_f64())
            .map(|d| (d as u64) << 32 | i as u64)
    };
    #[cfg(feature = "parallel")]
    if x.len() >= PAR_MIN {
        use rayon::prelude::*;
        let mut keys: Vec<u64> = x
            .par_iter()
            .zip(y.par_iter())
            .enumerate()
            .filter_map(key)
            .collect();
        keys.par_sort_unstable();
        let mut order: Vec<u32> = keys.par_iter().map(|&k| k as u32).collect();
        drop(keys);
        append_left_out(&mut order, x, y);
        return Ok(order);
    }
    let mut keys: Vec<u64> = x.iter().zip(y).enumerate().filter_map(key).collect();
    keys.sort_unstable();
    let mut order: Vec<u32> = keys.iter().map(|&k| k as u32).collect();
    append_left_out(&mut order, x, y);
    Ok(order)
}

fn append_left_out<T: Float>(order: &mut Vec<u32>, x: &[T], y: &[T]) {
    if order.len() < x.len() {
        order.extend(
            x.iter()
                .zip(y)
                .enumerate()
                .filter(|(_, (xi, yi))| !(xi.to_f64().is_finite() && yi.to_f64().is_finite()))
                .map(|(i, _)| i as u32),
        );
    }
}

/// A chunk of consecutive rows and the bounding box of its finite points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowPartition {
    pub start: usize,
    pub end: usize,
    /// Inverted (`x0 > x1`) when the chunk has no finite point.
    pub bounds: Rect,
}

/// Bounds of every chunk of `rows` consecutive rows (the last one may be shorter). Over
/// columns in Hilbert order the chunks are spatially compact, like spatialpandas' packed
/// partitions or the row groups of a Hilbert-sorted Parquet file.
pub fn partitions<T: Float>(x: &[T], y: &[T], rows: usize) -> Result<Vec<RowPartition>, Error> {
    check_len("y", y.len(), x.len())?;
    if rows == 0 {
        return Err(Error::InvalidQuery(
            "partitions need at least one row each".into(),
        ));
    }
    let part = |(c, (xs, ys)): (usize, (&[T], &[T]))| RowPartition {
        start: c * rows,
        end: c * rows + xs.len(),
        bounds: extent_of(xs, ys),
    };
    #[cfg(feature = "parallel")]
    if x.len() >= PAR_MIN {
        use rayon::prelude::*;
        return Ok(x
            .par_chunks(rows)
            .zip(y.par_chunks(rows))
            .enumerate()
            .map(part)
            .collect());
    }
    Ok(x.chunks(rows)
        .zip(y.chunks(rows))
        .enumerate()
        .map(part)
        .collect())
}

/// Chunks of at most `max_rows` consecutive rows of columns in Hilbert order (as
/// [`RowOrder::hilbert`](super::RowOrder::hilbert) sorts them) that follow the quadtree of
/// the curve: the rows of a cell holding more than `max_rows` points are split among its four
/// children, and consecutive children of one cell are merged while they fit. A chunk is then a
/// few neighbouring cells, never a dense cell together with distant points of a sparse one,
/// which [`partitions`]' fixed-size chunks do where density changes. The rows with a NaN or
/// infinite coordinate, last in Hilbert order, come in chunks of their own.
pub fn aligned_partitions<T: Float>(
    x: &[T],
    y: &[T],
    max_rows: usize,
) -> Result<Vec<RowPartition>, Error> {
    if max_rows == 0 {
        return Err(Error::InvalidQuery(
            "partitions need at least one row each".into(),
        ));
    }
    let curve = HilbertCurve::of(x, y)?;
    let keys = curve.distances(x, y)?;
    if keys.windows(2).any(|w| w[0] > w[1]) {
        return Err(Error::InvalidQuery(
            "aligned partitions need columns in Hilbert order".into(),
        ));
    }
    let finite = keys.partition_point(|&k| k != u64::MAX);
    let mut spans = Vec::new();
    split_cell(
        &keys[..finite],
        0,
        2 * HILBERT_BITS,
        0,
        max_rows,
        &mut spans,
    );
    let mut start = finite;
    while start < keys.len() {
        let end = (start + max_rows).min(keys.len());
        spans.push((start, end));
        start = end;
    }
    Ok(spans
        .into_iter()
        .map(|(start, end)| RowPartition {
            start,
            end,
            bounds: extent_of(&x[start..end], &y[start..end]),
        })
        .collect())
}

/// Splits the rows `offset..offset + keys.len()`, whose keys lie in the cell of `2^bits`
/// keys starting at `first`, into spans of at most `max_rows` rows.
fn split_cell(
    keys: &[u64],
    offset: usize,
    bits: u32,
    first: u64,
    max_rows: usize,
    out: &mut Vec<(usize, usize)>,
) {
    if keys.is_empty() {
        return;
    }
    if keys.len() <= max_rows || bits < 2 {
        // A single order-16 cell can hold more than max_rows equal keys: cut it plainly.
        for start in (0..keys.len()).step_by(max_rows) {
            out.push((offset + start, offset + (start + max_rows).min(keys.len())));
        }
        return;
    }
    let quarter = 1u64 << (bits - 2);
    let mut bounds = [0usize; 5];
    for (c, b) in bounds.iter_mut().enumerate().skip(1) {
        let end = first + quarter * c as u64;
        *b = if c == 4 {
            keys.len()
        } else {
            keys.partition_point(|&k| k < end)
        };
    }
    let mut pending: Option<(usize, usize)> = None;
    for c in 0..4 {
        let (a, b) = (bounds[c], bounds[c + 1]);
        if a == b {
            continue;
        }
        if b - a > max_rows {
            out.extend(pending.take().map(|(s, e)| (offset + s, offset + e)));
            split_cell(
                &keys[a..b],
                offset + a,
                bits - 2,
                first + quarter * c as u64,
                max_rows,
                out,
            );
        } else {
            match &mut pending {
                Some((s, e)) if b - *s <= max_rows => *e = b,
                _ => {
                    out.extend(pending.take().map(|(s, e)| (offset + s, offset + e)));
                    pending = Some((a, b));
                }
            }
        }
    }
    out.extend(pending.map(|(s, e)| (offset + s, offset + e)));
}

/// Rows `start..end` that hold points of a query. `inside` ranges hold only points in the
/// region; the others may hold points outside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowRange {
    pub start: u32,
    pub end: u32,
    pub inside: bool,
}

impl RowRange {
    pub fn len(&self) -> usize {
        (self.end - self.start) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }
}

/// An index over columns sorted by [`HilbertCurve`] distance. See the [module docs](self).
#[derive(Clone, Debug)]
pub struct HilbertIndex {
    len: usize,
    curve: HilbertCurve,
    /// Bits per axis of the index grid; its cells are the curve's cells at this order.
    level: u32,
    /// `offsets[d]..offsets[d + 1]` are the rows in the cell at distance `d`.
    offsets: Vec<u32>,
    eps_x: f64,
    eps_y: f64,
}

/// A sorted chunk's first and last key and its `(key, count)` runs.
type ChunkKeys = (u32, u32, Vec<(u32, u32)>);

/// A quadtree node: cell `(cx, cy)` of the grid at order `level`.
#[derive(Clone, Copy, Debug)]
struct Node {
    level: u32,
    cx: u32,
    cy: u32,
}

impl HilbertIndex {
    /// Builds the index over columns in Hilbert order (by [`RowOrder::hilbert`] and
    /// [`RowOrder::apply`]), with about 8 points per cell.
    ///
    /// Fails if the columns are not in that order: the index trusts the order to find a
    /// cell's rows, so it checks it once here. Points with a NaN or infinite coordinate
    /// must come last; they are never selected.
    ///
    /// [`RowOrder::hilbert`]: super::RowOrder::hilbert
    /// [`RowOrder::apply`]: super::RowOrder::apply
    pub fn new<T: Float>(x: &[T], y: &[T]) -> Result<Self, Error> {
        let cells = (x.len() / 8).max(1) as f64;
        let level = (cells.log2() / 2.0).round().clamp(0.0, MAX_LEVEL as f64) as u32;
        Self::with_level(x, y, level)
    }

    /// [`new`](Self::new) with a `2^level` by `2^level` grid (`level` at most 12).
    pub fn with_level<T: Float>(x: &[T], y: &[T], level: u32) -> Result<Self, Error> {
        check_len("y", y.len(), x.len())?;
        if level > MAX_LEVEL {
            return Err(Error::InvalidQuery(format!(
                "a Hilbert index has at most {MAX_LEVEL} levels, got {level}"
            )));
        }
        let len = x.len();
        if len >= u32::MAX as usize {
            return Err(Error::InvalidQuery(format!(
                "the index holds fewer than 2^32 - 1 points, got {len}"
            )));
        }
        let curve = HilbertCurve::of(x, y)?;
        let shift = 2 * (HILBERT_BITS - level);
        let key = |(xi, yi): (&T, &T)| {
            curve
                .distance(xi.to_f64(), yi.to_f64())
                // At level 0 the shift is 32, a u32's full width: every key is 0.
                .map_or(u32::MAX, |d| d.checked_shr(shift).unwrap_or(0))
        };
        let ncells = 1usize << (2 * level);
        let unsorted = || {
            Error::InvalidQuery(
                "the columns are not in Hilbert order: sort them with RowOrder::hilbert".into(),
            )
        };
        // Per chunk: whether its keys are sorted, its first and last key, and its histogram
        // as (key, count) runs, which are few in sorted data.
        let scan = |(xs, ys): (&[T], &[T])| -> Option<ChunkKeys> {
            let mut runs: Vec<(u32, u32)> = Vec::new();
            let mut prev = 0u32;
            let mut first = None;
            for k in xs.iter().zip(ys).map(key) {
                if k < prev {
                    return None;
                }
                first.get_or_insert(k);
                prev = k;
                if k == u32::MAX {
                    continue;
                }
                match runs.last_mut() {
                    Some((last, n)) if *last == k => *n += 1,
                    _ => runs.push((k, 1)),
                }
            }
            Some((first.unwrap_or(u32::MAX), prev, runs))
        };
        let chunk = 1 << 16;
        #[cfg(feature = "parallel")]
        let chunks: Vec<_> = {
            use rayon::prelude::*;
            x.par_chunks(chunk)
                .zip(y.par_chunks(chunk))
                .map(scan)
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let chunks: Vec<_> = x.chunks(chunk).zip(y.chunks(chunk)).map(scan).collect();

        let mut counts = vec![0u32; ncells + 1];
        let mut prev = 0u32;
        for c in chunks {
            let (first, last, runs) = c.ok_or_else(unsorted)?;
            if first < prev {
                return Err(unsorted());
            }
            prev = last;
            for (k, n) in runs {
                counts[k as usize + 1] += n;
            }
        }
        for d in 0..ncells {
            counts[d + 1] += counts[d];
        }
        let eps = |lo: f64, hi: f64| {
            if hi >= lo {
                let cell = (hi - lo) / (1u64 << HILBERT_BITS) as f64;
                cell * 1e-3 + (lo.abs().max(hi.abs())) * 64.0 * f64::EPSILON
            } else {
                0.0
            }
        };
        let e = curve.extent;
        Ok(Self {
            len,
            curve,
            level,
            offsets: counts,
            eps_x: eps(e.x0, e.x1),
            eps_y: eps(e.y0, e.y1),
        })
    }

    /// Rows indexed, including the points left out.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Points in the index: those with finite coordinates, the first rows.
    pub fn indexed(&self) -> usize {
        *self.offsets.last().unwrap() as usize
    }

    /// Bits per axis of the index grid.
    pub fn level(&self) -> u32 {
        self.level
    }

    pub fn curve(&self) -> &HilbertCurve {
        &self.curve
    }

    /// Extent of the indexed points, or `None` if there are none.
    pub fn extent(&self) -> Option<Rect> {
        (self.indexed() > 0).then_some(self.curve.extent)
    }

    /// Heap bytes held by the index.
    pub fn bytes(&self) -> usize {
        4 * self.offsets.len()
    }

    /// Rows of the cells of `node`.
    #[inline]
    fn node_rows(&self, n: Node) -> (u32, u32) {
        let d = hilbert_distance(n.level, n.cx, n.cy);
        let shift = 2 * (self.level - n.level);
        let lo = (d << shift) as usize;
        let hi = ((d + 1) << shift) as usize;
        (self.offsets[lo], self.offsets[hi])
    }

    /// Data-space rectangle of a node, widened by the rounding margin.
    fn node_rect(&self, n: Node) -> Rect {
        let e = &self.curve.extent;
        let size = 1u64 << (HILBERT_BITS - n.level);
        let edge = |c: u32, lo: f64, s: f64, eps: f64| {
            if s == 0.0 {
                return (lo - eps, lo + eps);
            }
            let a = c as u64 * size;
            (lo + a as f64 / s - eps, lo + (a + size) as f64 / s + eps)
        };
        let (x0, x1) = edge(n.cx, e.x0, self.curve.sx, self.eps_x);
        let (y0, y1) = edge(n.cy, e.y0, self.curve.sy, self.eps_y);
        Rect::new(x0, y0, x1, y1)
    }

    fn children(n: Node) -> [Node; 4] {
        let (l, x, y) = (n.level + 1, 2 * n.cx, 2 * n.cy);
        [
            Node {
                level: l,
                cx: x,
                cy: y,
            },
            Node {
                level: l,
                cx: x + 1,
                cy: y,
            },
            Node {
                level: l,
                cx: x,
                cy: y + 1,
            },
            Node {
                level: l,
                cx: x + 1,
                cy: y + 1,
            },
        ]
    }

    /// Recursion depth is at most `level <= 12`.
    fn walk<R: Region + ?Sized>(&self, region: &R, n: Node, out: &mut Vec<RowRange>) {
        let (lo, hi) = self.node_rows(n);
        if lo == hi {
            return;
        }
        match region.classify(&self.node_rect(n)) {
            Coverage::Outside => {}
            Coverage::Inside => out.push(RowRange {
                start: lo,
                end: hi,
                inside: true,
            }),
            Coverage::Partial if n.level == self.level || hi - lo <= LEAF_POINTS => {
                out.push(RowRange {
                    start: lo,
                    end: hi,
                    inside: false,
                })
            }
            Coverage::Partial => {
                for c in Self::children(n) {
                    self.walk(region, c, out);
                }
            }
        }
    }

    /// Ranges in row order; adjacent ranges of the same kind are merged.
    fn collect<R: Region + ?Sized>(&self, region: &R) -> Vec<RowRange> {
        let mut out = Vec::new();
        if self.indexed() == 0
            || region
                .bounds()
                .is_some_and(|b| b.disjoint(&self.curve.extent))
        {
            return out;
        }
        self.walk(
            region,
            Node {
                level: 0,
                cx: 0,
                cy: 0,
            },
            &mut out,
        );
        out.sort_unstable_by_key(|r| r.start);
        let mut merged: Vec<RowRange> = Vec::with_capacity(out.len());
        for r in out {
            match merged.last_mut() {
                Some(m) if m.end == r.start && m.inside == r.inside => m.end = r.end,
                _ => merged.push(r),
            }
        }
        merged
    }

    /// Row ranges, in row order, that hold every point in `region`; ranges with
    /// `inside` hold no other point. Adjacent ranges of the same kind are merged.
    pub fn ranges<R: Region + ?Sized>(&self, region: &R) -> Vec<RowRange> {
        self.collect(region)
    }

    /// Fewest row ranges, in row order, that hold every point in `region`, found without
    /// testing a point: a superset of the points in the region, for consumers that filter
    /// by position anyway (an aggregation bins out the points outside its view).
    pub fn cover<R: Region + ?Sized>(&self, region: &R) -> Vec<RowRange> {
        let mut merged: Vec<RowRange> = Vec::new();
        for r in self.collect(region) {
            match merged.last_mut() {
                Some(m) if m.end == r.start => {
                    m.end = r.end;
                    m.inside &= r.inside;
                }
                _ => merged.push(r),
            }
        }
        merged
    }

    fn check<T: Float>(&self, x: &[T], y: &[T]) -> Result<(), Error> {
        check_len("x", x.len(), self.len)?;
        check_len("y", y.len(), self.len)
    }

    /// Rows of the points in `region`, sorted.
    pub fn rows<T: Float, R: Region + ?Sized>(
        &self,
        x: &[T],
        y: &[T],
        region: &R,
    ) -> Result<Vec<u32>, Error> {
        self.check(x, y)?;
        let mut rows = Vec::new();
        for r in self.collect(region) {
            if r.inside {
                rows.extend(r.start..r.end);
            } else {
                rows.extend(
                    (r.start..r.end).filter(|&i| {
                        region.contains(x[i as usize].to_f64(), y[i as usize].to_f64())
                    }),
                );
            }
        }
        Ok(rows)
    }

    /// How many points are in `region`. With `limit`, counting stops once the count exceeds
    /// it and returns a number above `limit` rather than the exact count.
    pub fn count<T: Float, R: Region + ?Sized>(
        &self,
        x: &[T],
        y: &[T],
        region: &R,
        limit: Option<usize>,
    ) -> Result<usize, Error> {
        self.check(x, y)?;
        let limit = limit.unwrap_or(usize::MAX);
        let ranges = self.collect(region);
        let mut count: usize = ranges.iter().filter(|r| r.inside).map(|r| r.len()).sum();
        for r in ranges.iter().filter(|r| !r.inside) {
            if count > limit {
                break;
            }
            count += (r.start..r.end)
                .filter(|&i| region.contains(x[i as usize].to_f64(), y[i as usize].to_f64()))
                .count();
        }
        Ok(count)
    }

    /// Sets the bit of every point in `region` in a bitmask over the rows (see
    /// [`GridIndex::select`](super::GridIndex::select)) and returns how many points matched.
    pub fn select<T: Float, R: Region + ?Sized>(
        &self,
        x: &[T],
        y: &[T],
        region: &R,
        words: &mut [u64],
    ) -> Result<usize, Error> {
        self.check(x, y)?;
        if words.len() < words_for(self.len) {
            return Err(Error::LengthMismatch {
                name: "words",
                len: words.len(),
                expected: words_for(self.len),
            });
        }
        let ranges = self.collect(region);
        // `words` starts at row `base`, a multiple of 64; `r` is in absolute rows.
        let test = |words: &mut [u64], r: &RowRange, base: u32| -> usize {
            if r.inside {
                set_run(words, r.start - base, r.end - base);
                return r.len();
            }
            let mut n = 0;
            for i in r.start..r.end {
                if region.contains(x[i as usize].to_f64(), y[i as usize].to_f64()) {
                    set_bit(words, i - base);
                    n += 1;
                }
            }
            n
        };
        #[cfg(feature = "parallel")]
        {
            let work: usize = ranges.iter().map(|r| r.len()).sum();
            if work >= 1 << 20 && rayon::current_num_threads() > 1 {
                return Ok(self.select_par(&ranges, words, test));
            }
        }
        Ok(ranges.iter().map(|r| test(words, r, 0)).sum())
    }

    /// Splits the rows into word-aligned stripes, one per task, so no two threads write the
    /// same word; each stripe runs the parts of the ranges that fall in it.
    #[cfg(feature = "parallel")]
    fn select_par(
        &self,
        ranges: &[RowRange],
        words: &mut [u64],
        test: impl Fn(&mut [u64], &RowRange, u32) -> usize + Sync,
    ) -> usize {
        use rayon::prelude::*;
        let stripe_words = 1usize << 12;
        let stripe = (stripe_words * 64) as u32;
        let words = &mut words[..words_for(self.len)];
        words
            .par_chunks_mut(stripe_words)
            .enumerate()
            .map(|(s, ws)| {
                let base = s as u32 * stripe;
                let end = base.saturating_add(stripe);
                let first = ranges.partition_point(|r| r.end <= base);
                ranges[first..]
                    .iter()
                    .take_while(|r| r.start < end)
                    .map(|r| {
                        let part = RowRange {
                            start: r.start.max(base),
                            end: r.end.min(end),
                            inside: r.inside,
                        };
                        test(ws, &part, base)
                    })
                    .sum::<usize>()
            })
            .sum()
    }

    /// Sets the bit of every point in `rect` (bounds included).
    pub fn select_box<T: Float>(
        &self,
        x: &[T],
        y: &[T],
        rect: Rect,
        words: &mut [u64],
    ) -> Result<usize, Error> {
        self.select(x, y, &rect, words)
    }

    /// Sets the bit of every point inside `polygon` (even-odd rule).
    pub fn select_polygon<T: Float>(
        &self,
        x: &[T],
        y: &[T],
        polygon: &Polygon,
        words: &mut [u64],
    ) -> Result<usize, Error> {
        self.select(x, y, polygon, words)
    }

    /// Sets the bit of every point within distance `r` of `(cx, cy)`, boundary included.
    pub fn select_radius<T: Float>(
        &self,
        x: &[T],
        y: &[T],
        cx: f64,
        cy: f64,
        r: f64,
        words: &mut [u64],
    ) -> Result<usize, Error> {
        self.select(x, y, &Circle::new(cx, cy, r)?, words)
    }

    /// Rows of the `k` points nearest to `(px, py)`, nearest first, ties broken by row, as
    /// [`GridIndex::nearest`](super::GridIndex::nearest).
    pub fn nearest<T: Float>(
        &self,
        x: &[T],
        y: &[T],
        px: f64,
        py: f64,
        k: usize,
        max_dist: Option<f64>,
    ) -> Result<Vec<u32>, Error> {
        self.check(x, y)?;
        if !(px.is_finite() && py.is_finite()) || max_dist.is_some_and(|d| d.is_nan() || d < 0.0) {
            return Err(Error::InvalidQuery(
                "nearest needs a finite point and max_dist >= 0".into(),
            ));
        }
        let limit = max_dist.map_or(f64::INFINITY, |d| d * d);
        if k == 0 || self.indexed() == 0 {
            return Ok(Vec::new());
        }
        let k = k.min(self.indexed());
        let mut best: BinaryHeap<super::Near> = BinaryHeap::with_capacity(k + 1);
        let mut nodes = BinaryHeap::new();
        nodes.push(std::cmp::Reverse(NearNode {
            d2: 0.0,
            node: Node {
                level: 0,
                cx: 0,
                cy: 0,
            },
        }));
        while let Some(std::cmp::Reverse(NearNode { d2, node })) = nodes.pop() {
            if d2 > limit || (best.len() == k && d2 > best.peek().unwrap().d2) {
                break;
            }
            let (lo, hi) = self.node_rows(node);
            if node.level == self.level || hi - lo <= LEAF_POINTS {
                for i in lo..hi {
                    let (dx, dy) = (x[i as usize].to_f64() - px, y[i as usize].to_f64() - py);
                    let cand = super::Near {
                        d2: dx * dx + dy * dy,
                        row: i,
                    };
                    if cand.d2 > limit {
                        continue;
                    }
                    if best.len() < k {
                        best.push(cand);
                    } else if cand < *best.peek().unwrap() {
                        best.pop();
                        best.push(cand);
                    }
                }
                continue;
            }
            for c in Self::children(node) {
                let (lo, hi) = self.node_rows(c);
                if lo < hi {
                    let (d2, _) = rect_dist2(&self.node_rect(c), px, py);
                    nodes.push(std::cmp::Reverse(NearNode { d2, node: c }));
                }
            }
        }
        let mut rows = vec![0u32; best.len()];
        for slot in rows.iter_mut().rev() {
            *slot = best.pop().unwrap().row;
        }
        Ok(rows)
    }
}

/// Sets bits `start..end`.
fn set_run(words: &mut [u64], start: u32, end: u32) {
    if start >= end {
        return;
    }
    let (a, b) = (start as usize, end as usize);
    let (wa, wb) = (a >> 6, (b - 1) >> 6);
    let lo = !0u64 << (a & 63);
    let hi = !0u64 >> (63 - ((b - 1) & 63));
    if wa == wb {
        words[wa] |= lo & hi;
        return;
    }
    words[wa] |= lo;
    words[wa + 1..wb].fill(!0);
    words[wb] |= hi;
}

#[derive(Clone, Copy, Debug)]
struct NearNode {
    d2: f64,
    node: Node,
}

impl PartialEq for NearNode {
    fn eq(&self, other: &Self) -> bool {
        self.d2 == other.d2
    }
}
impl Eq for NearNode {}
impl PartialOrd for NearNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for NearNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.d2.total_cmp(&other.d2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::{GridIndex, RowOrder};
    use crate::selection::Selection;

    fn points(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut s = seed;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let (a, b) = (next(), next());
            if i % 101 == 7 {
                x.push(f64::NAN);
                y.push(b);
            } else {
                // Clustered, with a wide x extent like Web Mercator.
                x.push(-2e7 + 4e7 * a * a);
                y.push(3e6 + 4e6 * b * b * b);
            }
        }
        (x, y)
    }

    fn sorted(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let (x, y) = points(n, seed);
        let order = RowOrder::hilbert(&x, &y).unwrap();
        (order.apply(&x).unwrap(), order.apply(&y).unwrap())
    }

    fn scan(x: &[f64], y: &[f64], region: &(impl Region + ?Sized)) -> Vec<u32> {
        let mut w = vec![0u64; words_for(x.len())];
        GridIndex::select_scan(x, y, region, &mut w).unwrap();
        Selection::from_words(x.len(), w).unwrap().to_indices()
    }

    fn rects() -> Vec<Rect> {
        vec![
            Rect::new(-1.9e7, 3.1e6, -1.7e7, 3.4e6),
            Rect::new(-2e7, 3e6, 2e7, 7e6),
            Rect::new(0.0, 4e6, 5e6, 6e6),
            Rect::new(-1.95e7, 3.0e6, -1.94e7, 3.01e6),
            Rect::new(3e7, 0.0, 4e7, 1.0),
            Rect::new(1e7, 5e6, 1e7, 5e6),
        ]
    }

    #[test]
    fn aligned_partitions_follow_the_quadtree() {
        let (mut x, mut y) = sorted(20_000, 11);
        x.push(f64::NAN);
        y.push(1.0);
        let parts = aligned_partitions(&x, &y, 500).unwrap();
        assert_eq!(parts[0].start, 0);
        assert_eq!(parts.last().unwrap().end, x.len());
        for w in parts.windows(2) {
            assert_eq!(w[0].end, w[1].start);
        }
        assert!(parts
            .iter()
            .all(|p| p.end > p.start && p.end - p.start <= 500));
        // The rows with a NaN coordinate (last in Hilbert order) are chunks of their own.
        let first_nan = (0..x.len()).find(|&i| !(x[i].is_finite() && y[i].is_finite()));
        let tail = parts
            .iter()
            .position(|p| Some(p.start) == first_nan)
            .unwrap();
        assert!(parts[tail..].iter().all(|p| p.bounds.x0 > p.bounds.x1));
        // Chunks are unions of cells: their boxes overlap far less than fixed-size chunks'.
        let area = |ps: &[RowPartition]| -> f64 {
            ps.iter()
                .filter(|p| p.bounds.x0 <= p.bounds.x1)
                .map(|p| (p.bounds.x1 - p.bounds.x0) * (p.bounds.y1 - p.bounds.y0))
                .sum()
        };
        let n = x.len() - 1;
        let fixed = partitions(&x[..n], &y[..n], 500).unwrap();
        assert!(area(&parts) < area(&fixed));
        let mut unsorted = x.clone();
        unsorted.swap(0, 5000);
        assert!(aligned_partitions(&unsorted, &y, 500).is_err());
    }

    #[test]
    fn distance_is_a_curve_with_the_prefix_property() {
        for order in 1..=5u32 {
            let n = 1u32 << order;
            let mut seen = vec![None; (n * n) as usize];
            for x in 0..n {
                for y in 0..n {
                    let d = hilbert_distance(order, x, y) as usize;
                    assert!(seen[d].is_none());
                    seen[d] = Some((x, y));
                    let parent = hilbert_distance(order - 1, x >> 1, y >> 1);
                    assert_eq!(d as u64 >> 2, parent);
                }
            }
            // Consecutive cells are neighbours.
            for w in seen.windows(2) {
                let ((ax, ay), (bx, by)) = (w[0].unwrap(), w[1].unwrap());
                assert_eq!(ax.abs_diff(bx) + ay.abs_diff(by), 1);
            }
        }
        assert_eq!(hilbert_distance(16, 65535, 0), u32::MAX as u64);
        let d = hilbert_distance(16, 12345, 54321);
        assert_eq!(d >> 8, hilbert_distance(12, 12345 >> 4, 54321 >> 4));
    }

    #[test]
    fn order_sorts_by_distance_with_left_out_rows_last() {
        let (x, y) = points(20_000, 1);
        let order = RowOrder::hilbert(&x, &y).unwrap();
        assert_eq!(RowOrder::from_order(order.order().to_vec()).unwrap(), order);
        let curve = HilbertCurve::of(&x, &y).unwrap();
        let d = curve.distances(&x, &y).unwrap();
        let keys: Vec<(u64, u32)> = order.order().iter().map(|&i| (d[i as usize], i)).collect();
        assert!(keys.windows(2).all(|w| w[0] < w[1]));
        let nan = x.iter().filter(|v| v.is_nan()).count();
        assert!(keys[keys.len() - nan..].iter().all(|k| k.0 == u64::MAX));
    }

    #[test]
    fn level_zero_holds_every_point_in_one_cell() {
        let x = vec![0.0f64, 1.0, 2.0];
        let order = RowOrder::hilbert(&x, &x).unwrap();
        let (xs, ys) = (order.apply(&x).unwrap(), order.apply(&x).unwrap());
        for index in [
            HilbertIndex::new(&xs, &ys).unwrap(),
            HilbertIndex::with_level(&xs, &ys, 0).unwrap(),
        ] {
            let all = Rect::new(-1.0, -1.0, 3.0, 3.0);
            assert_eq!(index.rows(&xs, &ys, &all).unwrap(), vec![0, 1, 2]);
            let one = Rect::new(0.5, 0.5, 1.5, 1.5);
            assert_eq!(index.count(&xs, &ys, &one, None).unwrap(), 1);
        }
    }

    #[test]
    fn queries_match_the_scan() {
        let (x, y) = sorted(60_000, 2);
        let index = HilbertIndex::new(&x, &y).unwrap();
        assert_eq!(index.indexed(), x.iter().filter(|v| v.is_finite()).count());
        let poly =
            Polygon::from_rings([[[-1.5e7, 3.2e6], [1.5e7, 3.5e6], [0.0, 6.5e6], [-1e7, 5e6]]])
                .unwrap();
        let circle = Circle::new(-1.8e7, 3.2e6, 1.5e6).unwrap();
        let mut regions: Vec<Box<dyn Region>> = rects()
            .into_iter()
            .map(|r| Box::new(r) as Box<dyn Region>)
            .collect();
        regions.push(Box::new(poly));
        regions.push(Box::new(circle));
        for region in &regions {
            let expect = scan(&x, &y, region.as_ref());
            assert_eq!(index.rows(&x, &y, region.as_ref()).unwrap(), expect);
            assert_eq!(
                index.count(&x, &y, region.as_ref(), None).unwrap(),
                expect.len()
            );
            let mut w = vec![0u64; words_for(x.len())];
            assert_eq!(
                index.select(&x, &y, region.as_ref(), &mut w).unwrap(),
                expect.len()
            );
            assert_eq!(
                Selection::from_words(x.len(), w).unwrap().to_indices(),
                expect
            );

            let ranges = index.ranges(region.as_ref());
            assert!(ranges.windows(2).all(|w| w[0].end <= w[1].start));
            for r in ranges.iter().filter(|r| r.inside) {
                assert!((r.start..r.end).all(|i| expect.binary_search(&i).is_ok()));
            }
            let cover = index.cover(region.as_ref());
            assert!(cover.windows(2).all(|w| w[0].end < w[1].start));
            assert!(cover.len() <= ranges.len());
            for &i in &expect {
                assert!(cover.iter().any(|r| r.start <= i && i < r.end));
            }
        }
        let limited = index.count(&x, &y, &rects()[1], Some(100)).unwrap();
        assert!(limited > 100);
    }

    #[test]
    fn nearest_matches_grid_index() {
        let (x, y) = sorted(30_000, 3);
        let index = HilbertIndex::new(&x, &y).unwrap();
        let grid = GridIndex::new(&x, &y).unwrap();
        for (px, py, k, max) in [
            (-1.9e7, 3.1e6, 10, None),
            (0.0, 5e6, 1, None),
            (1.9e7, 6.9e6, 50, Some(1e6)),
            (5e7, 0.0, 3, None),
        ] {
            assert_eq!(
                index.nearest(&x, &y, px, py, k, max).unwrap(),
                grid.nearest(&x, &y, px, py, k, max).unwrap()
            );
        }
    }

    #[test]
    fn unsorted_columns_are_refused() {
        let (x, y) = points(10_000, 4);
        assert!(HilbertIndex::new(&x, &y).is_err());
        let (mut xs, ys) = sorted(10_000, 4);
        assert!(HilbertIndex::new(&xs, &ys).is_ok());
        // A NaN before the end breaks the order.
        xs[10] = f64::NAN;
        assert!(HilbertIndex::new(&xs, &ys).is_err());
        // So does a whole scan chunk of NaN rows before finite ones.
        let (mut xs, mut ys) = sorted(1 << 17, 5);
        let n = xs.iter().filter(|v| v.is_finite()).count();
        let chunk = 1 << 16;
        xs.splice(chunk..chunk, std::iter::repeat_n(f64::NAN, chunk));
        ys.splice(chunk..chunk, std::iter::repeat_n(0.0, chunk));
        assert!(n > chunk);
        assert!(HilbertIndex::new(&xs, &ys).is_err());
    }

    #[test]
    fn small_and_degenerate() {
        let index = HilbertIndex::new::<f32>(&[], &[]).unwrap();
        assert_eq!(index.indexed(), 0);
        assert!(index.extent().is_none());
        assert!(index
            .rows::<f32, _>(&[], &[], &Rect::new(0.0, 0.0, 1.0, 1.0))
            .unwrap()
            .is_empty());
        assert!(index
            .nearest::<f32>(&[], &[], 0.0, 0.0, 3, None)
            .unwrap()
            .is_empty());

        // Every point on one vertical line.
        let x = vec![2.0_f32; 100];
        let y: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let order = RowOrder::hilbert(&x, &y).unwrap();
        let (xs, ys) = (order.apply(&x).unwrap(), order.apply(&y).unwrap());
        let index = HilbertIndex::with_level(&xs, &ys, 3).unwrap();
        let rect = Rect::new(1.0, 10.0, 3.0, 19.5);
        assert_eq!(index.count(&xs, &ys, &rect, None).unwrap(), 10);
        assert_eq!(
            index.rows(&xs, &ys, &rect).unwrap(),
            scan_f32(&xs, &ys, &rect)
        );
        assert!(HilbertIndex::with_level(&xs, &ys, 13).is_err());
    }

    fn scan_f32(x: &[f32], y: &[f32], region: &Rect) -> Vec<u32> {
        let mut w = vec![0u64; words_for(x.len())];
        GridIndex::select_scan(x, y, region, &mut w).unwrap();
        Selection::from_words(x.len(), w).unwrap().to_indices()
    }

    #[test]
    fn partitions_bound_their_rows() {
        let (x, y) = sorted(70_001, 5);
        let parts = partitions(&x, &y, 4096).unwrap();
        assert_eq!(parts.len(), 70_001usize.div_ceil(4096));
        assert_eq!(parts.last().unwrap().end, 70_001);
        for p in &parts {
            for i in p.start..p.end {
                if x[i].is_finite() {
                    assert!(p.bounds.contains(x[i], y[i]));
                }
            }
        }
        // Sorted chunks are compact: much smaller than the extent on average.
        let e = extent_of(&x, &y);
        let area = |r: &Rect| (r.x1 - r.x0).max(0.0) * (r.y1 - r.y0).max(0.0);
        let mean: f64 = parts.iter().map(|p| area(&p.bounds)).sum::<f64>() / parts.len() as f64;
        assert!(mean < area(&e) / 4.0);
        assert!(partitions(&x, &y, 0).is_err());
    }

    /// Above the parallel thresholds of the sort, the index build and select.
    #[test]
    fn parallel_paths_match() {
        let (x, y) = sorted(2_000_000, 6);
        let index = HilbertIndex::new(&x, &y).unwrap();
        let rect = Rect::new(-1.9e7, 3.01e6, 1.5e7, 6.9e6);
        let expect = scan(&x, &y, &rect);
        assert!(expect.len() > 1 << 20);
        let mut w = vec![0u64; words_for(x.len())];
        assert_eq!(index.select(&x, &y, &rect, &mut w).unwrap(), expect.len());
        assert_eq!(
            Selection::from_words(x.len(), w).unwrap().to_indices(),
            expect
        );
        assert_eq!(index.rows(&x, &y, &rect).unwrap(), expect);
    }
}
