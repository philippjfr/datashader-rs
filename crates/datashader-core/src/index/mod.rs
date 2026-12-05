//! A spatial index over point coordinates for selection queries.
//!
//! [`GridIndex`] buckets the points into a uniform grid whose cells are numbered in Morton
//! (Z) order, so every aligned block of cells, down to a single cell, holds a contiguous
//! run of a row permutation. A query walks that implicit binary tree of blocks: blocks
//! entirely inside the query region are bulk-set, blocks entirely outside are skipped and
//! only the points of blocks on the boundary are tested.
//!
//! The index stores a `u32` permutation (4 bytes per point) and one `u32` offset per cell,
//! about half a byte per point at the default resolution. It does not keep the coordinates:
//! every query takes the same `x` and `y` slices the index was built from.
//!
//! Selections are written into a bitmask of little-endian `u64` words, bit `i` of word
//! `i / 64` standing for row `i`, which is the layout of the selection bitmask type. Queries
//! only set bits, so several queries into the same words take their union.

mod polygon;
mod region;

use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub use polygon::Polygon;
pub use region::{Circle, Coverage, Rect, Region};

use crate::{check_len, Error, Float};

/// Blocks with this many points or fewer are tested point by point rather than split.
const LEAF_POINTS: u32 = 32;

/// Average points per cell that [`GridIndex::new`] aims for.
pub const DEFAULT_POINTS_PER_CELL: usize = 8;

/// Most cells (and `u32` offsets) a grid gets: 2^24 cells, 64 MB of offsets.
const MAX_CELL_BITS: u32 = 24;

/// Number of `u64` words a bitmask over `len` rows needs.
pub const fn words_for(len: usize) -> usize {
    len.div_ceil(64)
}

#[inline(always)]
fn set_bit(words: &mut [u64], i: u32) {
    words[(i >> 6) as usize] |= 1u64 << (i & 63);
}

/// Points bucketed into a Morton-ordered uniform grid. See the [module docs](self).
#[derive(Clone, Debug)]
pub struct GridIndex {
    len: usize,
    /// Extent of the finite points; the grid spans it exactly.
    extent: Rect,
    /// Bits of the cell column (`kx`) and row (`ky`); the grid is `2^kx` by `2^ky`.
    kx: u32,
    ky: u32,
    sx: f64,
    sy: f64,
    /// How far a point can fall outside the cell it was assigned to through rounding, with a
    /// wide margin. Blocks are widened by it before they are classified.
    eps_x: f64,
    eps_y: f64,
    perm: Vec<u32>,
    /// `offsets[key]..offsets[key + 1]` is the range of `perm` in cell `key`.
    offsets: Vec<u32>,
}

impl GridIndex {
    /// Builds the index with about [`DEFAULT_POINTS_PER_CELL`] points per cell.
    ///
    /// Points with a NaN or infinite coordinate are left out and never selected. Fails if
    /// `x` and `y` differ in length or there are `u32::MAX` points or more.
    pub fn new<T: Float>(x: &[T], y: &[T]) -> Result<Self, Error> {
        Self::with_cells(x, y, x.len() / DEFAULT_POINTS_PER_CELL)
    }

    /// Builds the index with about `cells` grid cells (rounded to a power of two, at most
    /// 2^24), split between the axes to keep cells roughly square in data units.
    pub fn with_cells<T: Float>(x: &[T], y: &[T], cells: usize) -> Result<Self, Error> {
        check_len("y", y.len(), x.len())?;
        let len = x.len();
        if len >= u32::MAX as usize {
            return Err(Error::InvalidQuery(format!(
                "the index holds fewer than 2^32 - 1 points, got {len}"
            )));
        }
        let mut extent = Rect::new(
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        );
        for (xi, yi) in x.iter().zip(y) {
            let (xi, yi) = (xi.to_f64(), yi.to_f64());
            if xi.is_finite() && yi.is_finite() {
                extent.x0 = extent.x0.min(xi);
                extent.x1 = extent.x1.max(xi);
                extent.y0 = extent.y0.min(yi);
                extent.y1 = extent.y1.max(yi);
            }
        }
        let (w, h) = (extent.x1 - extent.x0, extent.y1 - extent.y0);
        let (kx, ky) = if extent.x0 > extent.x1 {
            (0, 0)
        } else {
            split_bits(cells, w, h)
        };
        let scale = |k: u32, size: f64| {
            if size > 0.0 {
                (1u64 << k) as f64 / size
            } else {
                0.0
            }
        };
        let eps = |lo: f64, hi: f64, k: u32| {
            let cell = (hi - lo) / (1u64 << k) as f64;
            cell * 1e-6 + (lo.abs().max(hi.abs())) * 64.0 * f64::EPSILON
        };
        let mut index = Self {
            len,
            extent,
            kx,
            ky,
            sx: scale(kx, w),
            sy: scale(ky, h),
            eps_x: if w >= 0.0 {
                eps(extent.x0, extent.x1, kx)
            } else {
                0.0
            },
            eps_y: if h >= 0.0 {
                eps(extent.y0, extent.y1, ky)
            } else {
                0.0
            },
            perm: Vec::new(),
            offsets: Vec::new(),
        };
        index.sort(x, y);
        Ok(index)
    }

    /// Counting sort of the finite points by cell key.
    fn sort<T: Float>(&mut self, x: &[T], y: &[T]) {
        let ncells = 1usize << (self.kx + self.ky);
        let keys = self.keys(x, y);
        let mut offsets = vec![0u32; ncells + 1];
        for &k in &keys {
            if k != u32::MAX {
                offsets[k as usize + 1] += 1;
            }
        }
        for c in 0..ncells {
            offsets[c + 1] += offsets[c];
        }
        let mut fill = offsets[..ncells].to_vec();
        let mut perm = vec![0u32; offsets[ncells] as usize];
        for (i, &k) in keys.iter().enumerate() {
            if k != u32::MAX {
                let f = &mut fill[k as usize];
                perm[*f as usize] = i as u32;
                *f += 1;
            }
        }
        self.perm = perm;
        self.offsets = offsets;
    }

    /// Cell key of every point, `u32::MAX` for points left out.
    fn keys<T: Float>(&self, x: &[T], y: &[T]) -> Vec<u32> {
        let key = |(xi, yi): (&T, &T)| self.key_of(xi.to_f64(), yi.to_f64());
        #[cfg(feature = "parallel")]
        if x.len() >= 1 << 16 {
            use rayon::prelude::*;
            return x.par_iter().zip(y.par_iter()).map(key).collect();
        }
        x.iter().zip(y).map(key).collect()
    }

    #[inline]
    fn key_of(&self, x: f64, y: f64) -> u32 {
        if !(x.is_finite() && y.is_finite()) {
            return u32::MAX;
        }
        let cell = |v: f64, lo: f64, s: f64, k: u32| {
            let c = (v - lo) * s;
            (c as u32).min((1u32 << k) - 1)
        };
        let cx = cell(x, self.extent.x0, self.sx, self.kx);
        let cy = cell(y, self.extent.y0, self.sy, self.ky);
        morton(cx, cy, self.kx, self.ky)
    }

    /// Rows indexed, including the points left out.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Points in the index: those with finite coordinates.
    pub fn indexed(&self) -> usize {
        self.perm.len()
    }

    /// `[width, height]` of the grid in cells.
    pub fn grid_shape(&self) -> [usize; 2] {
        [1 << self.kx, 1 << self.ky]
    }

    /// Extent of the indexed points, or `None` if there are none.
    pub fn extent(&self) -> Option<Rect> {
        (self.indexed() > 0).then_some(self.extent)
    }

    /// Heap bytes held by the index.
    pub fn bytes(&self) -> usize {
        4 * (self.perm.len() + self.offsets.len())
    }

    fn check_query<T: Float>(&self, x: &[T], y: &[T], words: &[u64]) -> Result<(), Error> {
        check_len("x", x.len(), self.len)?;
        check_len("y", y.len(), self.len)?;
        if words.len() < words_for(self.len) {
            return Err(Error::LengthMismatch {
                name: "words",
                len: words.len(),
                expected: words_for(self.len),
            });
        }
        Ok(())
    }

    /// Sets the bit of every point in `rect` (bounds included) and returns how many points
    /// matched.
    pub fn select_box<T: Float>(
        &self,
        x: &[T],
        y: &[T],
        rect: Rect,
        words: &mut [u64],
    ) -> Result<usize, Error> {
        self.select(x, y, &rect, words)
    }

    /// Sets the bit of every point inside `polygon` (even-odd rule, see [`Polygon`]).
    pub fn select_polygon<T: Float>(
        &self,
        x: &[T],
        y: &[T],
        polygon: &Polygon,
        words: &mut [u64],
    ) -> Result<usize, Error> {
        self.select(x, y, polygon, words)
    }

    /// Sets the bit of every point within Euclidean distance `r` of `(cx, cy)`, in data
    /// units, boundary included.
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

    /// Sets the bit of every point in `region` and returns how many points matched (whether
    /// or not their bit was already set).
    ///
    /// `x` and `y` must be the slices the index was built from; other slices of the same
    /// length give wrong selections but never touch memory out of bounds.
    pub fn select<T: Float, R: Region + ?Sized>(
        &self,
        x: &[T],
        y: &[T],
        region: &R,
        words: &mut [u64],
    ) -> Result<usize, Error> {
        self.check_query(x, y, words)?;
        if self.perm.is_empty() {
            return Ok(0);
        }
        if let Some(b) = region.bounds() {
            if b.disjoint(&self.extent) {
                return Ok(0);
            }
        }
        let mut q = Query {
            index: self,
            x,
            y,
            region,
            words,
            count: 0,
        };
        q.visit(0, self.kx + self.ky);
        Ok(q.count)
    }

    /// The reference `select` is tested and benchmarked against: every point tested.
    pub fn select_scan<T: Float, R: Region + ?Sized>(
        x: &[T],
        y: &[T],
        region: &R,
        words: &mut [u64],
    ) -> Result<usize, Error> {
        check_len("y", y.len(), x.len())?;
        if words.len() < words_for(x.len()) {
            return Err(Error::LengthMismatch {
                name: "words",
                len: words.len(),
                expected: words_for(x.len()),
            });
        }
        let mut count = 0;
        for (i, (xi, yi)) in x.iter().zip(y).enumerate() {
            let (xi, yi) = (xi.to_f64(), yi.to_f64());
            if xi.is_finite() && yi.is_finite() && region.contains(xi, yi) {
                set_bit(words, i as u32);
                count += 1;
            }
        }
        Ok(count)
    }

    /// Rows of the `k` points nearest to `(px, py)` by Euclidean distance, nearest first,
    /// ties broken by row. With `max_dist`, only points at most that far away.
    pub fn nearest<T: Float>(
        &self,
        x: &[T],
        y: &[T],
        px: f64,
        py: f64,
        k: usize,
        max_dist: Option<f64>,
    ) -> Result<Vec<u32>, Error> {
        check_len("x", x.len(), self.len)?;
        check_len("y", y.len(), self.len)?;
        if !(px.is_finite() && py.is_finite()) || max_dist.is_some_and(|d| d.is_nan() || d < 0.0) {
            return Err(Error::InvalidQuery(
                "nearest needs a finite point and max_dist >= 0".into(),
            ));
        }
        let limit = max_dist.map_or(f64::INFINITY, |d| d * d);
        if k == 0 || self.perm.is_empty() {
            return Ok(Vec::new());
        }
        // `k` comes from callers unchecked: never reserve more than the points there are.
        let k = k.min(self.perm.len());
        let mut best: BinaryHeap<Near> = BinaryHeap::with_capacity(k + 1);
        let mut blocks = BinaryHeap::new();
        blocks.push(std::cmp::Reverse(Block {
            d2: 0.0,
            start: 0,
            bits: self.kx + self.ky,
        }));
        while let Some(std::cmp::Reverse(b)) = blocks.pop() {
            if b.d2 > limit || (best.len() == k && b.d2 > best.peek().unwrap().d2) {
                break;
            }
            let (lo, hi) = self.range(b.start, b.bits);
            if b.bits == 0 || hi - lo <= LEAF_POINTS {
                for &i in &self.perm[lo as usize..hi as usize] {
                    let (dx, dy) = (x[i as usize].to_f64() - px, y[i as usize].to_f64() - py);
                    let cand = Near {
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
            let half = 1u32 << (b.bits - 1);
            for start in [b.start, b.start + half] {
                let (lo, hi) = self.range(start, b.bits - 1);
                if lo < hi {
                    let (d2, _) = region::rect_dist2(&self.block_rect(start, b.bits - 1), px, py);
                    blocks.push(std::cmp::Reverse(Block {
                        d2,
                        start,
                        bits: b.bits - 1,
                    }));
                }
            }
        }
        // Popping the max-heap rather than `into_sorted_vec` keeps a slice sort out of WASM
        // builds.
        let mut rows = vec![0u32; best.len()];
        for slot in rows.iter_mut().rev() {
            *slot = best.pop().unwrap().row;
        }
        Ok(rows)
    }

    /// Range of `perm` in the block of `2^bits` cells starting at key `start`.
    #[inline]
    fn range(&self, start: u32, bits: u32) -> (u32, u32) {
        let end = start as usize + (1usize << bits);
        (self.offsets[start as usize], self.offsets[end])
    }

    /// Data-space rectangle of a block, widened by the rounding margin.
    fn block_rect(&self, start: u32, bits: u32) -> Rect {
        let (cx, cy) = demorton(start, self.kx, self.ky);
        let (bx, by) = block_bits(bits, self.kx, self.ky);
        let edge = |c: u32, b: u32, lo: f64, s: f64, eps: f64| {
            if s == 0.0 {
                // Zero-width extent: one cell at `lo`.
                return (lo - eps, lo + eps);
            }
            let a = lo + c as f64 / s;
            let z = lo + (c as u64 + (1u64 << b)) as f64 / s;
            (a - eps, z + eps)
        };
        let (x0, x1) = edge(cx, bx, self.extent.x0, self.sx, self.eps_x);
        let (y0, y1) = edge(cy, by, self.extent.y0, self.sy, self.eps_y);
        Rect::new(x0, y0, x1, y1)
    }
}

struct Query<'a, T, R: ?Sized> {
    index: &'a GridIndex,
    x: &'a [T],
    y: &'a [T],
    region: &'a R,
    words: &'a mut [u64],
    count: usize,
}

impl<T: Float, R: Region + ?Sized> Query<'_, T, R> {
    /// Recursion depth is at most `kx + ky <= 24`.
    fn visit(&mut self, start: u32, bits: u32) {
        let (lo, hi) = self.index.range(start, bits);
        if lo == hi {
            return;
        }
        let rows = &self.index.perm[lo as usize..hi as usize];
        match self.region.classify(&self.index.block_rect(start, bits)) {
            Coverage::Outside => {}
            Coverage::Inside => {
                for &i in rows {
                    set_bit(self.words, i);
                }
                self.count += rows.len();
            }
            Coverage::Partial if bits == 0 || hi - lo <= LEAF_POINTS => {
                for &i in rows {
                    let (xi, yi) = (self.x[i as usize].to_f64(), self.y[i as usize].to_f64());
                    if self.region.contains(xi, yi) {
                        set_bit(self.words, i);
                        self.count += 1;
                    }
                }
            }
            Coverage::Partial => {
                let half = 1u32 << (bits - 1);
                self.visit(start, bits - 1);
                self.visit(start + half, bits - 1);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Block {
    d2: f64,
    start: u32,
    bits: u32,
}

impl PartialEq for Block {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Block {}
impl PartialOrd for Block {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Block {
    fn cmp(&self, other: &Self) -> Ordering {
        self.d2
            .total_cmp(&other.d2)
            .then(self.start.cmp(&other.start))
            .then(self.bits.cmp(&other.bits))
    }
}

/// A kNN candidate, ordered by distance and then row so ties resolve like a stable sort.
#[derive(Clone, Copy, Debug)]
struct Near {
    d2: f64,
    row: u32,
}

impl PartialEq for Near {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Near {}
impl PartialOrd for Near {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Near {
    fn cmp(&self, other: &Self) -> Ordering {
        self.d2.total_cmp(&other.d2).then(self.row.cmp(&other.row))
    }
}

/// Splits about `cells` cells into `2^kx` columns and `2^ky` rows with roughly square cells.
fn split_bits(cells: usize, w: f64, h: f64) -> (u32, u32) {
    let total = (cells.max(1) as f64)
        .log2()
        .round()
        .clamp(0.0, MAX_CELL_BITS as f64) as u32;
    // The extent of finite points: w and h are finite and >= 0.
    match (w > 0.0, h > 0.0) {
        (false, false) => return (0, 0),
        (true, false) => return (total, 0),
        (false, true) => return (0, total),
        (true, true) => {}
    }
    // kx - ky ~ log2(w / h), kx + ky = total.
    let diff = (w / h).log2();
    let kx = ((total as f64 + diff) / 2.0)
        .round()
        .clamp(0.0, total as f64) as u32;
    (kx, total - kx)
}

/// Bits of the block's x and y extent for a block of `2^bits` cells.
///
/// The low `2 * min(kx, ky)` key bits interleave x (even) and y (odd); the bits above belong
/// to the longer axis alone.
#[inline]
fn block_bits(bits: u32, kx: u32, ky: u32) -> (u32, u32) {
    let m = kx.min(ky);
    if bits <= 2 * m {
        (bits.div_ceil(2), bits / 2)
    } else if kx > ky {
        (m + bits - 2 * m, m)
    } else {
        (m, m + bits - 2 * m)
    }
}

#[inline]
fn spread(v: u32) -> u64 {
    let mut v = v as u64 & 0xffff_ffff;
    v = (v | (v << 16)) & 0x0000_ffff_0000_ffff;
    v = (v | (v << 8)) & 0x00ff_00ff_00ff_00ff;
    v = (v | (v << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
    v = (v | (v << 2)) & 0x3333_3333_3333_3333;
    v = (v | (v << 1)) & 0x5555_5555_5555_5555;
    v
}

#[inline]
fn compact(mut v: u64) -> u32 {
    v &= 0x5555_5555_5555_5555;
    v = (v | (v >> 1)) & 0x3333_3333_3333_3333;
    v = (v | (v >> 2)) & 0x0f0f_0f0f_0f0f_0f0f;
    v = (v | (v >> 4)) & 0x00ff_00ff_00ff_00ff;
    v = (v | (v >> 8)) & 0x0000_ffff_0000_ffff;
    v = (v | (v >> 16)) & 0x0000_0000_ffff_ffff;
    v as u32
}

#[inline]
fn morton(cx: u32, cy: u32, kx: u32, ky: u32) -> u32 {
    let m = kx.min(ky);
    let mask = (1u32 << m) - 1;
    let low = spread(cx & mask) | (spread(cy & mask) << 1);
    let high = if kx > ky { cx >> m } else { cy >> m };
    ((high as u64) << (2 * m) | low) as u32
}

#[inline]
fn demorton(key: u32, kx: u32, ky: u32) -> (u32, u32) {
    let m = kx.min(ky);
    let low = key as u64 & ((1u64 << (2 * m)) - 1);
    let (mut cx, mut cy) = (compact(low), compact(low >> 1));
    let high = (key as u64 >> (2 * m)) as u32;
    if kx > ky {
        cx |= high << m;
    } else {
        cy |= high << m;
    }
    (cx, cy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morton_roundtrip() {
        for (kx, ky) in [(0, 0), (3, 3), (5, 2), (1, 6), (12, 12)] {
            let mut seen = vec![false; 1 << (kx + ky)];
            for cx in 0..(1u32 << kx).min(64) {
                for cy in 0..(1u32 << ky).min(64) {
                    let k = morton(cx, cy, kx, ky);
                    assert_eq!(demorton(k, kx, ky), (cx, cy));
                    if kx + ky <= 12 {
                        assert!(!seen[k as usize]);
                        seen[k as usize] = true;
                    }
                }
            }
        }
    }

    #[test]
    fn blocks_are_aligned_rectangles() {
        let (kx, ky) = (5, 2);
        for bits in 0..=(kx + ky) {
            let (bx, by) = block_bits(bits, kx, ky);
            assert_eq!(bx + by, bits);
            for start in (0..1u32 << (kx + ky)).step_by(1 << bits) {
                let (x0, y0) = demorton(start, kx, ky);
                for k in start..start + (1 << bits) {
                    let (cx, cy) = demorton(k, kx, ky);
                    assert!(cx >= x0 && cx < x0 + (1 << bx));
                    assert!(cy >= y0 && cy < y0 + (1 << by));
                }
            }
        }
    }
}
