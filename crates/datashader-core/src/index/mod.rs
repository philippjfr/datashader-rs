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
//!
//! With the `parallel` feature, large builds and queries use rayon's thread pool: the build
//! is a two-level parallel counting sort, and a query walks the top of the block tree on
//! the calling thread, then hands the blocks it found (fully inside runs, split into
//! pieces, and boundary subtrees) to the pool. The rows of a block are scattered over the
//! whole bitmask, so rather than have every thread OR into every word (atomics on shared
//! cache lines scale poorly), the threads first partition the selected rows by row range,
//! and then each range's words are set by one thread.

mod geographic;
mod haversine;
mod hilbert;
mod order;
mod polygon;
mod readers;
mod region;

use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub use geographic::Geographic;
pub use haversine::{Coordinates, Haversine};
pub use hilbert::{
    aligned_partitions, hilbert_distance, partitions, HilbertCurve, HilbertIndex, RowPartition,
    RowRange, HILBERT_BITS,
};
pub use order::RowOrder;
pub use polygon::Polygon;
pub use readers::PolygonRings;
pub use region::{Circle, Coverage, Rect, Region};

use crate::{check_len, Error, Float};

/// Blocks with this many points or fewer are tested point by point rather than split.
const LEAF_POINTS: u32 = 32;

/// Average points per cell that [`GridIndex::new`] aims for.
pub const DEFAULT_POINTS_PER_CELL: usize = 8;

/// Most cells (and `u32` offsets) a grid gets: 2^24 cells, 64 MB of offsets.
const MAX_CELL_BITS: u32 = 24;

/// Fewest indexed points for a parallel build.
#[cfg(feature = "parallel")]
const PAR_BUILD_MIN: usize = 1 << 18;

/// Fewest rows for parallel key computation, ordering, partitioning and queries.
#[cfg(feature = "parallel")]
const PAR_MIN: usize = 1 << 16;

/// Least estimated work for a parallel query, in rows of fully inside runs: below it, the
/// pool's overhead (waking threads, partitioning rows) is more than it saves.
#[cfg(feature = "parallel")]
const PAR_QUERY_WORK: usize = 1 << 20;

/// Cost of a point in a boundary block relative to one in a fully inside run: it may be
/// tested against the region, and its coordinates are read from scattered rows.
#[cfg(feature = "parallel")]
const BOUNDARY_WEIGHT: usize = 8;

/// A parallel query plans blocks down to `2^PLAN_LEVELS` blocks below the root; deeper
/// boundary blocks are walked by the pool.
#[cfg(feature = "parallel")]
const PLAN_LEVELS: u32 = 12;

/// Fully inside runs are cut into pieces of at most this many rows for the pool.
#[cfg(feature = "parallel")]
const PAR_RUN: u32 = 1 << 14;

/// About this many row ranges in a parallel query's partition, so each range's words
/// (at 1e8 rows, 48 KB) stay in cache while they are set.
#[cfg(feature = "parallel")]
const PAR_RANGE_BITS: u32 = 8;

/// Number of `u64` words a bitmask over `len` rows needs.
pub const fn words_for(len: usize) -> usize {
    len.div_ceil(64)
}

#[inline(always)]
fn set_bit(words: &mut [u64], i: u32) {
    words[(i >> 6) as usize] |= 1u64 << (i & 63);
}

/// Where a query puts the rows it selects.
trait Sink {
    fn set(&mut self, rows: impl Iterator<Item = u32>);
}

/// Sets the bits directly, one OR per run of rows in the same word.
impl Sink for &mut [u64] {
    #[inline]
    fn set(&mut self, rows: impl Iterator<Item = u32>) {
        let (mut word, mut mask) = (usize::MAX, 0u64);
        for i in rows {
            let w = (i >> 6) as usize;
            if w != word {
                if mask != 0 {
                    self[word] |= mask;
                }
                (word, mask) = (w, 0);
            }
            mask |= 1u64 << (i & 63);
        }
        if mask != 0 {
            self[word] |= mask;
        }
    }
}

impl Sink for Vec<u32> {
    #[inline]
    fn set(&mut self, rows: impl Iterator<Item = u32>) {
        self.extend(rows);
    }
}

/// One worker's selected rows, split by row range (`row >> shift`).
#[cfg(feature = "parallel")]
struct Partition {
    shift: u32,
    lists: Vec<Vec<u32>>,
}

#[cfg(feature = "parallel")]
impl Sink for Partition {
    #[inline]
    fn set(&mut self, rows: impl Iterator<Item = u32>) {
        for i in rows {
            self.lists[(i >> self.shift) as usize].push(i);
        }
    }
}

fn check_words(words: &[u64], len: usize) -> Result<(), Error> {
    if words.len() < words_for(len) {
        return Err(Error::LengthMismatch {
            name: "words",
            len: words.len(),
            expected: words_for(len),
        });
    }
    Ok(())
}

fn check_max_points(len: usize) -> Result<(), Error> {
    if len >= u32::MAX as usize {
        return Err(Error::InvalidQuery(format!(
            "the index holds fewer than 2^32 - 1 points, got {len}"
        )));
    }
    Ok(())
}

#[cfg(feature = "parallel")]
fn use_pool(work: usize, min: usize) -> bool {
    work >= min && rayon::current_num_threads() > 1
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
        check_max_points(len)?;
        let extent = extent_of(x, y);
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
        let keys = self.keys(x, y);
        let bits = self.kx + self.ky;
        #[cfg(feature = "parallel")]
        if use_pool(keys.len(), PAR_BUILD_MIN) {
            (self.perm, self.offsets) = counting_sort_par(&keys, bits);
            return;
        }
        (self.perm, self.offsets) = counting_sort(&keys, bits);
    }

    /// Cell key of every point, `u32::MAX` for points left out.
    fn keys<T: Float>(&self, x: &[T], y: &[T]) -> Vec<u32> {
        let key = |(xi, yi): (&T, &T)| self.key_of(xi.to_f64(), yi.to_f64());
        #[cfg(feature = "parallel")]
        if x.len() >= PAR_MIN {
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

    fn check_xy<T: Float>(&self, x: &[T], y: &[T]) -> Result<(), Error> {
        check_len("x", x.len(), self.len)?;
        check_len("y", y.len(), self.len)
    }

    fn check_query<T: Float>(&self, x: &[T], y: &[T], words: &[u64]) -> Result<(), Error> {
        self.check_xy(x, y)?;
        check_words(words, self.len)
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
        #[cfg(feature = "parallel")]
        if use_pool(self.perm.len(), PAR_MIN) {
            return Ok(self.select_par(x, y, region, words, PAR_QUERY_WORK));
        }
        let mut q = Query {
            index: self,
            x,
            y,
            region,
            sink: words,
            count: 0,
        };
        q.visit(0, self.kx + self.ky);
        Ok(q.count)
    }

    /// Plans the top of the block tree, then runs the plan on the pool if it holds enough
    /// candidate points and on this thread otherwise.
    #[cfg(feature = "parallel")]
    fn select_par<T: Float, R: Region + ?Sized>(
        &self,
        x: &[T],
        y: &[T],
        region: &R,
        words: &mut [u64],
        min_work: usize,
    ) -> usize {
        use rayon::prelude::*;

        let bits = self.kx + self.ky;
        let mut plan = Vec::new();
        self.plan(region, 0, bits, bits.saturating_sub(PLAN_LEVELS), &mut plan);
        let work: usize = plan.iter().map(|t| t.work(self)).sum();
        if !use_pool(work, min_work) {
            let mut q = Query {
                index: self,
                x,
                y,
                region,
                sink: words,
                count: 0,
            };
            for t in plan {
                q.run(t);
            }
            return q.count;
        }
        let mut tasks = Vec::with_capacity(plan.len());
        for t in plan {
            match t {
                Task::Run(lo, hi) => {
                    let mut a = lo;
                    while a < hi {
                        let b = hi.min(a.saturating_add(PAR_RUN));
                        tasks.push(Task::Run(a, b));
                        a = b;
                    }
                }
                Task::Block(..) => tasks.push(t),
            }
        }
        // Ranges of `2^shift` rows, a whole number of words each.
        let shift = (usize::BITS - (self.len - 1).leading_zeros())
            .saturating_sub(PAR_RANGE_BITS)
            .max(6);
        let ranges = ((self.len - 1) >> shift) + 1;
        // One partition per group of tasks with about equal work: rayon's `fold` would make
        // one per split, each with its own `ranges` lists to grow.
        let groups = 2 * rayon::current_num_threads();
        let per_group = work.div_ceil(groups).max(1);
        let mut bounds = vec![0];
        let mut acc = 0;
        for (j, t) in tasks.iter().enumerate() {
            acc += t.work(self);
            if acc >= per_group {
                bounds.push(j + 1);
                acc = 0;
            }
        }
        if *bounds.last().unwrap() != tasks.len() {
            bounds.push(tasks.len());
        }
        let parts: Vec<(Partition, usize)> = bounds
            .par_windows(2)
            .map(|b| {
                let mut q = Query {
                    index: self,
                    x,
                    y,
                    region,
                    sink: Partition {
                        shift,
                        lists: vec![Vec::new(); ranges],
                    },
                    count: 0,
                };
                for &t in &tasks[b[0]..b[1]] {
                    q.run(t);
                }
                (q.sink, q.count)
            })
            .collect();
        let words = &mut words[..words_for(self.len)];
        words
            .par_chunks_mut(1 << (shift - 6))
            .enumerate()
            .for_each(|(r, ws)| {
                let base = r << (shift - 6);
                for (part, _) in &parts {
                    for &i in &part.lists[r] {
                        ws[(i >> 6) as usize - base] |= 1u64 << (i & 63);
                    }
                }
            });
        parts.iter().map(|(_, c)| c).sum()
    }

    /// Classifies blocks down to `cut` bits: fully inside ones become runs, boundary blocks
    /// at `cut` (or small enough to test point by point) become subtrees to walk.
    #[cfg(feature = "parallel")]
    fn plan<R: Region + ?Sized>(
        &self,
        region: &R,
        start: u32,
        bits: u32,
        cut: u32,
        out: &mut Vec<Task>,
    ) {
        let (lo, hi) = self.range(start, bits);
        if lo == hi {
            return;
        }
        match region.classify(&self.block_rect(start, bits)) {
            Coverage::Outside => {}
            Coverage::Inside => out.push(Task::Run(lo, hi)),
            Coverage::Partial if bits <= cut || hi - lo <= LEAF_POINTS => {
                out.push(Task::Block(start, bits))
            }
            Coverage::Partial => {
                let half = 1u32 << (bits - 1);
                self.plan(region, start, bits - 1, cut, out);
                self.plan(region, start + half, bits - 1, cut, out);
            }
        }
    }

    /// The reference `select` is tested and benchmarked against: every point tested.
    pub fn select_scan<T: Float, R: Region + ?Sized>(
        x: &[T],
        y: &[T],
        region: &R,
        words: &mut [u64],
    ) -> Result<usize, Error> {
        check_len("y", y.len(), x.len())?;
        check_words(words, x.len())?;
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

    /// Rows of the points in `region`, grouped by grid cell rather than sorted.
    ///
    /// For queries that hold a small share of the points, where a bitmask over every row
    /// would cost more to clear and scan than the query itself.
    pub fn rows<T: Float, R: Region + ?Sized>(
        &self,
        x: &[T],
        y: &[T],
        region: &R,
    ) -> Result<Vec<u32>, Error> {
        self.check_xy(x, y)?;
        if self.perm.is_empty() || region.bounds().is_some_and(|b| b.disjoint(&self.extent)) {
            return Ok(Vec::new());
        }
        let mut q = Query {
            index: self,
            x,
            y,
            region,
            sink: Vec::new(),
            count: 0,
        };
        q.visit(0, self.kx + self.ky);
        Ok(q.sink)
    }

    /// How many points are in `region`, without selecting them.
    ///
    /// Blocks fully inside the region are counted without visiting their points, so the cost
    /// is the number of points near its boundary. With `limit`, counting stops as soon as the
    /// count exceeds it and a number above `limit` (not the exact count) is returned: enough to
    /// decide whether the rows in a view fit a budget without walking all of them.
    pub fn count<T: Float, R: Region + ?Sized>(
        &self,
        x: &[T],
        y: &[T],
        region: &R,
        limit: Option<usize>,
    ) -> Result<usize, Error> {
        self.check_xy(x, y)?;
        if self.perm.is_empty() {
            return Ok(0);
        }
        if let Some(b) = region.bounds() {
            if b.disjoint(&self.extent) {
                return Ok(0);
            }
        }
        let mut c = Counter {
            index: self,
            x,
            y,
            region,
            limit: limit.unwrap_or(usize::MAX),
            count: 0,
        };
        c.visit(0, self.kx + self.ky);
        Ok(c.count)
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
        self.check_xy(x, y)?;
        nearest_search(
            x,
            y,
            self.perm.len(),
            px,
            py,
            k,
            max_dist,
            (0u32, self.kx + self.ky),
            |(start, bits), push_row, push_child| {
                let (lo, hi) = self.range(start, bits);
                if bits == 0 || hi - lo <= LEAF_POINTS {
                    for &i in &self.perm[lo as usize..hi as usize] {
                        push_row(i);
                    }
                    return;
                }
                let half = 1u32 << (bits - 1);
                for child_start in [start, start + half] {
                    let (lo, hi) = self.range(child_start, bits - 1);
                    if lo < hi {
                        let (d2, _) =
                            region::rect_dist2(&self.block_rect(child_start, bits - 1), px, py);
                        push_child(d2, (child_start, bits - 1));
                    }
                }
            },
        )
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

/// A unit of a parallel query: a range of `perm` fully inside the region, or a boundary
/// block (`start`, `bits`) to walk.
#[cfg(feature = "parallel")]
#[derive(Clone, Copy, Debug)]
enum Task {
    Run(u32, u32),
    Block(u32, u32),
}

#[cfg(feature = "parallel")]
impl Task {
    fn work(&self, index: &GridIndex) -> usize {
        match *self {
            Task::Run(lo, hi) => (hi - lo) as usize,
            Task::Block(start, bits) => {
                let (lo, hi) = index.range(start, bits);
                BOUNDARY_WEIGHT * (hi - lo) as usize
            }
        }
    }
}

struct Query<'a, T, R: ?Sized, S> {
    index: &'a GridIndex,
    x: &'a [T],
    y: &'a [T],
    region: &'a R,
    sink: S,
    count: usize,
}

impl<T: Float, R: Region + ?Sized, S: Sink> Query<'_, T, R, S> {
    #[cfg(feature = "parallel")]
    fn run(&mut self, task: Task) {
        match task {
            Task::Run(lo, hi) => {
                self.sink
                    .set(self.index.perm[lo as usize..hi as usize].iter().copied());
                self.count += (hi - lo) as usize;
            }
            Task::Block(start, bits) => self.visit(start, bits),
        }
    }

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
                self.sink.set(rows.iter().copied());
                self.count += rows.len();
            }
            Coverage::Partial if bits == 0 || hi - lo <= LEAF_POINTS => {
                let (x, y, region) = (self.x, self.y, self.region);
                let mut n = 0;
                self.sink.set(rows.iter().copied().filter(|&i| {
                    let hit = region.contains(x[i as usize].to_f64(), y[i as usize].to_f64());
                    n += hit as usize;
                    hit
                }));
                self.count += n;
            }
            Coverage::Partial => {
                let half = 1u32 << (bits - 1);
                self.visit(start, bits - 1);
                self.visit(start + half, bits - 1);
            }
        }
    }
}

struct Counter<'a, T, R: ?Sized> {
    index: &'a GridIndex,
    x: &'a [T],
    y: &'a [T],
    region: &'a R,
    limit: usize,
    count: usize,
}

impl<T: Float, R: Region + ?Sized> Counter<'_, T, R> {
    /// Recursion depth is at most `kx + ky <= 24`; returns early once over the limit.
    fn visit(&mut self, start: u32, bits: u32) {
        if self.count > self.limit {
            return;
        }
        let (lo, hi) = self.index.range(start, bits);
        if lo == hi {
            return;
        }
        match self.region.classify(&self.index.block_rect(start, bits)) {
            Coverage::Outside => {}
            Coverage::Inside => self.count += (hi - lo) as usize,
            Coverage::Partial if bits == 0 || hi - lo <= LEAF_POINTS => {
                let (x, y, region) = (self.x, self.y, self.region);
                self.count += self.index.perm[lo as usize..hi as usize]
                    .iter()
                    .filter(|&&i| region.contains(x[i as usize].to_f64(), y[i as usize].to_f64()))
                    .count();
            }
            Coverage::Partial => {
                let half = 1u32 << (bits - 1);
                self.visit(start, bits - 1);
                self.visit(start + half, bits - 1);
            }
        }
    }
}

/// Best-first kNN search shared by [`GridIndex`] and [`HilbertIndex`].
#[allow(clippy::too_many_arguments)]
fn nearest_search<T: Float, N>(
    x: &[T],
    y: &[T],
    indexed: usize,
    px: f64,
    py: f64,
    k: usize,
    max_dist: Option<f64>,
    root: N,
    mut step: impl FnMut(N, &mut dyn FnMut(u32), &mut dyn FnMut(f64, N)),
) -> Result<Vec<u32>, Error> {
    if !(px.is_finite() && py.is_finite()) || max_dist.is_some_and(|d| d.is_nan() || d < 0.0) {
        return Err(Error::InvalidQuery(
            "nearest needs a finite point and max_dist >= 0".into(),
        ));
    }
    let limit = max_dist.map_or(f64::INFINITY, |d| d * d);
    if k == 0 || indexed == 0 {
        return Ok(Vec::new());
    }
    // `k` comes from callers unchecked: never reserve more than the points there are.
    let k = k.min(indexed);
    let mut best: BinaryHeap<Near> = BinaryHeap::with_capacity(k + 1);
    let mut queue = BinaryHeap::new();
    queue.push(std::cmp::Reverse(Scored {
        d2: 0.0,
        node: root,
    }));
    while let Some(std::cmp::Reverse(Scored { d2, node })) = queue.pop() {
        if d2 > limit || (best.len() == k && d2 > best.peek().unwrap().d2) {
            break;
        }
        step(
            node,
            &mut |i| {
                let (dx, dy) = (x[i as usize].to_f64() - px, y[i as usize].to_f64() - py);
                let cand = Near {
                    d2: dx * dx + dy * dy,
                    row: i,
                };
                if cand.d2 > limit {
                    return;
                }
                if best.len() < k {
                    best.push(cand);
                } else if cand < *best.peek().unwrap() {
                    best.pop();
                    best.push(cand);
                }
            },
            &mut |cd2, child| {
                queue.push(std::cmp::Reverse(Scored {
                    d2: cd2,
                    node: child,
                }))
            },
        );
    }
    // Popping the max-heap rather than `into_sorted_vec` keeps a slice sort out of WASM
    // builds.
    let mut rows = vec![0u32; best.len()];
    for slot in rows.iter_mut().rev() {
        *slot = best.pop().unwrap().row;
    }
    Ok(rows)
}

#[derive(Clone, Copy, Debug)]
struct Scored<N> {
    d2: f64,
    node: N,
}

impl<N> PartialEq for Scored<N> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl<N> Eq for Scored<N> {}
impl<N> PartialOrd for Scored<N> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<N> Ord for Scored<N> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.d2.total_cmp(&other.d2)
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

/// Extent of the points with finite coordinates; inverted (`x0 > x1`) if there are none.
fn extent_of<T: Float>(x: &[T], y: &[T]) -> Rect {
    let empty = Rect::new(
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    let fold = |mut e: Rect, (xi, yi): (&T, &T)| {
        let (xi, yi) = (xi.to_f64(), yi.to_f64());
        if xi.is_finite() && yi.is_finite() {
            e.x0 = e.x0.min(xi);
            e.x1 = e.x1.max(xi);
            e.y0 = e.y0.min(yi);
            e.y1 = e.y1.max(yi);
        }
        e
    };
    #[cfg(feature = "parallel")]
    if use_pool(x.len(), PAR_BUILD_MIN) {
        use rayon::prelude::*;
        return x.par_iter().zip(y.par_iter()).fold(|| empty, fold).reduce(
            || empty,
            |a, b| {
                Rect::new(
                    a.x0.min(b.x0),
                    a.y0.min(b.y0),
                    a.x1.max(b.x1),
                    a.y1.max(b.y1),
                )
            },
        );
    }
    x.iter().zip(y).fold(empty, fold)
}

/// Stable counting sort of the rows by key (`u32::MAX` left out) into `2^bits` cells:
/// returns the rows in key order and the `2^bits + 1` cell offsets.
fn counting_sort(keys: &[u32], bits: u32) -> (Vec<u32>, Vec<u32>) {
    let ncells = 1usize << bits;
    let mut offsets = vec![0u32; ncells + 1];
    for &k in keys {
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
    (perm, offsets)
}

/// [`counting_sort`] on the pool, with the same result.
///
/// A full per-thread histogram would be `2^bits` counts per thread (64 MB each at 2^24
/// cells), so the sort runs in two levels: rows are scattered by the top bits of their key
/// into coarse buckets (per-chunk histograms, prefix sum, scatter), then each bucket is
/// counting-sorted by the remaining bits on its own. Both levels keep row order within a
/// key, so the permutation matches the serial sort exactly.
#[cfg(feature = "parallel")]
fn counting_sort_par(keys: &[u32], bits: u32) -> (Vec<u32>, Vec<u32>) {
    use rayon::prelude::*;

    let coarse_bits = bits.min(12);
    let shift = bits - coarse_bits;
    let nb = 1usize << coarse_bits;
    let chunk = keys
        .len()
        .div_ceil(4 * rayon::current_num_threads())
        .max(1 << 14);

    // Per chunk, then turned into each chunk's first position in each bucket.
    let mut starts: Vec<Vec<u32>> = keys
        .par_chunks(chunk)
        .map(|ks| {
            let mut h = vec![0u32; nb];
            for &k in ks {
                if k != u32::MAX {
                    h[(k >> shift) as usize] += 1;
                }
            }
            h
        })
        .collect();
    let mut bucket_start = vec![0u32; nb + 1];
    let mut total = 0u32;
    for b in 0..nb {
        bucket_start[b] = total;
        for h in starts.iter_mut() {
            let c = h[b];
            h[b] = total;
            total += c;
        }
    }
    bucket_start[nb] = total;
    let n = total as usize;

    let mut perm = vec![0u32; n];
    let mut sorted_keys = vec![0u32; n];
    {
        let out = Scatter {
            perm: perm.as_mut_ptr(),
            keys: sorted_keys.as_mut_ptr(),
            len: n,
        };
        keys.par_chunks(chunk)
            .zip(starts.par_iter_mut())
            .enumerate()
            .for_each(|(c, (ks, pos))| {
                let base = (c * chunk) as u32;
                for (j, &k) in ks.iter().enumerate() {
                    if k != u32::MAX {
                        let p = &mut pos[(k >> shift) as usize];
                        out.write(*p as usize, base + j as u32, k);
                        *p += 1;
                    }
                }
            });
    }

    let ncells = 1usize << bits;
    let mut offsets = vec![0u32; ncells + 1];
    offsets[ncells] = total;
    let mut perm_parts = Vec::with_capacity(nb);
    let mut key_parts = Vec::with_capacity(nb);
    let (mut p_rest, mut k_rest) = (perm.as_mut_slice(), sorted_keys.as_slice());
    for b in 0..nb {
        let len = (bucket_start[b + 1] - bucket_start[b]) as usize;
        let (p, pr) = p_rest.split_at_mut(len);
        let (k, kr) = k_rest.split_at(len);
        perm_parts.push(p);
        key_parts.push(k);
        (p_rest, k_rest) = (pr, kr);
    }
    let mask = (1u32 << shift) - 1;
    offsets[..ncells]
        .par_chunks_mut(1 << shift)
        .zip(perm_parts.into_par_iter())
        .zip(key_parts.into_par_iter())
        .zip(bucket_start[..nb].par_iter())
        .for_each(|(((offs, rows), ks), &base)| {
            offs.fill(0);
            for &k in ks {
                offs[(k & mask) as usize] += 1;
            }
            let mut acc = base;
            for o in offs.iter_mut() {
                let c = *o;
                *o = acc;
                acc += c;
            }
            let mut fill: Vec<u32> = offs.iter().map(|&o| o - base).collect();
            let src = rows.to_vec();
            for (&i, &k) in src.iter().zip(ks) {
                let f = &mut fill[(k & mask) as usize];
                rows[*f as usize] = i;
                *f += 1;
            }
        });
    (perm, offsets)
}

/// Output of the coarse scatter: every (chunk, bucket) pair owns a disjoint range of
/// positions, so the chunks write without synchronization.
#[cfg(feature = "parallel")]
struct Scatter {
    perm: *mut u32,
    keys: *mut u32,
    len: usize,
}

// SAFETY: see `Scatter`; the positions come from one prefix sum over the chunk histograms,
// so no two writes share an index.
#[cfg(feature = "parallel")]
unsafe impl Sync for Scatter {}

#[cfg(feature = "parallel")]
impl Scatter {
    #[inline(always)]
    fn write(&self, at: usize, row: u32, key: u32) {
        assert!(at < self.len);
        // SAFETY: in bounds (checked above) and written by one chunk only.
        unsafe {
            *self.perm.add(at) = row;
            *self.keys.add(at) = key;
        }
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

#[cfg(all(test, feature = "parallel"))]
mod par_tests;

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
