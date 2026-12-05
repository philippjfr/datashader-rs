//! Accumulator layouts. Each one owns the cells of one grid (a whole canvas for per-thread
//! grids, one stripe for tiling) and knows how to combine several grids into the output.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Cells of an aggregate, row-major. `Count` produces `U32`, every other reduction `F64`.
#[derive(Clone, Debug, PartialEq)]
pub enum Output {
    U32(Vec<u32>),
    F64(Vec<f64>),
}

impl Output {
    pub fn len(&self) -> usize {
        match self {
            Self::U32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_u32(&self) -> Option<&[u32]> {
        match self {
            Self::U32(v) => Some(v),
            Self::F64(_) => None,
        }
    }

    pub fn as_f64(&self) -> Option<&[f64]> {
        match self {
            Self::F64(v) => Some(v),
            Self::U32(_) => None,
        }
    }

    /// The cells as `f64`, converting counts.
    pub fn into_f64(self) -> Vec<f64> {
        match self {
            Self::U32(v) => v.into_iter().map(f64::from).collect(),
            Self::F64(v) => v,
        }
    }
}

/// Element types a layout can produce.
pub trait Element: Copy + Default + Send + Sync {
    fn wrap(v: Vec<Self>) -> Output;
}

impl Element for u32 {
    fn wrap(v: Vec<Self>) -> Output {
        Output::U32(v)
    }
}

impl Element for f64 {
    fn wrap(v: Vec<Self>) -> Output {
        Output::F64(v)
    }
}

/// Cells combined per rayon task when merging grids.
#[cfg(feature = "parallel")]
const MERGE_CHUNK: usize = 1 << 13;

pub trait Layout: Send + Sync + Sized {
    type Out: Element;
    /// Whether `add` looks at the value; lets the tiled path skip storing it.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    const USES_VALUES: bool;
    /// Bytes per cell, used to size tiles.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    const CELL_BYTES: usize;

    fn new(cells: usize) -> Self;

    /// Accumulate `v` into `cell`. NaN values never reach here.
    fn add(&mut self, cell: usize, v: f64);

    /// Prepare for `combine` once accumulation is done.
    fn seal(&mut self) {}

    /// Combine cells `start..start + out.len()` of all `grids` into `out`.
    fn combine(grids: &[Self], start: usize, out: &mut [Self::Out]);

    /// Combine whole grids; the merge is split across threads when `parallel`.
    fn finish(mut grids: Vec<Self>, cells: usize, parallel: bool) -> Vec<Self::Out> {
        grids.iter_mut().for_each(Self::seal);
        let mut out = vec![Self::Out::default(); cells];
        merge_chunks(&mut out, parallel, |start, chunk| {
            Self::combine(&grids, start, chunk)
        });
        out
    }
}

fn merge_chunks<T: Send>(out: &mut [T], parallel: bool, f: impl Fn(usize, &mut [T]) + Send + Sync) {
    #[cfg(feature = "parallel")]
    if parallel && out.len() > MERGE_CHUNK {
        out.par_chunks_mut(MERGE_CHUNK)
            .enumerate()
            .for_each(|(i, chunk)| f(i * MERGE_CHUNK, chunk));
        return;
    }
    let _ = parallel;
    f(0, out);
}

/// Merges `rest` into `first` in place, so a single grid is returned without a copy.
fn finish_in_place<T: Send + Sync>(
    mut first: Vec<T>,
    rest: &[Vec<T>],
    parallel: bool,
    merge: impl Fn(&mut T, &T) + Send + Sync,
) -> Vec<T> {
    merge_chunks(&mut first, parallel, |start, chunk| {
        for other in rest {
            for (a, b) in chunk.iter_mut().zip(&other[start..]) {
                merge(a, b);
            }
        }
    });
    first
}

// Count

/// Plain u32 counts.
pub struct CountU32 {
    counts: Vec<u32>,
}

impl Layout for CountU32 {
    type Out = u32;
    const USES_VALUES: bool = false;
    const CELL_BYTES: usize = 4;

    fn new(cells: usize) -> Self {
        Self {
            counts: vec![0; cells],
        }
    }

    #[inline(always)]
    fn add(&mut self, cell: usize, _: f64) {
        self.counts[cell] += 1;
    }

    fn combine(grids: &[Self], start: usize, out: &mut [u32]) {
        for g in grids {
            for (o, c) in out.iter_mut().zip(&g.counts[start..]) {
                *o += c;
            }
        }
    }

    fn finish(grids: Vec<Self>, _: usize, parallel: bool) -> Vec<u32> {
        let mut it = grids.into_iter().map(|g| g.counts);
        let first = it.next().unwrap_or_default();
        let rest: Vec<_> = it.collect();
        finish_in_place(first, &rest, parallel, |a, b| *a += b)
    }
}

/// Counter that wraps at `WRAP` and reports it so the owner can keep the carry.
pub trait Narrow: Copy + Default + Send + Sync {
    const WRAP: u32;
    fn bump(&mut self) -> bool;
    fn get(self) -> u32;
}

macro_rules! narrow {
    ($t:ty) => {
        impl Narrow for $t {
            const WRAP: u32 = <$t>::MAX as u32 + 1;
            #[inline(always)]
            fn bump(&mut self) -> bool {
                *self = self.wrapping_add(1);
                *self == 0
            }
            #[inline(always)]
            fn get(self) -> u32 {
                self as u32
            }
        }
    };
}

narrow!(u8);
narrow!(u16);

/// Cells whose narrow counter wrapped, one entry per wrap. Keeping the carries sparse means
/// grids that overflow in a few hot cells do not pay for a full-size carry array.
#[derive(Default)]
struct Wraps(Vec<u32>);

impl Wraps {
    #[cold]
    fn push(&mut self, cell: usize) {
        self.0.push(cell as u32);
    }

    fn seal(&mut self) {
        self.0.sort_unstable();
    }

    /// Adds `wrap` to `counts[cell - start]` for each recorded wrap in `start..start + len`.
    fn apply(&self, start: usize, counts: &mut [u32], wrap: u32) {
        let lo = self.0.partition_point(|&c| (c as usize) < start);
        for &c in &self.0[lo..] {
            match (c as usize).checked_sub(start) {
                Some(i) if i < counts.len() => counts[i] += wrap,
                _ => break,
            }
        }
    }
}

/// Narrow counters with an exact carry.
pub struct CountNarrow<T: Narrow> {
    small: Vec<T>,
    wraps: Wraps,
}

impl<T: Narrow> Layout for CountNarrow<T> {
    type Out = u32;
    const USES_VALUES: bool = false;
    const CELL_BYTES: usize = std::mem::size_of::<T>();

    fn new(cells: usize) -> Self {
        Self {
            small: vec![T::default(); cells],
            wraps: Wraps::default(),
        }
    }

    #[inline(always)]
    fn add(&mut self, cell: usize, _: f64) {
        if self.small[cell].bump() {
            self.wraps.push(cell);
        }
    }

    fn seal(&mut self) {
        self.wraps.seal();
    }

    fn combine(grids: &[Self], start: usize, out: &mut [u32]) {
        for g in grids {
            for (o, c) in out.iter_mut().zip(&g.small[start..]) {
                *o += c.get();
            }
            g.wraps.apply(start, out, T::WRAP);
        }
    }
}

// Sum, min, max

/// How a value folds into a cell. Cells start at `EMPTY`; values are never NaN.
pub trait Op: Send + Sync {
    const EMPTY: f64 = f64::NAN;
    #[inline(always)]
    fn is_empty(acc: f64) -> bool {
        acc.is_nan()
    }
    fn apply(acc: f64, v: f64) -> f64;
}

pub struct SumOp;
pub struct MinOp;
pub struct MaxOp;

/// A NaN payload arithmetic never produces (it yields the default NaN or propagates an input's
/// payload, and values are never NaN), so an empty sum stays distinct from a NaN sum.
const EMPTY_SUM: u64 = 0x7ff8_0000_e3b7_0001;

/// IEEE addition once a cell has a value: a cell holding both +inf and -inf is NaN whatever the
/// order of its points, as on the GPU backends and in datashader's CUDA path. Datashader's CPU
/// path restarts a NaN sum at the next value instead, which depends on point order.
impl Op for SumOp {
    const EMPTY: f64 = f64::from_bits(EMPTY_SUM);
    #[inline(always)]
    fn is_empty(acc: f64) -> bool {
        acc.to_bits() == EMPTY_SUM
    }
    #[inline(always)]
    fn apply(acc: f64, v: f64) -> f64 {
        if Self::is_empty(acc) {
            v
        } else {
            acc + v
        }
    }
}

const SIGN: u64 = 1 << 63;

// Min and max rank -0.0 below 0.0, like the order-preserving keys of the GPU backends, so a cell
// holding both zeros has the same result in any order. The sign is fixed up without a branch
// (a branch on zeros made serial min/max about 1.5x slower): when the plain min is a zero, `v`
// is a zero or positive, so OR-ing in its sign bit only turns 0.0 into -0.0 for v = -0.0; max
// is the mirror image.

impl Op for MinOp {
    #[inline(always)]
    fn apply(acc: f64, v: f64) -> f64 {
        let m = if acc.is_nan() || v < acc { v } else { acc };
        let sign = if m == 0.0 { v.to_bits() & SIGN } else { 0 };
        f64::from_bits(m.to_bits() | sign)
    }
}

impl Op for MaxOp {
    #[inline(always)]
    fn apply(acc: f64, v: f64) -> f64 {
        let m = if acc.is_nan() || v > acc { v } else { acc };
        let keep = if m == 0.0 { v.to_bits() | !SIGN } else { !0 };
        f64::from_bits(m.to_bits() & keep)
    }
}

pub struct Values<O: Op> {
    vals: Vec<f64>,
    op: std::marker::PhantomData<O>,
}

impl<O: Op> Layout for Values<O> {
    type Out = f64;
    const USES_VALUES: bool = true;
    const CELL_BYTES: usize = 8;

    fn new(cells: usize) -> Self {
        Self {
            vals: vec![O::EMPTY; cells],
            op: std::marker::PhantomData,
        }
    }

    #[inline(always)]
    fn add(&mut self, cell: usize, v: f64) {
        let a = &mut self.vals[cell];
        *a = O::apply(*a, v);
    }

    fn combine(grids: &[Self], start: usize, out: &mut [f64]) {
        out.fill(O::EMPTY);
        for g in grids {
            for (o, &b) in out.iter_mut().zip(&g.vals[start..]) {
                if !O::is_empty(b) {
                    *o = O::apply(*o, b);
                }
            }
        }
    }

    fn finish(grids: Vec<Self>, _: usize, parallel: bool) -> Vec<f64> {
        let mut it = grids.into_iter().map(|g| g.vals);
        let first = it.next().unwrap_or_default();
        let rest: Vec<_> = it.collect();
        finish_in_place(first, &rest, parallel, |a, &b| {
            if !O::is_empty(b) {
                *a = O::apply(*a, b);
            }
        })
    }
}

// Mean

#[inline(always)]
fn mean(sum: f64, count: u32) -> f64 {
    if count > 0 {
        sum / count as f64
    } else {
        f64::NAN
    }
}

/// Separate sum and u32 count arrays.
pub struct MeanSeparate {
    sums: Vec<f64>,
    counts: Vec<u32>,
}

impl Layout for MeanSeparate {
    type Out = f64;
    const USES_VALUES: bool = true;
    const CELL_BYTES: usize = 12;

    fn new(cells: usize) -> Self {
        Self {
            sums: vec![0.0; cells],
            counts: vec![0; cells],
        }
    }

    #[inline(always)]
    fn add(&mut self, cell: usize, v: f64) {
        self.sums[cell] += v;
        self.counts[cell] += 1;
    }

    fn combine(grids: &[Self], start: usize, out: &mut [f64]) {
        for (i, o) in out.iter_mut().enumerate() {
            let (mut s, mut n) = (0.0, 0);
            for g in grids {
                s += g.sums[start + i];
                n += g.counts[start + i];
            }
            *o = mean(s, n);
        }
    }
}

/// Sum and count in one 16-byte cell: one cache line touched per point.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Cell {
    sum: f64,
    count: u32,
}

pub struct MeanInterleaved {
    cells: Vec<Cell>,
}

impl Layout for MeanInterleaved {
    type Out = f64;
    const USES_VALUES: bool = true;
    const CELL_BYTES: usize = 16;

    fn new(cells: usize) -> Self {
        Self {
            cells: vec![Cell::default(); cells],
        }
    }

    #[inline(always)]
    fn add(&mut self, cell: usize, v: f64) {
        let c = &mut self.cells[cell];
        c.sum += v;
        c.count += 1;
    }

    fn combine(grids: &[Self], start: usize, out: &mut [f64]) {
        for (i, o) in out.iter_mut().enumerate() {
            let (mut s, mut n) = (0.0, 0);
            for g in grids {
                let c = g.cells[start + i];
                s += c.sum;
                n += c.count;
            }
            *o = mean(s, n);
        }
    }
}

/// Like `Cell` without padding: 12 bytes, at the price of unaligned loads.
#[derive(Clone, Copy, Default)]
#[repr(C, packed)]
pub struct PackedCell {
    sum: f64,
    count: u32,
}

pub struct MeanPacked {
    cells: Vec<PackedCell>,
}

impl Layout for MeanPacked {
    type Out = f64;
    const USES_VALUES: bool = true;
    const CELL_BYTES: usize = 12;

    fn new(cells: usize) -> Self {
        Self {
            cells: vec![PackedCell::default(); cells],
        }
    }

    #[inline(always)]
    fn add(&mut self, cell: usize, v: f64) {
        let c = &mut self.cells[cell];
        c.sum += v;
        c.count += 1;
    }

    fn combine(grids: &[Self], start: usize, out: &mut [f64]) {
        for (i, o) in out.iter_mut().enumerate() {
            let (mut s, mut n) = (0.0, 0);
            for g in grids {
                let c = g.cells[start + i];
                s += c.sum;
                n += c.count;
            }
            *o = mean(s, n);
        }
    }
}

/// Packed sum and narrow count: one cache line per point and 9 or 10 bytes per cell.
#[derive(Clone, Copy, Default)]
#[repr(C, packed)]
pub struct NarrowCell<T> {
    sum: f64,
    count: T,
}

pub struct MeanNarrow<T: Narrow> {
    cells: Vec<NarrowCell<T>>,
    wraps: Wraps,
}

impl<T: Narrow> Layout for MeanNarrow<T> {
    type Out = f64;
    const USES_VALUES: bool = true;
    const CELL_BYTES: usize = 8 + std::mem::size_of::<T>();

    fn new(cells: usize) -> Self {
        Self {
            cells: vec![NarrowCell::default(); cells],
            wraps: Wraps::default(),
        }
    }

    #[inline(always)]
    fn add(&mut self, cell: usize, v: f64) {
        let c = &mut self.cells[cell];
        c.sum += v;
        let mut n = c.count;
        if n.bump() {
            self.wraps.push(cell);
        }
        c.count = n;
    }

    fn seal(&mut self) {
        self.wraps.seal();
    }

    fn combine(grids: &[Self], start: usize, out: &mut [f64]) {
        out.fill(0.0);
        let mut counts = vec![0u32; out.len()];
        for g in grids {
            for ((o, n), c) in out.iter_mut().zip(&mut counts).zip(&g.cells[start..]) {
                let (sum, count) = (c.sum, c.count);
                *o += sum;
                *n += count.get();
            }
            g.wraps.apply(start, &mut counts, T::WRAP);
        }
        for (o, &n) in out.iter_mut().zip(&counts) {
            *o = mean(*o, n);
        }
    }
}
