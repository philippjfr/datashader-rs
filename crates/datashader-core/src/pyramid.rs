//! An aggregate pyramid: the whole dataset aggregated once onto a fine square grid and pooled
//! 2x2 into every coarser level, so that a wide view's aggregate is a copy of cells instead of
//! a pass over every point.
//!
//! Level 0 is the base grid of `2^bits` cells a side over a square extent; level `k` has
//! `2^(bits - k)` cells a side. The scales of the levels differ by powers of two, so a point's
//! bin at level `k` computed with [`Axis`](crate::Axis)'s rule (`v * scale + translate`) is its
//! base bin shifted right by `k`: count, count_cat, min and max at every level are bit for bit
//! what [`aggregate`](crate::aggregate) and [`count_cat`](crate::count_cat) return on that
//! level's canvas. Sums (and means) are equal up to float64 summation order.

use crate::{count_cat, Canvas, Error, Float, Options, Output, Reduction};

/// Per-cell values of one level.
#[derive(Clone, Debug)]
enum Cells {
    U32(Vec<u32>),
    F64(Vec<f64>),
    /// Mean, kept as sums and counts so that pooling stays exact.
    Mean(Vec<f64>, Vec<u32>),
}

impl Cells {
    fn bytes(&self) -> usize {
        match self {
            Cells::U32(v) => v.len() * 4,
            Cells::F64(v) => v.len() * 8,
            Cells::Mean(s, c) => s.len() * 8 + c.len() * 4,
        }
    }
}

/// What a pyramid aggregates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyramidKind {
    Reduction(Reduction),
    /// Per-category counts with this many categories.
    CountCat(usize),
}

impl PyramidKind {
    /// Bytes per base cell; the whole pyramid takes about 4/3 of `bytes_per_cell * 4^bits`.
    pub fn bytes_per_cell(self) -> usize {
        match self {
            PyramidKind::Reduction(Reduction::Count) => 4,
            PyramidKind::Reduction(Reduction::Mean) => 12,
            PyramidKind::Reduction(_) => 8,
            PyramidKind::CountCat(ncat) => 4 * ncat,
        }
    }
}

/// The cells of a pyramid level that cover a view.
#[derive(Clone, Debug, PartialEq)]
pub struct PyramidFrame {
    /// Row-major `(height, width)`, or `(height, width, ncat)` for count_cat (always
    /// [`Output::U32`] then). Empty cells are 0 for counts and NaN otherwise.
    pub data: Output,
    pub width: usize,
    pub height: usize,
    /// 0 unless count_cat.
    pub ncat: usize,
    /// The data range the columns cover: whole cells of the level, at least the view.
    pub x_range: (f64, f64),
    /// The data range the rows cover; row 0 is `y_range.0`.
    pub y_range: (f64, f64),
    /// The level the cells come from, 0 being the base.
    pub level: u32,
}

/// See the [module documentation](self).
#[derive(Clone, Debug)]
pub struct Pyramid {
    kind: PyramidKind,
    x0: f64,
    y0: f64,
    side: f64,
    bits: u32,
    /// `levels[k]` has `2^(bits - k)` cells a side.
    levels: Vec<Cells>,
}

/// Largest `bits` accepted, 2^14 = 16384 cells a side.
pub const MAX_BITS: u32 = 14;

impl Pyramid {
    /// The square extent a pyramid over these coordinates uses: anchored at the smallest
    /// finite x and y, with a side of the larger of the two spans (1 if both are 0). `None`
    /// if no point has finite coordinates.
    pub fn extent<T: Float>(x: &[T], y: &[T]) -> Option<(f64, f64, f64)> {
        let (mut x0, mut x1, mut y0, mut y1) = (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        );
        for (&a, &b) in x.iter().zip(y) {
            let (a, b) = (a.to_f64(), b.to_f64());
            if a.is_finite() && b.is_finite() {
                x0 = x0.min(a);
                x1 = x1.max(a);
                y0 = y0.min(b);
                y1 = y1.max(b);
            }
        }
        if x0 > x1 {
            return None;
        }
        let side = (x1 - x0).max(y1 - y0);
        Some((x0, y0, if side > 0.0 { side } else { 1.0 }))
    }

    /// Bytes all levels of a pyramid with a base of `2^bits` cells a side take, saturating.
    pub fn bytes_for(kind: PyramidKind, bits: u32) -> usize {
        let cells: u128 = (0..=bits.min(63)).map(|k| 1u128 << (2 * k)).sum();
        usize::try_from(cells * kind.bytes_per_cell() as u128).unwrap_or(usize::MAX)
    }

    /// The largest `bits` (at most [`MAX_BITS`]) whose pyramid fits in `budget` bytes.
    pub fn bits_for_budget(kind: PyramidKind, budget: usize) -> u32 {
        let mut bits = 0;
        while bits < MAX_BITS && Self::bytes_for(kind, bits + 1) <= budget {
            bits += 1;
        }
        bits
    }

    /// Aggregates the points onto a base grid of `2^bits` cells a side over the square with
    /// lower corner `(x0, y0)` and side `side`, and pools every coarser level.
    ///
    /// `values` is needed for sum, min, max and mean (and optional for count, as in
    /// [`aggregate`](crate::aggregate)); `codes` for count_cat, with codes outside `0..ncat`
    /// skipped. Points outside the square are dropped. Fails on mismatched lengths, a missing
    /// column, `bits > MAX_BITS`, an invalid square or `ncat == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn build<T: Float>(
        kind: PyramidKind,
        x: &[T],
        y: &[T],
        values: Option<&[T]>,
        codes: Option<&[i32]>,
        (x0, y0, side): (f64, f64, f64),
        bits: u32,
        options: &Options,
    ) -> Result<Self, Error> {
        if bits > MAX_BITS {
            return Err(Error::Invalid(format!(
                "pyramid bits must be at most {MAX_BITS}, got {bits}"
            )));
        }
        let n = 1usize << bits;
        let canvas = Canvas::new((x0, x0 + side), (y0, y0 + side), n, n)?;
        let base = match kind {
            PyramidKind::CountCat(ncat) => {
                if ncat == 0 {
                    return Err(Error::Invalid("count_cat needs ncat > 0".into()));
                }
                let codes = codes
                    .ok_or_else(|| Error::Invalid("a count_cat pyramid needs codes".into()))?;
                Cells::U32(count_cat(x, y, codes, ncat, &canvas, options)?.data)
            }
            PyramidKind::Reduction(Reduction::Mean) => {
                let sums = crate::aggregate(Reduction::Sum, x, y, values, &canvas, options)?;
                let counts = crate::aggregate(Reduction::Count, x, y, values, &canvas, options)?;
                match (sums.data, counts.data) {
                    (Output::F64(s), Output::U32(c)) => Cells::Mean(s, c),
                    _ => unreachable!("sum is float64 and count uint32"),
                }
            }
            PyramidKind::Reduction(r) => {
                match crate::aggregate(r, x, y, values, &canvas, options)?.data {
                    Output::U32(v) => Cells::U32(v),
                    Output::F64(v) => Cells::F64(v),
                }
            }
        };
        let mut levels = vec![base];
        for k in 1..=bits {
            let child = levels.last().expect("the base level is there");
            levels.push(pool(kind, child, 1usize << (bits - k + 1)));
        }
        Ok(Self {
            kind,
            x0,
            y0,
            side,
            bits,
            levels,
        })
    }

    /// Pools the coarser levels over a finished base; see [`PyramidBuilder`].
    fn from_base(
        kind: PyramidKind,
        (x0, y0, side): (f64, f64, f64),
        bits: u32,
        base: Cells,
    ) -> Self {
        let mut levels = vec![base];
        for k in 1..=bits {
            let child = levels.last().expect("the base level is there");
            levels.push(pool(kind, child, 1usize << (bits - k + 1)));
        }
        Self {
            kind,
            x0,
            y0,
            side,
            bits,
            levels,
        }
    }

    pub fn kind(&self) -> PyramidKind {
        self.kind
    }

    /// `(x0, y0, side)` of the square the pyramid covers.
    pub fn square(&self) -> (f64, f64, f64) {
        (self.x0, self.y0, self.side)
    }

    /// Base cells a side is `2^bits`.
    pub fn bits(&self) -> u32 {
        self.bits
    }

    /// Bytes held by all levels.
    pub fn bytes(&self) -> usize {
        self.levels.iter().map(Cells::bytes).sum()
    }

    /// The cells of the finest level whose cells are at least as large as a pixel of a
    /// `width` x `height` view over `x_range`, `y_range` (in both directions), covering that
    /// view.
    ///
    /// Drawn stretched to the view, every cell stays visible and covers at most `2x2` pixels
    /// unless the base cells are already larger than a pixel. Returns `None` when the base
    /// cells are more than `max_coarsening` pixels wide or high (the pyramid is too coarse
    /// for the view), when the view misses the square, or when the ranges are not finite and
    /// increasing.
    pub fn query(
        &self,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
        max_coarsening: f64,
    ) -> Option<PyramidFrame> {
        let (xa, xb) = x_range;
        let (ya, yb) = y_range;
        if !(xa.is_finite()
            && xb.is_finite()
            && ya.is_finite()
            && yb.is_finite()
            && xa < xb
            && ya < yb)
            || width == 0
            || height == 0
        {
            return None;
        }
        let pixel = ((xb - xa) / width as f64).max((yb - ya) / height as f64);
        let base_cell = self.side / (1u64 << self.bits) as f64;
        if base_cell > pixel * max_coarsening {
            return None;
        }
        let mut level = 0;
        while level < self.bits && base_cell * ((1u64 << level) as f64) < pixel {
            level += 1;
        }
        let n = 1usize << (self.bits - level);
        let cell = self.side / n as f64;
        let span = |lo: f64, hi: f64, origin: f64| -> Option<(usize, usize)> {
            let a = ((lo - origin) / cell).floor().max(0.0);
            let b = ((hi - origin) / cell).ceil().min(n as f64);
            (a < b).then_some((a as usize, b as usize))
        };
        let (c0, c1) = span(xa, xb, self.x0)?;
        let (r0, r1) = span(ya, yb, self.y0)?;
        let (w, h) = (c1 - c0, r1 - r0);
        let per = match self.kind {
            PyramidKind::CountCat(ncat) => ncat,
            PyramidKind::Reduction(_) => 1,
        };
        let rows = (r0..r1).map(|r| (r * n + c0) * per..(r * n + c1) * per);
        let data = match &self.levels[level as usize] {
            Cells::U32(v) => Output::U32(rows.flat_map(|s| v[s].iter().copied()).collect()),
            Cells::F64(v) => Output::F64(rows.flat_map(|s| v[s].iter().copied()).collect()),
            Cells::Mean(s, c) => Output::F64(
                rows.flat_map(|rg| {
                    s[rg.clone()].iter().zip(&c[rg]).map(|(&s, &c)| {
                        if c > 0 {
                            s / c as f64
                        } else {
                            f64::NAN
                        }
                    })
                })
                .collect(),
            ),
        };
        Some(PyramidFrame {
            data,
            width: w,
            height: h,
            ncat: if matches!(self.kind, PyramidKind::CountCat(_)) {
                per
            } else {
                0
            },
            x_range: (self.x0 + c0 as f64 * cell, self.x0 + c1 as f64 * cell),
            y_range: (self.y0 + r0 as f64 * cell, self.y0 + r1 as f64 * cell),
            level,
        })
    }
}

fn nan_add(a: f64, b: f64) -> f64 {
    match (a.is_nan(), b.is_nan()) {
        (true, _) => b,
        (_, true) => a,
        _ => a + b,
    }
}

fn nan_min(a: f64, b: f64) -> f64 {
    // f64::min returns the non-NaN operand, which is the empty-cell rule.
    a.min(b)
}

fn nan_max(a: f64, b: f64) -> f64 {
    a.max(b)
}

/// One level up from `child`, which has `n` cells a side.
fn pool(kind: PyramidKind, child: &Cells, n: usize) -> Cells {
    let half = n / 2;
    let per = match kind {
        PyramidKind::CountCat(ncat) => ncat,
        PyramidKind::Reduction(_) => 1,
    };
    fn pooled<V: Copy + Send + Sync>(
        src: &[V],
        n: usize,
        per: usize,
        f: impl Fn(V, V) -> V + Sync,
    ) -> Vec<V> {
        let half = n / 2;
        let row = |r: usize, out: &mut [V]| {
            let (a, b) = (2 * r * n * per, (2 * r + 1) * n * per);
            for c in 0..half {
                for k in 0..per {
                    let i = 2 * c * per + k;
                    let j = i + per;
                    out[c * per + k] = f(f(src[a + i], src[a + j]), f(src[b + i], src[b + j]));
                }
            }
        };
        let mut out: Vec<V> = Vec::with_capacity(half * half * per);
        // Every element is written by `row` before it is read.
        out.resize(half * half * per, src[0]);
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            out.par_chunks_mut(half * per)
                .enumerate()
                .for_each(|(r, o)| row(r, o));
        }
        #[cfg(not(feature = "parallel"))]
        for (r, o) in out.chunks_mut(half * per).enumerate() {
            row(r, o);
        }
        out
    }
    debug_assert!(half >= 1);
    match (child, kind) {
        (Cells::U32(v), _) => Cells::U32(pooled(v, n, per, u32::saturating_add)),
        (Cells::F64(v), PyramidKind::Reduction(Reduction::Min)) => {
            Cells::F64(pooled(v, n, 1, nan_min))
        }
        (Cells::F64(v), PyramidKind::Reduction(Reduction::Max)) => {
            Cells::F64(pooled(v, n, 1, nan_max))
        }
        (Cells::F64(v), _) => Cells::F64(pooled(v, n, 1, nan_add)),
        (Cells::Mean(s, c), _) => Cells::Mean(
            pooled(s, n, 1, nan_add),
            pooled(c, n, 1, u32::saturating_add),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pyramid_built_from_chunks_equals_one_built_at_once() {
        let (x, y, v, c) = points(5000);
        let square = Pyramid::extent(&x, &y).unwrap();
        let kinds = [
            PyramidKind::Reduction(Reduction::Count),
            PyramidKind::Reduction(Reduction::Sum),
            PyramidKind::Reduction(Reduction::Min),
            PyramidKind::Reduction(Reduction::Max),
            PyramidKind::Reduction(Reduction::Mean),
            PyramidKind::CountCat(4),
        ];
        for kind in kinds {
            let whole = Pyramid::build(
                kind,
                &x,
                &y,
                Some(&v),
                Some(&c),
                square,
                5,
                &Options::serial(),
            )
            .unwrap();
            let mut b = PyramidBuilder::new(kind, square, 5).unwrap();
            for start in (0..x.len()).step_by(777) {
                let end = (start + 777).min(x.len());
                b.add(
                    &x[start..end],
                    &y[start..end],
                    Some(&v[start..end]),
                    Some(&c[start..end]),
                )
                .unwrap();
            }
            let chunked = b.finish();
            assert_eq!(chunked.levels.len(), whole.levels.len());
            for (a, b) in chunked.levels.iter().zip(&whole.levels) {
                match (a, b) {
                    (Cells::U32(a), Cells::U32(b)) => assert_eq!(a, b, "{kind:?}"),
                    (Cells::F64(a), Cells::F64(b)) | (Cells::Mean(a, _), Cells::Mean(b, _)) => {
                        for (p, q) in a.iter().zip(b) {
                            assert!(
                                (p.is_nan() && q.is_nan())
                                    || (p - q).abs() <= 1e-9 * q.abs().max(1.0),
                                "{kind:?}: {p} != {q}"
                            );
                        }
                    }
                    _ => panic!("{kind:?}: different cell kinds"),
                }
                if let (Cells::Mean(_, a), Cells::Mean(_, b)) = (a, b) {
                    assert_eq!(a, b);
                }
            }
        }
    }

    fn points(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<i32>) {
        // A small LCG, so the test needs no dependency; clusters give empty and busy cells.
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut x, mut y, mut v, mut c) = (vec![], vec![], vec![], vec![]);
        for i in 0..n {
            let k = (i % 3) as f64;
            x.push(-3.0 + 2.0 * k + next() * next() * 1.5);
            y.push(10.0 + k * 0.7 + next() * 2.0);
            v.push(if i % 17 == 0 {
                f64::NAN
            } else {
                next() * 100.0 - 20.0
            });
            c.push((i % 5) as i32 - 1);
        }
        (x, y, v, c)
    }

    fn level_canvas(p: &Pyramid, level: u32) -> Canvas {
        let (x0, y0, side) = p.square();
        let n = 1usize << (p.bits() - level);
        Canvas::new((x0, x0 + side), (y0, y0 + side), n, n).unwrap()
    }

    #[test]
    fn every_level_equals_aggregating_on_its_canvas() {
        let (x, y, v, c) = points(20_000);
        let square = Pyramid::extent(&x, &y).unwrap();
        let opts = Options::serial();
        for kind in [
            PyramidKind::Reduction(Reduction::Count),
            PyramidKind::Reduction(Reduction::Min),
            PyramidKind::Reduction(Reduction::Max),
            PyramidKind::Reduction(Reduction::Sum),
            PyramidKind::Reduction(Reduction::Mean),
            PyramidKind::CountCat(3),
        ] {
            let p = Pyramid::build(kind, &x, &y, Some(&v), Some(&c), square, 7, &opts).unwrap();
            for level in 0..=7 {
                let canvas = level_canvas(&p, level);
                let n = canvas.width();
                // A pixel exactly one cell of this level picks this level.
                let (x0, y0, side) = p.square();
                let f = p
                    .query((x0, x0 + side), (y0, y0 + side), n, n, 4.0)
                    .unwrap();
                assert_eq!(f.level, level);
                assert_eq!((f.width, f.height), (n, n));
                match kind {
                    PyramidKind::CountCat(ncat) => {
                        let want = count_cat(&x, &y, &c, ncat, &canvas, &opts).unwrap();
                        assert_eq!(f.data, Output::U32(want.data), "{kind:?} level {level}");
                    }
                    PyramidKind::Reduction(r) => {
                        let want = crate::aggregate(r, &x, &y, Some(&v), &canvas, &opts)
                            .unwrap()
                            .data;
                        match (&f.data, &want) {
                            (Output::U32(a), Output::U32(b)) => {
                                assert_eq!(a, b, "{kind:?} level {level}")
                            }
                            (Output::F64(a), Output::F64(b)) => {
                                for (i, (a, b)) in a.iter().zip(b).enumerate() {
                                    let tol = if matches!(r, Reduction::Sum | Reduction::Mean) {
                                        1e-9 * b.abs().max(1.0)
                                    } else {
                                        0.0
                                    };
                                    assert!(
                                        (a.is_nan() && b.is_nan()) || (a - b).abs() <= tol,
                                        "{kind:?} level {level} cell {i}: {a} vs {b}"
                                    );
                                }
                            }
                            _ => panic!("dtype differs for {kind:?}"),
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn query_picks_the_finest_level_no_finer_than_a_pixel_and_covers_the_view() {
        let (x, y, _, _) = points(5_000);
        let square = Pyramid::extent(&x, &y).unwrap();
        let kind = PyramidKind::Reduction(Reduction::Count);
        let p = Pyramid::build(kind, &x, &y, None, None, square, 8, &Options::serial()).unwrap();
        let (x0, y0, side) = square;
        let base = side / 256.0;
        let view = (
            (x0 + 0.3 * side, x0 + 0.55 * side),
            (y0 + 0.1 * side, y0 + 0.3 * side),
        );
        for (w, h) in [(40, 30), (64, 51), (100, 80), (13, 7)] {
            let f = p.query(view.0, view.1, w, h, 4.0).unwrap();
            let pixel =
                ((view.0 .1 - view.0 .0) / w as f64).max((view.1 .1 - view.1 .0) / h as f64);
            let cell = base * (1u64 << f.level) as f64;
            assert!(cell >= pixel || f.level == 0);
            assert!(f.level == 0 || cell / 2.0 < pixel);
            assert!(f.x_range.0 <= view.0 .0 && f.x_range.1 >= view.0 .1);
            assert!(f.y_range.0 <= view.1 .0 && f.y_range.1 >= view.1 .1);
            assert_eq!(f.data.len(), f.width * f.height);
            // The window is a slice of the level's grid.
            let full = p
                .query(
                    (x0, x0 + side),
                    (y0, y0 + side),
                    256 >> f.level,
                    256 >> f.level,
                    4.0,
                )
                .unwrap();
            let Output::U32(all) = &full.data else {
                panic!()
            };
            let Output::U32(win) = &f.data else { panic!() };
            let n = 256 >> f.level;
            let c0 = ((f.x_range.0 - x0) / cell).round() as usize;
            let r0 = ((f.y_range.0 - y0) / cell).round() as usize;
            for r in 0..f.height {
                assert_eq!(
                    &win[r * f.width..(r + 1) * f.width],
                    &all[(r0 + r) * n + c0..(r0 + r) * n + c0 + f.width]
                );
            }
        }
    }

    #[test]
    fn too_fine_views_and_misses_return_none() {
        let (x, y, _, _) = points(1_000);
        let square = Pyramid::extent(&x, &y).unwrap();
        let p = Pyramid::build(
            PyramidKind::Reduction(Reduction::Count),
            &x,
            &y,
            None,
            None,
            square,
            4,
            &Options::serial(),
        )
        .unwrap();
        let (x0, y0, side) = square;
        // 16 base cells a side: a 1000-pixel view of the whole square wants far finer cells.
        assert!(p
            .query((x0, x0 + side), (y0, y0 + side), 1000, 1000, 4.0)
            .is_none());
        assert!(p
            .query((x0, x0 + side), (y0, y0 + side), 64, 64, 4.0)
            .is_some());
        assert!(p
            .query(
                (x0 - 10.0 * side, x0 - 9.0 * side),
                (y0, y0 + side),
                4,
                4,
                4.0
            )
            .is_none());
        assert!(p.query((1.0, 0.0), (y0, y0 + side), 4, 4, 4.0).is_none());
    }

    #[test]
    fn budget_sizes_the_base() {
        let k = PyramidKind::CountCat(5);
        let b = Pyramid::bits_for_budget(k, 512 << 20);
        assert_eq!(b, 12);
        assert!(20 * 4usize.pow(b) * 4 / 3 <= 512 << 20);
        assert_eq!(Pyramid::bits_for_budget(k, 0), 0);
        let (x, y, _, c) = points(1_000);
        let square = Pyramid::extent(&x, &y).unwrap();
        let p = Pyramid::build(k, &x, &y, None, Some(&c), square, 6, &Options::serial()).unwrap();
        assert_eq!(p.bytes(), Pyramid::bytes_for(k, 6));
    }
}

/// Builds a [`Pyramid`] from points that arrive in chunks, such as the row groups of a file
/// larger than memory: each chunk is binned into the base grid as it comes, and
/// [`finish`](Self::finish) pools the coarser levels. Bins follow the same rule as
/// [`Pyramid::build`], so counts, min and max are bit for bit the same; sums and means equal
/// up to float64 summation order.
#[derive(Clone, Debug)]
pub struct PyramidBuilder {
    kind: PyramidKind,
    square: (f64, f64, f64),
    bits: u32,
    canvas: Canvas,
    base: Cells,
}

impl PyramidBuilder {
    /// An empty base of `2^bits` cells a side over `square`; fails like [`Pyramid::build`].
    pub fn new(kind: PyramidKind, square: (f64, f64, f64), bits: u32) -> Result<Self, Error> {
        if bits > MAX_BITS {
            return Err(Error::Invalid(format!(
                "pyramid bits must be at most {MAX_BITS}, got {bits}"
            )));
        }
        let n = 1usize << bits;
        let (x0, y0, side) = square;
        let canvas = Canvas::new((x0, x0 + side), (y0, y0 + side), n, n)?;
        let cells = n * n;
        let base = match kind {
            PyramidKind::CountCat(0) => {
                return Err(Error::Invalid("count_cat needs ncat > 0".into()))
            }
            PyramidKind::CountCat(ncat) => Cells::U32(vec![0; cells * ncat]),
            PyramidKind::Reduction(Reduction::Count) => Cells::U32(vec![0; cells]),
            PyramidKind::Reduction(Reduction::Mean) => {
                Cells::Mean(vec![f64::NAN; cells], vec![0; cells])
            }
            PyramidKind::Reduction(_) => Cells::F64(vec![f64::NAN; cells]),
        };
        Ok(Self {
            kind,
            square,
            bits,
            canvas,
            base,
        })
    }

    /// Bins one chunk of points into the base, with the same `values` and `codes` rules as
    /// [`Pyramid::build`].
    pub fn add<T: Float>(
        &mut self,
        x: &[T],
        y: &[T],
        values: Option<&[T]>,
        codes: Option<&[i32]>,
    ) -> Result<(), Error> {
        crate::check_len("y", y.len(), x.len())?;
        if let Some(v) = values {
            crate::check_len("values", v.len(), x.len())?;
        }
        if let Some(c) = codes {
            crate::check_len("codes", c.len(), x.len())?;
        }
        let canvas = &self.canvas;
        let cells = x
            .iter()
            .zip(y)
            .map(|(&a, &b)| canvas.cell(a.to_f64(), b.to_f64()));
        match (self.kind, &mut self.base) {
            (PyramidKind::CountCat(ncat), Cells::U32(base)) => {
                let codes = codes
                    .ok_or_else(|| Error::Invalid("a count_cat pyramid needs codes".into()))?;
                for (cell, &c) in cells.zip(codes) {
                    if let (Some(cell), Ok(c)) = (cell, usize::try_from(c)) {
                        if c < ncat {
                            base[cell * ncat + c] += 1;
                        }
                    }
                }
            }
            (PyramidKind::Reduction(Reduction::Count), Cells::U32(base)) => match values {
                Some(v) => {
                    for (cell, &v) in cells.zip(v) {
                        if let Some(cell) = cell.filter(|_| !v.to_f64().is_nan()) {
                            base[cell] += 1;
                        }
                    }
                }
                None => {
                    for cell in cells.flatten() {
                        base[cell] += 1;
                    }
                }
            },
            (PyramidKind::CountCat(_), _) => unreachable!("count_cat bases are counts"),
            (PyramidKind::Reduction(r), base) => {
                let v = values.ok_or(Error::MissingValues(r))?;
                for (cell, &v) in cells.zip(v) {
                    let v = v.to_f64();
                    let Some(cell) = cell.filter(|_| !v.is_nan()) else {
                        continue;
                    };
                    match base {
                        Cells::F64(b) => {
                            let o = &mut b[cell];
                            *o = match r {
                                _ if o.is_nan() => v,
                                Reduction::Sum => *o + v,
                                Reduction::Min => o.min(v),
                                _ => o.max(v),
                            };
                        }
                        Cells::Mean(s, c) => {
                            s[cell] = if s[cell].is_nan() { v } else { s[cell] + v };
                            c[cell] += 1;
                        }
                        Cells::U32(_) => unreachable!("counts are handled above"),
                    }
                }
            }
        }
        Ok(())
    }

    /// The pyramid of every chunk added.
    pub fn finish(self) -> Pyramid {
        Pyramid::from_base(self.kind, self.square, self.bits, self.base)
    }
}
