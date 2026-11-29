//! Pure-Rust aggregation kernels, independent of Python.
//!
//! The pixel mapping reproduces datashader's `Point._build_extend` with a `LinearAxis`.

use std::ops::Range;

use rayon::prelude::*;

/// Smallest chunk worth giving to a thread; avoids allocating a grid per few points.
const MIN_CHUNK: usize = 1 << 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    Count,
    Sum,
    Min,
    Max,
    Mean,
}

impl Reduction {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "count" => Some(Self::Count),
            "sum" => Some(Self::Sum),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "mean" => Some(Self::Mean),
            _ => None,
        }
    }
}

/// One linear axis: data range (inclusive on both ends) mapped onto `n` bins.
#[derive(Clone, Copy, Debug)]
pub struct Axis {
    lo: f64,
    hi: f64,
    scale: f64,
    translate: f64,
    pub n: usize,
}

impl Axis {
    /// Mirrors `Axis.compute_scale_and_translate`.
    pub fn new(lo: f64, hi: f64, n: usize) -> Result<Self, String> {
        if n == 0 {
            return Err("number of bins must be positive".into());
        }
        let scale = n as f64 / (hi - lo);
        if !(lo.is_finite() && hi.is_finite() && scale.is_finite() && scale > 0.0) {
            return Err(format!(
                "invalid range ({lo}, {hi}): must be finite with lo < hi"
            ));
        }
        Ok(Self {
            lo,
            hi,
            scale,
            translate: -lo * scale,
            n,
        })
    }

    /// Bin for `v`, or `None` if it is NaN or outside the range.
    #[inline(always)]
    pub fn pixel(&self, v: f64) -> Option<usize> {
        // NaN fails both comparisons, so it is skipped here.
        if !(self.lo <= v && v <= self.hi) {
            return None;
        }
        // The saturating cast sends the tiny negatives from rounding to 0, like `int()`.
        // The upper bound lands on bin `n` and is folded into the last bin.
        Some(((v * self.scale + self.translate) as usize).min(self.n - 1))
    }
}

pub use crate::layout::Output;
use crate::layout::{
    CountNarrow, CountU32, Layout, MaxOp, MeanInterleaved, MeanNarrow, MeanPacked, MeanSeparate,
    MinOp, SumOp, Values,
};
use crate::tiled::{self, Tuning};

/// Where each accumulator lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// One full-canvas grid per thread, merged at the end.
    Grid,
    /// Points are binned into stripes that each thread owns exclusively.
    Tiled,
}

/// How count and mean cells are laid out. Other reductions have a single array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutKind {
    /// Separate sum and u32 count arrays.
    Separate,
    /// Sum and count in one 16-byte cell.
    Interleaved,
    /// Sum and count in one unpadded 12-byte cell.
    Packed,
    /// u16 counters with an exact carry.
    U16,
    /// u8 counters with an exact carry.
    U8,
}

/// Strategy for a `parallel=True` call (`Grid` layouts also apply to serial calls).
///
/// Strings look like `auto`, `grid`, `grid_interleaved`, `tiled_u16`, with optional
/// tiling knobs: `tiled:stripes=64,tile_bytes=131072,round=1048576`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Strategy {
    /// `None` lets `aggregate` choose.
    pub kind: Option<Kind>,
    pub layout: LayoutKind,
    pub tuning: Tuning,
}

impl Strategy {
    pub const AUTO: Self = Self {
        kind: None,
        layout: LayoutKind::Separate,
        tuning: Tuning {
            stripes: 128,
            tile_bytes: 256 << 10,
            round: 0,
            max_buffer_bytes: 2 << 30,
        },
    };

    pub fn parse(s: &str) -> Result<Self, String> {
        let (name, opts) = s.split_once(':').unwrap_or((s, ""));
        let (kind, layout) = match name {
            "auto" => (None, LayoutKind::Separate),
            _ => {
                let (k, l) = name.split_once('_').unwrap_or((name, "separate"));
                let kind = match k {
                    "grid" => Kind::Grid,
                    "tiled" => Kind::Tiled,
                    _ => return Err(format!("unknown strategy {s:?}")),
                };
                let layout = match l {
                    "separate" => LayoutKind::Separate,
                    "interleaved" => LayoutKind::Interleaved,
                    "packed" => LayoutKind::Packed,
                    "u16" => LayoutKind::U16,
                    "u8" => LayoutKind::U8,
                    _ => return Err(format!("unknown layout in strategy {s:?}")),
                };
                (Some(kind), layout)
            }
        };
        let mut tuning = Self::AUTO.tuning;
        for opt in opts.split(',').filter(|o| !o.is_empty()) {
            let bad = || format!("invalid option {opt:?} in strategy {s:?}");
            let (key, val) = opt.split_once('=').ok_or_else(bad)?;
            let val: usize = val.parse().map_err(|_| bad())?;
            match key {
                "stripes" => tuning.stripes = val,
                "tile_bytes" => tuning.tile_bytes = val,
                "round" => tuning.round = val,
                "max_buffer_bytes" => tuning.max_buffer_bytes = val,
                _ => return Err(bad()),
            }
        }
        Ok(Self {
            kind,
            layout,
            tuning,
        })
    }
}

/// Calls `f(i, px, py)` for each point that lands on the canvas.
#[inline(always)]
pub fn for_each_pixel(
    xs: &[f64],
    ys: &[f64],
    ax: &Axis,
    ay: &Axis,
    mut f: impl FnMut(usize, usize, usize),
) {
    for (i, (&x, &y)) in xs.iter().zip(ys).enumerate() {
        if let (Some(px), Some(py)) = (ax.pixel(x), ay.pixel(y)) {
            f(i, px, py);
        }
    }
}

/// Calls `f(i, cell)` for each point that lands on the canvas.
#[inline(always)]
fn for_each_cell(xs: &[f64], ys: &[f64], ax: &Axis, ay: &Axis, mut f: impl FnMut(usize, usize)) {
    for_each_pixel(xs, ys, ax, ay, |i, px, py| f(i, py * ax.n + px));
}

fn accumulate<L: Layout>(xs: &[f64], ys: &[f64], vs: Option<&[f64]>, ax: &Axis, ay: &Axis) -> L {
    let mut g = L::new(ax.n * ay.n);
    match vs {
        None => for_each_cell(xs, ys, ax, ay, |_, c| g.add(c, 0.0)),
        Some(vs) => for_each_cell(xs, ys, ax, ay, |i, c| {
            let v = vs[i];
            if !v.is_nan() {
                g.add(c, v);
            }
        }),
    }
    g
}

/// One chunk per thread, so at most one local grid per thread is allocated and merged.
fn chunks(len: usize) -> Vec<Range<usize>> {
    let size = len.div_ceil(rayon::current_num_threads()).max(MIN_CHUNK);
    (0..len)
        .step_by(size)
        .map(|s| s..(s + size).min(len))
        .collect()
}

fn grid<L: Layout>(
    xs: &[f64],
    ys: &[f64],
    vs: Option<&[f64]>,
    ax: &Axis,
    ay: &Axis,
    parallel: bool,
) -> Output {
    let cells = ax.n * ay.n;
    let mut grids: Vec<L> = if parallel {
        chunks(xs.len())
            .into_par_iter()
            .map(|r| accumulate(&xs[r.clone()], &ys[r.clone()], vs.map(|v| &v[r]), ax, ay))
            .collect()
    } else {
        vec![accumulate(xs, ys, vs, ax, ay)]
    };
    if grids.is_empty() {
        grids.push(L::new(cells));
    }
    <L::Out as crate::layout::Element>::wrap(L::finish(grids, cells, parallel))
}

fn tiled<L: Layout>(
    xs: &[f64],
    ys: &[f64],
    vs: Option<&[f64]>,
    ax: &Axis,
    ay: &Axis,
    parallel: bool,
    tuning: &Tuning,
) -> Result<Output, String> {
    let run = || tiled::aggregate::<L>(xs, ys, vs, ax, ay, tuning);
    let out = if parallel {
        run()
    } else {
        // A single-thread pool measures the binning overhead without parallelism.
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("thread pool")
            .install(run)
    };
    out.map(<L::Out as crate::layout::Element>::wrap)
}

fn run<L: Layout>(
    kind: Kind,
    strategy: &Strategy,
    (xs, ys, vs): (&[f64], &[f64], Option<&[f64]>),
    (ax, ay): (&Axis, &Axis),
    parallel: bool,
) -> Result<Output, String> {
    match kind {
        Kind::Grid => Ok(grid::<L>(xs, ys, vs, ax, ay, parallel)),
        Kind::Tiled => tiled::<L>(xs, ys, vs, ax, ay, parallel, &strategy.tuning),
    }
}

/// 2D point aggregation into a `(ay.n, ax.n)` row-major grid.
///
/// `vs` must be provided for everything except `Count`; for `Count` it restricts the
/// count to non-NaN values, like `ds.count('col')`. Fails only when an explicit tiled
/// strategy would exceed its buffer limit.
#[allow(clippy::too_many_arguments)]
pub fn aggregate(
    red: Reduction,
    xs: &[f64],
    ys: &[f64],
    vs: Option<&[f64]>,
    ax: &Axis,
    ay: &Axis,
    parallel: bool,
    strategy: &Strategy,
) -> Result<Output, String> {
    let (kind, layout) = match strategy.kind {
        Some(kind) => (kind, strategy.layout),
        None => {
            let c = crate::auto::choose(red, (xs, ys), (ax, ay), parallel);
            (c.kind, c.layout)
        }
    };
    let data = (xs, ys, vs);
    let axes = (ax, ay);
    use LayoutKind::*;
    match (red, layout) {
        (Reduction::Count, U16) => run::<CountNarrow<u16>>(kind, strategy, data, axes, parallel),
        (Reduction::Count, U8) => run::<CountNarrow<u8>>(kind, strategy, data, axes, parallel),
        (Reduction::Count, _) => run::<CountU32>(kind, strategy, data, axes, parallel),
        (Reduction::Sum, _) => run::<Values<SumOp>>(kind, strategy, data, axes, parallel),
        (Reduction::Min, _) => run::<Values<MinOp>>(kind, strategy, data, axes, parallel),
        (Reduction::Max, _) => run::<Values<MaxOp>>(kind, strategy, data, axes, parallel),
        (Reduction::Mean, Separate) => run::<MeanSeparate>(kind, strategy, data, axes, parallel),
        (Reduction::Mean, Interleaved) => {
            run::<MeanInterleaved>(kind, strategy, data, axes, parallel)
        }
        (Reduction::Mean, Packed) => run::<MeanPacked>(kind, strategy, data, axes, parallel),
        (Reduction::Mean, U16) => run::<MeanNarrow<u16>>(kind, strategy, data, axes, parallel),
        (Reduction::Mean, U8) => run::<MeanNarrow<u8>>(kind, strategy, data, axes, parallel),
    }
}

fn accumulate_cat(
    xs: &[f64],
    ys: &[f64],
    codes: &[i32],
    ncat: usize,
    ax: &Axis,
    ay: &Axis,
) -> Vec<u32> {
    let mut counts = vec![0u32; ax.n * ay.n * ncat];
    for_each_cell(xs, ys, ax, ay, |i, c| {
        // Negative codes mark missing categories.
        if let Ok(k) = usize::try_from(codes[i]) {
            if k < ncat {
                counts[c * ncat + k] += 1;
            }
        }
    });
    counts
}

/// Per-category point counts into a `(ay.n, ax.n, ncat)` row-major grid.
/// Codes outside `0..ncat` are skipped.
pub fn aggregate_count_cat(
    xs: &[f64],
    ys: &[f64],
    codes: &[i32],
    ncat: usize,
    ax: &Axis,
    ay: &Axis,
    parallel: bool,
) -> Vec<u32> {
    if !parallel {
        return accumulate_cat(xs, ys, codes, ncat, ax, ay);
    }
    chunks(xs.len())
        .into_par_iter()
        .map(|r| accumulate_cat(&xs[r.clone()], &ys[r.clone()], &codes[r], ncat, ax, ay))
        .reduce_with(|mut a, b| {
            a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
            a
        })
        .unwrap_or_else(|| vec![0; ax.n * ay.n * ncat])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axes() -> (Axis, Axis) {
        (
            Axis::new(0.0, 10.0, 10).unwrap(),
            Axis::new(0.0, 10.0, 5).unwrap(),
        )
    }

    #[test]
    fn upper_bound_folds_into_last_bin() {
        let (ax, _) = axes();
        assert_eq!(ax.pixel(0.0), Some(0));
        assert_eq!(ax.pixel(9.999), Some(9));
        assert_eq!(ax.pixel(10.0), Some(9));
        assert_eq!(ax.pixel(10.0 + 1e-12), None);
        assert_eq!(ax.pixel(f64::NAN), None);
    }

    const STRATEGIES: [&str; 11] = [
        "grid",
        "grid_interleaved",
        "grid_packed",
        "grid_u16",
        "grid_u8",
        "tiled",
        "tiled_interleaved",
        "tiled_u8",
        // Tiny rounds and stripes exercise multi-round binning and many stripes.
        "tiled:stripes=1000,round=1000",
        "tiled_u16:stripes=3,tile_bytes=1,round=7",
        "auto",
    ];

    #[test]
    fn strategies_agree() {
        let (ax, ay) = axes();
        let n = 3 * MIN_CHUNK + 17;
        let xs: Vec<f64> = (0..n).map(|i| (i % 1000) as f64 / 90.0).collect();
        let ys: Vec<f64> = (0..n).map(|i| (i % 777) as f64 / 70.0).collect();
        let vs: Vec<f64> = (0..n).map(|i| (i % 13) as f64).collect();
        for red in [
            Reduction::Count,
            Reduction::Sum,
            Reduction::Min,
            Reduction::Max,
            Reduction::Mean,
        ] {
            let auto = Strategy::AUTO;
            let want = aggregate(red, &xs, &ys, Some(&vs), &ax, &ay, false, &auto).unwrap();
            for name in STRATEGIES {
                let strategy = Strategy::parse(name).unwrap();
                for parallel in [false, true] {
                    let got =
                        aggregate(red, &xs, &ys, Some(&vs), &ax, &ay, parallel, &strategy).unwrap();
                    match (&want, got) {
                        (Output::U32(a), Output::U32(b)) => assert_eq!(a, &b, "{name} {red:?}"),
                        // Small integer values keep float sums exact.
                        (Output::F64(a), Output::F64(b)) => assert!(
                            a.iter()
                                .zip(&b)
                                .all(|(p, q)| p == q || (p.is_nan() && q.is_nan())),
                            "{name} {red:?}"
                        ),
                        _ => panic!("dtype mismatch"),
                    }
                }
            }
        }
    }

    #[test]
    fn narrow_counters_carry_exactly() {
        let (ax, ay) = axes();
        // Far more points in one cell than a u16 holds, plus a few elsewhere.
        let mut xs = vec![0.5; 200_000];
        let mut ys = vec![0.5; 200_000];
        xs.extend([5.5, 9.5, 10.0]);
        ys.extend([2.5, 4.5, 10.0]);
        for name in ["grid_u8", "grid_u16", "tiled_u8", "tiled_u16"] {
            let s = Strategy::parse(name).unwrap();
            for parallel in [false, true] {
                let Output::U32(c) =
                    aggregate(Reduction::Count, &xs, &ys, None, &ax, &ay, parallel, &s).unwrap()
                else {
                    panic!("dtype")
                };
                assert_eq!(c[0], 200_000, "{name}");
                assert_eq!(c.iter().sum::<u32>(), 200_003, "{name}");
            }
        }
    }

    #[test]
    fn tiled_buffer_limit_is_an_error() {
        let (ax, ay) = axes();
        let xs = vec![1.0; 1000];
        let s = Strategy::parse("tiled:round=1000000,max_buffer_bytes=1000").unwrap();
        let r = aggregate(Reduction::Count, &xs, &xs, None, &ax, &ay, true, &s);
        assert!(r.unwrap_err().contains("limit"));
    }

    #[test]
    fn parse_rejects_garbage() {
        for bad in [
            "fast",
            "grid_wide",
            "tiled:stripes",
            "tiled:foo=1",
            "tiled:round=x",
        ] {
            assert!(Strategy::parse(bad).is_err(), "{bad}");
        }
    }
}
