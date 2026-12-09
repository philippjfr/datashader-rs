//! Grid and tiled aggregation over the accumulator layouts.

#[cfg(feature = "parallel")]
use std::ops::Range;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::layout::{
    CountNarrow, CountU32, Element, Layout, MaxOp, MeanInterleaved, MeanNarrow, MeanPacked,
    MeanSeparate, MinOp, SumOp, Values,
};
use crate::{Axis, Error, Float, Kind, LayoutKind, Output, Reduction, Strategy, Tuning};

/// Smallest chunk worth giving to a thread; avoids allocating a grid per few points.
#[cfg(feature = "parallel")]
pub(crate) const MIN_CHUNK: usize = 1 << 16;

/// Threads a parallel call spreads over.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn threads() -> usize {
    #[cfg(feature = "parallel")]
    return rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    return 1;
}

/// Calls `f(i, px, py)` for each point that lands on the canvas.
#[inline(always)]
pub(crate) fn for_each_pixel<T: Float>(
    xs: &[T],
    ys: &[T],
    ax: &Axis,
    ay: &Axis,
    mut f: impl FnMut(usize, usize, usize),
) {
    // Two copies of the loop, so that the default float64 rule has no per-point branch on
    // the axis kind.
    if !ax.is_browser() && !ay.is_browser() {
        for (i, (&x, &y)) in xs.iter().zip(ys).enumerate() {
            if let (Some(px), Some(py)) = (ax.exact_pixel(x.to_f64()), ay.exact_pixel(y.to_f64())) {
                f(i, px, py);
            }
        }
        return;
    }
    if let (Some(rx), Some(ry)) = (ax.browser_rule(), ay.browser_rule()) {
        for (i, (&x, &y)) in xs.iter().zip(ys).enumerate() {
            if let (Some(px), Some(py)) = (rx.pixel(x.to_f64(), ax.n), ry.pixel(y.to_f64(), ay.n)) {
                f(i, px, py);
            }
        }
        return;
    }
    for (i, (&x, &y)) in xs.iter().zip(ys).enumerate() {
        if let (Some(px), Some(py)) = (ax.pixel(x.to_f64()), ay.pixel(y.to_f64())) {
            f(i, px, py);
        }
    }
}

/// Calls `f(i, cell)` for each point that lands on the canvas.
#[inline(always)]
fn for_each_cell<T: Float>(
    xs: &[T],
    ys: &[T],
    ax: &Axis,
    ay: &Axis,
    mut f: impl FnMut(usize, usize),
) {
    for_each_pixel(xs, ys, ax, ay, |i, px, py| f(i, py * ax.n + px));
}

fn accumulate<L: Layout, T: Float>(
    xs: &[T],
    ys: &[T],
    vs: Option<&[T]>,
    ax: &Axis,
    ay: &Axis,
) -> L {
    let mut g = L::new(ax.n * ay.n);
    match vs {
        None => for_each_cell(xs, ys, ax, ay, |_, c| g.add(c, 0.0)),
        Some(vs) => for_each_cell(xs, ys, ax, ay, |i, c| {
            let v = vs[i].to_f64();
            if !v.is_nan() {
                g.add(c, v);
            }
        }),
    }
    g
}

#[cfg(feature = "parallel")]
fn chunk_size(len: usize, cells: usize) -> usize {
    let min = len.div_ceil(threads()).max(MIN_CHUNK).max(cells);
    // Spread the remainder over whole chunks instead of giving it a grid of its own.
    len.div_ceil((len / min).max(1)).max(1)
}

/// How many grids of `cells` cells a parallel grid pass over `len` points allocates.
pub(crate) fn grid_count(len: usize, cells: usize) -> usize {
    #[cfg(feature = "parallel")]
    return len.div_ceil(chunk_size(len, cells)).max(1);
    #[cfg(not(feature = "parallel"))]
    return {
        let _ = (len, cells);
        1
    };
}

/// Row ranges, at most one per thread, each with its own grid of `cells` cells. A range
/// holds at least `cells` points: below that, clearing and merging its grid costs more than
/// accumulating the points (a zoomed-in view over a large canvas).
#[cfg(feature = "parallel")]
pub(crate) fn chunks(len: usize, cells: usize) -> Vec<Range<usize>> {
    let size = chunk_size(len, cells);
    (0..len)
        .step_by(size)
        .map(|s| s..(s + size).min(len))
        .collect()
}

fn grid<L: Layout, T: Float>(
    xs: &[T],
    ys: &[T],
    vs: Option<&[T]>,
    ax: &Axis,
    ay: &Axis,
    parallel: bool,
) -> Output {
    let cells = ax.n * ay.n;
    // With a single grid, waking the pool for it and for a parallel finish only adds latency.
    let parallel = parallel && grid_count(xs.len(), cells) > 1;
    #[cfg(feature = "parallel")]
    let mut grids: Vec<L> = if parallel {
        chunks(xs.len(), cells)
            .into_par_iter()
            .map(|r| accumulate(&xs[r.clone()], &ys[r.clone()], vs.map(|v| &v[r]), ax, ay))
            .collect()
    } else {
        vec![accumulate(xs, ys, vs, ax, ay)]
    };
    #[cfg(not(feature = "parallel"))]
    let mut grids: Vec<L> = vec![accumulate(xs, ys, vs, ax, ay)];
    if grids.is_empty() {
        grids.push(L::new(cells));
    }
    <L::Out as Element>::wrap(L::finish(grids, cells, parallel))
}

#[cfg(feature = "parallel")]
fn tiled<L: Layout, T: Float>(
    data: (&[T], &[T], Option<&[T]>),
    (ax, ay): (&Axis, &Axis),
    parallel: bool,
    tuning: &Tuning,
) -> Result<Output, Error> {
    let (xs, ys, vs) = data;
    let run = || crate::tiled::aggregate::<L, T>(xs, ys, vs, ax, ay, tuning);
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
    out.map(<L::Out as Element>::wrap)
}

fn run<L: Layout, T: Float>(
    kind: Kind,
    tuning: &Tuning,
    (xs, ys, vs): (&[T], &[T], Option<&[T]>),
    (ax, ay): (&Axis, &Axis),
    parallel: bool,
) -> Result<Output, Error> {
    match kind {
        Kind::Grid => Ok(grid::<L, T>(xs, ys, vs, ax, ay, parallel)),
        #[cfg(feature = "parallel")]
        Kind::Tiled => tiled::<L, T>((xs, ys, vs), (ax, ay), parallel, tuning),
        #[cfg(not(feature = "parallel"))]
        Kind::Tiled => {
            let _ = tuning;
            Ok(grid::<L, T>(xs, ys, vs, ax, ay, parallel))
        }
    }
}

/// Aggregation into a `(ay.n, ax.n)` row-major grid. Inputs are already validated.
#[allow(clippy::too_many_arguments)]
pub(crate) fn aggregate<T: Float>(
    red: Reduction,
    xs: &[T],
    ys: &[T],
    vs: Option<&[T]>,
    ax: &Axis,
    ay: &Axis,
    parallel: bool,
    strategy: &Strategy,
) -> Result<Output, Error> {
    let parallel = parallel && cfg!(feature = "parallel");
    let (kind, layout) = match strategy.kind {
        Some(kind) => (kind, strategy.layout),
        None => crate::auto::choose(red, (xs, ys), (ax, ay), parallel),
    };
    let t = &strategy.tuning;
    let data = (xs, ys, vs);
    let axes = (ax, ay);
    use LayoutKind::*;
    match (red, layout) {
        (Reduction::Count, U16) => run::<CountNarrow<u16>, T>(kind, t, data, axes, parallel),
        (Reduction::Count, U8) => run::<CountNarrow<u8>, T>(kind, t, data, axes, parallel),
        (Reduction::Count, _) => run::<CountU32, T>(kind, t, data, axes, parallel),
        (Reduction::Sum, _) => run::<Values<SumOp>, T>(kind, t, data, axes, parallel),
        (Reduction::Min, _) => run::<Values<MinOp>, T>(kind, t, data, axes, parallel),
        (Reduction::Max, _) => run::<Values<MaxOp>, T>(kind, t, data, axes, parallel),
        (Reduction::Mean, Separate) => run::<MeanSeparate, T>(kind, t, data, axes, parallel),
        (Reduction::Mean, Interleaved) => run::<MeanInterleaved, T>(kind, t, data, axes, parallel),
        (Reduction::Mean, Packed) => run::<MeanPacked, T>(kind, t, data, axes, parallel),
        (Reduction::Mean, U16) => run::<MeanNarrow<u16>, T>(kind, t, data, axes, parallel),
        (Reduction::Mean, U8) => run::<MeanNarrow<u8>, T>(kind, t, data, axes, parallel),
    }
}

fn accumulate_cat<T: Float>(
    xs: &[T],
    ys: &[T],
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

/// Per-category counts into a `(ay.n, ax.n, ncat)` row-major grid. Inputs are validated.
pub(crate) fn count_cat<T: Float>(
    (xs, ys, codes): (&[T], &[T], &[i32]),
    ncat: usize,
    (ax, ay): (&Axis, &Axis),
    parallel: bool,
    strategy: &Strategy,
) -> Result<Vec<u32>, Error> {
    #[cfg(feature = "parallel")]
    if parallel {
        let kind = strategy
            .kind
            .unwrap_or_else(|| crate::auto::choose_cat((xs, ys), (ax, ay), ncat, parallel));
        if kind == Kind::Tiled {
            let tuning = &strategy.tuning;
            if let Some(out) = crate::tiled::count_cat(xs, ys, codes, ncat, (ax, ay), tuning) {
                return out;
            }
        }
        if grid_count(xs.len(), ax.n * ay.n * ncat) == 1 {
            return Ok(accumulate_cat(xs, ys, codes, ncat, ax, ay));
        }
        return Ok(chunks(xs.len(), ax.n * ay.n * ncat)
            .into_par_iter()
            .map(|r| accumulate_cat(&xs[r.clone()], &ys[r.clone()], &codes[r], ncat, ax, ay))
            .reduce_with(|mut a, b| {
                a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                a
            })
            .unwrap_or_else(|| vec![0; ax.n * ay.n * ncat]));
    }
    let _ = (parallel, strategy);
    Ok(accumulate_cat(xs, ys, codes, ncat, ax, ay))
}
