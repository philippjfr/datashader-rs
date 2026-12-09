//! Picks a layout and partitioning for `strategy="auto"`.
//!
//! The thresholds were calibrated on an Apple M-series machine (see docs/notes/datashader-rs.md in the repository). The model is
//! that a per-thread grid is fast while the part of it a thread touches stays in L2, and
//! that tiling pays for an extra pass over the points, so it only wins when it avoids
//! misses or the cost of allocating and merging one grid per thread.

use crate::kernels::grid_count;
use crate::{Axis, Float, Kind, LayoutKind, Reduction};

/// Cache line size used to count touched memory.
const LINE: usize = 128;
/// Per-thread working set above which grids start missing L2.
const L2_BUDGET: usize = 3 << 20;
/// A lone thread has a whole cache cluster to itself.
const L2_BUDGET_SERIAL: usize = 8 << 20;
/// Points inspected to estimate the working set.
const SAMPLE: usize = 1 << 18;
/// Allocating and merging one grid per thread costs about as much as this many bytes
/// of grid per point; beyond it tiling wins even for cache-friendly input.
const GRID_BYTES_PER_POINT: usize = 48;
/// Below this many points tiling's fixed cost (binning buffers, a second pass) is more than
/// grids cost, even when the grids miss L2.
const MIN_TILED_POINTS: usize = 1 << 21;
/// `count_cat` grids are `ncat` times larger, so tiling pays from fewer points.
#[cfg(feature = "parallel")]
const MIN_TILED_POINTS_CAT: usize = 1 << 19;
/// Canvases smaller than this keep the plain u32 layouts, where narrow counters do not pay.
const NARROW_MIN_CELLS: usize = 1 << 16;

/// Narrow counters need no extra memory (sparse carries) and shrink the footprint,
/// so they are the default once the canvas is big enough to matter. A count with fewer
/// points than cells keeps u32 counters: its grid is mostly untouched zero pages, which the
/// u32 output can be without a pass that widens every narrow counter.
fn layout(red: Reduction, cells: usize, points: usize) -> LayoutKind {
    match (red, cells >= NARROW_MIN_CELLS) {
        (Reduction::Count, true) if points >= cells => LayoutKind::U8,
        (Reduction::Mean, true) => LayoutKind::U8,
        (Reduction::Mean, false) => LayoutKind::Packed,
        _ => LayoutKind::Separate,
    }
}

fn cell_bytes(red: Reduction, layout: LayoutKind) -> usize {
    match (red, layout) {
        (Reduction::Count, LayoutKind::U8) => 1,
        (Reduction::Count, _) => 4,
        (Reduction::Mean, LayoutKind::U8) => 9,
        (Reduction::Mean, _) => 12,
        _ => 8,
    }
}

pub(crate) fn choose<T: Float>(
    red: Reduction,
    points: (&[T], &[T]),
    axes: (&Axis, &Axis),
    parallel: bool,
) -> (Kind, LayoutKind) {
    let cells = axes.0.n * axes.1.n;
    let layout = layout(red, cells, points.0.len());
    match kind(
        points,
        axes,
        cell_bytes(red, layout),
        cells,
        MIN_TILED_POINTS,
        parallel,
    ) {
        Kind::Grid => (Kind::Grid, layout),
        Kind::Tiled if red == Reduction::Mean => (Kind::Tiled, LayoutKind::Packed),
        Kind::Tiled => (Kind::Tiled, LayoutKind::Separate),
    }
}

/// `count_cat` keeps `ncat` u32 counters per cell.
#[cfg(feature = "parallel")]
pub(crate) fn choose_cat<T: Float>(
    points: (&[T], &[T]),
    axes: (&Axis, &Axis),
    ncat: usize,
    parallel: bool,
) -> Kind {
    let cells = axes.0.n * axes.1.n * ncat.max(1);
    kind(
        points,
        axes,
        4 * ncat.max(1),
        cells,
        MIN_TILED_POINTS_CAT,
        parallel,
    )
}

fn kind<T: Float>(
    (xs, ys): (&[T], &[T]),
    (ax, ay): (&Axis, &Axis),
    cell_bytes: usize,
    grid_cells: usize,
    min_tiled_points: usize,
    parallel: bool,
) -> Kind {
    let budget = if parallel {
        L2_BUDGET
    } else {
        L2_BUDGET_SERIAL
    };
    let n = xs.len();
    let bytes = ax.n * ay.n * cell_bytes;
    if n < min_tiled_points {
        return Kind::Grid;
    }
    // A grid pass gives each grid at least as many points as it has cells, so with few
    // points per cell it allocates fewer grids than there are threads.
    let grids = if parallel {
        grid_count(n, grid_cells)
    } else {
        1
    };
    if grids * bytes > GRID_BYTES_PER_POINT * n {
        return Kind::Tiled;
    }
    if bytes <= budget {
        return Kind::Grid;
    }
    if working_set(xs, ys, (ax, ay), cell_bytes, n / grids) > budget {
        Kind::Tiled
    } else {
        Kind::Grid
    }
}

/// Estimated bytes of grid one thread touches when processing `per_thread` points.
///
/// Counts the cache lines hit by a contiguous window of the input, which keeps sorted input
/// looking like what one thread's slice looks like, then extrapolates to `per_thread` points
/// assuming the points spread uniformly over the lines seen.
fn working_set<T: Float>(
    xs: &[T],
    ys: &[T],
    (ax, ay): (&Axis, &Axis),
    cell_bytes: usize,
    per_thread: usize,
) -> usize {
    let total_lines = (ax.n * ay.n * cell_bytes).div_ceil(LINE);
    let k = xs.len().min(SAMPLE);
    let start = (xs.len() - k) / 2;
    let mut seen = vec![0u64; total_lines.div_ceil(64)];
    for (&x, &y) in xs[start..start + k].iter().zip(&ys[start..start + k]) {
        if let (Some(px), Some(py)) = (ax.pixel(x.to_f64()), ay.pixel(y.to_f64())) {
            let line = (py * ax.n + px) * cell_bytes / LINE;
            seen[line / 64] |= 1 << (line % 64);
        }
    }
    let distinct = seen.iter().map(|w| w.count_ones() as usize).sum::<usize>();

    // Solve distinct = L * (1 - exp(-k / L)) for the effective number of lines L, then
    // evaluate the same curve at `per_thread` points.
    let hit = |l: f64, m: f64| l * (1.0 - (-m / l).exp());
    let (mut lo, mut hi) = (distinct.max(1) as f64, total_lines as f64);
    if hit(hi, k as f64) <= distinct as f64 {
        lo = hi;
    }
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if hit(mid, k as f64) < distinct as f64 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let lines = hit(hi, per_thread as f64).min(total_lines as f64);
    lines as usize * LINE
}
