//! Picks a layout and partitioning for `strategy="auto"`.
//!
//! The thresholds were calibrated on an Apple M-series machine (see README). The model is
//! that a per-thread grid is fast while the part of it a thread touches stays in L2, and
//! that tiling pays for an extra pass over the points, so it only wins when it avoids
//! misses or the cost of allocating and merging one grid per thread.

use crate::core::{Axis, Kind, LayoutKind, Reduction};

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
/// Below this many points a single thread's chunk is all there is, so grids are free.
const MIN_TILED_POINTS: usize = 1 << 19;
/// Canvases smaller than this keep the plain u32 layouts, where narrow counters do not pay.
const NARROW_MIN_CELLS: usize = 1 << 16;

pub struct Choice {
    pub kind: Kind,
    pub layout: LayoutKind,
}

impl Choice {
    /// The equivalent explicit strategy string.
    pub fn name(&self) -> String {
        let kind = match self.kind {
            Kind::Grid => "grid",
            Kind::Tiled => "tiled",
        };
        let layout = match self.layout {
            LayoutKind::Separate => "separate",
            LayoutKind::Interleaved => "interleaved",
            LayoutKind::Packed => "packed",
            LayoutKind::U16 => "u16",
            LayoutKind::U8 => "u8",
        };
        format!("{kind}_{layout}")
    }
}

/// Narrow counters need no extra memory (sparse carries) and shrink the footprint,
/// so they are the default once the canvas is big enough to matter.
fn layout(red: Reduction, cells: usize) -> LayoutKind {
    match (red, cells >= NARROW_MIN_CELLS) {
        (Reduction::Count | Reduction::Mean, true) => LayoutKind::U8,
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

pub fn choose(
    red: Reduction,
    (xs, ys): (&[f64], &[f64]),
    (ax, ay): (&Axis, &Axis),
    parallel: bool,
) -> Choice {
    let cells = ax.n * ay.n;
    let layout = layout(red, cells);
    let grid = Choice {
        kind: Kind::Grid,
        layout,
    };
    let threads = if parallel {
        rayon::current_num_threads()
    } else {
        1
    };
    let budget = if parallel {
        L2_BUDGET
    } else {
        L2_BUDGET_SERIAL
    };
    let n = xs.len();
    let bytes = cells * cell_bytes(red, layout);
    if n < MIN_TILED_POINTS {
        return grid;
    }
    let tiled = Choice {
        kind: Kind::Tiled,
        layout: if red == Reduction::Mean {
            LayoutKind::Packed
        } else {
            LayoutKind::Separate
        },
    };
    if threads * bytes > GRID_BYTES_PER_POINT * n {
        return tiled;
    }
    if bytes <= budget {
        return grid;
    }
    let ws = working_set(xs, ys, (ax, ay), cell_bytes(red, layout), n / threads);
    if ws > budget {
        tiled
    } else {
        grid
    }
}

/// Estimated bytes of grid one thread touches when processing `per_thread` points.
///
/// Counts the cache lines hit by a contiguous window of the input, which keeps sorted input
/// looking like what one thread's slice looks like, then extrapolates to `per_thread` points
/// assuming the points spread uniformly over the lines seen.
fn working_set(
    xs: &[f64],
    ys: &[f64],
    (ax, ay): (&Axis, &Axis),
    cell_bytes: usize,
    per_thread: usize,
) -> usize {
    let total_lines = (ax.n * ay.n * cell_bytes).div_ceil(LINE);
    let k = xs.len().min(SAMPLE);
    let start = (xs.len() - k) / 2;
    let mut seen = vec![0u64; total_lines.div_ceil(64)];
    for (&x, &y) in xs[start..start + k].iter().zip(&ys[start..start + k]) {
        if let (Some(px), Some(py)) = (ax.pixel(x), ay.pixel(y)) {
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
