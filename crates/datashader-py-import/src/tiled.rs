//! Tiled aggregation: points are binned into horizontal stripes, then each stripe is
//! accumulated by a single thread, so there are no per-thread canvases to merge.
//!
//! Points are processed in rounds. Within a round every thread bins its slice of the
//! input into per-stripe buckets (pass 1); then each stripe is drained by one task
//! (pass 2). Rounds keep the buckets small, and the threads' slices advance in lockstep
//! through the input so that sorted input still reaches every stripe in each round.

use rayon::prelude::*;

use crate::core::{for_each_pixel, Axis};
use crate::layout::Layout;

/// Tunable knobs, exposed through the strategy string for experiments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tuning {
    /// Target number of stripes; the actual count follows from the row granularity.
    pub stripes: usize,
    /// Upper bound on one stripe's accumulator size.
    pub tile_bytes: usize,
    /// Points binned per round across all threads; 0 picks a size from the input length.
    pub round: usize,
    /// Upper bound on the bytes of binning buffers; larger requests are an error.
    pub max_buffer_bytes: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            stripes: 128,
            tile_bytes: 256 << 10,
            round: 0,
            max_buffer_bytes: 2 << 30,
        }
    }
}

/// A binned point: stripe-local cell index, plus the value when the layout needs it.
trait Record: Copy + Send + Sync {
    fn new(cell: u32, val: f64) -> Self;
    fn cell(self) -> usize;
    fn val(self) -> f64;
}

impl Record for u32 {
    #[inline(always)]
    fn new(cell: u32, _: f64) -> Self {
        cell
    }
    #[inline(always)]
    fn cell(self) -> usize {
        self as usize
    }
    #[inline(always)]
    fn val(self) -> f64 {
        0.0
    }
}

/// Unpadded, 12 instead of 16 bytes per point.
#[derive(Clone, Copy)]
#[repr(C, packed)]
struct WithValue {
    val: f64,
    cell: u32,
}

impl Record for WithValue {
    #[inline(always)]
    fn new(cell: u32, val: f64) -> Self {
        Self { val, cell }
    }
    #[inline(always)]
    fn cell(self) -> usize {
        self.cell as usize
    }
    #[inline(always)]
    fn val(self) -> f64 {
        self.val
    }
}

/// Stripes of `1 << shift` rows, so the stripe of a row is a shift.
struct Plan {
    shift: u32,
    count: usize,
}

impl Plan {
    fn new<L: Layout>(w: usize, h: usize, t: &Tuning) -> Self {
        let by_count = h.div_ceil(t.stripes.max(1)).max(1);
        let by_bytes = (t.tile_bytes / (w * L::CELL_BYTES).max(1)).max(1);
        let rows = by_count.min(by_bytes);
        // Round down to a power of two.
        let shift = usize::BITS - 1 - rows.leading_zeros();
        Self {
            shift,
            count: h.div_ceil(1 << shift),
        }
    }

    fn rows(&self, stripe: usize, h: usize) -> usize {
        (1usize << self.shift).min(h - (stripe << self.shift))
    }
}

/// Worst-case bytes held by the two sets of bucket buffers. Each set holds at most one
/// round of records however skewed the input is, because buffers are cleared per round;
/// Vec doubling can overshoot that by 2x.
fn buffer_bytes<R: Record>(round: usize) -> usize {
    2 * 2 * round * std::mem::size_of::<R>()
}

pub fn aggregate<L: Layout>(
    xs: &[f64],
    ys: &[f64],
    vs: Option<&[f64]>,
    ax: &Axis,
    ay: &Axis,
    tuning: &Tuning,
) -> Result<Vec<L::Out>, String> {
    if L::USES_VALUES {
        aggregate_with::<L, WithValue>(xs, ys, vs, ax, ay, tuning)
    } else {
        aggregate_with::<L, u32>(xs, ys, vs, ax, ay, tuning)
    }
}

fn aggregate_with<L: Layout, R: Record>(
    xs: &[f64],
    ys: &[f64],
    vs: Option<&[f64]>,
    ax: &Axis,
    ay: &Axis,
    tuning: &Tuning,
) -> Result<Vec<L::Out>, String> {
    let (w, h) = (ax.n, ay.n);
    let plan = Plan::new::<L>(w, h, tuning);
    let threads = rayon::current_num_threads();
    // Rounds large enough to amortise thread wake-ups, small enough to stay in cache.
    let round = match tuning.round {
        0 => (xs.len() / 10).clamp(1 << 20, 4 << 20),
        r => r,
    };
    let need = buffer_bytes::<R>(round);
    if need > tuning.max_buffer_bytes {
        return Err(format!(
            "tiled round of {round} points needs up to {need} bytes of buffers, \
             above the limit of {}",
            tuning.max_buffer_bytes
        ));
    }

    let mut stripes: Vec<L> = (0..plan.count)
        .map(|s| L::new(plan.rows(s, h) * w))
        .collect();
    // Uniform input fills each bucket to about this size; skewed buckets still grow.
    let cap = (round / (threads * plan.count)).min(xs.len() / (threads * plan.count)) * 5 / 4 + 16;
    let mut buckets: [Vec<Vec<Vec<R>>>; 2] = std::array::from_fn(|_| {
        (0..threads)
            .map(|_| (0..plan.count).map(|_| Vec::with_capacity(cap)).collect())
            .collect()
    });

    let slice = xs.len().div_ceil(threads);
    let step = (round / threads).max(1);
    let mask = (1usize << plan.shift) - 1;
    let rounds = slice.div_ceil(step);

    let fill = |bs: &mut Vec<Vec<Vec<R>>>, round: usize| {
        bs.par_iter_mut()
            .with_max_len(1)
            .enumerate()
            .for_each(|(t, bs)| {
                let lo = t * slice + round * step;
                let start = lo.min(xs.len());
                let end = (lo + step).min((t + 1) * slice).min(xs.len());
                bs.iter_mut().for_each(Vec::clear);
                bin::<R>(
                    &xs[start..end],
                    &ys[start..end],
                    vs.map(|v| &v[start..end]),
                    (ax, ay),
                    (plan.shift, mask),
                    bs,
                );
            });
    };
    let drain = |stripes: &mut Vec<L>, bs: &Vec<Vec<Vec<R>>>| {
        stripes
            .par_iter_mut()
            .with_max_len(1)
            .enumerate()
            .for_each(|(s, acc)| {
                for b in bs {
                    for &r in &b[s] {
                        acc.add(r.cell(), r.val());
                    }
                }
            });
    };

    // Draining round r overlaps with binning round r + 1: one is bound by memory
    // bandwidth and the other by cache latency.
    if rounds > 0 {
        fill(&mut buckets[0], 0);
    }
    for r in 0..rounds {
        let [cur, next] = &mut buckets;
        if r + 1 < rounds {
            rayon::join(|| drain(&mut stripes, cur), || fill(next, r + 1));
        } else {
            drain(&mut stripes, cur);
        }
        buckets.swap(0, 1);
    }

    stripes.par_iter_mut().for_each(L::seal);

    // Stripes are contiguous row ranges, so each one writes its own slice of the output.
    let mut out = vec![L::Out::default(); w * h];
    let mut rest = out.as_mut_slice();
    let mut parts = Vec::with_capacity(plan.count);
    for s in 0..plan.count {
        let (head, tail) = rest.split_at_mut(plan.rows(s, h) * w);
        parts.push(head);
        rest = tail;
    }
    parts
        .into_par_iter()
        .zip(&stripes)
        .for_each(|(part, stripe)| L::combine(std::slice::from_ref(stripe), 0, part));
    Ok(out)
}

fn bin<R: Record>(
    xs: &[f64],
    ys: &[f64],
    vs: Option<&[f64]>,
    (ax, ay): (&Axis, &Axis),
    (shift, mask): (u32, usize),
    buckets: &mut [Vec<R>],
) {
    let w = ax.n;
    for_each_pixel(xs, ys, ax, ay, |i, px, py| {
        let v = match vs {
            Some(vs) if vs[i].is_nan() => return,
            Some(vs) => vs[i],
            None => 0.0,
        };
        buckets[py >> shift].push(R::new(((py & mask) * w + px) as u32, v));
    });
}
