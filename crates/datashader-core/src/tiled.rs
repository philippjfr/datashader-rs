//! Tiled aggregation: points are binned into horizontal stripes, then each stripe is
//! accumulated by a single thread, so there are no per-thread canvases to merge.
//!
//! Points are processed in rounds. Within a round every thread bins its slice of the
//! input into per-stripe buckets (pass 1); then each stripe is drained by one task
//! (pass 2). Rounds keep the buckets small, and the threads' slices advance in lockstep
//! through the input so that sorted input still reaches every stripe in each round.
//!
//! `count_cat` uses the same pipeline, with each stripe owning its rows of the output
//! directly, so the only memory beyond the output is the bucket buffers.

use std::ops::Range;

use rayon::prelude::*;

use crate::kernels::{for_each_pixel, threads};
use crate::layout::Layout;
use crate::{Axis, Error, Float, Tuning};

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
    fn new(w: usize, h: usize, cell_bytes: usize, t: &Tuning) -> Self {
        let by_count = h.div_ceil(t.stripes.max(1)).max(1);
        let by_bytes = (t.tile_bytes / (w * cell_bytes).max(1)).max(1);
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

pub(crate) fn aggregate<L: Layout, T: Float>(
    xs: &[T],
    ys: &[T],
    vs: Option<&[T]>,
    ax: &Axis,
    ay: &Axis,
    tuning: &Tuning,
) -> Result<Vec<L::Out>, Error> {
    if L::USES_VALUES {
        aggregate_with::<L, WithValue, T>(xs, ys, vs, ax, ay, tuning)
    } else {
        aggregate_with::<L, u32, T>(xs, ys, vs, ax, ay, tuning)
    }
}

fn aggregate_with<L: Layout, R: Record, T: Float>(
    xs: &[T],
    ys: &[T],
    vs: Option<&[T]>,
    ax: &Axis,
    ay: &Axis,
    tuning: &Tuning,
) -> Result<Vec<L::Out>, Error> {
    let (w, h) = (ax.n, ay.n);
    let plan = Plan::new(w, h, L::CELL_BYTES, tuning);
    let mask = (1usize << plan.shift) - 1;
    let mut stripes: Vec<L> = (0..plan.count)
        .map(|s| L::new(plan.rows(s, h) * w))
        .collect();
    pipeline::<R, L>(
        xs.len(),
        tuning,
        &mut stripes,
        |r, bs| {
            bin::<R, T>(
                &xs[r.clone()],
                &ys[r.clone()],
                vs.map(|v| &v[r]),
                (ax, ay),
                (plan.shift, mask),
                bs,
            )
        },
        |acc, r| acc.add(r.cell(), r.val()),
    )?;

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

/// Rounds of binning `n` points into one bucket per stripe and draining each stripe's
/// buckets into `stripes` with `add`. `bin` fills the buckets for a range of points.
fn pipeline<R: Record, S: Send>(
    n: usize,
    tuning: &Tuning,
    stripes: &mut [S],
    bin: impl Fn(Range<usize>, &mut [Vec<R>]) + Sync,
    add: impl Fn(&mut S, R) + Sync,
) -> Result<(), Error> {
    let count = stripes.len();
    let threads = threads();
    // Rounds large enough to amortise thread wake-ups, small enough to stay in cache.
    let round = match tuning.round {
        0 => (n / 10).clamp(1 << 20, 4 << 20),
        r => r,
    };
    let need = buffer_bytes::<R>(round);
    if need > tuning.max_buffer_bytes {
        return Err(Error::BufferLimit {
            round,
            needed: need,
            limit: tuning.max_buffer_bytes,
        });
    }

    // Uniform input fills each bucket to about this size; skewed buckets still grow.
    let cap = (round / (threads * count)).min(n / (threads * count)) * 5 / 4 + 16;
    let mut buckets: [Vec<Vec<Vec<R>>>; 2] = std::array::from_fn(|_| {
        (0..threads)
            .map(|_| (0..count).map(|_| Vec::with_capacity(cap)).collect())
            .collect()
    });

    let slice = n.div_ceil(threads);
    let step = (round / threads).max(1);
    let rounds = slice.div_ceil(step);

    let fill = |bs: &mut Vec<Vec<Vec<R>>>, round: usize| {
        bs.par_iter_mut()
            .with_max_len(1)
            .enumerate()
            .for_each(|(t, bs)| {
                let lo = t * slice + round * step;
                let start = lo.min(n);
                let end = (lo + step).min((t + 1) * slice).min(n);
                bs.iter_mut().for_each(Vec::clear);
                bin(start..end.max(start), bs);
            });
    };
    let drain = |stripes: &mut [S], bs: &Vec<Vec<Vec<R>>>| {
        stripes
            .par_iter_mut()
            .with_max_len(1)
            .enumerate()
            .for_each(|(s, acc)| {
                for b in bs {
                    for &r in &b[s] {
                        add(acc, r);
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
            rayon::join(|| drain(stripes, cur), || fill(next, r + 1));
        } else {
            drain(stripes, cur);
        }
        buckets.swap(0, 1);
    }
    Ok(())
}

/// Per-category counts into a `(ay.n, ax.n, ncat)` row-major grid. Returns `None` when
/// there are no categories or a stripe's counts do not fit the u32 record index.
pub(crate) fn count_cat<T: Float>(
    xs: &[T],
    ys: &[T],
    codes: &[i32],
    ncat: usize,
    (ax, ay): (&Axis, &Axis),
    tuning: &Tuning,
) -> Option<Result<Vec<u32>, Error>> {
    let (w, h) = (ax.n, ay.n);
    let row = w
        .checked_mul(ncat)
        .filter(|&r| r > 0 && r <= u32::MAX as usize)?;
    let plan = Plan::new(w, h, 4 * ncat, tuning);
    let rows = 1usize << plan.shift;
    if rows * row > 1 << 32 {
        return None;
    }
    let mask = rows - 1;
    let mut out = vec![0u32; row * h];
    let mut stripes: Vec<&mut [u32]> = out.chunks_mut(rows * row).collect();
    let res = pipeline::<u32, &mut [u32]>(
        xs.len(),
        tuning,
        &mut stripes,
        |r, bs| {
            let codes = &codes[r.clone()];
            for_each_pixel(&xs[r.clone()], &ys[r], ax, ay, |i, px, py| {
                // Negative codes mark missing categories.
                if let Ok(k) = usize::try_from(codes[i]) {
                    if k < ncat {
                        bs[py >> plan.shift].push((((py & mask) * w + px) * ncat + k) as u32);
                    }
                }
            });
        },
        |stripe, r| stripe[r as usize] += 1,
    );
    drop(stripes);
    Some(res.map(|()| out))
}

fn bin<R: Record, T: Float>(
    xs: &[T],
    ys: &[T],
    vs: Option<&[T]>,
    (ax, ay): (&Axis, &Axis),
    (shift, mask): (u32, usize),
    buckets: &mut [Vec<R>],
) {
    let w = ax.n;
    for_each_pixel(xs, ys, ax, ay, |i, px, py| {
        let v = match vs {
            Some(vs) => match vs[i].to_f64() {
                v if v.is_nan() => return,
                v => v,
            },
            None => 0.0,
        };
        buckets[py >> shift].push(R::new(((py & mask) * w + px) as u32, v));
    });
}
