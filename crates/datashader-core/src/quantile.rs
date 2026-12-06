//! Exact quantiles with numpy's default (`linear`) method, without sorting or copying the data.
//!
//! The value at each needed rank is found by histogram refinement: a pass counts the values
//! in [`BINS`] equal-width bins over the current range and records each bin's minimum and
//! maximum, the bin holding the rank becomes the next range, and once a range holds at most
//! [`GATHER`] values they are copied and sorted. Bins are monotone in the value, so a bin's
//! values are exactly those between its minimum and maximum and each step loses no values;
//! the minimum and maximum of a range land in its first and last bin, so every step with two
//! distinct values makes progress. After [`MAX_DEPTH`] steps the rest is gathered, which
//! bounds the passes on adversarial data (values spread over many orders of magnitude).

use crate::Error;

/// Bins per refinement pass.
const BINS: usize = 4096;
/// Values copied and sorted once a range holds at most this many.
const GATHER: u64 = 1 << 16;
/// Refinement passes before the remaining range is gathered whatever its size.
const MAX_DEPTH: usize = 6;

/// Values to take quantiles of, visited in any order. NaN values are skipped.
pub(crate) trait Source: Sync {
    /// Folds every value into one accumulator per block and merges the blocks; `acc_bytes`
    /// is the size of one accumulator, which a parallel source uses to limit its threads.
    fn fold<A: Send>(
        &self,
        acc_bytes: usize,
        new: impl Fn() -> A + Send + Sync,
        add: impl Fn(&mut A, f64) + Send + Sync,
        merge: impl Fn(A, A) -> A + Send + Sync,
    ) -> A;
}

#[derive(Clone, Copy)]
struct Summary {
    finite: u64,
    neg_inf: u64,
    pos_inf: u64,
    min: f64,
    max: f64,
}

impl Summary {
    const EMPTY: Self = Self {
        finite: 0,
        neg_inf: 0,
        pos_inf: 0,
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
    };

    fn add(&mut self, v: f64) {
        if v.is_finite() {
            self.finite += 1;
            self.min = self.min.min(v);
            self.max = self.max.max(v);
        } else if v == f64::NEG_INFINITY {
            self.neg_inf += 1;
        } else if v == f64::INFINITY {
            self.pos_inf += 1;
        }
    }

    fn merge(mut self, o: Self) -> Self {
        self.finite += o.finite;
        self.neg_inf += o.neg_inf;
        self.pos_inf += o.pos_inf;
        self.min = self.min.min(o.min);
        self.max = self.max.max(o.max);
        self
    }

    fn len(&self) -> u64 {
        self.finite + self.neg_inf + self.pos_inf
    }
}

/// Checks that every quantile is in `[0, 1]`.
pub(crate) fn check_quantiles(qs: &[f64]) -> Result<(), Error> {
    if qs.iter().all(|q| (0.0..=1.0).contains(q)) {
        Ok(())
    } else {
        Err(Error::Invalid("quantiles must be between 0 and 1".into()))
    }
}

/// The quantiles `qs` (each in `[0, 1]`) of the non-NaN values of `src`, as
/// `numpy.nanquantile(values, qs)` computes them for float64 data. NaN for every quantile
/// when there are no values.
pub(crate) fn quantiles<S: Source>(src: &S, qs: &[f64]) -> Result<Vec<f64>, Error> {
    check_quantiles(qs)?;
    if qs.is_empty() {
        return Ok(Vec::new());
    }
    let s = src.fold(
        std::mem::size_of::<Summary>(),
        || Summary::EMPTY,
        Summary::add,
        Summary::merge,
    );
    let n = s.len();
    if n == 0 {
        return Ok(vec![f64::NAN; qs.len()]);
    }
    // numpy's _quantile and _get_indexes for method="linear".
    let last = (n - 1) as f64;
    let plan: Vec<(u64, u64, f64)> = qs
        .iter()
        .map(|&q| {
            let virt = last * q;
            if virt >= last {
                // numpy sets both indexes to -1, so gamma is virt + 1.
                (n - 1, n - 1, virt + 1.0)
            } else {
                let prev = virt.floor();
                (prev as u64, prev as u64 + 1, virt - prev)
            }
        })
        .collect();
    let mut ranks: Vec<u64> = plan.iter().flat_map(|&(a, b, _)| [a, b]).collect();
    ranks.sort_unstable();
    ranks.dedup();
    let values = select(src, &s, &ranks);
    let at = |r: u64| values[ranks.binary_search(&r).unwrap()];
    Ok(plan
        .iter()
        .map(|&(a, b, t)| lerp(at(a), at(b), t))
        .collect())
}

/// numpy's `_lerp`.
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    let d = b - a;
    if t >= 0.5 {
        b - d * (1.0 - t)
    } else {
        a + d * t
    }
}

/// The values at the sorted, distinct `ranks` (positions in the sorted non-NaN values).
fn select<S: Source>(src: &S, s: &Summary, ranks: &[u64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; ranks.len()];
    let mut finite = Vec::new();
    for (k, &r) in ranks.iter().enumerate() {
        if r < s.neg_inf {
            out[k] = f64::NEG_INFINITY;
        } else if r >= s.neg_inf + s.finite {
            out[k] = f64::INFINITY;
        } else {
            finite.push((k, r - s.neg_inf));
        }
    }
    if !finite.is_empty() {
        refine(src, (s.min, s.max), 0, s.finite, &finite, 0, &mut out);
    }
    out
}

/// Bin of `v` in `[lo, hi]`, monotone in `v`. Halving first keeps `hi - lo` finite.
#[inline(always)]
fn bin(v: f64, lo: f64, width: f64) -> usize {
    let t = (v * 0.5 - lo * 0.5) / width;
    ((t * BINS as f64) as usize).min(BINS - 1)
}

/// Resolves `ranks` (output slot, rank among finite values), all within the finite values in
/// `range`, of which there are `count` and below which there are `below`.
fn refine<S: Source>(
    src: &S,
    (lo, hi): (f64, f64),
    below: u64,
    count: u64,
    ranks: &[(usize, u64)],
    depth: usize,
    out: &mut [f64],
) {
    if lo == hi {
        for &(k, _) in ranks {
            out[k] = lo;
        }
        return;
    }
    let width = hi * 0.5 - lo * 0.5;
    if count <= GATHER || depth >= MAX_DEPTH || width <= 0.0 {
        let mut vals = src.fold(
            8 * count.min(GATHER) as usize,
            Vec::new,
            |acc: &mut Vec<f64>, v| {
                if lo <= v && v <= hi {
                    acc.push(v);
                }
            },
            |mut a, b| {
                a.extend(b);
                a
            },
        );
        vals.sort_unstable_by(f64::total_cmp);
        for &(k, r) in ranks {
            out[k] = vals[(r - below) as usize];
        }
        return;
    }
    struct Hist {
        counts: Vec<u64>,
        min: Vec<f64>,
        max: Vec<f64>,
    }
    let h = src.fold(
        BINS * 24,
        || Hist {
            counts: vec![0; BINS],
            min: vec![f64::INFINITY; BINS],
            max: vec![f64::NEG_INFINITY; BINS],
        },
        |h, v| {
            if lo <= v && v <= hi {
                let b = bin(v, lo, width);
                h.counts[b] += 1;
                h.min[b] = h.min[b].min(v);
                h.max[b] = h.max[b].max(v);
            }
        },
        |mut a, b| {
            for i in 0..BINS {
                a.counts[i] += b.counts[i];
                a.min[i] = a.min[i].min(b.min[i]);
                a.max[i] = a.max[i].max(b.max[i]);
            }
            a
        },
    );
    let mut start = below;
    let mut i = 0;
    for b in 0..BINS {
        let c = h.counts[b];
        let end = start + c;
        let j = i + ranks[i..].iter().take_while(|&&(_, r)| r < end).count();
        if j > i {
            refine(
                src,
                (h.min[b], h.max[b]),
                start,
                c,
                &ranks[i..j],
                depth + 1,
                out,
            );
            i = j;
            if i == ranks.len() {
                break;
            }
        }
        start = end;
    }
}

/// A slice with a per-element value (NaN to skip), folded in fixed blocks.
pub(crate) struct Slice<'a, T, F> {
    pub data: &'a [T],
    pub value: F,
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub parallel: bool,
}

impl<T: Sync, F: Fn(&T) -> f64 + Sync> Source for Slice<'_, T, F> {
    fn fold<A: Send>(
        &self,
        acc_bytes: usize,
        new: impl Fn() -> A + Send + Sync,
        add: impl Fn(&mut A, f64) + Send + Sync,
        merge: impl Fn(A, A) -> A + Send + Sync,
    ) -> A {
        const BLOCK: usize = 1 << 18;
        #[cfg(feature = "parallel")]
        if self.parallel && self.data.len() > BLOCK {
            use rayon::prelude::*;
            let _ = acc_bytes;
            return self
                .data
                .par_chunks(BLOCK)
                .map(|c| {
                    let mut a = new();
                    for x in c {
                        let v = (self.value)(x);
                        if !v.is_nan() {
                            add(&mut a, v);
                        }
                    }
                    a
                })
                .reduce(&new, &merge);
        }
        let _ = (acc_bytes, &merge, BLOCK);
        let mut a = new();
        for x in self.data {
            let v = (self.value)(x);
            if !v.is_nan() {
                add(&mut a, v);
            }
        }
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(data: &[f64], qs: &[f64]) -> Vec<f64> {
        let src = Slice {
            data,
            value: |v: &f64| *v,
            parallel: false,
        };
        quantiles(&src, qs).unwrap()
    }

    /// numpy.nanquantile by sorting, for reference.
    fn reference(data: &[f64], qs: &[f64]) -> Vec<f64> {
        let mut v: Vec<f64> = data.iter().copied().filter(|v| !v.is_nan()).collect();
        v.sort_unstable_by(f64::total_cmp);
        let n = v.len();
        qs.iter()
            .map(|&q| {
                if n == 0 {
                    return f64::NAN;
                }
                let last = (n - 1) as f64;
                let virt = last * q;
                if virt >= last {
                    lerp(v[n - 1], v[n - 1], virt + 1.0)
                } else {
                    let p = virt.floor();
                    lerp(v[p as usize], v[p as usize + 1], virt - p)
                }
            })
            .collect()
    }

    fn same(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!(x == y || (x.is_nan() && y.is_nan()), "{a:?} != {b:?}");
        }
    }

    /// xorshift, so the tests need no dependencies.
    fn rng(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    const QS: [f64; 9] = [0.0, 0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999, 1.0];

    #[test]
    fn small_inputs() {
        same(&q(&[], &[0.5]), &[f64::NAN]);
        same(&q(&[f64::NAN], &[0.5]), &[f64::NAN]);
        same(&q(&[3.0], &QS), &[3.0; 9]);
        same(&q(&[1.0, 2.0, 3.0, 4.0], &[0.5]), &[2.5]);
        same(&q(&[4.0, f64::NAN, 1.0, 2.0, 3.0], &[0.25]), &[1.75]);
        assert_eq!(q(&[1.0, 2.0], &[]), Vec::<f64>::new());
        assert!(quantiles(
            &Slice {
                data: &[1.0f64],
                value: |v: &f64| *v,
                parallel: false
            },
            &[1.5]
        )
        .is_err());
    }

    #[test]
    fn large_random_and_skewed_data_match_sorting() {
        let mut r = rng(7);
        let n = 300_000;
        let uniform: Vec<f64> = (0..n).map(|_| r()).collect();
        same(&q(&uniform, &QS), &reference(&uniform, &QS));
        // Heavy tail: a few huge outliers put nearly everything in the first bin.
        let skewed: Vec<f64> = (0..n)
            .map(|i| {
                if i % 50_000 == 0 {
                    1e12 * r()
                } else {
                    10.0 * r()
                }
            })
            .collect();
        same(&q(&skewed, &QS), &reference(&skewed, &QS));
        // Values over hundreds of orders of magnitude exhaust MAX_DEPTH.
        let spread: Vec<f64> = (0..n).map(|_| (r() * 600.0 - 300.0).exp2()).collect();
        same(&q(&spread, &QS), &reference(&spread, &QS));
        let few: Vec<f64> = (0..n).map(|i| (i % 3) as f64).collect();
        same(&q(&few, &QS), &reference(&few, &QS));
        let extremes: Vec<f64> = (0..n)
            .map(|i| {
                if i % 2 == 0 {
                    f64::MAX
                } else {
                    -f64::MAX * r()
                }
            })
            .collect();
        same(&q(&extremes, &QS), &reference(&extremes, &QS));
    }

    #[test]
    fn infinities_follow_numpy() {
        let mut d: Vec<f64> = (0..100_000).map(|i| i as f64).collect();
        d.extend([f64::INFINITY, f64::NEG_INFINITY, f64::NAN]);
        same(&q(&d, &QS), &reference(&d, &QS));
        same(
            &q(&[1.0, f64::INFINITY], &[1.0]),
            &reference(&[1.0, f64::INFINITY], &[1.0]),
        );
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_matches_serial() {
        let mut r = rng(3);
        let d: Vec<f64> = (0..1_000_000).map(|_| r() * r() * 1e4).collect();
        let p = quantiles(
            &Slice {
                data: &d,
                value: |v: &f64| *v,
                parallel: true,
            },
            &QS,
        )
        .unwrap();
        same(&p, &q(&d, &QS));
    }
}
