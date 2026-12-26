//! How mixed the categories within each pixel are, from a [`count_cat`](crate::count_cat)
//! aggregate: the normalized entropy of the category shares, or the share of the dominant
//! category. Integration QC for embeddings: batches that mixed well give high entropy and low
//! purity, batch effects show up as pure islands.

use std::fmt;
use std::str::FromStr;

use crate::{CategoricalGrid, Error, Grid, Output};

/// A per-pixel measure of how mixed the categories are. Both lie in `[0, 1]` and are NaN for
/// empty pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mixing {
    /// Shannon entropy of the category shares `p_k = c_k / n`, divided by `ln(ncat)`:
    /// `-sum(p_k ln p_k) / ln(ncat)`, skipping empty categories. 0 when one category holds
    /// every point, 1 when all `ncat` categories are equally represented. Normalizing by the
    /// declared number of categories, not the number present, keeps one scale across pixels
    /// and views; multiply by `ln(ncat)` for nats. With `ncat == 1` it is 0.
    Entropy,
    /// The share of the most frequent category, `max_k c_k / n`: 1 for a pure pixel, down to
    /// `1 / ncat` for a uniform one.
    Purity,
}

impl Mixing {
    pub const ALL: [Self; 2] = [Self::Entropy, Self::Purity];

    /// `entropy` or `purity`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Entropy => "entropy",
            Self::Purity => "purity",
        }
    }

    /// The measure of one pixel's category counts.
    #[inline]
    pub fn cell(self, counts: &[u32]) -> f64 {
        let n: u64 = counts.iter().map(|&c| u64::from(c)).sum();
        if n == 0 {
            return f64::NAN;
        }
        let n = n as f64;
        match self {
            Self::Entropy => {
                if counts.len() < 2 {
                    return 0.0;
                }
                let mut h = 0.0;
                for &c in counts {
                    if c > 0 {
                        let p = f64::from(c) / n;
                        h -= p * p.ln();
                    }
                }
                // Rounding can put a uniform pixel a few ulp above 1.
                (h / (counts.len() as f64).ln()).clamp(0.0, 1.0)
            }
            Self::Purity => f64::from(counts.iter().copied().max().unwrap_or(0)) / n,
        }
    }

    /// The measure of every pixel of `counts`, `ncat` contiguous counts per pixel as in
    /// [`CategoricalGrid::data`]. Fails if `ncat` is 0 or does not divide the length.
    pub fn cells(self, counts: &[u32], ncat: usize) -> Result<Vec<f64>, Error> {
        if ncat == 0 || !counts.len().is_multiple_of(ncat) {
            return Err(Error::Invalid(format!(
                "{} counts are not a whole number of pixels with ncat {ncat}",
                counts.len()
            )));
        }
        Ok(counts.chunks_exact(ncat).map(|c| self.cell(c)).collect())
    }
}

impl FromStr for Mixing {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Error> {
        Self::ALL
            .into_iter()
            .find(|m| m.name() == name)
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "unknown mixing measure {name:?}, expected entropy or purity"
                ))
            })
    }
}

impl fmt::Display for Mixing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Most categories a [`summary`] can name.
pub const SUMMARY_MAX_CATEGORIES: usize = 256;

/// Bits of the quantized entropy in an [`SummaryKind::Entropy`] summary.
pub const ENTROPY_BITS: u32 = 12;
/// The largest quantized entropy, standing for 1.
pub const ENTROPY_SCALE: u32 = (1 << ENTROPY_BITS) - 1;

/// A value in `[0, 1]` in [`ENTROPY_BITS`] bits, rounded to nearest.
#[inline]
pub fn quantize_unit(v: f64) -> u32 {
    (v.clamp(0.0, 1.0) * ENTROPY_SCALE as f64 + 0.5).floor() as u32
}

/// What a [`summary`] of per-pixel category counts keeps: just what one count_cat shading
/// needs, as planes of one u32 per pixel. Every plane is 0 for an empty pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SummaryKind {
    /// For predominance shading: the total, the total minus the largest count (0 for a pure
    /// pixel, so the plane compresses like a sparse count grid), and the dominant category
    /// (the first with the largest count). The purity follows exactly.
    Predominance,
    /// For entropy shading: the total and the normalised entropy in [`ENTROPY_BITS`] bits
    /// ([`quantize_unit`] of [`Mixing::Entropy`]).
    Entropy,
}

impl SummaryKind {
    /// u32 planes per pixel.
    pub fn planes(self) -> usize {
        match self {
            Self::Predominance => 3,
            Self::Entropy => 2,
        }
    }

    /// The planes of one pixel's counts.
    #[inline]
    pub fn cell(self, counts: &[u32]) -> [u32; 3] {
        let (mut k, mut top, mut total) = (0usize, 0u32, 0u64);
        for (j, &c) in counts.iter().enumerate() {
            if c > top {
                top = c;
                k = j;
            }
            total += u64::from(c);
        }
        if total == 0 {
            return [0; 3];
        }
        // Fewer than 2^32 points reach a pixel (point counts are u32 everywhere). When a
        // caller passes per-category counts summing past u32::MAX, scale the non-dominant
        // count alongside the clamped total so the recovered purity stays accurate.
        let others = if total <= u64::from(u32::MAX) {
            total as u32 - top
        } else {
            let non_dom = total - u64::from(top);
            ((u128::from(non_dom) * u128::from(u32::MAX) + u128::from(total) / 2)
                / u128::from(total))
            .min(u128::from(u32::MAX)) as u32
        };
        let total = total.min(u64::from(u32::MAX)) as u32;
        match self {
            Self::Predominance => [total, others, k as u32],
            Self::Entropy => [total, quantize_unit(Mixing::Entropy.cell(counts)), 0],
        }
    }
}

/// The [`SummaryKind`] planes of a count_cat aggregate (`ncat` contiguous counts per pixel),
/// plane after plane: `kind.planes() * pixels` words. They carry what the predominance or
/// entropy shading needs in 8 or 12 bytes a pixel instead of `4 * ncat`, and are what the
/// aggregate wire format sends as `predominance` and `entropy_count`.
pub fn summary(
    counts: &[u32],
    ncat: usize,
    kind: SummaryKind,
    parallel: bool,
) -> Result<Vec<u32>, Error> {
    if ncat == 0 || ncat > SUMMARY_MAX_CATEGORIES || !counts.len().is_multiple_of(ncat) {
        return Err(Error::Invalid(format!(
            "{} counts are not a whole number of pixels with ncat {ncat} (1 to {SUMMARY_MAX_CATEGORIES})",
            counts.len()
        )));
    }
    let n = counts.len() / ncat;
    let cells = crate::shade::pmap(n, parallel, |i| {
        kind.cell(&counts[i * ncat..(i + 1) * ncat])
    });
    let planes = kind.planes();
    let mut out = vec![0u32; planes * n];
    for (i, cell) in cells.into_iter().enumerate() {
        for (p, &v) in cell[..planes].iter().enumerate() {
            out[p * n + i] = v;
        }
    }
    Ok(out)
}

impl CategoricalGrid {
    /// The [`Mixing`] measure of every pixel, as an [`Output::F64`] grid with NaN for empty
    /// pixels (every pixel when `ncat` is 0).
    pub fn mixing(&self, measure: Mixing) -> Grid {
        let data = if self.ncat == 0 {
            vec![f64::NAN; self.height * self.width]
        } else {
            self.data
                .chunks_exact(self.ncat)
                .map(|c| measure.cell(c))
                .collect()
        };
        Grid {
            data: Output::F64(data),
            height: self.height,
            width: self.width,
        }
    }

    /// [`Mixing::Entropy`] of every pixel.
    pub fn entropy(&self) -> Grid {
        self.mixing(Mixing::Entropy)
    }

    /// [`Mixing::Purity`] of every pixel.
    pub fn purity(&self) -> Grid {
        self.mixing(Mixing::Purity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn pure_uniform_and_empty_pixels() {
        for counts in [[7, 0, 0, 0], [0, 0, 0, 1]] {
            assert_eq!(Mixing::Entropy.cell(&counts), 0.0);
            assert_eq!(Mixing::Purity.cell(&counts), 1.0);
        }
        for k in [2, 3, 5, 7, 256] {
            let counts = vec![13u32; k];
            assert!(close(Mixing::Entropy.cell(&counts), 1.0), "{k}");
            assert!(Mixing::Entropy.cell(&counts) <= 1.0);
            assert!(close(Mixing::Purity.cell(&counts), 1.0 / k as f64), "{k}");
        }
        assert!(Mixing::Entropy.cell(&[0, 0, 0]).is_nan());
        assert!(Mixing::Purity.cell(&[0, 0, 0]).is_nan());
        assert!(Mixing::Entropy.cell(&[]).is_nan());
        assert_eq!(Mixing::Entropy.cell(&[4]), 0.0);
        assert_eq!(Mixing::Purity.cell(&[4]), 1.0);
    }

    #[test]
    fn matches_the_formula() {
        let counts = [3u32, 1, 0, 4];
        let n = 8.0_f64;
        let h: f64 = [3.0, 1.0, 4.0]
            .iter()
            .map(|c: &f64| -(c / n) * (c / n).ln())
            .sum();
        assert!(close(Mixing::Entropy.cell(&counts), h / 4.0_f64.ln()));
        assert_eq!(Mixing::Purity.cell(&counts), 0.5);
        // Two of four categories split evenly: half the maximum entropy.
        assert!(close(Mixing::Entropy.cell(&[5, 0, 5, 0]), 0.5));
    }

    #[test]
    fn counts_above_u32_sum_do_not_overflow() {
        let counts = [u32::MAX, u32::MAX];
        assert!(close(Mixing::Entropy.cell(&counts), 1.0));
        assert_eq!(Mixing::Purity.cell(&counts), 0.5);
    }

    #[test]
    fn grid_and_cells() {
        let g = CategoricalGrid {
            data: vec![1, 1, 0, 0, 2, 0],
            height: 1,
            width: 3,
            ncat: 2,
        };
        let e = g.entropy();
        assert_eq!(e.shape(), [1, 3]);
        let e = e.data.as_f64().unwrap().to_vec();
        assert!(close(e[0], 1.0) && e[1].is_nan() && e[2] == 0.0);
        let p = g.purity().data.into_f64();
        assert_eq!(&p[..1], &[0.5]);
        assert_eq!(Mixing::Purity.cells(&g.data, 2).unwrap()[2], 1.0);
        assert!(Mixing::Purity.cells(&g.data, 4).is_err());
        assert!(Mixing::Purity.cells(&g.data, 0).is_err());

        let none = CategoricalGrid {
            data: vec![],
            height: 2,
            width: 2,
            ncat: 0,
        };
        let e = none.entropy().data.into_f64();
        assert_eq!(e.len(), 4);
        assert!(e.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn names_round_trip() {
        for m in Mixing::ALL {
            assert_eq!(m.name().parse::<Mixing>().unwrap(), m);
            assert_eq!(m.to_string(), m.name());
        }
        assert!("count".parse::<Mixing>().is_err());
    }

    #[test]
    fn summary_planes() {
        let counts = [0, 3, 1, 0, 0, 0, 2, 2, 0, 5, 0, 0];
        let s = summary(&counts, 3, SummaryKind::Predominance, false).unwrap();
        // Totals, totals minus the top count, dominant categories (ties go to the first).
        assert_eq!(s, [4, 0, 4, 5, 1, 0, 2, 0, 1, 0, 0, 0]);
        let e = summary(&counts, 3, SummaryKind::Entropy, false).unwrap();
        let q = |c: &[u32]| quantize_unit(Mixing::Entropy.cell(c));
        assert_eq!(e, [4, 0, 4, 5, q(&[0, 3, 1]), 0, q(&[2, 2, 0]), 0]);
        for kind in [SummaryKind::Predominance, SummaryKind::Entropy] {
            assert_eq!(
                summary(&counts, 3, kind, true).unwrap(),
                summary(&counts, 3, kind, false).unwrap()
            );
            assert!(summary(&counts, 5, kind, false).is_err());
            assert!(summary(&[0; 257], 257, kind, false).is_err());
        }
    }

    #[test]
    fn predominance_summary_preserves_purity_above_u32_sum() {
        for counts in [[u32::MAX, u32::MAX], [3_000_000_000, 3_000_000_000]] {
            let [total, others, dom] = SummaryKind::Predominance.cell(&counts);
            assert_eq!(total, u32::MAX);
            assert_eq!(dom, 0);
            assert!(others > 0, "mixed pixel must not look pure: {counts:?}");
            let purity = f64::from(total - others) / f64::from(total);
            assert!(
                (purity - 0.5).abs() < 1e-8,
                "expected purity ~0.5, got {purity}"
            );
        }
        let [total, others, dom] = SummaryKind::Predominance.cell(&[u32::MAX, 1]);
        assert_eq!((total, dom), (u32::MAX, 0));
        assert!(others > 0);
    }
}
