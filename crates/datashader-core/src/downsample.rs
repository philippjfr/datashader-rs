//! 1D time-series downsampling: LTTB, MinMax, M4 and MinMaxLTTB.
//!
//! Each function takes an optional ascending `x` slice (`f32` or `f64`, or `None` for implicit
//! `0..n`) and a `y` slice, optionally restricts them to an `x_range` found by binary search
//! (with one neighbour on each side by default so the line still crosses the viewport edges),
//! and returns sorted row indices into the original arrays so that every other column (hover,
//! colour) follows the selection.
//!
//! - [`lttb`]: Largest Triangle Three Buckets, matching HoloViews' NumPy `_lttb` index for index
//!   for `f32` and `f64` inputs (including mixed): `np.arange` bucket offsets, NumPy's
//!   pairwise-summed bucket means and each intermediate rounded to the dtype NumPy computes in,
//!   so all-`f32` inputs use `f32` arithmetic. Implicit `x` behaves like a `float64` `arange`.
//! - [`minmax`]: minimum and maximum `y` per equal-width `x` bin (or equal-size index bin when
//!   `x` is `None`), matching `tsdownsample`'s `MinMaxDownsampler` bin for bin except that the
//!   last bin always extends to `len`, where `tsdownsample`'s float rounding (the implicit-`x`
//!   floor, or an explicit-`x` search value rounding below `x_max`) drops the trailing rows.
//!   Runs in parallel with rayon when [`Options::parallel`] is set.
//! - [`m4`]: first, min, max and last point per bin, matching `tsdownsample`'s `M4Downsampler`
//!   except that bins with `<= 4` points emit all unique indices for both explicit and implicit
//!   `x` (avoiding duplicate endpoints on implicit `x`) and the final bin always extends to `len`.
//!   Runs in parallel with rayon.
//! - [`minmax_lttb`]: two-stage pre-selection with `minmax` followed by LTTB, matching
//!   `tsdownsample`'s `MinMaxLTTBDownsampler` except where its pre-selection drops trailing rows
//!   as above. Runs in parallel with rayon.
//!
//! `NaN` handling precedence:
//! 1. **Passthrough (`n_out >= slice_len`)**: returns every row index in the selected window
//!    verbatim, retaining any leading, interior or trailing `NaN`s.
//! 2. **Downsampling (`n_out < slice_len`)**: all-`NaN` slices return empty indices; leading and
//!    trailing `NaN`s are skipped; consecutive kept non-`NaN` runs are separated by the index of
//!    the first `NaN` after the earlier run, so the line breaks. Every run is kept when each can
//!    have `min(len, 2)` points plus the breaks; the remaining budget is then split by run
//!    length with largest-remainder apportionment. Otherwise single-sample runs (which a line
//!    cannot draw) are dropped first, and if the multi-sample runs still do not fit at two points
//!    each, `(n_out + 1) / 3` evenly spaced ones are kept, so every kept run draws a segment.
//!    Only when no run has two samples are `ceil(n_out / 2)` evenly spaced single points kept.
//!
//! Unsorted or `NaN`-containing `x` returns an error rather than sorting silently. Public raw
//! functions validate the full `x` slice before searching; use [`SortedSlice`] to validate once
//! and reuse across repeated zooms.

use std::fmt;
use std::ops::Range;
use std::str::FromStr;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::{check_len, Error, Float};

/// Minimum number of samples before rayon parallelizes bin scans or sortedness checks.
#[cfg(feature = "parallel")]
const PARALLEL_MIN_LEN: usize = 65_536;

/// Which 1D downsampling algorithm to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm {
    Lttb,
    MinMax,
    M4,
    MinMaxLttb,
}

impl fmt::Display for Algorithm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Lttb => "lttb",
            Self::MinMax => "minmax",
            Self::M4 => "m4",
            Self::MinMaxLttb => "minmax-lttb",
        })
    }
}

impl FromStr for Algorithm {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "lttb" => Ok(Self::Lttb),
            "minmax" => Ok(Self::MinMax),
            "m4" => Ok(Self::M4),
            "minmax-lttb" | "minmax_lttb" => Ok(Self::MinMaxLttb),
            _ => Err(Error::Invalid(format!(
                "unknown downsampling algorithm {s:?}, expected one of lttb, minmax, m4, minmax-lttb"
            ))),
        }
    }
}

/// Options for 1D downsampling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// Optional visible `(x_min, x_max)` window selected by binary search on `x`.
    pub x_range: Option<(f64, f64)>,
    /// When `x_range` is set, include one sample immediately outside each end of the range so
    /// the rendered line reaches the plot edges. Defaults to `true`.
    pub neighbors: bool,
    /// Candidate multiplier for [`Algorithm::MinMaxLttb`]. Defaults to `4`.
    pub minmax_ratio: usize,
    /// Use rayon for `minmax`, `m4`, `minmax_lttb` and sortedness checks. Ignored without the
    /// `parallel` feature.
    pub parallel: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            x_range: None,
            neighbors: true,
            minmax_ratio: 4,
            parallel: false,
        }
    }
}

impl Options {
    pub const fn serial() -> Self {
        Self {
            x_range: None,
            neighbors: true,
            minmax_ratio: 4,
            parallel: false,
        }
    }

    pub const fn parallel() -> Self {
        Self {
            x_range: None,
            neighbors: true,
            minmax_ratio: 4,
            parallel: true,
        }
    }

    pub const fn with_x_range(mut self, x_range: (f64, f64)) -> Self {
        self.x_range = Some(x_range);
        self
    }

    pub const fn with_neighbors(mut self, neighbors: bool) -> Self {
        self.neighbors = neighbors;
        self
    }

    pub const fn with_minmax_ratio(mut self, minmax_ratio: usize) -> Self {
        self.minmax_ratio = minmax_ratio;
        self
    }
}

fn unsorted_error() -> Error {
    Error::Invalid("x must be sorted in ascending order without NaN".into())
}

/// Verifies that `x` has no `NaN`s and is non-decreasing (`x[i] <= x[i + 1]`).
///
/// Uses branchless 64-element blocks so LLVM vectorizes the comparisons at memory bandwidth.
fn check_sorted_slice<X: Float>(x: &[X]) -> bool {
    if x.is_empty() {
        return true;
    }
    if x[0].to_f64().is_nan() {
        return false;
    }
    const CHUNK: usize = 64;
    let n = x.len();
    let mut i = 0usize;
    while i + CHUNK < n {
        let mut ok = true;
        for j in 0..CHUNK {
            ok &= x[i + j].to_f64() <= x[i + j + 1].to_f64();
        }
        if !ok {
            return false;
        }
        i += CHUNK;
    }
    while i + 1 < n {
        let a = x[i].to_f64();
        let b = x[i + 1].to_f64();
        if a.is_nan() || b.is_nan() || a > b {
            return false;
        }
        i += 1;
    }
    true
}

/// Validates that `x` has no `NaN` values and is non-decreasing (`x[i] <= x[i + 1]`).
pub fn check_sorted<X: Float>(x: &[X], parallel: bool) -> Result<(), Error> {
    if x.is_empty() {
        return Ok(());
    }
    #[cfg(feature = "parallel")]
    if parallel && x.len() >= PARALLEL_MIN_LEN * 2 {
        let chunk = PARALLEL_MIN_LEN;
        let ok = (0..x.len().div_ceil(chunk)).into_par_iter().all(|c| {
            let start = c * chunk;
            let end = ((c + 1) * chunk + 1).min(x.len());
            check_sorted_slice(&x[start..end])
        });
        return if ok { Ok(()) } else { Err(unsorted_error()) };
    }
    let _ = parallel;
    if check_sorted_slice(x) {
        Ok(())
    } else {
        Err(unsorted_error())
    }
}

/// An `x` slice already verified to be sorted in ascending order without `NaN`s.
///
/// Construct once via [`SortedSlice::new`] and pass to [`downsample_sorted`] or
/// [`visible_range_sorted`] so repeated zooms stay `O(log n + visible)` without re-scanning
/// the full coordinate array.
#[derive(Clone, Copy, Debug)]
pub struct SortedSlice<'a, X: Float>(&'a [X]);

impl<'a, X: Float> SortedSlice<'a, X> {
    /// Validates `x` in full and wraps it as a [`SortedSlice`].
    pub fn new(x: &'a [X], parallel: bool) -> Result<Self, Error> {
        check_sorted(x, parallel)?;
        Ok(Self(x))
    }

    /// Wraps a slice that the caller has already validated via [`check_sorted`] (and guaranteed
    /// immutable since validation).
    #[doc(hidden)]
    pub const fn from_validated_unchecked(x: &'a [X]) -> Self {
        Self(x)
    }

    pub const fn as_slice(&self) -> &'a [X] {
        self.0
    }
}

/// Finds the row range covering `x_range = (lo, hi)` (plus one neighbour on each side when
/// `neighbors` is `true`) by binary search on ascending `x` (or implicit `0..len`).
///
/// Validates the full `x` slice before searching. Returns an empty range when `len == 0` or
/// no samples overlap or straddle `x_range`. Fails on non-finite or inverted `x_range`,
/// mismatched `x.len()`, or unsorted/`NaN` `x`.
pub fn visible_range<X: Float>(
    x: Option<&[X]>,
    len: usize,
    x_range: (f64, f64),
    neighbors: bool,
) -> Result<Range<usize>, Error> {
    visible_range_inner(x, len, x_range, neighbors, false, false)
}

/// Like [`visible_range`], skipping the full-array sortedness check for a pre-validated
/// [`SortedSlice`].
pub fn visible_range_sorted<X: Float>(
    x: Option<SortedSlice<'_, X>>,
    len: usize,
    x_range: (f64, f64),
    neighbors: bool,
) -> Result<Range<usize>, Error> {
    visible_range_inner(x.map(|s| s.0), len, x_range, neighbors, false, true)
}

fn visible_range_inner<X: Float>(
    x: Option<&[X]>,
    len: usize,
    x_range: (f64, f64),
    neighbors: bool,
    parallel: bool,
    x_validated: bool,
) -> Result<Range<usize>, Error> {
    let (lo, hi) = x_range;
    if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
        return Err(Error::InvalidRange { lo, hi });
    }
    if let Some(xs) = x {
        check_len("x", xs.len(), len)?;
        if !x_validated {
            check_sorted(xs, parallel)?;
        }
        if len == 0 {
            return Ok(0..0);
        }
        let first = xs[0].to_f64();
        let last = xs[len - 1].to_f64();
        if last < lo || first > hi {
            return Ok(0..0);
        }
        let left = xs.partition_point(|v| v.to_f64() < lo);
        let right = xs.partition_point(|v| v.to_f64() <= hi);
        let (start, end) = if neighbors {
            (left.saturating_sub(1), (right + 1).min(len))
        } else {
            (left, right)
        };
        Ok(start..end)
    } else {
        if len == 0 {
            return Ok(0..0);
        }
        let last = (len - 1) as f64;
        if last < lo || 0.0 > hi {
            return Ok(0..0);
        }
        let left = if lo <= 0.0 {
            0
        } else {
            (lo.ceil() as usize).min(len)
        };
        let right = if hi >= last {
            len
        } else {
            ((hi.floor() as isize + 1).max(0) as usize).min(len)
        };
        if neighbors {
            Ok(left.saturating_sub(1)..(right + 1).min(len))
        } else {
            Ok(left..right)
        }
    }
}

/// Resolves the row range `[start..end)` to downsample, validating `x` length and sortedness.
fn resolve_range<X: Float>(
    x: Option<&[X]>,
    len: usize,
    options: &Options,
    x_validated: bool,
) -> Result<Range<usize>, Error> {
    if let Some(xs) = x {
        check_len("y", len, xs.len())?;
    }
    if let Some(xr) = options.x_range {
        visible_range_inner(x, len, xr, options.neighbors, options.parallel, x_validated)
    } else {
        if let Some(xs) = x {
            if !x_validated {
                check_sorted(xs, options.parallel)?;
            }
        }
        Ok(0..len)
    }
}

/// Scans `ys` for the first index of the minimum and maximum values.
///
/// Returns `None` if any element in `ys` is `NaN`. Uses 64-element blocks so the inner
/// min/max scan vectorizes cleanly and only searches for exact indices in blocks that beat
/// the running extremum.
#[inline]
fn scan_minmax<Y: Float>(ys: &[Y]) -> Option<(usize, usize)> {
    debug_assert!(!ys.is_empty());
    const CHUNK: usize = 64;
    let first = ys[0].to_f64();
    if first.is_nan() {
        return None;
    }
    let mut min_val = first;
    let mut max_val = first;
    let mut min_idx = 0usize;
    let mut max_idx = 0usize;

    let mut offset = 0usize;
    for chunk in ys.chunks(CHUNK) {
        let mut cmin = min_val;
        let mut cmax = max_val;
        let mut any_nan = false;
        for &v in chunk {
            let f = v.to_f64();
            any_nan |= f.is_nan();
            if f < cmin {
                cmin = f;
            }
            if f > cmax {
                cmax = f;
            }
        }
        if any_nan {
            return None;
        }
        if cmin < min_val {
            for (j, &v) in chunk.iter().enumerate() {
                let f = v.to_f64();
                if f < min_val {
                    min_val = f;
                    min_idx = offset + j;
                }
            }
        }
        if cmax > max_val {
            for (j, &v) in chunk.iter().enumerate() {
                let f = v.to_f64();
                if f > max_val {
                    max_val = f;
                    max_idx = offset + j;
                }
            }
        }
        offset += chunk.len();
    }
    Some((min_idx, max_idx))
}

#[inline]
fn has_any_nan<Y: Float>(ys: &[Y]) -> bool {
    ys.iter().any(|v| v.to_f64().is_nan())
}

/// Equal-index bin boundaries matching `tsdownsample`'s no-x binning:
/// bin `b` covers `floor(b * step) + 1 ..= floor((b + 1) * step)` where `step = (len - 1) / nb_bins`.
fn index_bins(len: usize, nb_bins: usize) -> Vec<Range<usize>> {
    if nb_bins <= 1 {
        return std::iter::once(0..len).collect();
    }
    let step = (len - 1) as f64 / nb_bins as f64;
    let mut bins = Vec::with_capacity(nb_bins);
    let mut start = 0usize;
    for b in 0..nb_bins {
        let end = if b + 1 == nb_bins {
            len
        } else {
            (((b + 1) as f64 * step).floor() as usize + 1).min(len)
        };
        bins.push(start..end);
        start = end;
    }
    bins
}

/// Offset `tsdownsample` adds to each bin's search value.
const TSD_BIN_EPSILON: f64 = 1e-12;

/// Equal-width `x` bins reproducing `tsdownsample`'s sequential binning: the step is
/// `x1 / nb - x0 / nb`, bin `b`'s search value is `x0 + step * h + step * h + 1e-12` with
/// `h = (b + 1) / 2`, rounded to `X`, a bin whose first row is already `>=` that value is empty,
/// and a bin ends at the lower bound of the search value plus one row when that row equals it.
/// The one deliberate difference: the last bin always runs to `len`, where `tsdownsample`'s
/// search value can round below `x1` and silently drop the trailing rows.
/// Falls back to [`index_bins`] when `x` is constant or its span is not finite.
fn x_bins<X: Float>(xs: Option<&[X]>, len: usize, nb_bins: usize) -> Vec<Range<usize>> {
    let Some(xs) = xs else {
        return index_bins(len, nb_bins);
    };
    if nb_bins <= 1 || len == 0 {
        return std::iter::once(0..len).collect();
    }
    let x0 = xs[0].to_f64();
    let x1 = xs[len - 1].to_f64();
    let span = x1 - x0;
    if !(span > 0.0 && span.is_finite()) {
        return index_bins(len, nb_bins);
    }
    let nb = nb_bins as f64;
    let step = x1 / nb - x0 / nb;
    let mut bins = Vec::with_capacity(nb_bins);
    let mut start = 0usize;
    for b in 0..nb_bins {
        if b + 1 == nb_bins {
            bins.push(start..len);
            break;
        }
        let half = (b + 1) as f64 / 2.0;
        let sv = X::from_f64(x0 + step * half + step * half + TSD_BIN_EPSILON).to_f64();
        if start >= len || xs[start].to_f64() >= sv {
            bins.push(start..start);
            continue;
        }
        let lb = start + xs[start..len - 1].partition_point(|v| v.to_f64() < sv);
        let end = if xs[lb].to_f64() <= sv { lb + 1 } else { lb };
        bins.push(start..end);
        start = end;
    }
    bins
}

/// MinMax over a slice assumed NaN-free. Returns `None` if any `NaN` is found in `ys`.
fn minmax_no_nan<X: Float, Y: Float>(
    xs: Option<&[X]>,
    ys: &[Y],
    n_out: usize,
    base: usize,
    parallel: bool,
) -> Option<Vec<usize>> {
    let len = ys.len();
    if len == 0 {
        return Some(Vec::new());
    }
    if n_out >= len {
        return Some((base..base + len).collect());
    }
    if n_out == 1 {
        if has_any_nan(ys) {
            return None;
        }
        return Some(vec![base]);
    }
    let nb_bins = n_out / 2;
    let bins = x_bins(xs, len, nb_bins);

    let eval_bin = |r: &Range<usize>| -> Option<[usize; 2]> {
        let s = r.start;
        let e = r.end;
        let m = e - s;
        if m == 0 {
            return Some([usize::MAX, usize::MAX]);
        }
        if m == 1 {
            if ys[s].to_f64().is_nan() {
                return None;
            }
            return Some([base + s, usize::MAX]);
        }
        if m == 2 {
            if ys[s].to_f64().is_nan() || ys[s + 1].to_f64().is_nan() {
                return None;
            }
            return Some([base + s, base + s + 1]);
        }
        let (lo, hi) = scan_minmax(&ys[s..e])?;
        let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        Some([base + s + a, base + s + b])
    };

    #[cfg(feature = "parallel")]
    let per_bin: Option<Vec<[usize; 2]>> = if parallel && len >= PARALLEL_MIN_LEN && bins.len() >= 2
    {
        bins.par_iter().map(eval_bin).collect()
    } else {
        bins.iter().map(eval_bin).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let per_bin: Option<Vec<[usize; 2]>> = {
        let _ = parallel;
        bins.iter().map(eval_bin).collect()
    };

    let per_bin = per_bin?;
    let mut out = Vec::with_capacity(per_bin.len() * 2);
    for [a, b] in per_bin {
        if a != usize::MAX {
            out.push(a);
        }
        if b != usize::MAX {
            out.push(b);
        }
    }
    Some(out)
}

/// M4 over a slice assumed NaN-free. Returns `None` if any `NaN` is found in `ys`.
fn m4_no_nan<X: Float, Y: Float>(
    xs: Option<&[X]>,
    ys: &[Y],
    n_out: usize,
    base: usize,
    parallel: bool,
) -> Option<Vec<usize>> {
    let len = ys.len();
    if len == 0 {
        return Some(Vec::new());
    }
    if n_out >= len {
        return Some((base..base + len).collect());
    }
    if n_out < 4 {
        return match n_out {
            1 => {
                if has_any_nan(ys) {
                    None
                } else {
                    Some(vec![base])
                }
            }
            2 => {
                if has_any_nan(ys) {
                    None
                } else {
                    Some(vec![base, base + len - 1])
                }
            }
            _ => lttb_no_nan(xs, ys, 3, base, false),
        };
    }
    let nb_bins = n_out / 4;
    let bins = x_bins(xs, len, nb_bins);

    let eval_bin = |r: &Range<usize>| -> Option<(usize, [usize; 4])> {
        let s = r.start;
        let e = r.end;
        let m = e - s;
        if m == 0 {
            return Some((0, [0; 4]));
        }
        if m <= 4 {
            if has_any_nan(&ys[s..e]) {
                return None;
            }
            let mut buf = [0usize; 4];
            for (k, slot) in buf.iter_mut().take(m).enumerate() {
                *slot = base + s + k;
            }
            return Some((m, buf));
        }
        let (lo, hi) = scan_minmax(&ys[s..e])?;
        let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        Some((4, [base + s, base + s + a, base + s + b, base + e - 1]))
    };

    #[cfg(feature = "parallel")]
    let per_bin: Option<Vec<(usize, [usize; 4])>> =
        if parallel && len >= PARALLEL_MIN_LEN && bins.len() >= 2 {
            bins.par_iter().map(eval_bin).collect()
        } else {
            bins.iter().map(eval_bin).collect()
        };
    #[cfg(not(feature = "parallel"))]
    let per_bin: Option<Vec<(usize, [usize; 4])>> = {
        let _ = parallel;
        bins.iter().map(eval_bin).collect()
    };

    let per_bin = per_bin?;
    let mut out = Vec::with_capacity(per_bin.len() * 4);
    for (count, buf) in per_bin {
        out.extend_from_slice(&buf[..count]);
    }
    Some(out)
}

#[inline]
fn sum_f64<T: Float>(slice: &[T]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut chunks = slice.chunks_exact(4);
    for c in &mut chunks {
        s0 += c[0].to_f64();
        s1 += c[1].to_f64();
        s2 += c[2].to_f64();
        s3 += c[3].to_f64();
    }
    let mut tail = 0.0_f64;
    for &v in chunks.remainder() {
        tail += v.to_f64();
    }
    (s0 + s1) + (s2 + s3) + tail
}

/// LTTB over a slice assumed NaN-free. Returns `None` if any `NaN` is found in `ys`.
///
/// When `mid_avg_x` is `false` this reproduces HoloViews' NumPy `_lttb` (see [`lttb_numpy`]).
/// When `true`, `avg_next_x` is `0.5 * (x[o1] + x[o2 - 1])`, matching `tsdownsample`'s LTTB
/// stage in `MinMaxLTTBDownsampler`.
fn lttb_no_nan<X: Float, Y: Float>(
    xs: Option<&[X]>,
    ys: &[Y],
    n_out: usize,
    base: usize,
    mid_avg_x: bool,
) -> Option<Vec<usize>> {
    let len = ys.len();
    if len == 0 {
        return Some(Vec::new());
    }
    if n_out >= len {
        return Some((base..base + len).collect());
    }
    if n_out == 1 {
        if has_any_nan(ys) {
            return None;
        }
        return Some(vec![base]);
    }
    if n_out == 2 {
        if has_any_nan(ys) {
            return None;
        }
        return Some(vec![base, base + len - 1]);
    }

    let y_first = ys[0].to_f64();
    let y_last = ys[len - 1].to_f64();
    if y_first.is_nan() || y_last.is_nan() {
        return None;
    }
    if !mid_avg_x {
        return lttb_numpy(xs, ys, n_out, base);
    }

    let block_size = (len - 2) as f64 / (n_out - 2) as f64;
    let offset = |i: usize| -> usize { ((1.0 + i as f64 * block_size) as usize).min(len - 1) };

    let mut out = Vec::with_capacity(n_out);
    out.push(base);

    let x_at = |i: usize| -> f64 {
        match xs {
            Some(s) => s[i].to_f64(),
            None => i as f64,
        }
    };

    let mut prev_x = x_at(0);
    let mut prev_y = y_first;

    for i in 0..n_out - 3 {
        let o0 = offset(i);
        let o1 = offset(i + 1);
        let o2 = offset(i + 2);
        let next_len = (o2 - o1) as f64;

        let sum_y = sum_f64(&ys[o1..o2]);
        // Only treat a NaN sum as an input NaN when the slice actually holds a NaN (inf + -inf
        // also sums to NaN without any NaN input).
        if sum_y.is_nan() && has_any_nan(&ys[o1..o2]) {
            return None;
        }
        let avg_next_y = sum_y / next_len;

        let avg_next_x = match xs {
            None => 0.5 * ((o1 + o2 - 1) as f64),
            Some(s) => 0.5 * (s[o1].to_f64() + s[o2 - 1].to_f64()),
        };

        let a = argmax_area(xs, ys, o0..o1, prev_x, prev_y, avg_next_x, avg_next_y)?;
        prev_x = x_at(a);
        prev_y = ys[a].to_f64();
        out.push(base + a);
    }

    // Last interior bucket: `tsdownsample` averages `o1..len`, which equals the final point
    // unless float floor leaves `o1 < len - 1`.
    let o0 = offset(n_out - 3);
    let o1 = offset(n_out - 2);
    let (next_x, next_y) = if o1 + 1 < len {
        let sum_y = sum_f64(&ys[o1..len]);
        if sum_y.is_nan() && has_any_nan(&ys[o1..len]) {
            return None;
        }
        let avg_x = match xs {
            None => 0.5 * ((o1 + len - 1) as f64),
            Some(s) => 0.5 * (s[o1].to_f64() + s[len - 1].to_f64()),
        };
        (avg_x, sum_y / (len - o1) as f64)
    } else {
        (x_at(len - 1), y_last)
    };
    let best = argmax_area(xs, ys, o0..o1, prev_x, prev_y, next_x, next_y)?;
    out.push(base + best);
    out.push(base + len - 1);
    Some(out)
}

/// Rounds an `f64` intermediate to `f32` when `to_f32` is set. NumPy computes `float32 op
/// float32` in `float32`; doing it in `f64` and rounding once gives the same result for `+`, `-`,
/// `*` and `/`, because `f64` has more than twice the precision of `f32`.
#[inline(always)]
fn round_if(to_f32: bool, v: f64) -> f64 {
    if to_f32 {
        v as f32 as f64
    } else {
        v
    }
}

#[inline(always)]
fn is_f32<T: Float>() -> bool {
    std::mem::size_of::<T>() == 4
}

/// NumPy's pairwise summation (`np.add.reduce` over a contiguous `float32`/`float64` array),
/// accumulating in `T`'s precision so bucket means match `ndarray.mean()` bit for bit.
fn pairwise_sum<T: Float>(a: &[T]) -> f64 {
    let f32_acc = is_f32::<T>();
    let add = |p: f64, q: f64| round_if(f32_acc, p + q);
    let n = a.len();
    if n < 8 {
        let mut res = -0.0_f64;
        for &v in a {
            res = add(res, v.to_f64());
        }
        res
    } else if n <= 128 {
        let mut r = [0.0_f64; 8];
        for (rj, v) in r.iter_mut().zip(&a[..8]) {
            *rj = v.to_f64();
        }
        let mut chunks = a[8..].chunks_exact(8);
        for c in &mut chunks {
            for (rj, v) in r.iter_mut().zip(c) {
                *rj = add(*rj, v.to_f64());
            }
        }
        let mut res = add(
            add(add(r[0], r[1]), add(r[2], r[3])),
            add(add(r[4], r[5]), add(r[6], r[7])),
        );
        for v in chunks.remainder() {
            res = add(res, v.to_f64());
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        add(pairwise_sum(&a[..n2]), pairwise_sum(&a[n2..]))
    }
}

/// LTTB reproducing HoloViews' NumPy `_lttb` index for index: `np.arange(1, len, block_size)`
/// bucket offsets (`1 + i * ((1 + block_size) - 1)`), NumPy's pairwise-summed bucket means and
/// every intermediate rounded to the dtype NumPy would produce (`float32` only when both operands
/// are `float32`). Implicit `x` behaves like a `float64` `arange`.
fn lttb_numpy<X: Float, Y: Float>(
    xs: Option<&[X]>,
    ys: &[Y],
    n_out: usize,
    base: usize,
) -> Option<Vec<usize>> {
    let len = ys.len();
    let x32 = xs.is_some() && is_f32::<X>();
    let y32 = is_f32::<Y>();
    let p32 = x32 && y32;

    let block_size = (len - 2) as f64 / (n_out - 2) as f64;
    let delta = (1.0 + block_size) - 1.0;
    let offset = |i: usize| -> usize { ((1.0 + i as f64 * delta) as usize).min(len - 1) };
    let x_at = |i: usize| -> f64 {
        match xs {
            Some(s) => s[i].to_f64(),
            None => i as f64,
        }
    };
    let mean_x = |o1: usize, o2: usize| -> f64 {
        match xs {
            Some(s) => round_if(x32, pairwise_sum(&s[o1..o2]) / (o2 - o1) as f64),
            None => 0.5 * ((o1 + o2 - 1) as f64),
        }
    };

    let mut out = Vec::with_capacity(n_out);
    out.push(base);
    let mut prev_x = x_at(0);
    let mut prev_y = ys[0].to_f64();
    for i in 0..n_out - 2 {
        let o0 = offset(i);
        let o1 = offset(i + 1);
        let (next_x, next_y) = if i + 3 < n_out {
            let o2 = offset(i + 2);
            let sum_y = pairwise_sum(&ys[o1..o2]);
            if sum_y.is_nan() && has_any_nan(&ys[o1..o2]) {
                return None;
            }
            (mean_x(o1, o2), round_if(y32, sum_y / (o2 - o1) as f64))
        } else {
            // Last interior bucket: the reference uses the final point as the next average.
            if o1 + 1 < len && has_any_nan(&ys[o1..len - 1]) {
                return None;
            }
            (x_at(len - 1), ys[len - 1].to_f64())
        };
        let dy = round_if(y32, prev_y - next_y);
        let dx = round_if(x32, next_x - prev_x);
        let c = round_if(
            p32,
            round_if(p32, prev_x * next_y) - round_if(p32, next_x * prev_y),
        );
        let a = argmax_area_numpy(xs, ys, o0..o1, dy, dx, c, p32)?;
        prev_x = x_at(a);
        prev_y = ys[a].to_f64();
        out.push(base + a);
    }
    out.push(base + len - 1);
    Some(out)
}

/// `np.abs(x * dy + y * dx + c).argmax()` over `bucket`, in the reference's precision. Like
/// NumPy's `argmax`, the first `NaN` area (from `inf - inf`) wins. Returns `None` on a `NaN` `y`.
#[inline]
fn argmax_area_numpy<X: Float, Y: Float>(
    xs: Option<&[X]>,
    ys: &[Y],
    bucket: Range<usize>,
    dy: f64,
    dx: f64,
    c: f64,
    p32: bool,
) -> Option<usize> {
    match xs {
        Some(s) => argmax_area_numpy_by(|j| s[j].to_f64(), ys, bucket, dy, dx, c, p32),
        None => argmax_area_numpy_by(|j| j as f64, ys, bucket, dy, dx, c, p32),
    }
}

#[inline(always)]
fn argmax_area_numpy_by<Y: Float, FX: Fn(usize) -> f64>(
    x_at: FX,
    ys: &[Y],
    bucket: Range<usize>,
    dy: f64,
    dx: f64,
    c: f64,
    p32: bool,
) -> Option<usize> {
    const CHUNK: usize = 64;
    let area = |xb: f64, yb: f64| -> f64 {
        round_if(
            p32,
            round_if(p32, round_if(p32, xb * dy) + round_if(p32, yb * dx)) + c,
        )
        .abs()
    };
    let mut best_idx = bucket.start;
    let mut best_area = -1.0_f64;
    let mut off = bucket.start;
    while off < bucket.end {
        let hi = (off + CHUNK).min(bucket.end);
        let mut cmax = best_area;
        let mut any_nan_y = false;
        let mut any_nan_area = false;
        for (j, yv) in (off..hi).zip(&ys[off..hi]) {
            let yb = yv.to_f64();
            any_nan_y |= yb.is_nan();
            let a = area(x_at(j), yb);
            any_nan_area |= a.is_nan();
            cmax = if a > cmax { a } else { cmax };
        }
        if any_nan_y {
            return None;
        }
        if cmax > best_area || any_nan_area {
            for (j, yv) in (off..hi).zip(&ys[off..hi]) {
                let a = area(x_at(j), yv.to_f64());
                if a.is_nan() {
                    return (!has_any_nan(&ys[hi..bucket.end])).then_some(j);
                }
                if a > best_area {
                    best_area = a;
                    best_idx = j;
                }
            }
        }
        off = hi;
    }
    Some(best_idx)
}

#[inline]
fn argmax_area<X: Float, Y: Float>(
    xs: Option<&[X]>,
    ys: &[Y],
    bucket: Range<usize>,
    prev_x: f64,
    prev_y: f64,
    avg_next_x: f64,
    avg_next_y: f64,
) -> Option<usize> {
    const CHUNK: usize = 64;
    // tsdownsample's form, relative to the previous pick: expanding it into
    // `x * dy + y * dx + c` cancels badly for epoch-scale x and picks different rows.
    let d1 = prev_x - avg_next_x;
    let d2 = avg_next_y - prev_y;
    let area_at = |xb: f64, yb: f64| (d1 * (yb - prev_y) - (prev_x - xb) * d2).abs();
    let mut best_idx = bucket.start;
    let mut best_area = -1.0_f64;

    match xs {
        Some(s) => {
            let mut off = bucket.start;
            let end = bucket.end;
            while off < end {
                let hi = (off + CHUNK).min(end);
                let mut cmax = best_area;
                let mut any_nan = false;
                for j in off..hi {
                    let yb = ys[j].to_f64();
                    any_nan |= yb.is_nan();
                    let xb = s[j].to_f64();
                    let area = area_at(xb, yb);
                    if area > cmax {
                        cmax = area;
                    }
                }
                if any_nan {
                    return None;
                }
                if cmax > best_area {
                    for j in off..hi {
                        let xb = s[j].to_f64();
                        let yb = ys[j].to_f64();
                        let area = area_at(xb, yb);
                        if area > best_area {
                            best_area = area;
                            best_idx = j;
                        }
                    }
                }
                off = hi;
            }
        }
        None => {
            let mut off = bucket.start;
            let end = bucket.end;
            while off < end {
                let hi = (off + CHUNK).min(end);
                let mut cmax = best_area;
                let mut any_nan = false;
                for (k, &v) in ys[off..hi].iter().enumerate() {
                    let yb = v.to_f64();
                    any_nan |= yb.is_nan();
                    let xb = (off + k) as f64;
                    let area = area_at(xb, yb);
                    if area > cmax {
                        cmax = area;
                    }
                }
                if any_nan {
                    return None;
                }
                if cmax > best_area {
                    for (k, &v) in ys[off..hi].iter().enumerate() {
                        let xb = (off + k) as f64;
                        let yb = v.to_f64();
                        let area = area_at(xb, yb);
                        if area > best_area {
                            best_area = area;
                            best_idx = off + k;
                        }
                    }
                }
                off = hi;
            }
        }
    }
    Some(best_idx)
}

/// MinMaxLTTB over a slice assumed NaN-free. Returns `None` if any `NaN` is found in `ys`.
fn minmax_lttb_no_nan<X: Float, Y: Float>(
    xs: Option<&[X]>,
    ys: &[Y],
    n_out: usize,
    minmax_ratio: usize,
    base: usize,
    parallel: bool,
) -> Option<Vec<usize>> {
    let len = ys.len();
    if len == 0 {
        return Some(Vec::new());
    }
    if n_out >= len {
        return Some((base..base + len).collect());
    }
    if n_out < 3 || minmax_ratio <= 1 || len < n_out.saturating_mul(minmax_ratio + 1) {
        return lttb_no_nan(xs, ys, n_out, base, true);
    }
    if ys[0].to_f64().is_nan() || ys[len - 1].to_f64().is_nan() {
        return None;
    }

    let mm_n_out = n_out.saturating_mul(minmax_ratio) & !1;
    let inner_x = xs.map(|s| &s[1..len - 1]);
    let inner_y = &ys[1..len - 1];
    let mm_idx = minmax_no_nan(inner_x, inner_y, mm_n_out, 1, parallel)?;

    let mut cand = Vec::with_capacity(mm_idx.len() + 2);
    cand.push(0usize);
    cand.extend_from_slice(&mm_idx);
    cand.push(len - 1);

    let cx: Vec<f64> = match xs {
        Some(s) => cand.iter().map(|&i| s[i].to_f64()).collect(),
        None => cand.iter().map(|&i| i as f64).collect(),
    };
    let cy: Vec<f64> = cand.iter().map(|&i| ys[i].to_f64()).collect();

    let picked = lttb_no_nan(Some(&cx), &cy, n_out, 0, true)?;
    Some(picked.into_iter().map(|p| base + cand[p]).collect())
}

/// Dispatches the NaN-free inner kernel for `algorithm` on a guaranteed NaN-free run.
fn run_clean<X: Float, Y: Float>(
    algorithm: Algorithm,
    xs: Option<&[X]>,
    ys: &[Y],
    n_out: usize,
    base: usize,
    options: &Options,
) -> Result<Vec<usize>, Error> {
    let res = match algorithm {
        Algorithm::Lttb => lttb_no_nan(xs, ys, n_out, base, false),
        Algorithm::MinMax => minmax_no_nan(xs, ys, n_out, base, options.parallel),
        Algorithm::M4 => m4_no_nan(xs, ys, n_out, base, options.parallel),
        Algorithm::MinMaxLttb => {
            minmax_lttb_no_nan(xs, ys, n_out, options.minmax_ratio, base, options.parallel)
        }
    };
    res.ok_or_else(|| Error::Invalid("unexpected NaN encountered in non-NaN run".into()))
}

/// Chooses which non-`NaN` runs fit in `n_out`. A run drawn as a line needs two points and
/// consecutive kept runs need one `NaN` break between them. All runs are kept when each can have
/// `min(len, 2)` points. Otherwise single-sample runs, which a line cannot draw, are dropped and
/// evenly spaced multi-sample runs are kept at two points each. Only when no run has two samples
/// are evenly spaced singletons returned.
fn select_runs(runs: &[Range<usize>], n_out: usize) -> Vec<Range<usize>> {
    let k = runs.len();
    let min_cost = runs.iter().map(|r| r.len().min(2)).sum::<usize>() + k - 1;
    if min_cost <= n_out {
        return runs.to_vec();
    }
    let multi: Vec<Range<usize>> = runs.iter().filter(|r| r.len() >= 2).cloned().collect();
    if multi.is_empty() {
        return evenly_spaced(runs, n_out.div_ceil(2));
    }
    if multi.len().saturating_mul(3) - 1 <= n_out {
        return multi;
    }
    evenly_spaced(&multi, (n_out.saturating_add(1) / 3).max(1))
}

/// `m` evenly spaced entries of `runs` including the first and last. Products are widened to
/// `u128` so 32-bit wasm targets cannot overflow.
fn evenly_spaced(runs: &[Range<usize>], m: usize) -> Vec<Range<usize>> {
    let k = runs.len();
    if m >= k {
        return runs.to_vec();
    }
    (0..m)
        .map(|j| {
            let idx = if m == 1 {
                0
            } else {
                ((j as u128 * (k - 1) as u128) / (m - 1) as u128) as usize
            };
            runs[idx].clone()
        })
        .collect()
}

/// Splits `ys` into maximal non-NaN runs, apportions `n_out` by run length, downsamples each
/// run, and inserts one `NaN` row index per interior gap so the line still breaks.
fn downsample_with_gaps<X: Float, Y: Float>(
    algorithm: Algorithm,
    xs: Option<&[X]>,
    ys: &[Y],
    n_out: usize,
    base: usize,
    options: &Options,
) -> Result<Vec<usize>, Error> {
    let mut runs: Vec<Range<usize>> = Vec::new();
    let mut i = 0usize;
    let len = ys.len();
    while i < len {
        while i < len && ys[i].to_f64().is_nan() {
            i += 1;
        }
        let start = i;
        while i < len && !ys[i].to_f64().is_nan() {
            i += 1;
        }
        if start < i {
            runs.push(start..i);
        }
    }
    if runs.is_empty() {
        return Ok(Vec::new());
    }

    let runs = select_runs(&runs, n_out);
    if runs.len() == 1 {
        let r = &runs[0];
        return run_clean(
            algorithm,
            xs.map(|s| &s[r.clone()]),
            &ys[r.clone()],
            n_out,
            base + r.start,
            options,
        );
    }

    let k = runs.len();
    let finite_budget = n_out - (k - 1);
    let total_finite: usize = runs.iter().map(|r| r.len()).sum();
    if finite_budget >= total_finite {
        let mut out = Vec::with_capacity(total_finite + k - 1);
        for (idx, r) in runs.iter().enumerate() {
            if idx > 0 {
                out.push(base + runs[idx - 1].end);
            }
            out.extend(base + r.start..base + r.end);
        }
        return Ok(out);
    }

    // `select_runs` guarantees every kept run can have min(len, 2) points; the remaining budget
    // is split by run length using largest-remainder apportionment.
    let mut alloc: Vec<usize> = runs.iter().map(|r| r.len().min(2)).collect();
    let used: usize = alloc.iter().sum();
    let rem_budget = finite_budget - used;
    let caps: Vec<usize> = runs.iter().zip(&alloc).map(|(r, &a)| r.len() - a).collect();
    let total_cap: usize = caps.iter().sum();

    if rem_budget > 0 && total_cap > 0 {
        let mut fracs: Vec<(usize, u128)> = Vec::with_capacity(k);
        let mut added = 0usize;
        for (idx, &cap) in caps.iter().enumerate() {
            if cap == 0 {
                continue;
            }
            let num = rem_budget as u128 * cap as u128;
            let whole = (num / total_cap as u128) as usize;
            let give = whole.min(cap);
            alloc[idx] += give;
            added += give;
            if give < cap {
                fracs.push((idx, num % total_cap as u128));
            }
        }
        let mut leftover = rem_budget - added;
        fracs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (idx, _) in fracs {
            if leftover == 0 {
                break;
            }
            if alloc[idx] < runs[idx].len() {
                alloc[idx] += 1;
                leftover -= 1;
            }
        }
    }

    let mut out = Vec::with_capacity(n_out);
    for (idx, r) in runs.iter().enumerate() {
        if idx > 0 {
            out.push(base + runs[idx - 1].end);
        }
        let part = run_clean(
            algorithm,
            xs.map(|s| &s[r.clone()]),
            &ys[r.clone()],
            alloc[idx],
            base + r.start,
            options,
        )?;
        out.extend_from_slice(&part);
    }
    Ok(out)
}

fn downsample_inner<X: Float, Y: Float>(
    algorithm: Algorithm,
    x: Option<&[X]>,
    y: &[Y],
    n_out: usize,
    options: &Options,
    x_validated: bool,
) -> Result<Vec<usize>, Error> {
    if n_out == 0 {
        return Err(Error::Invalid("n_out must be positive".into()));
    }
    if options.minmax_ratio == 0 {
        return Err(Error::Invalid("minmax_ratio must be positive".into()));
    }
    let range = resolve_range(x, y.len(), options, x_validated)?;
    if range.is_empty() {
        return Ok(Vec::new());
    }
    let slice_x = x.map(|s| &s[range.clone()]);
    let slice_y = &y[range.clone()];
    let base = range.start;

    if n_out >= slice_y.len() {
        return Ok(range.collect());
    }

    let fast = match algorithm {
        Algorithm::Lttb => lttb_no_nan(slice_x, slice_y, n_out, base, false),
        Algorithm::MinMax => minmax_no_nan(slice_x, slice_y, n_out, base, options.parallel),
        Algorithm::M4 => m4_no_nan(slice_x, slice_y, n_out, base, options.parallel),
        Algorithm::MinMaxLttb => minmax_lttb_no_nan(
            slice_x,
            slice_y,
            n_out,
            options.minmax_ratio,
            base,
            options.parallel,
        ),
    };
    match fast {
        Some(indices) => Ok(indices),
        None => downsample_with_gaps(algorithm, slice_x, slice_y, n_out, base, options),
    }
}

/// Downsamples `(x, y)` to at most `n_out` row indices using `algorithm`.
///
/// Validates the full `x` slice before searching or downsampling. See the module documentation
/// for algorithm details, `x_range` slicing, `NaN` gap handling and error conditions.
pub fn downsample<X: Float, Y: Float>(
    algorithm: Algorithm,
    x: Option<&[X]>,
    y: &[Y],
    n_out: usize,
    options: &Options,
) -> Result<Vec<usize>, Error> {
    downsample_inner(algorithm, x, y, n_out, options, false)
}

/// Like [`downsample`], skipping the full-array sortedness check for a pre-validated
/// [`SortedSlice`].
pub fn downsample_sorted<X: Float, Y: Float>(
    algorithm: Algorithm,
    x: Option<SortedSlice<'_, X>>,
    y: &[Y],
    n_out: usize,
    options: &Options,
) -> Result<Vec<usize>, Error> {
    downsample_inner(algorithm, x.map(|s| s.0), y, n_out, options, true)
}

/// Largest Triangle Three Buckets downsampling, returning row indices.
pub fn lttb<X: Float, Y: Float>(
    x: Option<&[X]>,
    y: &[Y],
    n_out: usize,
    options: &Options,
) -> Result<Vec<usize>, Error> {
    downsample(Algorithm::Lttb, x, y, n_out, options)
}

/// MinMax downsampling (min and max `y` per bin), returning row indices.
pub fn minmax<X: Float, Y: Float>(
    x: Option<&[X]>,
    y: &[Y],
    n_out: usize,
    options: &Options,
) -> Result<Vec<usize>, Error> {
    downsample(Algorithm::MinMax, x, y, n_out, options)
}

/// M4 downsampling (first, min, max and last per bin), returning row indices.
pub fn m4<X: Float, Y: Float>(
    x: Option<&[X]>,
    y: &[Y],
    n_out: usize,
    options: &Options,
) -> Result<Vec<usize>, Error> {
    downsample(Algorithm::M4, x, y, n_out, options)
}

/// MinMaxLTTB downsampling (parallel MinMax pre-selection followed by LTTB), returning row
/// indices.
pub fn minmax_lttb<X: Float, Y: Float>(
    x: Option<&[X]>,
    y: &[Y],
    n_out: usize,
    options: &Options,
) -> Result<Vec<usize>, Error> {
    downsample(Algorithm::MinMaxLttb, x, y, n_out, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic(n: usize) -> (Vec<f64>, Vec<f64>) {
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut t = 0.0_f64;
        for i in 0..n {
            t += 0.5 + ((i * 7919) % 100) as f64 * 0.01;
            x.push(t);
            let f = i as f64;
            y.push(
                (f * 0.037).sin() + 0.5 * (f * 0.213).cos() + ((i * 2654435761) % 97) as f64 * 0.01,
            );
        }
        (x, y)
    }

    /// 600 samples built only from exactly rounded `+` and `*`, so the goldens below (from
    /// HoloViews' NumPy `_lttb` with tsdownsample disabled) are reproducible bit for bit.
    fn exact_series() -> (Vec<f64>, Vec<f64>) {
        let mut x = Vec::with_capacity(600);
        let mut y = Vec::with_capacity(600);
        let mut t = 0.0_f64;
        for i in 0..600usize {
            t += 0.5 + ((i * 7919) % 100) as f64 * 0.01;
            x.push(t);
            y.push(((i * 2654435761) % 1009) as f64 * 0.01 - (i % 37) as f64 * 0.25);
        }
        (x, y)
    }

    #[test]
    fn lttb_matches_holoviews_reference() {
        let opts = Options::serial();
        let (x, y) = exact_series();
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let y32: Vec<f32> = y.iter().map(|&v| v as f32).collect();
        let want20 = vec![
            0, 1, 36, 74, 100, 148, 184, 202, 258, 274, 331, 333, 369, 407, 432, 481, 517, 534,
            590, 599,
        ];
        assert_eq!(lttb(Some(&x), &y, 3, &opts).unwrap(), vec![0, 590, 599]);
        assert_eq!(
            lttb(Some(&x), &y, 7, &opts).unwrap(),
            vec![0, 1, 144, 260, 403, 519, 599]
        );
        assert_eq!(lttb(Some(&x), &y, 20, &opts).unwrap(), want20);
        assert_eq!(lttb(Some(&x32), &y32, 20, &opts).unwrap(), want20);
        assert_eq!(lttb(Some(&x32), &y, 20, &opts).unwrap(), want20);
        assert_eq!(lttb(Some(&x), &y32, 20, &opts).unwrap(), want20);
        assert_eq!(
            lttb::<f64, f64>(None, &y, 7, &opts).unwrap(),
            vec![0, 1, 144, 260, 360, 590, 599]
        );

        // Collinear points: the choice depends only on rounding of NumPy's sequential sums.
        let xa: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let ya: Vec<f64> = xa.iter().map(|v| v * 0.1).collect();
        assert_eq!(lttb(Some(&xa), &ya, 4, &opts).unwrap(), vec![0, 4, 6, 9]);
        let y_cancel = [0.0, 0.0, 0.0, 0.0, 0.0, 1e16, 1.0, -1e16, 1.0, 0.0];
        assert_eq!(
            lttb::<f64, f64>(None, &y_cancel, 4, &opts).unwrap(),
            vec![0, 4, 5, 9]
        );

        // float32 arithmetic where NumPy computes in float32 (both operands float32).
        let xf: Vec<f32> = (0..6).map(|i| 1e7 + i as f32).collect();
        let yf: Vec<f32> = (0..6).map(|i| (i as f32).sin()).collect();
        assert_eq!(lttb(Some(&xf), &yf, 4, &opts).unwrap(), vec![0, 2, 3, 5]);
        let x1: [f32; 9] = [
            22000004.0, 22000004.0, 22000004.0, 22000008.0, 22000012.0, 22000012.0, 22000012.0,
            22000016.0, 22000018.0,
        ];
        let y1: [f32; 9] = [
            -0.537, 0.581, 0.365, 0.294, 0.028, 0.547, -0.736, -0.163, -0.482,
        ];
        assert_eq!(lttb(Some(&x1), &y1, 5, &opts).unwrap(), vec![0, 1, 3, 6, 8]);
        // Mixed: float32 x means, float64 areas.
        let x2: [f32; 10] = [
            4000001.0, 4000003.0, 4000006.0, 4000009.0, 4000012.0, 4000014.0, 4000017.0, 4000018.0,
            4000021.0, 4000023.0,
        ];
        let y2 = [
            0.438, 0.199, -0.675, -1.392, -0.226, -0.875, 1.001, 0.144, 0.782, 0.135,
        ];
        assert_eq!(lttb(Some(&x2), &y2, 5, &opts).unwrap(), vec![0, 2, 3, 6, 9]);
        // Mixed: float32 y means and slopes.
        let x3 = [
            4000002.0, 4000003.0, 4000004.0, 4000005.0, 4000006.0, 4000007.0,
        ];
        let y3: [f32; 6] = [-1.436, -1.777, -1.621, -0.551, 1.03, 0.174];
        assert_eq!(lttb(Some(&x3), &y3, 5, &opts).unwrap(), vec![0, 1, 2, 3, 5]);
    }

    #[test]
    fn edge_cases_and_errors() {
        let x = [0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let y = [10.0_f64, 20.0, 5.0, 30.0, 15.0];
        let opts = Options::serial();

        for alg in [
            Algorithm::Lttb,
            Algorithm::MinMax,
            Algorithm::M4,
            Algorithm::MinMaxLttb,
        ] {
            // Empty input.
            assert_eq!(
                downsample::<f64, f64>(alg, Some(&[]), &[], 10, &opts).unwrap(),
                Vec::<usize>::new()
            );
            assert_eq!(
                downsample::<f64, f64>(alg, None, &[], 10, &opts).unwrap(),
                Vec::<usize>::new()
            );
            // n_out >= n returns all indices.
            assert_eq!(
                downsample(alg, Some(&x), &y, 5, &opts).unwrap(),
                vec![0, 1, 2, 3, 4]
            );
            assert_eq!(
                downsample(alg, Some(&x), &y, 100, &opts).unwrap(),
                vec![0, 1, 2, 3, 4]
            );
            // n_out < 3.
            assert_eq!(downsample(alg, Some(&x), &y, 1, &opts).unwrap(), vec![0]);
            let two = downsample(alg, Some(&x), &y, 2, &opts).unwrap();
            assert_eq!(two.len(), 2);
            assert!(two[0] <= two[1]);
            // n_out == 0 errors.
            assert!(downsample(alg, Some(&x), &y, 0, &opts).is_err());
            // Length mismatch errors.
            assert!(downsample(alg, Some(&x[..3]), &y, 3, &opts).is_err());
            // Unsorted x errors.
            assert!(downsample(alg, Some(&[0.0, 2.0, 1.0, 3.0, 4.0]), &y, 3, &opts).is_err());
            assert!(downsample(alg, Some(&[0.0, f64::NAN, 2.0, 3.0, 4.0]), &y, 3, &opts).is_err());
        }
        // minmax_ratio == 0 errors for minmax_lttb.
        assert!(minmax_lttb(Some(&x), &y, 3, &opts.with_minmax_ratio(0)).is_err());
    }

    #[test]
    fn all_nan_and_gaps() {
        let n = 200;
        let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let all_nan = vec![f64::NAN; n];
        for alg in [
            Algorithm::Lttb,
            Algorithm::MinMax,
            Algorithm::M4,
            Algorithm::MinMaxLttb,
        ] {
            assert_eq!(
                downsample(alg, Some(&x), &all_nan, 20, &Options::serial()).unwrap(),
                Vec::<usize>::new(),
                "all NaN for {alg}"
            );
        }

        // Two runs with an interior gap, plus leading and trailing NaNs.
        let mut y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin()).collect();
        for v in &mut y[0..5] {
            *v = f64::NAN;
        }
        for v in &mut y[80..100] {
            *v = f64::NAN;
        }
        for v in &mut y[195..200] {
            *v = f64::NAN;
        }

        for alg in [
            Algorithm::Lttb,
            Algorithm::MinMax,
            Algorithm::M4,
            Algorithm::MinMaxLttb,
        ] {
            let idx = downsample(alg, Some(&x), &y, 40, &Options::serial()).unwrap();
            assert!(
                !idx.is_empty() && idx.len() <= 40,
                "{alg}: len={}",
                idx.len()
            );
            assert!(idx.windows(2).all(|w| w[0] <= w[1]), "{alg}: not sorted");
            // Exactly one NaN index, located in the interior gap 80..100.
            let nans: Vec<usize> = idx.iter().copied().filter(|&i| y[i].is_nan()).collect();
            assert_eq!(nans, vec![80], "{alg}: gap separator");
            assert!(
                idx.iter().any(|&i| (5..80).contains(&i)),
                "{alg}: run 1 missing"
            );
            assert!(
                idx.iter().any(|&i| (100..195).contains(&i)),
                "{alg}: run 2 missing"
            );
        }

        // Alternating value / NaN (more runs than budget) stays bounded by n_out.
        let alt: Vec<f64> = (0..200)
            .map(|i| if i % 2 == 0 { i as f64 } else { f64::NAN })
            .collect();
        let idx = lttb(Some(&x), &alt, 20, &Options::serial()).unwrap();
        assert!(idx.len() <= 20);
        assert!(idx.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn x_range_slicing_and_neighbors() {
        let x: Vec<f64> = (0..100).map(|i| i as f64 * 10.0).collect();
        let y: Vec<f64> = (0..100).map(|i| (i as f64).sin()).collect();

        // Range [205, 595] contains x=210..590 (indices 21..60); with neighbors: 20..61.
        assert_eq!(
            visible_range(Some(&x), 100, (205.0, 595.0), true).unwrap(),
            20..61
        );
        assert_eq!(
            visible_range(Some(&x), 100, (205.0, 595.0), false).unwrap(),
            21..60
        );

        // Range strictly between two adjacent samples includes both bracketing neighbors.
        assert_eq!(
            visible_range(Some(&x), 100, (202.0, 208.0), true).unwrap(),
            20..22
        );
        assert_eq!(
            visible_range(Some(&x), 100, (202.0, 208.0), false).unwrap(),
            21..21
        );

        // Completely outside data extent returns empty.
        assert_eq!(
            visible_range(Some(&x), 100, (-50.0, -10.0), true).unwrap(),
            0..0
        );
        assert_eq!(
            visible_range(Some(&x), 100, (1000.0, 2000.0), true).unwrap(),
            0..0
        );

        // Returned indices are original row indices within 20..61.
        let opts = Options::serial().with_x_range((205.0, 595.0));
        for alg in [
            Algorithm::Lttb,
            Algorithm::MinMax,
            Algorithm::M4,
            Algorithm::MinMaxLttb,
        ] {
            let idx = downsample(alg, Some(&x), &y, 12, &opts).unwrap();
            assert!(!idx.is_empty());
            assert!(*idx.first().unwrap() >= 20);
            assert!(*idx.last().unwrap() <= 60);
            if matches!(alg, Algorithm::Lttb | Algorithm::MinMaxLttb) {
                assert_eq!(*idx.first().unwrap(), 20);
                assert_eq!(*idx.last().unwrap(), 60);
            }
        }

        // Implicit x range slicing.
        let idx =
            lttb::<f64, f64>(None, &y, 10, &Options::serial().with_x_range((20.5, 59.5))).unwrap();
        assert_eq!(*idx.first().unwrap(), 20);
        assert_eq!(*idx.last().unwrap(), 60);

        // Invalid ranges.
        assert!(visible_range(Some(&x), 100, (10.0, 5.0), true).is_err());
        assert!(visible_range(Some(&x), 100, (f64::NAN, 5.0), true).is_err());
    }

    #[test]
    fn f32_and_serial_parallel_agreement() {
        let (x64, y64) = synthetic(150_000);
        let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
        let y32: Vec<f32> = y64.iter().map(|&v| v as f32).collect();

        for alg in [Algorithm::MinMax, Algorithm::M4, Algorithm::MinMaxLttb] {
            let s64 = downsample(alg, Some(&x64), &y64, 400, &Options::serial()).unwrap();
            let p64 = downsample(alg, Some(&x64), &y64, 400, &Options::parallel()).unwrap();
            assert_eq!(s64, p64, "f64 serial vs parallel {alg}");

            let s32 = downsample(alg, Some(&x32), &y32, 400, &Options::serial()).unwrap();
            let p32 = downsample(alg, Some(&x32), &y32, 400, &Options::parallel()).unwrap();
            assert_eq!(s32, p32, "f32 serial vs parallel {alg}");

            // Implicit x serial vs parallel.
            let si = downsample::<f64, f64>(alg, None, &y64, 400, &Options::serial()).unwrap();
            let pi = downsample::<f64, f64>(alg, None, &y64, 400, &Options::parallel()).unwrap();
            assert_eq!(si, pi, "implicit x serial vs parallel {alg}");
        }

        // Constant x does not panic.
        let xc = vec![5.0_f64; 100];
        let yc: Vec<f64> = (0..100).map(|i| (i as f64).sin()).collect();
        for alg in [
            Algorithm::Lttb,
            Algorithm::MinMax,
            Algorithm::M4,
            Algorithm::MinMaxLttb,
        ] {
            let idx = downsample(alg, Some(&xc), &yc, 12, &Options::serial()).unwrap();
            assert!(!idx.is_empty());
        }
    }

    #[test]
    fn interior_nan_in_rounded_tail_and_infinities() {
        // Finding 3: offset(n_out - 2) rounds down to 15 < len - 1 = 16; row 15 NaN must not be missed.
        let mut y: Vec<f64> = (0..17).map(|i| i as f64).collect();
        y[15] = f64::NAN;
        let idx = lttb::<f64, f64>(None, &y, 13, &Options::serial()).unwrap();
        assert!(
            idx.contains(&15),
            "expected NaN gap at row 15 to be retained, got {idx:?}"
        );
        assert!(idx.windows(2).all(|w| w[0] < w[1]));

        // Finding 3: inf + (-inf) produces NaN in bucket mean without any NaN input; must not panic.
        let y_inf = [0.0_f64, 1.0, 2.0, f64::INFINITY, f64::NEG_INFINITY, 0.0];
        for alg in [
            Algorithm::Lttb,
            Algorithm::MinMax,
            Algorithm::M4,
            Algorithm::MinMaxLttb,
        ] {
            let out = downsample::<f64, f64>(alg, None, &y_inf, 4, &Options::serial()).unwrap();
            assert!(!out.is_empty() && out.len() <= 4, "{alg}: {out:?}");
            assert!(out.windows(2).all(|w| w[0] <= w[1]), "{alg}: {out:?}");
        }
        assert_eq!(
            lttb::<f64, f64>(None, &y_inf, 4, &Options::serial()).unwrap(),
            vec![0, 1, 3, 5]
        );
    }

    #[test]
    fn ranged_unsorted_x_rejected_and_sorted_slice() {
        // Finding 7: out-of-order value outside the searched window must still be rejected.
        let mut x: Vec<f64> = (0..20).map(|i| i as f64).collect();
        x[2] = 15.0;
        let opts = Options::serial().with_x_range((14.0, 16.0));
        assert!(visible_range(Some(&x), x.len(), (14.0, 16.0), true).is_err());
        assert!(SortedSlice::new(&x, false).is_err());
        for alg in [
            Algorithm::Lttb,
            Algorithm::MinMax,
            Algorithm::M4,
            Algorithm::MinMaxLttb,
        ] {
            assert!(downsample(alg, Some(&x), &x, 10, &opts).is_err());
        }

        // Valid sorted slice works with downsample_sorted.
        let xs: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let sorted = SortedSlice::new(&xs, false).unwrap();
        let idx = downsample_sorted(Algorithm::Lttb, Some(sorted), &xs, 10, &opts).unwrap();
        assert_eq!(idx, vec![13, 14, 15, 16, 17]);
    }

    #[test]
    fn nan_precedence_passthrough_vs_gaps_vs_tight_budget() {
        // Finding 14: passthrough (n_out >= len) retains all NaNs verbatim.
        let y = [f64::NAN, 1.0, f64::NAN, f64::NAN, 2.0, f64::NAN];
        assert_eq!(
            lttb::<f64, f64>(None, &y, 6, &Options::serial()).unwrap(),
            vec![0, 1, 2, 3, 4, 5]
        );
        // Normal downsampling (n_out < len) strips leading/trailing NaNs and collapses interior gap.
        assert_eq!(
            lttb::<f64, f64>(None, &y, 5, &Options::serial()).unwrap(),
            vec![1, 2, 4]
        );
        // Tight budget (2*k - 1 > n_out): 4 runs need 7 slots; n_out=4 keeps 2 runs + 1 break.
        let y_alt = [1.0, f64::NAN, 2.0, f64::NAN, 3.0, f64::NAN, 4.0];
        let tight = lttb::<f64, f64>(None, &y_alt, 4, &Options::serial()).unwrap();
        assert!(tight.len() <= 4);
        assert_eq!(tight, vec![0, 1, 6]);
    }

    /// Count of consecutive output pairs that draw a segment, asserting none bridges a `NaN`.
    fn drawn_segments(y: &[f64], idx: &[usize]) -> usize {
        let mut segs = 0;
        for w in idx.windows(2) {
            if !y[w[0]].is_nan() && !y[w[1]].is_nan() {
                assert!(
                    y[w[0]..=w[1]].iter().all(|v| !v.is_nan()),
                    "segment {w:?} bridges a gap"
                );
                segs += 1;
            }
        }
        segs
    }

    #[test]
    fn tight_gap_budget_keeps_drawable_segments() {
        let opts = Options::serial();
        let x: Vec<f64> = (0..1200).map(|i| i as f64).collect();
        let mut y: Vec<f64> = x.iter().map(|v| v.sin()).collect();
        for i in (99..1200).step_by(100) {
            y[i] = f64::NAN;
        }
        // Mixed with real singletons, which a line cannot draw and are dropped first.
        let mut y_single = y.clone();
        for i in (1101..1199).step_by(2) {
            y_single[i] = f64::NAN;
        }
        for alg in [
            Algorithm::Lttb,
            Algorithm::MinMax,
            Algorithm::M4,
            Algorithm::MinMaxLttb,
        ] {
            for n_out in [2, 3, 5, 20, 34, 40] {
                for (ys, drawable) in [(&y, 12), (&y_single, 11)] {
                    let idx = downsample(alg, Some(&x), ys, n_out, &opts).unwrap();
                    assert!(idx.len() <= n_out, "{alg} n_out={n_out}");
                    assert!(idx.windows(2).all(|w| w[0] < w[1]));
                    let segs = drawn_segments(ys, &idx);
                    let runs = (n_out + 1) / 3;
                    assert!(
                        segs >= runs.min(drawable),
                        "{alg} n_out={n_out}: {segs} segments"
                    );
                }
            }
        }
        // Twelve 99-sample runs at n_out=20: seven runs of two points with six breaks.
        let idx = lttb(Some(&x), &y, 20, &opts).unwrap();
        assert_eq!(idx.len(), 20);
        assert_eq!(drawn_segments(&y, &idx), 7);
    }

    #[test]
    fn high_gap_density_no_overflow_and_boundary_cases() {
        // Finding 4: large alternating NaN series (tests u128 scaling).
        let y_big: Vec<f64> = (0..40_000)
            .map(|i| if i % 2 == 0 { 1.0 } else { f64::NAN })
            .collect();
        let idx = lttb::<f64, f64>(None, &y_big, 5_000, &Options::serial()).unwrap();
        assert!(idx.len() <= 5_000);
        assert!(idx.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(*idx.last().unwrap(), 39_998);

        // Finding 6: exact boundary cases.
        let sin_n = |n: usize| -> (Vec<f64>, Vec<f64>) {
            let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
            let y: Vec<f64> = x.iter().map(|v| v.sin()).collect();
            (x, y)
        };
        // MinMaxLTTB equality cutoff n == n_out * (ratio + 1) matches tsdownsample.
        let (x40, y40) = sin_n(40);
        assert_eq!(
            minmax_lttb(Some(&x40), &y40, 8, &Options::serial().with_minmax_ratio(4)).unwrap(),
            vec![0, 2, 11, 14, 24, 27, 36, 39]
        );
        // LTTB (10, 8) follows `np.arange`'s `1 + i * ((1 + step) - 1)` offsets like HoloViews.
        let (x10, y10) = sin_n(10);
        assert_eq!(
            lttb(Some(&x10), &y10, 8, &Options::serial()).unwrap(),
            vec![0, 1, 2, 3, 5, 6, 7, 9]
        );
        // MinMax implicit x clamps last bin end to len (keeps index 30 rather than dropping it).
        let (_, y31) = sin_n(31);
        assert_eq!(
            *minmax::<f64, f64>(None, &y31, 22, &Options::serial())
                .unwrap()
                .last()
                .unwrap(),
            30
        );
        // M4 implicit x emits all unique indices for bins of size <= 4 (matching explicit x).
        let (_, y9) = sin_n(9);
        assert_eq!(
            m4::<f64, f64>(None, &y9, 8, &Options::serial()).unwrap(),
            vec![0, 2, 4, 4, 5, 6, 7, 8]
        );
    }

    #[test]
    fn x_bins_follow_tsdownsample_edges_and_ties() {
        // Golden outputs from tsdownsample 0.1.5.1, which an `x0 + (b + 1) * span / nb` edge misses.
        let x16: Vec<f64> = (0..16).map(|i| i as f64 * 0.1).collect();
        let y16: Vec<f64> = (0..16).map(|i| (i as f64 * 1.7).sin()).collect();
        assert_eq!(
            minmax(Some(&x16), &y16, 10, &Options::serial()).unwrap(),
            vec![1, 3, 5, 6, 7, 8, 10, 12, 14, 15]
        );
        // A float32 search value landing exactly on duplicated x keeps only the first duplicate.
        let x_tie: [f32; 10] = [0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0];
        let y_tie = [3.0, -1.0, 2.0, 0.0, 5.0, -2.0, 1.0, 4.0, -3.0, 0.5];
        assert_eq!(
            minmax(Some(&x_tie), &y_tie, 8, &Options::serial()).unwrap(),
            vec![0, 1, 3, 4, 5, 6, 7, 8]
        );
        let x_m4: [f32; 17] = [
            0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 5.0, 5.0, 5.0, 6.0,
        ];
        let y_m4: Vec<f64> = (0..17).map(|i| (i as f64 * 1.3).sin()).collect();
        assert_eq!(
            m4(Some(&x_m4), &y_m4, 12, &Options::serial()).unwrap(),
            vec![0, 1, 4, 4, 5, 6, 8, 10, 11, 11, 13, 16]
        );
        // Deliberate difference: where tsdownsample's last search value rounds below x_max and
        // drops row 39 from the pre-selection, the last bin here runs to the end.
        let x41: Vec<f64> = (0..41).map(|i| (i as f64).powi(4)).collect();
        let y41: Vec<f64> = (0..41).map(|i| (i as f64).sin()).collect();
        assert_eq!(
            minmax_lttb(Some(&x41), &y41, 8, &Options::serial()).unwrap(),
            vec![0, 20, 23, 27, 30, 33, 36, 40]
        );
    }
}
