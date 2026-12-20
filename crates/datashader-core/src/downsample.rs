//! 1D time-series downsampling: LTTB, MinMax, M4 and MinMaxLTTB.
//!
//! Each function takes an optional ascending `x` slice (`f32` or `f64`, or `None` for implicit
//! `0..n`) and a `y` slice, optionally restricts them to an `x_range` found by binary search
//! (with one neighbour on each side by default so the line still crosses the viewport edges),
//! and returns sorted row indices into the original arrays so that every other column (hover,
//! colour) follows the selection.
//!
//! - [`lttb`]: Largest Triangle Three Buckets with arithmetic-mean next-bucket `x` (like
//!   HoloViews' numpy `_lttb`) and portable IEEE-754 `1.0 + i * block_size` bucket offsets
//!   (avoiding `numpy.arange`'s `(1.0 + step) - 1.0` / platform-FMA rounding quirks).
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
//!    trailing `NaN`s are skipped; for `k` contiguous non-`NaN` runs separated by `k - 1`
//!    interior gaps, when `2 * k - 1 <= n_out` each gap keeps its first `NaN` index and the
//!    remaining budget is split proportionally across runs by largest-remainder apportionment;
//!    when `2 * k - 1 > n_out`, `ceil(n_out / 2)` evenly spaced runs (one point each) and their
//!    intervening `NaN` breaks are returned so the output stays within `n_out`.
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
/// When `mid_avg_x` is `false`, `avg_next_x` is the arithmetic mean of `x` in the next bucket,
/// matching HoloViews' numpy `_lttb`. When `true`, `avg_next_x` is `0.5 * (x[o1] + x[o2 - 1])`,
/// matching `tsdownsample`'s LTTB stage in `MinMaxLTTBDownsampler`.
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
            Some(s) if mid_avg_x => 0.5 * (s[o1].to_f64() + s[o2 - 1].to_f64()),
            Some(s) => sum_f64(&s[o1..o2]) / next_len,
        };

        let a = argmax_area(xs, ys, o0..o1, prev_x, prev_y, avg_next_x, avg_next_y)?;
        prev_x = x_at(a);
        prev_y = ys[a].to_f64();
        out.push(base + a);
    }

    // Last interior bucket: HoloViews `_lttb` uses the final point directly, while
    // `tsdownsample` averages `o1..len` (which equals the final point unless float floor
    // leaves `o1 < len - 1`). In both modes, check any unvisited tail `o1..len - 1` for NaN
    // so an interior gap is never missed when `offset(n_out - 2)` rounds down below `len - 1`.
    let o0 = offset(n_out - 3);
    let o1 = offset(n_out - 2);
    let (next_x, next_y) = if mid_avg_x && o1 + 1 < len {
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
        if o1 + 1 < len && has_any_nan(&ys[o1..len - 1]) {
            return None;
        }
        (x_at(len - 1), y_last)
    };
    let best = argmax_area(xs, ys, o0..o1, prev_x, prev_y, next_x, next_y)?;
    out.push(base + best);
    out.push(base + len - 1);
    Some(out)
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
    let dy = prev_y - avg_next_y;
    let dx = avg_next_x - prev_x;
    let c = prev_x * avg_next_y - avg_next_x * prev_y;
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
                    let area = (xb * dy + yb * dx + c).abs();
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
                        let area = (xb * dy + yb * dx + c).abs();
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
                    let area = (xb * dy + yb * dx + c).abs();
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
                        let area = (xb * dy + yb * dx + c).abs();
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
    let gaps = k - 1;

    // Extreme gap density (e.g. alternating value/NaN): pick evenly spaced runs so the result
    // never exceeds n_out while keeping interior NaN breaks. Widen products to u128 so 32-bit
    // wasm targets cannot overflow.
    if k.saturating_mul(2).saturating_sub(1) > n_out {
        let max_runs = n_out.div_ceil(2);
        let mut out = Vec::with_capacity(n_out);
        let mut prev_idx = 0usize;
        for j in 0..max_runs {
            let idx = if max_runs == 1 {
                0
            } else {
                ((j as u128 * (k - 1) as u128) / (max_runs - 1) as u128) as usize
            };
            if j > 0 {
                // First NaN after the previous kept run.
                out.push(base + runs[prev_idx].end);
            }
            out.push(base + runs[idx].start);
            prev_idx = idx;
        }
        return Ok(out);
    }

    let finite_budget = n_out - gaps;
    let total_finite: usize = runs.iter().map(|r| r.len()).sum();
    if finite_budget >= total_finite {
        let mut out = Vec::with_capacity(total_finite + gaps);
        for (idx, r) in runs.iter().enumerate() {
            if idx > 0 {
                out.push(base + runs[idx - 1].end);
            }
            out.extend(base + r.start..base + r.end);
        }
        return Ok(out);
    }

    // Proportional budget split by run length using largest-remainder apportionment.
    // Give each run at least min(len, 2) when the budget allows so short segments stay lines.
    let min_two_sum: usize = runs.iter().map(|r| r.len().min(2)).sum();
    let mut alloc: Vec<usize> = if min_two_sum <= finite_budget {
        runs.iter().map(|r| r.len().min(2)).collect()
    } else {
        vec![1usize; k]
    };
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

    /// Reference implementation of HoloViews' numpy `_lttb` for direct Rust verification.
    fn ref_hv_lttb(x: &[f64], y: &[f64], n_out: usize) -> Vec<usize> {
        let n = y.len();
        let block_size = (n - 2) as f64 / (n_out - 2) as f64;
        let offset: Vec<usize> = (0..n_out - 1)
            .map(|i| {
                if i == n_out - 2 {
                    n - 1
                } else {
                    (1.0 + i as f64 * block_size) as usize
                }
            })
            .collect();
        let mut out = vec![0usize; n_out];
        out[0] = 0;
        out[n_out - 1] = n - 1;
        let mut a = 0usize;
        for i in 0..n_out - 3 {
            let (o0, o1, o2) = (offset[i], offset[i + 1], offset[i + 2]);
            let avg_x = x[o1..o2].iter().sum::<f64>() / (o2 - o1) as f64;
            let avg_y = y[o1..o2].iter().sum::<f64>() / (o2 - o1) as f64;
            let (px, py) = (x[a], y[a]);
            let mut best = o0;
            let mut best_a = -1.0_f64;
            for j in o0..o1 {
                let area =
                    (x[j] * (py - avg_y) + y[j] * (avg_x - px) + (px * avg_y - avg_x * py)).abs();
                if area > best_a {
                    best_a = area;
                    best = j;
                }
            }
            a = best;
            out[i + 1] = a;
        }
        let (o0, o1) = (offset[n_out - 3], offset[n_out - 2]);
        let (px, py) = (x[a], y[a]);
        let (lx, ly) = (x[n - 1], y[n - 1]);
        let mut best = o0;
        let mut best_a = -1.0_f64;
        for j in o0..o1 {
            let area = (x[j] * (py - ly) + y[j] * (lx - px) + (px * ly - lx * py)).abs();
            if area > best_a {
                best_a = area;
                best = j;
            }
        }
        out[n_out - 2] = best;
        out
    }

    #[test]
    fn lttb_matches_holoviews_reference() {
        let (x, y) = synthetic(5_000);
        for n_out in [3, 5, 10, 50, 200, 999] {
            let got = lttb(Some(&x), &y, n_out, &Options::serial()).unwrap();
            let want = ref_hv_lttb(&x, &y, n_out);
            assert_eq!(got, want, "n_out={n_out}");
        }
        // Implicit x = 0..n matches explicit 0..n.
        let xi: Vec<f64> = (0..y.len()).map(|i| i as f64).collect();
        for n_out in [3, 17, 100] {
            let got = lttb::<f64, f64>(None, &y, n_out, &Options::serial()).unwrap();
            let want = lttb(Some(&xi), &y, n_out, &Options::serial()).unwrap();
            assert_eq!(got, want, "implicit x n_out={n_out}");
        }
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

        // Finding 5: 4-lane summation cancellation golden case (matches JS CPU).
        let y_cancel = [0.0, 0.0, 0.0, 0.0, 0.0, 1e16, 1.0, -1e16, 1.0, 0.0];
        assert_eq!(
            lttb::<f64, f64>(None, &y_cancel, 4, &Options::serial()).unwrap(),
            vec![0, 1, 5, 9]
        );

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
        // LTTB (10, 8) uses portable 1 + i * block_size offsets (matches tsdownsample.LTTB).
        let (x10, y10) = sin_n(10);
        assert_eq!(
            lttb(Some(&x10), &y10, 8, &Options::serial()).unwrap(),
            vec![0, 1, 2, 4, 5, 6, 8, 9]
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
