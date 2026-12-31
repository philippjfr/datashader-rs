//! Shading: datashader's `tf.shade` and `tf.set_background`.
//!
//! The arithmetic follows datashader and numpy step by step (`np.linspace`, `np.interp`,
//! `np.histogram` and the `uint8` truncation), including the precision each step runs in, so
//! that `u32` and `f64` aggregates shade to the same pixels as `tf.shade`. `f32` aggregates
//! are transformed in `f32` as datashader does; `log1p` and `pow` come from the platform's
//! libm, so on some targets a channel can differ by one.

use std::str::FromStr;

use crate::color_names::NAMED;
pub use crate::color_names::SETS1TO3;
use crate::Error;

/// An RGB colour.
pub type Rgb = [u8; 3];

/// Number of bins `eq_hist` uses, as datashader's `eq_hist(nbins=256*256)`.
pub const EQ_HIST_BINS: usize = 256 * 256;

/// Parses `'#rrggbb'` or a colour name from `datashader.colors.color_lookup`, like
/// `datashader.colors.rgb`.
pub fn parse_color(s: &str) -> Result<Rgb, Error> {
    if let Some(hex) = s.strip_prefix('#') {
        let bad = || Error::InvalidColor(s.to_owned());
        if hex.len() != 6 || !hex.is_ascii() {
            return Err(bad());
        }
        let ch = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).map_err(|_| bad());
        return Ok([ch(0)?, ch(2)?, ch(4)?]);
    }
    NAMED
        .binary_search_by(|(name, _)| (*name).cmp(s))
        .map(|i| NAMED[i].1)
        .map_err(|_| Error::InvalidColor(s.to_owned()))
}

/// The transform applied before colormapping (datashader's `how`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum How {
    Linear,
    /// `log1p`
    Log,
    /// `x ** (1/3)`
    Cbrt,
    /// Histogram equalization over [`EQ_HIST_BINS`] bins, exact for integer data spanning
    /// fewer values.
    #[default]
    EqHist,
}

impl How {
    pub fn name(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Log => "log",
            Self::Cbrt => "cbrt",
            Self::EqHist => "eq_hist",
        }
    }
}

impl FromStr for How {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Error> {
        match s {
            "linear" => Ok(Self::Linear),
            "log" => Ok(Self::Log),
            "cbrt" => Ok(Self::Cbrt),
            "eq_hist" => Ok(Self::EqHist),
            _ => Err(Error::Invalid(format!(
                "unknown how {s:?}, expected linear, log, cbrt or eq_hist"
            ))),
        }
    }
}

/// A 2D aggregate to shade: counts with 0 for empty cells, or floats with NaN for empty cells.
#[derive(Clone, Copy, Debug)]
pub enum Cells<'a> {
    U32(&'a [u32]),
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl Cells<'_> {
    pub fn len(&self) -> usize {
        match self {
            Self::U32(d) => d.len(),
            Self::F32(d) => d.len(),
            Self::F64(d) => d.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<'a> From<&'a crate::Output> for Cells<'a> {
    fn from(out: &'a crate::Output) -> Self {
        match out {
            crate::Output::U32(v) => Self::U32(v),
            crate::Output::F64(v) => Self::F64(v),
        }
    }
}

/// How values map to colours.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Colormap {
    /// Interpolate between these colours (a list `cmap` in datashader); alpha is the fixed
    /// `alpha` for every non-empty cell.
    Ramp(Vec<Rgb>),
    /// One colour with alpha ramping from `min_alpha` to `alpha` (a single colour `cmap`).
    Alpha(Rgb),
}

/// Parameters of [`shade`] and [`shade_categorical`], with datashader's defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadeOptions {
    pub how: How,
    /// Alpha of non-empty cells, in `[0, 255]`.
    pub alpha: f64,
    /// Lowest alpha of non-empty cells when alpha encodes the value, in `[0, 255]`.
    pub min_alpha: f64,
    /// Fixed data range instead of the data's own; not valid with [`How::EqHist`].
    pub span: Option<(f64, f64)>,
    /// With [`How::EqHist`] and few distinct values, raise the lower end of the colormap so
    /// low values are not washed out.
    pub rescale_discrete_levels: bool,
    /// Transform and colormap the cells on rayon's thread pool. Ignored without the
    /// `parallel` feature; the result is the same either way.
    pub parallel: bool,
}

impl Default for ShadeOptions {
    fn default() -> Self {
        Self {
            how: How::EqHist,
            alpha: 255.0,
            min_alpha: 40.0,
            span: None,
            rescale_discrete_levels: false,
            parallel: false,
        }
    }
}

impl ShadeOptions {
    pub(crate) fn validate(&self) -> Result<(), Error> {
        let ok = |v: f64| (0.0..=255.0).contains(&v);
        if !(ok(self.alpha) && ok(self.min_alpha)) {
            return Err(Error::Invalid(
                "min_alpha and alpha must be between 0 and 255".into(),
            ));
        }
        if self.span.is_some() && self.how == How::EqHist {
            return Err(Error::Invalid(
                "span is not (yet) valid to use with eq_hist".into(),
            ));
        }
        if let Some((lo, hi)) = self.span {
            if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
                return Err(Error::Invalid("span must be finite with lo <= hi".into()));
            }
        }
        Ok(())
    }

    fn rescale(&self) -> bool {
        self.rescale_discrete_levels && self.how == How::EqHist
    }
}

/// A shaded image: `height * width` packed straight-alpha RGBA pixels
/// (`r | g << 8 | b << 16 | a << 24`), row-major with row 0 at the bottom of the y range,
/// like `tf.shade(...).data`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub data: Vec<u32>,
    pub height: usize,
    pub width: usize,
}

impl Image {
    /// `[height, width]`.
    pub fn shape(&self) -> [usize; 2] {
        [self.height, self.width]
    }

    pub(crate) fn transparent(height: usize, width: usize) -> Self {
        Self {
            data: vec![0; height * width],
            height,
            width,
        }
    }
}

/// Packs straight-alpha RGBA into the `u32` layout of [`Image`].
#[inline]
pub fn pack(r: u8, g: u8, b: u8, a: u8) -> u32 {
    r as u32 | (g as u32) << 8 | (b as u32) << 16 | (a as u32) << 24
}

/// The output of [`normalize`]: the transformed values (NaN for empty cells) and the span
/// that maps onto the colormap.
#[derive(Clone, Debug, PartialEq)]
pub struct Normalized {
    pub values: Vec<f64>,
    pub span: (f64, f64),
    /// Distinct levels found by `eq_hist`, `None` for the other transforms.
    pub discrete_levels: Option<usize>,
}

/// Datashader's pre-colormap transform (`_interpolate` up to the colormap lookup).
///
/// Without `span` the data is offset by its minimum and the output span is the min and max of
/// the transformed data; with `span = (lo, hi)` the data is clipped to it, offset by `lo` and
/// the output span is `how` applied to `(0, hi - lo)`. Returns `None` when every cell is
/// empty.
pub fn normalize(
    cells: Cells<'_>,
    how: How,
    span: Option<(f64, f64)>,
    rescale_discrete_levels: bool,
) -> Result<Option<Normalized>, Error> {
    let opts = ShadeOptions {
        how,
        span,
        rescale_discrete_levels,
        ..ShadeOptions::default()
    };
    opts.validate()?;
    check_eq_hist_finite(cells, how)?;
    Ok(transform(cells, &opts).map(|t| Normalized {
        values: t.values,
        span: t.span,
        discrete_levels: t.levels,
    }))
}

/// Shades a 2D aggregate like `tf.shade(agg, cmap, how=..., alpha=..., ...)`.
///
/// Empty cells (0 counts, NaN floats) are transparent. With [`Colormap::Ramp`] they are 0;
/// with [`Colormap::Alpha`] they keep the colour with alpha 0, as datashader does.
pub fn shade(
    cells: Cells<'_>,
    height: usize,
    width: usize,
    cmap: &Colormap,
    opts: &ShadeOptions,
) -> Result<Image, Error> {
    crate::check_len("agg", cells.len(), height * width)?;
    opts.validate()?;
    check_eq_hist_finite(cells, opts.how)?;
    if let Colormap::Ramp(stops) = cmap {
        if stops.is_empty() {
            return Err(Error::Invalid("cmap needs at least one colour".into()));
        }
    }
    let Some(t) = transform(cells, opts) else {
        return Ok(Image::transparent(height, width));
    };
    let data = match cmap {
        Colormap::Ramp(stops) => {
            let xp = t.linspace(stops.len());
            let ch: [Vec<f64>; 3] =
                std::array::from_fn(|c| stops.iter().map(|s| s[c] as f64).collect());
            let alpha = opts.alpha as u8;
            pmap(t.values.len(), opts.parallel, |i| {
                let v = t.values[i];
                if v.is_nan() {
                    return 0;
                }
                let at = locate(v, &xp);
                let [r, g, b] =
                    std::array::from_fn(|c| to_u8(interp_at(at, v, &xp, &ch[c], 255.0, None)));
                pack(r, g, b, alpha)
            })
        }
        Colormap::Alpha(color) => {
            // np.arange(min_alpha, alpha + 1)
            let n = ((opts.alpha + 1.0 - opts.min_alpha).ceil()).max(0.0) as usize;
            let aspan: Vec<f64> = (0..n).map(|k| opts.min_alpha + k as f64).collect();
            let xp = t.linspace(n);
            let [r, g, b] = *color;
            pmap(t.values.len(), opts.parallel, |i| {
                let a = if n == 0 {
                    0
                } else {
                    to_u8(interp(t.values[i], &xp, &aspan, 0.0, Some(255.0)))
                };
                pack(r, g, b, a)
            })
        }
    };
    Ok(Image {
        data,
        height,
        width,
    })
}

/// Shades per-category counts (`height * width * ncat`, as [`crate::CategoricalGrid`]) like
/// `tf.shade` on a `ds.by(..., ds.count())` aggregate.
///
/// Each pixel's colour is the mean of `colors` weighted by `count - color_baseline`
/// (truncated to `u8`), and its alpha is `opts.how` applied to the pixel's total count,
/// mapped onto `[min_alpha, alpha]`. `color_baseline` defaults to the smallest count anywhere;
/// an explicit baseline clips weights at 0. Empty pixels have alpha 0.
pub fn shade_categorical(
    counts: &[u32],
    height: usize,
    width: usize,
    ncat: usize,
    colors: &[Rgb],
    color_baseline: Option<f64>,
    opts: &ShadeOptions,
) -> Result<Image, Error> {
    crate::check_len("agg", counts.len(), height * width * ncat)?;
    opts.validate()?;
    check_baseline(color_baseline)?;
    let n = height * width;
    if ncat == 0 {
        return Ok(Image::transparent(height, width));
    }
    crate::color_sum::check_colors(colors, ncat)?;
    let colors = &colors[..ncat];
    let baseline = match color_baseline {
        Some(b) => b,
        None => counts.iter().copied().min().unwrap_or(0) as f64,
    };
    // Only positive baselines need to clip individual counts. For the others,
    // subtract the baseline once, after summing, just as for colour sums.
    let mix = color_mixer(colors, baseline.min(0.0));
    let mixed = pmap(n, opts.parallel, |i| {
        let px = &counts[i * ncat..(i + 1) * ncat];
        let (mut sum, mut total, mut count) = ([0.0; 3], 0.0, 0u64);
        for (&v, c) in px.iter().zip(colors) {
            let w = if baseline > 0.0 {
                (f64::from(v) - baseline).max(0.0)
            } else {
                f64::from(v)
            };
            total += w;
            for k in 0..3 {
                sum[k] += w * f64::from(c[k]);
            }
            count += u64::from(v);
        }
        (mix(sum, total), count)
    });
    let (rgb, totals): (Vec<[u8; 3]>, Vec<u64>) = mixed.into_iter().unzip();
    Ok(categorical_image(&rgb, &totals, opts, height, width))
}

pub(crate) fn check_baseline(color_baseline: Option<f64>) -> Result<(), Error> {
    if let Some(b) = color_baseline {
        if !b.is_finite() {
            return Err(Error::Invalid("color_baseline must be finite".into()));
        }
    }
    Ok(())
}

/// Apply the baseline to the channel sums before rounding to float32 for the
/// division. Accumulating fractional weights in float32 can change the last bit.
pub(crate) fn color_mixer(colors: &[Rgb], baseline: f64) -> impl Fn([f64; 3], f64) -> Rgb {
    let ncat = colors.len() as f64;
    let mut key = [0.0; 3];
    for c in colors {
        for k in 0..3 {
            key[k] += f64::from(c[k]);
        }
    }
    let fallback = key.map(|s| (s / ncat) as u8);
    move |sum, total| {
        let weight = (total - baseline * ncat) as f32;
        if weight == 0.0 {
            return fallback;
        }
        std::array::from_fn(|k| ((sum[k] - baseline * key[k]) as f32 / weight) as u8)
    }
}

/// Applies categorical alpha to `rgb` and packs the result into an [`Image`].
pub(crate) fn categorical_image(
    rgb: &[[u8; 3]],
    totals: &[u64],
    opts: &ShadeOptions,
    height: usize,
    width: usize,
) -> Image {
    let alpha = categorical_alpha(totals, opts);
    let data = rgb
        .iter()
        .zip(&alpha)
        .map(|(c, &a)| pack(c[0], c[1], c[2], a))
        .collect();
    Image {
        data,
        height,
        width,
    }
}

/// Datashader's `_interpolate_alpha` for per-pixel totals of counts.
fn categorical_alpha(totals: &[u64], opts: &ShadeOptions) -> Vec<u8> {
    let Some((scaled, span)) = scaled_totals(totals, opts) else {
        return vec![0; totals.len()];
    };
    let xp = [span.0, span.1];
    let fp = [opts.min_alpha, opts.alpha];
    pmap(scaled.len(), opts.parallel, |i| {
        to_u8(interp(scaled[i], &xp, &fp, 0.0, Some(255.0)))
    })
}

/// Per-pixel totals transformed by `how` (NaN for empty pixels) and the span that maps onto
/// the alpha range, as in `_interpolate_alpha`. `None` when every pixel is empty.
pub(crate) fn scaled_totals(totals: &[u64], opts: &ShadeOptions) -> Option<(Vec<f64>, (f64, f64))> {
    if !totals.is_empty() && totals.iter().all(|&t| t == 0) {
        return None;
    }
    let any_zero = totals.contains(&0);
    let mask: Vec<bool> = totals.iter().map(|&t| t == 0).collect();
    let (scaled, span): (Vec<f64>, (f64, f64)) = match opts.span {
        None => {
            let offset = totals.iter().copied().filter(|&t| t > 0).min().unwrap_or(0);
            let t = if any_zero {
                // The totals become float64 with NaN for empty pixels.
                let d: Vec<f64> = totals
                    .iter()
                    .map(|&t| {
                        if t == 0 {
                            f64::NAN
                        } else {
                            (t - offset) as f64
                        }
                    })
                    .collect();
                transform_float(&d, &mask, opts.how, opts.parallel)
            } else {
                let d: Vec<u64> = totals.iter().map(|&t| t - offset).collect();
                transform_uint(&d, &mask, opts.how, opts.parallel)
            };
            let span = maybe_rescale(t.span, t.levels, opts);
            (t.values, span)
        }
        Some((lo, hi)) => {
            // np.array(span, dtype=uint32)[0]
            let offset = lo as u32 as f64;
            let d: Vec<f64> = totals
                .iter()
                .map(|&t| {
                    if any_zero && t == 0 {
                        return f64::NAN;
                    }
                    let mut v = t as f64;
                    if v < lo {
                        v = lo;
                    } else if v > hi {
                        v = hi;
                    }
                    if !any_zero {
                        // masked_clip_2d writes the bounds into a uint64 array.
                        v = v as u64 as f64;
                    }
                    v - offset
                })
                .collect();
            let mask: Vec<bool> = d.iter().map(|v| v.is_nan()).collect();
            let t = transform_float(&d, &mask, opts.how, opts.parallel);
            (t.values, explicit_span(opts.how, lo, hi))
        }
    };
    Some((scaled, span))
}

/// The quantiles `qs` (each in `[0, 1]`) of the non-empty cells (non-zero counts, non-NaN
/// floats), as `numpy.nanquantile` computes them on the aggregate with empty cells as NaN.
/// NaN for every quantile when all cells are empty. Exact, without sorting the cells.
pub fn cell_quantiles(cells: Cells<'_>, qs: &[f64], parallel: bool) -> Result<Vec<f64>, Error> {
    use crate::quantile::{quantiles, Slice};
    match cells {
        Cells::U32(data) => quantiles(
            &Slice {
                data,
                value: |&c: &u32| if c == 0 { f64::NAN } else { c as f64 },
                parallel,
            },
            qs,
        ),
        Cells::F32(data) => quantiles(
            &Slice {
                data,
                value: |&v: &f32| v as f64,
                parallel,
            },
            qs,
        ),
        Cells::F64(data) => quantiles(
            &Slice {
                data,
                value: |&v: &f64| v,
                parallel,
            },
            qs,
        ),
    }
}

/// Converts percentiles `(lo, hi)` in `[0, 100]` to quantiles as `numpy.percentile` does.
pub(crate) fn percentile_quantiles((lo, hi): (f64, f64)) -> Result<[f64; 2], Error> {
    if !((0.0..=100.0).contains(&lo) && (0.0..=100.0).contains(&hi) && lo <= hi) {
        return Err(Error::Invalid(
            "percentiles must be between 0 and 100 with lo <= hi".into(),
        ));
    }
    Ok([lo / 100.0, hi / 100.0])
}

/// A span from two quantile values, `None` unless both are finite.
pub(crate) fn finite_span(q: &[f64]) -> Option<(f64, f64)> {
    (q[0].is_finite() && q[1].is_finite()).then_some((q[0], q[1]))
}

/// A robust colour span for [`ShadeOptions::span`]: the `lo` and `hi` percentiles (0 to 100)
/// of the non-empty cells, so a few extreme cells don't compress the colormap for the rest.
/// Cells outside the span clip to its ends when shaded. `None` when every cell is empty or a
/// percentile is infinite. For a span over the points behind the cells, optionally only the
/// selected ones, see [`selection::percentile_span`](crate::selection::percentile_span).
pub fn percentile_span(
    cells: Cells<'_>,
    percentiles: (f64, f64),
    parallel: bool,
) -> Result<Option<(f64, f64)>, Error> {
    let qs = percentile_quantiles(percentiles)?;
    Ok(finite_span(&cell_quantiles(cells, &qs, parallel)?))
}

/// Composites `image` over an opaque `color`, like `tf.set_background`.
pub fn set_background(image: &mut [u32], color: Rgb) {
    let bg = pack(color[0], color[1], color[2], 255);
    for px in image {
        *px = crate::spread::over(*px, bg);
    }
}

/// `np.histogram` refuses an infinite range, so datashader's `eq_hist` raises on infinite values.
fn check_eq_hist_finite(cells: Cells<'_>, how: How) -> Result<(), Error> {
    let infinite = match cells {
        Cells::U32(_) => false,
        Cells::F32(d) => d.iter().any(|v| v.is_infinite()),
        Cells::F64(d) => d.iter().any(|v| v.is_infinite()),
    };
    if how == How::EqHist && infinite {
        return Err(Error::Invalid(
            "eq_hist needs finite values; the aggregate has infinite ones".into(),
        ));
    }
    Ok(())
}

/// The transformed data, its colormap span and whether the span is `f32` (datashader keeps
/// `float32` aggregates in `float32` through linear, log and cbrt).
struct Transformed {
    values: Vec<f64>,
    span: (f64, f64),
    single: bool,
    levels: Option<usize>,
}

impl Transformed {
    /// `np.linspace(span[0], span[1], n)` in the span's precision.
    fn linspace(&self, n: usize) -> Vec<f64> {
        if self.single {
            linspace(self.span.0 as f32, self.span.1 as f32, n)
                .into_iter()
                .map(|v| v as f64)
                .collect()
        } else {
            linspace(self.span.0, self.span.1, n)
        }
    }
}

fn transform(cells: Cells<'_>, opts: &ShadeOptions) -> Option<Transformed> {
    let mut t = match cells {
        Cells::U32(d) => transform_u32(d, opts)?,
        Cells::F32(d) => transform_real(d, opts)?,
        Cells::F64(d) => transform_real(d, opts)?,
    };
    t.span = maybe_rescale(t.span, t.levels, opts);
    Some(t)
}

fn transform_u32(data: &[u32], opts: &ShadeOptions) -> Option<Transformed> {
    let mask: Vec<bool> = data.iter().map(|&v| v == 0).collect();
    let offset = match opts.span {
        None => data.iter().copied().filter(|&v| v != 0).min()?,
        Some(_) if mask.iter().all(|&m| m) => return None,
        Some((lo, _)) => lo as u32,
    };
    let shifted: Vec<u64> = data
        .iter()
        .map(|&v| {
            let mut v = v;
            if let Some((lo, hi)) = opts.span {
                if v != 0 {
                    if (v as f64) < lo {
                        v = lo as u32;
                    } else if (v as f64) > hi {
                        v = hi as u32;
                    }
                }
            }
            v.wrapping_sub(offset) as u64
        })
        .collect();
    let mut t = transform_uint(&shifted, &mask, opts.how, opts.parallel);
    if let Some((lo, hi)) = opts.span {
        t.span = explicit_span(opts.how, lo, hi);
    }
    Some(t)
}

/// `how` on unsigned integer data already offset (and clipped): float64 output, the integer
/// branch of `eq_hist`.
fn transform_uint(d: &[u64], mask: &[bool], how: How, par: bool) -> Transformed {
    if how == How::EqHist {
        let (values, levels) = eq_hist_uint(d, mask, par);
        let span = nan_min_max(&values);
        return Transformed {
            values,
            span,
            single: false,
            levels: Some(levels),
        };
    }
    let f: Vec<f64> = d
        .iter()
        .zip(mask)
        .map(|(&v, &m)| if m { f64::NAN } else { v as f64 })
        .collect();
    transform_float(&f, mask, how, par)
}

/// `how` on float64 data already offset, NaN where masked.
fn transform_float(d: &[f64], mask: &[bool], how: How, par: bool) -> Transformed {
    let (values, levels) = match how {
        How::EqHist => {
            let (v, l) = eq_hist_real(d, mask, par);
            (v, Some(l))
        }
        _ => (
            pmap(d.len(), par, |i| {
                if mask[i] {
                    f64::NAN
                } else {
                    d[i].apply(how)
                }
            }),
            None,
        ),
    };
    let span = nan_min_max(&values);
    Transformed {
        values,
        span,
        single: false,
        levels,
    }
}

fn transform_real<T: Real>(data: &[T], opts: &ShadeOptions) -> Option<Transformed> {
    let mask: Vec<bool> = data.iter().map(|v| v.is_nan()).collect();
    if mask.iter().all(|&m| m) {
        return None;
    }
    let offset = match opts.span {
        None => data
            .iter()
            .copied()
            .filter(|v| !v.is_nan())
            .reduce(|a, b| if b < a { b } else { a })?,
        Some((lo, _)) => T::from_f64(lo),
    };
    let shifted: Vec<T> = data
        .iter()
        .map(|&v| {
            let mut v = v;
            if let Some((lo, hi)) = opts.span {
                let f = v.to_f64();
                if f < lo {
                    v = T::from_f64(lo);
                } else if f > hi {
                    v = T::from_f64(hi);
                }
            }
            v - offset
        })
        .collect();
    let (values, span_t, levels) = match opts.how {
        How::EqHist => {
            let (v, levels) = eq_hist_real(&shifted, &mask, opts.parallel);
            (v, None, Some(levels))
        }
        how => {
            let t: Vec<T> = pmap(shifted.len(), opts.parallel, |i| {
                if mask[i] {
                    T::nan()
                } else {
                    shifted[i].apply(how)
                }
            });
            let span = nan_min_max(&t);
            let v = t.iter().map(|v| v.to_f64()).collect();
            (v, Some(span), None)
        }
    };
    let (span, single) = match (opts.span, span_t) {
        (Some((lo, hi)), _) => (explicit_span(opts.how, lo, hi), false),
        (None, Some((a, b))) => ((a.to_f64(), b.to_f64()), T::SINGLE),
        (None, None) => (nan_min_max(&values), false),
    };
    Some(Transformed {
        values,
        span,
        single,
        levels,
    })
}

/// Span for an explicit `(lo, hi)`: `how` on a Python float (`f64`), as datashader
/// transforms an explicit span even for `f32` aggregates.
fn explicit_span(how: How, lo: f64, hi: f64) -> (f64, f64) {
    (0.0_f64.apply(how), (hi - lo).apply(how))
}

fn maybe_rescale(span: (f64, f64), levels: Option<usize>, opts: &ShadeOptions) -> (f64, f64) {
    match levels {
        Some(levels) if opts.rescale() => rescale_discrete_levels(levels, span),
        _ => span,
    }
}

/// `_rescale_discrete_levels`.
fn rescale_discrete_levels(levels: usize, span: (f64, f64)) -> (f64, f64) {
    let m = -0.5 / 98.0;
    let c = 1.5 - 2.0 * m;
    let multiple = m * levels as f64 + c;
    if multiple > 1.0 {
        let lower = (span.1 - multiple * (span.1 - span.0)).max(0.0);
        (lower, 1.0)
    } else {
        span
    }
}

/// `eq_hist` on unsigned data: exact value counts when the data spans fewer than
/// [`EQ_HIST_BINS`] values, otherwise the float histogram.
fn eq_hist_uint(d: &[u64], mask: &[bool], par: bool) -> (Vec<f64>, usize) {
    let (mut vmin, mut vmax) = (u64::MAX, 0u64);
    for (&v, &m) in d.iter().zip(mask) {
        if !m {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
    }
    if vmin > vmax {
        return (vec![f64::NAN; d.len()], 0);
    }
    if vmax - vmin >= EQ_HIST_BINS as u64 {
        let f: Vec<f64> = d.iter().map(|&v| v as f64).collect();
        return eq_hist_real(&f, mask, par);
    }
    let mut hist = vec![0u64; (vmax - vmin + 1) as usize];
    for (&v, &m) in d.iter().zip(mask) {
        if !m {
            hist[(v - vmin) as usize] += 1;
        }
    }
    let levels = hist.iter().filter(|&&h| h > 0).count();
    let cdf = cdf(&hist);
    // Every value is a bin centre, where np.interp returns the cdf exactly.
    let values = d
        .iter()
        .zip(mask)
        .map(|(&v, &m)| {
            if m {
                f64::NAN
            } else {
                cdf[(v - vmin) as usize]
            }
        })
        .collect();
    (values, levels)
}

fn cdf(hist: &[u64]) -> Vec<f64> {
    let mut run = 0u64;
    let cum: Vec<u64> = hist
        .iter()
        .map(|&h| {
            run += h;
            run
        })
        .collect();
    let total = run as f64;
    cum.iter().map(|&c| c as f64 / total).collect()
}

/// `eq_hist` on float data through `np.histogram(data[~mask], bins=EQ_HIST_BINS)`, in the
/// data's precision.
fn eq_hist_real<T: Real>(d: &[T], mask: &[bool], par: bool) -> (Vec<f64>, usize) {
    let nbins = EQ_HIST_BINS;
    let mut first = T::nan();
    let mut last = T::nan();
    for (&v, &m) in d.iter().zip(mask) {
        if !m {
            if first.is_nan() || v < first {
                first = v;
            }
            if last.is_nan() || v > last {
                last = v;
            }
        }
    }
    if first == last {
        first = first - T::from_f64(0.5);
        last = last + T::from_f64(0.5);
    }
    let edges = linspace(first, last, nbins + 1);
    let denom = last - first;
    let n = T::from_f64(nbins as f64);
    let mut hist = vec![0u64; nbins];
    for (&v, &m) in d.iter().zip(mask) {
        if m {
            continue;
        }
        let mut i = (((v - first) / denom) * n).to_f64() as isize;
        if i == nbins as isize {
            i -= 1;
        }
        let mut i = i.clamp(0, nbins as isize - 1) as usize;
        if v < edges[i] && i > 0 {
            i -= 1;
        }
        if v >= edges[i + 1] && i != nbins - 1 {
            i += 1;
        }
        hist[i] += 1;
    }
    let half = T::from_f64(2.0);
    let mut centers = Vec::new();
    let mut kept = Vec::new();
    for (k, &h) in hist.iter().enumerate() {
        if h > 0 {
            centers.push(((edges[k] + edges[k + 1]) / half).to_f64());
            kept.push(h);
        }
    }
    let levels = kept.len();
    let cdf = cdf(&kept);
    let values = pmap(d.len(), par, |i| {
        if mask[i] {
            f64::NAN
        } else {
            interp(d[i].to_f64(), &centers, &cdf, cdf[0], None)
        }
    });
    (values, levels)
}

fn nan_min_max<T: Real>(v: &[T]) -> (T, T) {
    let mut lo = T::nan();
    let mut hi = T::nan();
    for &x in v {
        if x.is_nan() {
            continue;
        }
        if lo.is_nan() || x < lo {
            lo = x;
        }
        if hi.is_nan() || x > hi {
            hi = x;
        }
    }
    (lo, hi)
}

/// `np.linspace(start, stop, n)` with `endpoint=True`, in `T`.
pub(crate) fn linspace<T: Real>(start: T, stop: T, n: usize) -> Vec<T> {
    if n == 0 {
        return Vec::new();
    }
    let div = n - 1;
    let delta = stop - start;
    let mut y: Vec<T> = (0..n).map(|i| T::from_f64(i as f64)).collect();
    if div > 0 {
        let d = T::from_f64(div as f64);
        let step = delta / d;
        if step == T::from_f64(0.0) {
            for v in &mut y {
                *v = (*v / d) * delta;
            }
        } else {
            for v in &mut y {
                *v = *v * step;
            }
        }
    } else {
        for v in &mut y {
            *v = *v * delta;
        }
    }
    for v in &mut y {
        *v = *v + start;
    }
    if n > 1 {
        y[n - 1] = stop;
    }
    y
}

/// Where `x` falls in `xp`, as `np.interp` decides it.
#[derive(Clone, Copy)]
enum Loc {
    Nan,
    Left,
    Right,
    At(usize),
    Between(usize),
}

fn locate(x: f64, xp: &[f64]) -> Loc {
    let n = xp.len();
    if x.is_nan() {
        return Loc::Nan;
    }
    if x > xp[n - 1] {
        return Loc::Right;
    }
    if x < xp[0] {
        return Loc::Left;
    }
    if x == xp[n - 1] {
        return Loc::At(n - 1);
    }
    // A NaN `xp[0]` (from an infinite or overflowing span) fails every comparison above;
    // numpy's search then lands on the first interval.
    let Some(j) = xp.partition_point(|&e| e <= x).checked_sub(1) else {
        return if n == 1 { Loc::At(0) } else { Loc::Between(0) };
    };
    if xp[j] == x {
        Loc::At(j)
    } else {
        Loc::Between(j)
    }
}

fn interp_at(at: Loc, x: f64, xp: &[f64], fp: &[f64], left: f64, right: Option<f64>) -> f64 {
    match at {
        Loc::Nan => f64::NAN,
        Loc::Left => left,
        Loc::Right => right.unwrap_or(fp[fp.len() - 1]),
        Loc::At(j) => fp[j],
        Loc::Between(j) => {
            let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
            let mut r = slope * (x - xp[j]) + fp[j];
            if r.is_nan() {
                r = slope * (x - xp[j + 1]) + fp[j + 1];
                if r.is_nan() && fp[j] == fp[j + 1] {
                    r = fp[j];
                }
            }
            r
        }
    }
}

/// `np.interp(x, xp, fp, left, right)` for one value; `right` defaults to `fp[-1]`.
pub(crate) fn interp(x: f64, xp: &[f64], fp: &[f64], left: f64, right: Option<f64>) -> f64 {
    interp_at(locate(x, xp), x, xp, fp, left, right)
}

/// `(0..n).map(f).collect()`, on rayon when `parallel`.
pub(crate) fn pmap<U: Send>(
    n: usize,
    parallel: bool,
    f: impl Fn(usize) -> U + Sync + Send,
) -> Vec<U> {
    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::prelude::*;
        return (0..n)
            .into_par_iter()
            .with_min_len(1 << 14)
            .map(f)
            .collect();
    }
    let _ = parallel;
    (0..n).map(f).collect()
}

/// `np.nan_to_num(v).astype(np.uint8)` for values in `[0, 255]`.
#[inline]
pub(crate) fn to_u8(v: f64) -> u8 {
    v as u8
}

/// `f32` or `f64` arithmetic, so the transforms run in the aggregate's precision.
pub(crate) trait Real:
    Copy
    + PartialOrd
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + Send
    + Sync
{
    const SINGLE: bool;
    fn nan() -> Self;
    fn is_nan(self) -> bool;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn apply(self, how: How) -> Self;
}

macro_rules! real {
    ($t:ty, $single:expr) => {
        impl Real for $t {
            const SINGLE: bool = $single;
            #[inline]
            fn nan() -> Self {
                <$t>::NAN
            }
            #[inline]
            fn is_nan(self) -> bool {
                <$t>::is_nan(self)
            }
            #[inline]
            fn from_f64(v: f64) -> Self {
                v as $t
            }
            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline]
            fn apply(self, how: How) -> Self {
                match how {
                    How::Linear | How::EqHist => self,
                    How::Log => self.ln_1p(),
                    // datashader computes `d ** (1/3.)`, not cbrt.
                    How::Cbrt => self.powf((1.0f64 / 3.0) as $t),
                }
            }
        }
    };
}

real!(f32, true);
real!(f64, false);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_span_of_cells() {
        // Counts 1..=100 with zeros (empty) in between; empty cells don't count.
        let mut counts = vec![0u32; 200];
        for k in 0..100 {
            counts[2 * k] = k as u32 + 1;
        }
        let span = percentile_span(Cells::U32(&counts), (1.0, 99.0), false).unwrap();
        assert_eq!(span, Some((1.99, 99.01)));
        assert_eq!(
            percentile_span(Cells::U32(&counts), (0.0, 100.0), false).unwrap(),
            Some((1.0, 100.0))
        );
        let floats = [f64::NAN, 3.0, 1.0, f64::NAN, 2.0];
        assert_eq!(
            cell_quantiles(Cells::F64(&floats), &[0.5], false).unwrap(),
            vec![2.0]
        );
        let f32s = [f32::NAN; 4];
        assert_eq!(
            percentile_span(Cells::F32(&f32s), (1.0, 99.0), false),
            Ok(None)
        );
        assert_eq!(
            percentile_span(Cells::U32(&[0, 0]), (1.0, 99.0), false),
            Ok(None)
        );
        let inf = [1.0f64, 2.0, f64::INFINITY];
        assert_eq!(
            percentile_span(Cells::F64(&inf), (0.0, 100.0), false),
            Ok(None)
        );
        assert!(percentile_span(Cells::U32(&counts), (-1.0, 50.0), false).is_err());
    }

    #[test]
    fn linspace_matches_numpy() {
        assert_eq!(linspace(0.0, 1.0, 5), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(linspace(2.0, 2.0, 3), vec![2.0, 2.0, 2.0]);
        assert_eq!(linspace(1.0, 3.0, 1), vec![1.0]);
    }

    #[test]
    fn interp_matches_numpy() {
        let xp = [0.0, 1.0, 2.0];
        let fp = [0.0, 10.0, 30.0];
        assert_eq!(interp(0.5, &xp, &fp, -1.0, None), 5.0);
        assert_eq!(interp(1.5, &xp, &fp, -1.0, None), 20.0);
        assert_eq!(interp(-1.0, &xp, &fp, -1.0, None), -1.0);
        assert_eq!(interp(3.0, &xp, &fp, -1.0, Some(99.0)), 99.0);
        assert_eq!(interp(2.0, &xp, &fp, -1.0, Some(99.0)), 30.0);
        // A flat span returns the last entry.
        assert_eq!(interp(1.0, &[1.0, 1.0, 1.0], &fp, -1.0, None), 30.0);
    }

    #[test]
    fn colors() {
        assert_eq!(parse_color("#ff8000").unwrap(), [255, 128, 0]);
        assert_eq!(parse_color("lightblue").unwrap(), [173, 216, 230]);
        assert!(parse_color("#fff").is_err());
        assert!(parse_color("nope").is_err());
    }
}
