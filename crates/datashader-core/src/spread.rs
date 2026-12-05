//! Spreading: datashader's `tf.spread` and `tf.dynspread`.
//!
//! Like datashader, every non-empty source pixel is scattered onto the pixels its mask covers,
//! visiting sources in row-major order, which the order-dependent image operators rely on.
//! With `parallel` the output is split into bands of rows computed independently (see
//! `scatter`), which gives the same result.

use std::str::FromStr;

use crate::Error;

/// Upper bound on the spread radius, which keeps the mask and the per-pixel loops bounded.
pub const MAX_SPREAD_PX: usize = 64;

/// A square stencil with odd side length; `true` cells receive the centre pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpreadMask {
    size: usize,
    cells: Vec<bool>,
    /// Per mask row, the half-open column ranges of `true` cells.
    runs: Vec<Vec<(usize, usize)>>,
}

impl SpreadMask {
    fn build(size: usize, cells: Vec<bool>) -> Self {
        let runs = cells
            .chunks(size)
            .map(|row| {
                let mut runs = Vec::new();
                let mut j = 0;
                while j < size {
                    if row[j] {
                        let a = j;
                        while j < size && row[j] {
                            j += 1;
                        }
                        runs.push((a, j));
                    }
                    j += 1;
                }
                runs
            })
            .collect();
        Self { size, cells, runs }
    }

    /// Datashader's circle: cells with `sqrt(dx^2 + dy^2) <= px + 0.5`.
    pub fn circle(px: usize) -> Result<Self, Error> {
        check_px(px)?;
        let w = 2 * px + 1;
        let r = px as f64 + 0.5;
        let cells = (0..w * w)
            .map(|k| {
                let dy = (k / w) as f64 - px as f64;
                let dx = (k % w) as f64 - px as f64;
                (dx * dx + dy * dy).sqrt() <= r
            })
            .collect();
        Ok(Self::build(w, cells))
    }

    /// All `(2 px + 1)^2` cells.
    pub fn square(px: usize) -> Result<Self, Error> {
        check_px(px)?;
        let w = 2 * px + 1;
        Ok(Self::build(w, vec![true; w * w]))
    }

    /// A custom row-major `size * size` mask; `size` must be odd.
    pub fn new(size: usize, cells: Vec<bool>) -> Result<Self, Error> {
        if size.is_multiple_of(2) || cells.len() != size * size || size / 2 > MAX_SPREAD_PX {
            return Err(Error::Invalid(
                "mask must be a square 2 dimensional array with odd dimensions".into(),
            ));
        }
        Ok(Self::build(size, cells))
    }

    /// `shape` is `"circle"` or `"square"`.
    pub fn from_shape(shape: &str, px: usize) -> Result<Self, Error> {
        match shape {
            "circle" => Self::circle(px),
            "square" => Self::square(px),
            _ => Err(Error::Invalid(format!(
                "unknown shape {shape:?}, expected circle or square"
            ))),
        }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// The radius, `size / 2`.
    pub fn px(&self) -> usize {
        self.size / 2
    }
}

fn check_px(px: usize) -> Result<(), Error> {
    if px > MAX_SPREAD_PX {
        return Err(Error::Invalid(format!(
            "px must be at most {MAX_SPREAD_PX}"
        )));
    }
    Ok(())
}

/// Compositing operators for images (`datashader.composite`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImageOp {
    #[default]
    Over,
    Add,
    Saturate,
    Source,
}

impl FromStr for ImageOp {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Error> {
        match s {
            "over" => Ok(Self::Over),
            "add" => Ok(Self::Add),
            "saturate" => Ok(Self::Saturate),
            "source" => Ok(Self::Source),
            _ => Err(Error::Invalid(format!(
                "Operator {s:?} not one of the supported image operators: over, add, saturate, source"
            ))),
        }
    }
}

/// Compositing operators for aggregates (`datashader.composite`'s `*_arr`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ArrayOp {
    #[default]
    Add,
    Max,
    Min,
    Source,
}

impl FromStr for ArrayOp {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Error> {
        match s {
            "add" => Ok(Self::Add),
            "max" => Ok(Self::Max),
            "min" => Ok(Self::Min),
            "source" => Ok(Self::Source),
            _ => Err(Error::Invalid(format!(
                "Operator {s:?} not one of the supported array operators: add, max, min, source"
            ))),
        }
    }
}

#[inline]
fn extract(x: u32) -> [f64; 4] {
    std::array::from_fn(|k| ((x >> (8 * k)) & 255) as f64 / 255.0)
}

#[inline]
fn combine(r: f64, g: f64, b: f64, a: f64) -> u32 {
    let q = |v: f64| ((v * 255.0) as u32).min(255);
    q(a) << 24 | q(b) << 16 | q(g) << 8 | q(r)
}

/// `datashader.composite.over`.
#[inline]
pub(crate) fn over(src: u32, dst: u32) -> u32 {
    let [sr, sg, sb, sa] = extract(src);
    let [dr, dg, db, da] = extract(dst);
    let factor = 1.0 - sa;
    let a = sa + da * factor;
    if a == 0.0 {
        return 0;
    }
    combine(
        (sr * sa + dr * da * factor) / a,
        (sg * sa + dg * da * factor) / a,
        (sb * sa + db * da * factor) / a,
        a,
    )
}

impl ImageOp {
    #[inline]
    pub fn apply(self, src: u32, dst: u32) -> u32 {
        match self {
            Self::Source => {
                if src & 0xff00_0000 != 0 {
                    src
                } else {
                    dst
                }
            }
            Self::Over => over(src, dst),
            Self::Add | Self::Saturate => {
                let [sr, sg, sb, sa] = extract(src);
                let [dr, dg, db, da] = extract(dst);
                let a = (sa + da).min(1.0);
                if a == 0.0 {
                    return 0;
                }
                let f = if self == Self::Add {
                    sa
                } else {
                    sa.min(1.0 - da)
                };
                // add multiplies the source colour by its alpha; saturate by the factor.
                combine(
                    (sr * f + dr * da) / a,
                    (sg * f + dg * da) / a,
                    (sb * f + db * da) / a,
                    a,
                )
            }
        }
    }
}

/// A cell type [`spread`] works on: `u32` counts (0 empty) or floats (NaN empty).
pub trait SpreadValue: Copy + Send + Sync + PartialOrd + 'static {
    fn is_empty(self) -> bool;
    fn empty() -> Self;
    fn add(self, other: Self) -> Self;
    /// Truthiness for the `source` operator.
    fn truthy(self) -> bool;
}

impl SpreadValue for u32 {
    #[inline]
    fn is_empty(self) -> bool {
        self == 0
    }
    #[inline]
    fn empty() -> Self {
        0
    }
    #[inline]
    fn add(self, other: Self) -> Self {
        self.wrapping_add(other)
    }
    #[inline]
    fn truthy(self) -> bool {
        self != 0
    }
}

macro_rules! spread_float {
    ($t:ty) => {
        impl SpreadValue for $t {
            #[inline]
            fn is_empty(self) -> bool {
                self.is_nan()
            }
            #[inline]
            fn empty() -> Self {
                <$t>::NAN
            }
            #[inline]
            fn add(self, other: Self) -> Self {
                self + other
            }
            #[inline]
            fn truthy(self) -> bool {
                self != 0.0
            }
        }
    };
}

spread_float!(f32);
spread_float!(f64);

impl ArrayOp {
    #[inline]
    fn apply<T: SpreadValue>(self, src: T, dst: T) -> T {
        match self {
            Self::Add => src.add(dst),
            // Python's max([src, dst]) keeps the first of equal or unordered values.
            Self::Max => {
                if dst > src {
                    dst
                } else {
                    src
                }
            }
            Self::Min => {
                if dst < src {
                    dst
                } else {
                    src
                }
            }
            Self::Source => {
                if src.truthy() {
                    src
                } else {
                    dst
                }
            }
        }
    }
}

/// Rows per band of output when spreading in parallel.
#[cfg(feature = "parallel")]
const BAND_ROWS: usize = 16;

/// Scatters every non-empty source onto the cells its mask covers, in datashader's row-major
/// source order, with `out` split into bands of output rows. Each band replays the sources
/// that can reach it (its rows plus `px` above and below) and keeps only its own writes, so
/// every output cell sees the same sources in the same order as one serial pass, while empty
/// sources cost one test each. `cell` is the number of values per pixel (`layers`);
/// `combine(source_pixel, run)` composites one source pixel into a run of output pixels
/// (`cell` values each) along one row.
#[allow(clippy::too_many_arguments)]
fn scatter<T: Copy + Send>(
    out: &mut [T],
    height: usize,
    width: usize,
    cell: usize,
    mask: &SpreadMask,
    parallel: bool,
    nonempty: impl Fn(usize) -> bool + Sync,
    combine: impl Fn(usize, &mut [T]) + Sync,
) {
    if width == 0 || height == 0 {
        return;
    }
    let (w, px) = (mask.size, mask.px());
    let band = |y0: usize, rows: &mut [T]| {
        let y1 = y0 + rows.len() / (width * cell);
        for sy in y0.saturating_sub(px)..(y1 + px).min(height) {
            // Mask row i writes output row sy + i - px.
            let i0 = (y0 + px).saturating_sub(sy);
            let i1 = (y1 + px - sy).min(w);
            for sx in 0..width {
                let s = sy * width + sx;
                if !nonempty(s) {
                    continue;
                }
                // Mask column j writes output column sx + j - px, kept inside [0, width).
                let j0 = px.saturating_sub(sx);
                let j1 = (width + px - sx).min(w);
                for (i, runs) in mask.runs.iter().enumerate().take(i1).skip(i0) {
                    let row = (sy + i - px - y0) * width;
                    for &(a, b) in runs {
                        let (a, b) = (a.max(j0), b.min(j1));
                        if a < b {
                            let o0 = (row + sx + a - px) * cell;
                            let o1 = (row + sx + b - px) * cell;
                            combine(s, &mut rows[o0..o1]);
                        }
                    }
                }
            }
        }
    };
    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::prelude::*;
        out.par_chunks_mut(BAND_ROWS * width * cell)
            .enumerate()
            .for_each(|(b, rows)| band(b * BAND_ROWS, rows));
        return;
    }
    let _ = parallel;
    band(0, out);
}

/// Spreads a packed RGBA image (see [`crate::shade::Image`]) like `tf.spread` on an `Image`:
/// transparent sources are skipped, the others composited with `op` onto a transparent image.
pub fn spread_image(
    image: &[u32],
    height: usize,
    width: usize,
    mask: &SpreadMask,
    op: ImageOp,
    parallel: bool,
) -> Result<Vec<u32>, Error> {
    crate::check_len("image", image.len(), height * width)?;
    let mut out = vec![0u32; image.len()];
    scatter(
        &mut out,
        height,
        width,
        1,
        mask,
        parallel,
        |s| image[s] >> 24 != 0,
        |s, run| {
            let el = image[s];
            for o in run {
                *o = if *o == 0 { el } else { op.apply(el, *o) };
            }
        },
    );
    Ok(out)
}

/// An empty destination takes the source, otherwise they combine.
#[inline(always)]
fn merge<T: SpreadValue>(el: T, o: T, f: impl Fn(T, T) -> T) -> T {
    if o.is_empty() {
        el
    } else {
        f(el, o)
    }
}

/// Spreads an aggregate like `tf.spread` on a non-`Image` array: empty sources are skipped,
/// empty destinations take the source, others combine with `op`. `layers` is 1 for a 2D
/// aggregate or `ncat` for a categorical one (`height * width * ncat`, each category spread
/// separately).
pub fn spread<T: SpreadValue>(
    data: &[T],
    height: usize,
    width: usize,
    layers: usize,
    mask: &SpreadMask,
    op: ArrayOp,
    parallel: bool,
) -> Result<Vec<T>, Error> {
    let layers = layers.max(1);
    crate::check_len("agg", data.len(), height * width * layers)?;
    let mut out = vec![T::empty(); data.len()];
    scatter(
        &mut out,
        height,
        width,
        layers,
        mask,
        parallel,
        |s| {
            data[s * layers..(s + 1) * layers]
                .iter()
                .any(|v| !v.is_empty())
        },
        |s, run| {
            let src = &data[s * layers..(s + 1) * layers];
            if layers == 1 {
                let el = src[0];
                match op {
                    ArrayOp::Add => run.iter_mut().for_each(|o| *o = merge(el, *o, T::add)),
                    _ => run
                        .iter_mut()
                        .for_each(|o| *o = merge(el, *o, |a, b| op.apply(a, b))),
                }
                return;
            }
            for px in run.chunks_exact_mut(layers) {
                for (o, &el) in px.iter_mut().zip(src) {
                    if !el.is_empty() {
                        *o = merge(el, *o, |a, b| op.apply(a, b));
                    }
                }
            }
        },
    );
    Ok(out)
}

/// Datashader's density heuristic (`_array_density` / `_rgb_density`): the fraction of
/// non-empty pixels with another non-empty pixel within the square of half-width `r`, or
/// infinity when no pixel is non-empty.
pub fn density(nonempty: &[bool], height: usize, width: usize, r: usize, parallel: bool) -> f64 {
    let row = |y: usize| -> (u64, u64) {
        let (mut cnt, mut has) = (0u64, 0u64);
        for x in 0..width {
            if !nonempty[y * width + x] {
                continue;
            }
            cnt += 1;
            let mut neighbors = 0;
            'outer: for i in y.saturating_sub(r)..(y + r + 1).min(height) {
                for j in x.saturating_sub(r)..(x + r + 1).min(width) {
                    if nonempty[i * width + j] {
                        neighbors += 1;
                        if neighbors > 1 {
                            break 'outer;
                        }
                    }
                }
            }
            if neighbors > 1 {
                has += 1;
            }
        }
        (cnt, has)
    };
    let sum = |a: (u64, u64), b: (u64, u64)| (a.0 + b.0, a.1 + b.1);
    #[cfg(feature = "parallel")]
    let (cnt, has) = if parallel {
        use rayon::prelude::*;
        (0..height).into_par_iter().map(row).reduce(|| (0, 0), sum)
    } else {
        (0..height).map(row).fold((0, 0), sum)
    };
    #[cfg(not(feature = "parallel"))]
    let (cnt, has) = {
        let _ = parallel;
        (0..height).map(row).fold((0, 0), sum)
    };
    if cnt == 0 {
        f64::INFINITY
    } else {
        has as f64 / cnt as f64
    }
}

/// The radius `tf.dynspread` picks: the largest `px` in `0..=max_px` whose density at radius
/// `2 * px` is at most `threshold`.
pub fn dynspread_px(
    nonempty: &[bool],
    height: usize,
    width: usize,
    threshold: f64,
    max_px: usize,
    parallel: bool,
) -> Result<usize, Error> {
    crate::check_len("mask", nonempty.len(), height * width)?;
    if !(0.0..=1.0).contains(&threshold) {
        return Err(Error::Invalid("threshold must be in [0, 1]".into()));
    }
    check_px(max_px)?;
    for px in 1..=max_px {
        if density(nonempty, height, width, 2 * px, parallel) > threshold {
            return Ok(px - 1);
        }
    }
    Ok(max_px)
}

/// Non-empty pixels of an image: alpha above 0.
pub fn image_nonempty(image: &[u32]) -> Vec<bool> {
    image.iter().map(|&p| p >> 24 != 0).collect()
}

/// Non-empty cells of an aggregate with `layers` interleaved categories: any layer non-empty.
pub fn agg_nonempty<T: SpreadValue>(data: &[T], layers: usize) -> Vec<bool> {
    data.chunks_exact(layers.max(1))
        .map(|c| c.iter().any(|v| !v.is_empty()))
        .collect()
}

/// `tf.dynspread` on an image; returns the image and the radius used.
#[allow(clippy::too_many_arguments)]
pub fn dynspread_image(
    image: &[u32],
    height: usize,
    width: usize,
    threshold: f64,
    max_px: usize,
    shape: &str,
    op: ImageOp,
    parallel: bool,
) -> Result<(Vec<u32>, usize), Error> {
    crate::check_len("image", image.len(), height * width)?;
    let px = dynspread_px(
        &image_nonempty(image),
        height,
        width,
        threshold,
        max_px,
        parallel,
    )?;
    if px == 0 {
        return Ok((image.to_vec(), 0));
    }
    let mask = SpreadMask::from_shape(shape, px)?;
    Ok((spread_image(image, height, width, &mask, op, parallel)?, px))
}

/// `tf.dynspread` on an aggregate; returns the spread aggregate and the radius used.
#[allow(clippy::too_many_arguments)]
pub fn dynspread<T: SpreadValue>(
    data: &[T],
    height: usize,
    width: usize,
    layers: usize,
    threshold: f64,
    max_px: usize,
    shape: &str,
    op: ArrayOp,
    parallel: bool,
) -> Result<(Vec<T>, usize), Error> {
    crate::check_len("agg", data.len(), height * width * layers.max(1))?;
    let px = dynspread_px(
        &agg_nonempty(data, layers),
        height,
        width,
        threshold,
        max_px,
        parallel,
    )?;
    if px == 0 {
        return Ok((data.to_vec(), 0));
    }
    let mask = SpreadMask::from_shape(shape, px)?;
    Ok((
        spread(data, height, width, layers, &mask, op, parallel)?,
        px,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circle_mask() {
        let m = SpreadMask::circle(2).unwrap();
        let s: String = m.cells.iter().map(|&c| if c { '#' } else { '.' }).collect();
        assert_eq!(s, ".###.###############.###.");
    }

    #[test]
    fn spread_counts_add() {
        let data = [0u32, 0, 0, 0, 2, 0, 0, 0, 1];
        let m = SpreadMask::square(1).unwrap();
        let out = spread(&data, 3, 3, 1, &m, ArrayOp::Add, false).unwrap();
        assert_eq!(out, vec![2, 2, 2, 2, 3, 3, 2, 3, 3]);
    }
}
