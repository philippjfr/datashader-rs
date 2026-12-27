//! Colour sums of categorical points: the aggregate behind `count_cat` shaded with
//! datashader's default colour mixing, in four planes whatever the number of categories.
//!
//! Datashader colours a pixel of a `count_cat` aggregate with the mean of the category colours
//! weighted by `count_k - baseline`, and sets its alpha from the pixel's total. Both are linear
//! in the counts, so it is enough to accumulate per pixel the total `N` and the sums of the
//! colour channels of its points, `R = sum_k count_k * r_k` and the same for green and blue:
//!
//! ```text
//! rgb = (R - baseline * sum_k r_k) / (N - baseline * ncat)
//! ```
//!
//! which is exact for any baseline that clips no count, that is every baseline at or below the
//! smallest count. That covers datashader's default (the smallest count anywhere, 0 as soon as
//! one pixel lacks a category) and every explicit baseline `<= 0`. A positive explicit baseline
//! clips some weights to 0 and needs the per-category counts.
//!
//! The breakdown of one pixel by category, which the shading no longer needs, is counted on
//! demand from the rows with [`cell_counts`].

use crate::kernels::for_each_pixel;
use crate::shade::{categorical_alpha, pack, pmap, Image, Rgb, ShadeOptions};
use crate::{Canvas, CategoricalGrid, Error, Float, Options};

/// Planes of a [`ColorSumGrid`]: the totals, then the sums of red, green and blue.
pub const COLOR_SUM_PLANES: usize = 4;

/// Per-pixel totals and colour sums: [`COLOR_SUM_PLANES`] planes of `height * width` cells,
/// each row-major with row 0 at the bottom. Plane 0 holds the point counts, planes 1 to 3 the
/// sums of the red, green and blue components (0 to 255) of their categories' colours. A `u32`
/// sum overflows past about 16.8 million points of one pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColorSumGrid {
    pub data: Vec<u32>,
    pub height: usize,
    pub width: usize,
}

impl ColorSumGrid {
    /// `[planes, height, width]`.
    pub fn shape(&self) -> [usize; 3] {
        [COLOR_SUM_PLANES, self.height, self.width]
    }

    /// The point count of each pixel.
    pub fn totals(&self) -> &[u32] {
        self.plane(0)
    }

    /// Plane `k` (0 totals, 1 red, 2 green, 3 blue).
    pub fn plane(&self, k: usize) -> &[u32] {
        let n = self.height * self.width;
        &self.data[k * n..(k + 1) * n]
    }
}

impl CategoricalGrid {
    /// The colour sums of these counts, the aggregate [`color_sum`] builds from the points.
    /// Fails if `colors` has fewer than `ncat` entries.
    pub fn color_sum(&self, colors: &[Rgb]) -> Result<ColorSumGrid, Error> {
        check_colors(colors, self.ncat)?;
        let n = self.height * self.width;
        let mut data = vec![0u32; COLOR_SUM_PLANES * n];
        if self.ncat > 0 {
            for (i, px) in self.data.chunks_exact(self.ncat).enumerate() {
                for (&v, c) in px.iter().zip(colors) {
                    data[i] += v;
                    for k in 0..3 {
                        data[(k + 1) * n + i] += v * c[k] as u32;
                    }
                }
            }
        }
        Ok(ColorSumGrid {
            data,
            height: self.height,
            width: self.width,
        })
    }
}

fn check_colors(colors: &[Rgb], ncat: usize) -> Result<(), Error> {
    if colors.len() < ncat {
        return Err(Error::Invalid(format!(
            "Insufficient colors provided ({}) for the categorical fields available ({ncat})",
            colors.len()
        )));
    }
    Ok(())
}

/// Adds the points of `rows` to `out`, [`COLOR_SUM_PLANES`] planes of `cells` cells.
pub(crate) struct Accumulator<'a> {
    pub out: Vec<u32>,
    cells: usize,
    colors: &'a [Rgb],
    ncat: usize,
}

impl<'a> Accumulator<'a> {
    pub(crate) fn new(cells: usize, colors: &'a [Rgb], ncat: usize) -> Self {
        Self {
            out: vec![0; COLOR_SUM_PLANES * cells],
            cells,
            colors,
            ncat,
        }
    }

    /// Adds one point of category `code` in cell `c`; codes outside `0..ncat` are skipped.
    #[inline(always)]
    pub(crate) fn add(&mut self, c: usize, code: i32) {
        if let Ok(k) = usize::try_from(code) {
            if k < self.ncat {
                let rgb = self.colors[k];
                let n = self.cells;
                self.out[c] += 1;
                self.out[n + c] += rgb[0] as u32;
                self.out[2 * n + c] += rgb[1] as u32;
                self.out[3 * n + c] += rgb[2] as u32;
            }
        }
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn merge(mut self, other: Self) -> Self {
        self.out
            .iter_mut()
            .zip(other.out)
            .for_each(|(a, b)| *a += b);
        self
    }
}

/// Colour sums of the points per pixel: the aggregate of `count_cat` reduced to what its
/// default colour mixing needs (see the module docs), [`COLOR_SUM_PLANES`] words per pixel
/// instead of `ncat`.
///
/// `codes` and `ncat` are as in [`count_cat`](crate::count_cat): codes outside `0..ncat` are
/// skipped. `colors[k]` is the colour of category `k`. Points bin exactly as in `count_cat`.
///
/// Fails if the slices differ in length or `colors` has fewer than `ncat` entries.
pub fn color_sum<T: Float>(
    x: &[T],
    y: &[T],
    codes: &[i32],
    ncat: usize,
    colors: &[Rgb],
    canvas: &Canvas,
    options: &Options,
) -> Result<ColorSumGrid, Error> {
    crate::check_len("y", y.len(), x.len())?;
    crate::check_len("codes", codes.len(), x.len())?;
    check_colors(colors, ncat)?;
    let (ax, ay) = (canvas.x(), canvas.y());
    let cells = canvas.cells();
    let run = |r: std::ops::Range<usize>| {
        let mut acc = Accumulator::new(cells, colors, ncat);
        let codes = &codes[r.clone()];
        for_each_pixel(&x[r.clone()], &y[r], ax, ay, |i, px, py| {
            acc.add(py * ax.n + px, codes[i])
        });
        acc
    };
    #[cfg(feature = "parallel")]
    let acc = if options.parallel {
        use rayon::prelude::*;
        crate::kernels::chunks(x.len(), COLOR_SUM_PLANES * cells)
            .into_par_iter()
            .map(run)
            .reduce_with(Accumulator::merge)
            .unwrap_or_else(|| Accumulator::new(cells, colors, ncat))
    } else {
        run(0..x.len())
    };
    #[cfg(not(feature = "parallel"))]
    let acc = {
        let _ = options;
        run(0..x.len())
    };
    Ok(ColorSumGrid {
        data: acc.out,
        height: canvas.height(),
        width: canvas.width(),
    })
}

/// The per-category counts of the one pixel `(col, row)` (row 0 at the bottom), counted from
/// the points as [`count_cat`](crate::count_cat) bins them: the breakdown that a
/// [`ColorSumGrid`] does not keep, for a hover. A scan over every point.
///
/// Fails if the slices differ in length or the pixel is outside the canvas.
pub fn cell_counts<T: Float>(
    x: &[T],
    y: &[T],
    codes: &[i32],
    ncat: usize,
    canvas: &Canvas,
    col: usize,
    row: usize,
) -> Result<Vec<u32>, Error> {
    crate::check_len("y", y.len(), x.len())?;
    crate::check_len("codes", codes.len(), x.len())?;
    if col >= canvas.width() || row >= canvas.height() {
        return Err(Error::Invalid(format!(
            "cell ({col}, {row}) is outside the {}x{} canvas",
            canvas.width(),
            canvas.height()
        )));
    }
    let mut counts = vec![0u32; ncat];
    for_each_pixel(x, y, canvas.x(), canvas.y(), |i, px, py| {
        if px == col && py == row {
            if let Ok(k) = usize::try_from(codes[i]) {
                if k < ncat {
                    counts[k] += 1;
                }
            }
        }
    });
    Ok(counts)
}

/// Why a [`ColorSumGrid`] cannot be shaded with some `color_baseline` and needs the
/// per-category counts instead; `None` when it can. See the module docs.
pub fn needs_counts(
    totals: &[u32],
    ncat: usize,
    color_baseline: Option<f64>,
) -> Option<&'static str> {
    match color_baseline {
        Some(b) if b > 0.0 => Some("a positive color_baseline clips counts"),
        Some(_) => None,
        // The default baseline is the smallest count of any pixel and category: 0 when some
        // pixel holds fewer points than there are categories, unknown otherwise.
        None if ncat <= 1 || totals.iter().any(|&t| (t as usize) < ncat) => None,
        None => {
            Some("every pixel may hold every category, so the default color_baseline is unknown")
        }
    }
}

/// Shades colour sums like [`shade_categorical`](crate::shade::shade_categorical) shades the
/// per-category counts they came from, to the same pixels.
///
/// `sums` is a [`ColorSumGrid`]'s data, `ncat` and `colors` those it was built with. Fails
/// where [`needs_counts`] says the counts are needed.
pub fn shade_color_sum(
    sums: &[u32],
    height: usize,
    width: usize,
    ncat: usize,
    colors: &[Rgb],
    color_baseline: Option<f64>,
    opts: &ShadeOptions,
) -> Result<Image, Error> {
    let n = height * width;
    crate::check_len("sums", sums.len(), COLOR_SUM_PLANES * n)?;
    opts.validate()?;
    if ncat == 0 {
        return Ok(Image {
            data: vec![0; n],
            height,
            width,
        });
    }
    check_colors(colors, ncat)?;
    let colors = &colors[..ncat];
    let totals = &sums[..n];
    if let Some(why) = needs_counts(totals, ncat, color_baseline) {
        return Err(Error::Invalid(format!(
            "colour sums cannot be shaded here: {why}"
        )));
    }
    let baseline = match color_baseline {
        Some(b) => b,
        // ncat == 1: the smallest total; otherwise needs_counts found a pixel without a category.
        None if ncat == 1 => totals.iter().copied().min().unwrap_or(0) as f64,
        None => 0.0,
    };
    // shade_categorical sums count * colour in f32, exact below 2**24 like these u32 sums.
    let mut key = [0f32; 3];
    for c in colors {
        for k in 0..3 {
            key[k] += c[k] as f32;
        }
    }
    let fallback: [u8; 3] = std::array::from_fn(|k| (key[k] / ncat as f32) as u8);
    let b = baseline as f32;
    let total_w = |t: u32| (t as f64 - baseline * ncat as f64) as f32;
    let rgb = pmap(n, opts.parallel, |i| {
        let w = if baseline == 0.0 {
            totals[i] as f32
        } else {
            total_w(totals[i])
        };
        if w == 0.0 {
            return fallback;
        }
        std::array::from_fn(|k| {
            let s = sums[(k + 1) * n + i] as f32;
            let s = if baseline == 0.0 { s } else { s - b * key[k] };
            (s / w) as u8
        })
    });
    let totals64: Vec<u64> = totals.iter().map(|&t| t as u64).collect();
    let alpha = categorical_alpha(&totals64, opts);
    let data = rgb
        .iter()
        .zip(&alpha)
        .map(|(c, &a)| pack(c[0], c[1], c[2], a))
        .collect();
    Ok(Image {
        data,
        height,
        width,
    })
}
