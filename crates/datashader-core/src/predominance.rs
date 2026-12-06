//! Shading a [`count_cat`](crate::count_cat) aggregate in OKLab so that lightness, hue and
//! chroma each carry one quantity:
//!
//! - lightness: the pixel's total count, normalised with `how` like the alpha of
//!   [`shade_categorical`](crate::shade::shade_categorical) and mapped onto `lightness`,
//! - [`shade_predominance`]: hue from the colour of the dominant category, chroma from its
//!   purity rescaled from `[1/ncat, 1]` to `[0, 1]`, so mixed pixels fade to grey (a
//!   value-suppressing palette, as in predominance maps),
//! - [`shade_entropy`]: hue and chroma from a colormap sampled at the pixel's entropy.
//!
//! The colour is built in OKLCH from the target lightness, the hue of the source colour and
//! the target chroma. Where that colour is outside sRGB the chroma is reduced (by bisection,
//! keeping lightness and hue) until it fits. Every backend (WGSL, JS) follows the same steps;
//! they run in f32 there, so a channel can differ by one.

use crate::mixing::{Mixing, SummaryKind, ENTROPY_SCALE};
use crate::shade::{pack, pmap, scaled_totals, Image, Rgb, ShadeOptions};
use crate::Error;

/// Default OKLab lightness of the sparsest and densest non-empty pixels.
pub const DEFAULT_LIGHTNESS: (f64, f64) = (0.35, 0.9);

/// Bisection steps when the chroma is reduced into the sRGB gamut; the chroma is then within
/// `C / 2**GAMUT_STEPS` of the boundary, well below one 8-bit step.
pub const GAMUT_STEPS: u32 = 16;

/// Slack of the gamut test on linear RGB, so that greys (whose matrix rows sum to 1 only up
/// to rounding) count as inside.
pub const GAMUT_EPS: f64 = 1e-5;

/// An OKLab colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Oklab {
    pub l: f64,
    pub a: f64,
    pub b: f64,
}

/// sRGB transfer function, 0..1 encoded to linear.
#[inline]
pub fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Inverse sRGB transfer function, linear to 0..1 encoded.
#[inline]
pub fn linear_to_srgb(c: f64) -> f64 {
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// OKLab of an 8-bit sRGB colour (Björn Ottosson's matrices).
pub fn rgb_to_oklab(rgb: Rgb) -> Oklab {
    let [r, g, b] = rgb.map(|c| srgb_to_linear(c as f64 / 255.0));
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
    Oklab {
        l: 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        a: 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        b: 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    }
}

/// Linear sRGB of an OKLab colour, not clipped to the gamut.
pub fn oklab_to_linear(c: Oklab) -> [f64; 3] {
    let l = c.l + 0.3963377774 * c.a + 0.2158037573 * c.b;
    let m = c.l - 0.1055613458 * c.a - 0.0638541728 * c.b;
    let s = c.l - 0.0894841775 * c.a - 1.2914855480 * c.b;
    let (l, m, s) = (l * l * l, m * m * m, s * s * s);
    [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ]
}

fn in_gamut(rgb: [f64; 3]) -> bool {
    rgb.iter()
        .all(|&c| (-GAMUT_EPS..=1.0 + GAMUT_EPS).contains(&c))
}

/// A hue and chroma: the unit direction `(cos h, sin h)` in the a-b plane and the chroma.
/// Greys have chroma 0 and direction `(0, 0)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HueChroma {
    pub cos: f64,
    pub sin: f64,
    pub chroma: f64,
}

impl HueChroma {
    pub fn of(c: Oklab) -> Self {
        let chroma = c.a.hypot(c.b);
        if chroma > 0.0 {
            Self {
                cos: c.a / chroma,
                sin: c.b / chroma,
                chroma,
            }
        } else {
            Self {
                cos: 0.0,
                sin: 0.0,
                chroma: 0.0,
            }
        }
    }
}

/// The 8-bit sRGB colour with OKLab lightness `l`, the hue of `hc` and chroma `chroma`, the
/// chroma reduced by [`GAMUT_STEPS`] bisection steps when it is outside sRGB.
pub fn oklch_to_rgb(l: f64, hc: HueChroma, chroma: f64) -> Rgb {
    let at = |c: f64| {
        oklab_to_linear(Oklab {
            l,
            a: c * hc.cos,
            b: c * hc.sin,
        })
    };
    let mut rgb = at(chroma);
    if !in_gamut(rgb) {
        let (mut lo, mut hi) = (0.0, chroma);
        for _ in 0..GAMUT_STEPS {
            let mid = 0.5 * (lo + hi);
            if in_gamut(at(mid)) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        rgb = at(lo);
    }
    rgb.map(|c| (linear_to_srgb(c.clamp(0.0, 1.0)) * 255.0 + 0.5).floor() as u8)
}

/// The purity of `counts` rescaled from `[1/ncat, 1]` onto `[0, 1]`, and the dominant
/// category (the first one with the largest count). `counts` must not all be 0.
#[inline]
pub fn dominance(counts: &[u32]) -> (usize, f64) {
    let ncat = counts.len();
    let (mut k, mut max, mut total) = (0, 0u32, 0u64);
    for (j, &c) in counts.iter().enumerate() {
        if c > max {
            max = c;
            k = j;
        }
        total += u64::from(c);
    }
    if ncat < 2 {
        return (k, 1.0);
    }
    let p = f64::from(max) / total as f64;
    let floor = 1.0 / ncat as f64;
    (k, ((p - floor) / (1.0 - floor)).clamp(0.0, 1.0))
}

fn check_lightness(lightness: (f64, f64)) -> Result<(), Error> {
    let ok = |v: f64| (0.0..=1.0).contains(&v);
    if !(ok(lightness.0) && ok(lightness.1)) {
        return Err(Error::Invalid("lightness must be between 0 and 1".into()));
    }
    Ok(())
}

/// Shades per-pixel category counts with `f(pixel counts) -> (hue and chroma, chroma
/// scale)`, lightness from the normalised totals and alpha `opts.alpha`.
fn shade_lightness(
    counts: &[u32],
    height: usize,
    width: usize,
    ncat: usize,
    lightness: (f64, f64),
    opts: &ShadeOptions,
    color: impl Fn(&[u32]) -> (HueChroma, f64) + Sync + Send,
) -> Result<Image, Error> {
    crate::check_len("agg", counts.len(), height * width * ncat)?;
    let n = height * width;
    if ncat == 0 {
        opts.validate()?;
        check_lightness(lightness)?;
        return Ok(Image {
            data: vec![0; n],
            height,
            width,
        });
    }
    let totals: Vec<u64> = pmap(n, opts.parallel, |i| {
        counts[i * ncat..(i + 1) * ncat]
            .iter()
            .map(|&c| u64::from(c))
            .sum()
    });
    shade_totals(&totals, height, width, lightness, opts, |i| {
        color(&counts[i * ncat..(i + 1) * ncat])
    })
}

/// [`shade_lightness`] from the per-pixel totals, with `color(pixel index)`.
fn shade_totals(
    totals: &[u64],
    height: usize,
    width: usize,
    lightness: (f64, f64),
    opts: &ShadeOptions,
    color: impl Fn(usize) -> (HueChroma, f64) + Sync + Send,
) -> Result<Image, Error> {
    opts.validate()?;
    check_lightness(lightness)?;
    let n = height * width;
    let blank = || Image {
        data: vec![0; n],
        height,
        width,
    };
    let Some((scaled, (lo, hi))) = scaled_totals(totals, opts) else {
        return Ok(blank());
    };
    let alpha = opts.alpha as u8;
    let data = pmap(n, opts.parallel, |i| {
        if totals[i] == 0 {
            return 0;
        }
        // A flat span maps onto the top, as np.interp does.
        let t = if hi > lo {
            ((scaled[i] - lo) / (hi - lo)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let l = lightness.0 + (lightness.1 - lightness.0) * t;
        let (hc, scale) = color(i);
        let [r, g, b] = oklch_to_rgb(l, hc, hc.chroma * scale);
        pack(r, g, b, alpha)
    });
    Ok(Image {
        data,
        height,
        width,
    })
}

/// Predominance shading of per-category counts (`height * width * ncat`, as
/// [`crate::CategoricalGrid`]).
///
/// Per non-empty pixel: OKLab lightness `lightness.0 + (lightness.1 - lightness.0) * t`,
/// with `t` the total count normalised by `opts.how` (and `opts.span`) as in
/// [`shade_categorical`](crate::shade::shade_categorical); the hue of the dominant
/// category's colour; and that colour's chroma times the purity rescaled from
/// `[1/ncat, 1]` to `[0, 1]`. Alpha is `opts.alpha`; empty pixels are transparent.
/// `opts.min_alpha` is not used.
pub fn shade_predominance(
    counts: &[u32],
    height: usize,
    width: usize,
    ncat: usize,
    colors: &[Rgb],
    lightness: (f64, f64),
    opts: &ShadeOptions,
) -> Result<Image, Error> {
    if colors.len() < ncat {
        return Err(Error::Invalid(format!(
            "Insufficient colors provided ({}) for the categorical fields available ({ncat})",
            colors.len()
        )));
    }
    let hues: Vec<HueChroma> = colors[..ncat]
        .iter()
        .map(|&c| HueChroma::of(rgb_to_oklab(c)))
        .collect();
    shade_lightness(counts, height, width, ncat, lightness, opts, |px| {
        let (k, s) = dominance(px);
        (hues[k], s)
    })
}

/// The colour of a ramp of `stops` at `t` in `[0, 1]`, interpolated linearly in 8-bit sRGB
/// like datashader's colormaps, before rounding.
pub fn ramp_at(stops: &[Rgb], t: f64) -> [f64; 3] {
    if stops.len() == 1 {
        return stops[0].map(f64::from);
    }
    let pos = t.clamp(0.0, 1.0) * (stops.len() - 1) as f64;
    let k = (pos.floor() as usize).min(stops.len() - 2);
    let w = pos - k as f64;
    std::array::from_fn(|c| {
        let (a, b) = (f64::from(stops[k][c]), f64::from(stops[k + 1][c]));
        a + (b - a) * w
    })
}

/// Entropy shading of per-category counts: as [`shade_predominance`], but the hue and
/// chroma come from `stops` (a colormap) sampled at the pixel's normalised entropy
/// ([`Mixing::Entropy`]), rounded to 8 bits first.
pub fn shade_entropy(
    counts: &[u32],
    height: usize,
    width: usize,
    ncat: usize,
    stops: &[Rgb],
    lightness: (f64, f64),
    opts: &ShadeOptions,
) -> Result<Image, Error> {
    if stops.is_empty() {
        return Err(Error::Invalid("cmap needs at least one colour".into()));
    }
    shade_lightness(counts, height, width, ncat, lightness, opts, |px| {
        let e = Mixing::Entropy.cell(px);
        let c = ramp_at(stops, e).map(|v| (v + 0.5).floor() as u8);
        (HueChroma::of(rgb_to_oklab(c)), 1.0)
    })
}

fn check_summary(
    summary: &[u32],
    height: usize,
    width: usize,
    ncat: usize,
    kind: SummaryKind,
) -> Result<(), Error> {
    crate::check_len("summary", summary.len(), kind.planes() * height * width)?;
    if ncat == 0 || ncat > crate::mixing::SUMMARY_MAX_CATEGORIES {
        return Err(Error::Invalid(format!(
            "a summary needs ncat in 1..=256, got {ncat}"
        )));
    }
    Ok(())
}

/// [`shade_predominance`] of the [`SummaryKind::Predominance`] summary of the counts
/// instead of the counts, with the same result.
pub fn shade_summary_predominance(
    summary: &[u32],
    height: usize,
    width: usize,
    ncat: usize,
    colors: &[Rgb],
    lightness: (f64, f64),
    opts: &ShadeOptions,
) -> Result<Image, Error> {
    check_summary(summary, height, width, ncat, SummaryKind::Predominance)?;
    if colors.len() < ncat {
        return Err(Error::Invalid(format!(
            "Insufficient colors provided ({}) for the categorical fields available ({ncat})",
            colors.len()
        )));
    }
    let hues: Vec<HueChroma> = colors[..ncat]
        .iter()
        .map(|&c| HueChroma::of(rgb_to_oklab(c)))
        .collect();
    let n = height * width;
    let totals: Vec<u64> = summary[..n].iter().map(|&t| u64::from(t)).collect();
    let (others, dominant) = (&summary[n..2 * n], &summary[2 * n..]);
    shade_totals(&totals, height, width, lightness, opts, |i| {
        let k = (dominant[i] as usize).min(ncat - 1);
        if ncat < 2 {
            return (hues[k], 1.0);
        }
        let total = f64::from(summary[i]);
        let p = (total - f64::from(others[i])) / total;
        let floor = 1.0 / ncat as f64;
        (hues[k], ((p - floor) / (1.0 - floor)).clamp(0.0, 1.0))
    })
}

/// [`shade_entropy`] of the [`SummaryKind::Entropy`] summary of the counts, whose entropy is
/// quantized to 12 bits; the colour it picks on the ramp then moves a channel by up to three.
pub fn shade_summary_entropy(
    summary: &[u32],
    height: usize,
    width: usize,
    ncat: usize,
    stops: &[Rgb],
    lightness: (f64, f64),
    opts: &ShadeOptions,
) -> Result<Image, Error> {
    check_summary(summary, height, width, ncat, SummaryKind::Entropy)?;
    if stops.is_empty() {
        return Err(Error::Invalid("cmap needs at least one colour".into()));
    }
    let n = height * width;
    let totals: Vec<u64> = summary[..n].iter().map(|&t| u64::from(t)).collect();
    let entropy = &summary[n..];
    shade_totals(&totals, height, width, lightness, opts, |i| {
        let e = f64::from(entropy[i].min(ENTROPY_SCALE)) / f64::from(ENTROPY_SCALE);
        let c = ramp_at(stops, e).map(|v| (v + 0.5).floor() as u8);
        (HueChroma::of(rgb_to_oklab(c)), 1.0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shade::How;

    fn unpack(p: u32) -> [u8; 4] {
        p.to_le_bytes()
    }

    #[test]
    fn oklab_round_trips_and_matches_reference_values() {
        let w = rgb_to_oklab([255, 255, 255]);
        assert!((w.l - 1.0).abs() < 1e-6 && w.a.abs() < 1e-6 && w.b.abs() < 1e-6);
        // Ottosson's published value for sRGB red.
        let r = rgb_to_oklab([255, 0, 0]);
        assert!((r.l - 0.627955).abs() < 1e-4, "{r:?}");
        assert!((r.a - 0.224863).abs() < 1e-4 && (r.b - 0.125846).abs() < 1e-4);
        for c in [
            [255, 0, 0],
            [0, 255, 255],
            [12, 200, 90],
            [0, 0, 0],
            [128, 128, 128],
        ] {
            let lab = rgb_to_oklab(c);
            let hc = HueChroma::of(lab);
            assert_eq!(oklch_to_rgb(lab.l, hc, hc.chroma), c);
        }
    }

    #[test]
    fn out_of_gamut_chroma_is_reduced_keeping_hue() {
        let red = HueChroma::of(rgb_to_oklab([255, 0, 0]));
        // Red's chroma does not fit at lightness 0.9: the result is a lighter, paler red.
        let [r, g, b] = oklch_to_rgb(0.9, red, red.chroma);
        assert!(r > g && r > b && g > 100, "{r} {g} {b}");
        let back = rgb_to_oklab([r, g, b]);
        assert!((back.l - 0.9).abs() < 0.01);
    }

    #[test]
    fn purity_sets_chroma_and_count_sets_lightness() {
        // Four pixels, two categories: pure few, pure many, even split, empty.
        let counts = [1, 0, 50, 0, 25, 25, 0, 0];
        let colors = [[255, 0, 0], [0, 0, 255]];
        let opts = ShadeOptions {
            how: How::Linear,
            ..ShadeOptions::default()
        };
        let img = shade_predominance(&counts, 1, 4, 2, &colors, (0.3, 0.9), &opts).unwrap();
        let px: Vec<[u8; 4]> = img.data.iter().map(|&p| unpack(p)).collect();
        assert_eq!(px[3], [0; 4]);
        let lab: Vec<Oklab> = px[..3]
            .iter()
            .map(|p| rgb_to_oklab([p[0], p[1], p[2]]))
            .collect();
        assert!((lab[0].l - 0.3).abs() < 0.01 && (lab[1].l - 0.9).abs() < 0.01);
        assert!(lab[0].a > 0.05, "pure red keeps its hue: {:?}", lab[0]);
        assert!(
            lab[2].a.hypot(lab[2].b) < 0.005,
            "an even split is grey: {:?}",
            lab[2]
        );
        assert!(px[..3].iter().all(|p| p[3] == 255));
    }

    #[test]
    fn dominance_ties_go_to_the_first_category() {
        let (k, s) = dominance(&[3, 3, 0]);
        assert!(k == 0 && (s - 0.25).abs() < 1e-12);
        assert_eq!(dominance(&[0, 7]), (1, 1.0));
        assert_eq!(dominance(&[4]), (0, 1.0));
    }

    #[test]
    fn entropy_shading_uses_the_ramp() {
        let counts = [10, 0, 5, 5];
        let stops = [[0, 0, 255], [255, 0, 0]];
        let opts = ShadeOptions {
            how: How::Linear,
            ..ShadeOptions::default()
        };
        let img = shade_entropy(&counts, 1, 2, 2, &stops, (0.6, 0.6), &opts).unwrap();
        let [p0, p1] = [unpack(img.data[0]), unpack(img.data[1])];
        assert!(p0[2] > p0[0], "entropy 0 is blue: {p0:?}");
        assert!(p1[0] > p1[2], "entropy 1 is red: {p1:?}");
    }

    #[test]
    fn rejects_bad_input() {
        let opts = ShadeOptions::default();
        assert!(shade_predominance(&[1, 2], 1, 1, 2, &[[0, 0, 0]], (0.3, 0.9), &opts).is_err());
        assert!(shade_predominance(&[1, 2], 1, 1, 2, &[[0; 3]; 2], (0.3, 1.5), &opts).is_err());
        assert!(shade_entropy(&[1, 2], 1, 1, 2, &[], (0.3, 0.9), &opts).is_err());
        let all_empty = shade_predominance(&[0, 0], 1, 1, 2, &[[0; 3]; 2], (0.3, 0.9), &opts);
        assert_eq!(all_empty.unwrap().data, vec![0]);
    }

    // A deterministic count_cat grid with pure, mixed, sparse, dense and empty pixels.
    fn mixed_counts(n: usize, ncat: usize) -> Vec<u32> {
        let mut state = 0x2545_f491_u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        (0..n * ncat)
            .map(|i| match next() % 7 {
                0 | 1 => 0,
                2 => next() % 3,
                3 => next() % 400,
                4 => (i % ncat == 2) as u32 * (next() % 90_000),
                _ => next() % 40,
            })
            .collect()
    }

    fn max_channel_diff(a: &Image, b: &Image) -> u8 {
        a.data
            .iter()
            .zip(&b.data)
            .map(|(&x, &y)| {
                let (x, y) = (unpack(x), unpack(y));
                (0..4).map(|c| x[c].abs_diff(y[c])).max().unwrap()
            })
            .max()
            .unwrap()
    }

    #[test]
    fn summary_shading_matches_shading_the_counts() {
        let (h, w) = (37, 53);
        let stops = [[0, 0, 80], [200, 40, 160], [255, 240, 80]];
        let colors = [
            [0, 200, 255],
            [76, 255, 76],
            [255, 60, 60],
            [255, 76, 255],
            [255, 228, 76],
        ];
        for ncat in [1, 2, 5] {
            let counts = mixed_counts(h * w, ncat);
            let pred =
                crate::mixing::summary(&counts, ncat, SummaryKind::Predominance, false).unwrap();
            let ent = crate::mixing::summary(&counts, ncat, SummaryKind::Entropy, false).unwrap();
            for how in [How::Linear, How::Log, How::Cbrt, How::EqHist] {
                let opts = ShadeOptions {
                    how,
                    ..ShadeOptions::default()
                };
                let full =
                    shade_predominance(&counts, h, w, ncat, &colors, DEFAULT_LIGHTNESS, &opts)
                        .unwrap();
                let compact = shade_summary_predominance(
                    &pred,
                    h,
                    w,
                    ncat,
                    &colors,
                    DEFAULT_LIGHTNESS,
                    &opts,
                )
                .unwrap();
                let d = max_channel_diff(&full, &compact);
                assert_eq!(d, 0, "predominance ncat {ncat} {how:?}");
                let full =
                    shade_entropy(&counts, h, w, ncat, &stops, DEFAULT_LIGHTNESS, &opts).unwrap();
                let compact =
                    shade_summary_entropy(&ent, h, w, ncat, &stops, DEFAULT_LIGHTNESS, &opts)
                        .unwrap();
                let d = max_channel_diff(&full, &compact);
                assert!(d <= 3, "entropy ncat {ncat} {how:?}");
            }
        }
    }

    #[test]
    fn summary_rejects_bad_shapes() {
        assert!(shade_summary_predominance(
            &[0; 5],
            1,
            3,
            2,
            &[[0; 3]; 2],
            DEFAULT_LIGHTNESS,
            &ShadeOptions::default()
        )
        .is_err());
        assert!(shade_summary_entropy(
            &[0; 6],
            1,
            3,
            0,
            &[[0; 3]],
            DEFAULT_LIGHTNESS,
            &ShadeOptions::default()
        )
        .is_err());
    }
}
