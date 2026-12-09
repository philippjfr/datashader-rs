use datashader_core::color_sum::{cell_counts, color_sum, needs_counts, shade_color_sum};
use datashader_core::selection::{color_sum_selected, count_cat_selected, Selection};
use datashader_core::shade::{shade_categorical, How, Rgb, ShadeOptions, SETS1TO3};
use datashader_core::{count_cat, Canvas, Options};

// xorshift64*, so the data is the same on every run and platform.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Clustered points so that densities span several orders of magnitude, with a few codes
/// outside `0..ncat` and NaN coordinates.
fn points(n: usize, ncat: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<i32>) {
    let mut r = Rng(seed);
    let (mut x, mut y, mut c) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let k = (r.next() % (ncat as u64 + 1)) as i32 - (i % 97 == 0) as i32;
        let spread = 0.02 + 0.3 * r.unit().powi(3);
        let cx = 0.2 + 0.6 * (k.max(0) as f64 / ncat as f64);
        let mut px = (cx + spread * (r.unit() - 0.5)) as f32;
        let py = (0.5 + spread * (r.unit() - 0.5) * 2.0) as f32;
        if i % 1001 == 0 {
            px = f32::NAN;
        }
        x.push(px);
        y.push(py);
        c.push(k);
    }
    (x, y, c)
}

fn colors(ncat: usize) -> Vec<Rgb> {
    (0..ncat)
        .map(|k| {
            // Vary the colours past the 22 of the palette.
            let c = SETS1TO3[k % SETS1TO3.len()];
            let j = (k / SETS1TO3.len()) as u8;
            [c[0].wrapping_add(37 * j), c[1], c[2] ^ (j * 16)]
        })
        .collect()
}

fn canvases() -> Vec<Canvas> {
    vec![
        Canvas::new((0.0, 1.0), (0.0, 1.0), 61, 37).unwrap(),
        Canvas::browser((0.1, 0.9), (0.2, 0.8), 40, 23, (0.0, 0.0)).unwrap(),
    ]
}

#[test]
fn color_sum_matches_the_counts() {
    for ncat in [1, 3, 77] {
        let (x, y, c) = points(20_000, ncat, 7 + ncat as u64);
        let key = colors(ncat);
        for canvas in canvases() {
            let cube = count_cat(&x, &y, &c, ncat, &canvas, &Options::serial()).unwrap();
            let want = cube.color_sum(&key).unwrap();
            for opts in [Options::serial(), Options::parallel()] {
                assert_eq!(
                    color_sum(&x, &y, &c, ncat, &key, &canvas, &opts).unwrap(),
                    want
                );
            }
            let flags: Vec<bool> = (0..x.len()).map(|i| i % 3 != 1).collect();
            let sel = Selection::from_bools(&flags);
            let cube =
                count_cat_selected(&x, &y, &c, ncat, &sel, &canvas, &Options::serial()).unwrap();
            let want = cube.color_sum(&key).unwrap();
            for opts in [Options::serial(), Options::parallel()] {
                assert_eq!(
                    color_sum_selected(&x, &y, &c, ncat, &key, &sel, &canvas, &opts).unwrap(),
                    want
                );
            }
        }
    }
}

#[test]
fn cell_counts_match_the_counts() {
    let ncat = 5;
    let (x, y, c) = points(5_000, ncat, 3);
    for canvas in canvases() {
        let cube = count_cat(&x, &y, &c, ncat, &canvas, &Options::serial()).unwrap();
        for (col, row) in [
            (0, 0),
            (canvas.width() / 2, canvas.height() / 2),
            (canvas.width() - 1, canvas.height() - 1),
        ] {
            let i = (row * canvas.width() + col) * ncat;
            assert_eq!(
                cell_counts(&x, &y, &c, ncat, &canvas, col, row).unwrap(),
                &cube.data[i..i + ncat]
            );
        }
        assert!(cell_counts(&x, &y, &c, ncat, &canvas, canvas.width(), 0).is_err());
    }
}

#[test]
fn shading_the_sums_matches_shading_the_counts() {
    let hows = [How::Linear, How::Log, How::Cbrt, How::EqHist];
    for ncat in [1, 2, 9, 77] {
        let (x, y, c) = points(30_000, ncat, 11 * ncat as u64);
        let key = colors(ncat);
        for canvas in canvases() {
            let (h, w) = (canvas.height(), canvas.width());
            let cube = count_cat(&x, &y, &c, ncat, &canvas, &Options::serial()).unwrap();
            let sums = cube.color_sum(&key).unwrap();
            for how in hows {
                for (alpha, min_alpha) in [(255.0, 40.0), (200.0, 0.0), (128.0, 128.0)] {
                    for span in [None, Some((2.0, 40.0))] {
                        if span.is_some() && how == How::EqHist {
                            continue;
                        }
                        for baseline in [None, Some(0.0), Some(-3.0)] {
                            for rescale in [false, true] {
                                let opts = ShadeOptions {
                                    how,
                                    alpha,
                                    min_alpha,
                                    span,
                                    rescale_discrete_levels: rescale,
                                    ..ShadeOptions::default()
                                };
                                let want = shade_categorical(
                                    &cube.data, h, w, ncat, &key, baseline, &opts,
                                )
                                .unwrap();
                                let got =
                                    shade_color_sum(&sums.data, h, w, ncat, &key, baseline, &opts)
                                        .unwrap();
                                assert_eq!(
                                    got, want,
                                    "ncat {ncat} {how:?} {alpha} {min_alpha} {span:?} {baseline:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn sums_refuse_what_needs_the_counts() {
    // Every pixel holds both categories: the default baseline is the smallest count, unknown
    // from the sums.
    let canvas = Canvas::new((0.0, 2.0), (0.0, 1.0), 2, 1).unwrap();
    let x = [0.1f32, 0.2, 0.3, 1.1, 1.2, 1.3, 1.4];
    let y = [0.5f32; 7];
    let c = [0, 1, 0, 1, 0, 1, 1];
    let key = colors(2);
    let sums = color_sum(&x, &y, &c, 2, &key, &canvas, &Options::serial()).unwrap();
    let opts = ShadeOptions::default();
    assert!(needs_counts(sums.totals(), 2, None).is_some());
    assert!(shade_color_sum(&sums.data, 1, 2, 2, &key, None, &opts).is_err());
    // Explicit baselines at or below 0 are exact; positive ones clip.
    let cube = count_cat(&x, &y, &c, 2, &canvas, &Options::serial()).unwrap();
    for b in [0.0, -1.5] {
        assert_eq!(
            shade_color_sum(&sums.data, 1, 2, 2, &key, Some(b), &opts).unwrap(),
            shade_categorical(&cube.data, 1, 2, 2, &key, Some(b), &opts).unwrap()
        );
    }
    assert!(needs_counts(sums.totals(), 2, Some(1.0)).is_some());
    assert!(shade_color_sum(&sums.data, 1, 2, 2, &key, Some(1.0), &opts).is_err());
    assert!(shade_color_sum(&sums.data, 1, 2, 3, &key, Some(0.0), &opts).is_err());
}
