mod common;

use common::points;
use datashader_core::color_sum::{cell_counts, color_sum, needs_counts, shade_color_sum};
use datashader_core::selection::{color_sum_selected, count_cat_selected, Selection};
use datashader_core::shade::{shade_categorical, How, Rgb, ShadeOptions, SETS1TO3};
use datashader_core::{count_cat, Canvas, Options};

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
fn fractional_baselines_round_identically() {
    let key = [[3, 2, 1], [255; 3]];
    let cube = datashader_core::CategoricalGrid {
        data: vec![1, 0, 0, 7, 14, 6],
        height: 1,
        width: 3,
        ncat: 2,
    };
    let sums = cube.color_sum(&key).unwrap();
    let opts = ShadeOptions::default();
    for b in [-0.1, -1.0 / 3.0, -2.7] {
        let got = shade_color_sum(&sums.data, 1, 3, 2, &key, Some(b), &opts).unwrap();
        let want = shade_categorical(&cube.data, 1, 3, 2, &key, Some(b), &opts).unwrap();
        assert_eq!(got.data, want.data, "baseline {b}");
    }
}

#[test]
fn non_finite_baselines_are_rejected() {
    let key = [[3, 2, 1], [255; 3]];
    let cube = datashader_core::CategoricalGrid {
        data: vec![1, 0, 0, 7],
        height: 1,
        width: 2,
        ncat: 2,
    };
    let sums = cube.color_sum(&key).unwrap();
    let opts = ShadeOptions::default();
    for b in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            shade_categorical(&cube.data, 1, 2, 2, &key, Some(b), &opts),
            Err(datashader_core::Error::Invalid(_))
        ));
        assert!(matches!(
            shade_color_sum(&sums.data, 1, 2, 2, &key, Some(b), &opts),
            Err(datashader_core::Error::Invalid(_))
        ));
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
