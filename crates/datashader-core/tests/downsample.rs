//! Parity tests for 1D downsampling against reference outputs from HoloViews' numpy `_lttb`
//! and `tsdownsample` (`MinMaxDownsampler`, `M4Downsampler`, `MinMaxLTTBDownsampler`).

use datashader_core::downsample::{downsample, lttb, m4, minmax, minmax_lttb, Algorithm, Options};

fn base_series() -> (Vec<f64>, Vec<f64>) {
    let n = 500;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut acc = 0.0_f64;
    for i in 0..n {
        acc += 0.5 + ((i * 7919) % 100) as f64 * 0.01;
        x.push(acc);
        let f = i as f64;
        y.push((f * 0.037).sin() + 0.5 * (f * 0.213).cos() + ((i * 37) % 97) as f64 * 0.01);
    }
    (x, y)
}

fn skewed_series() -> (Vec<f64>, Vec<f64>) {
    let n = 300;
    let x: Vec<f64> = (0..n)
        .map(|i| {
            if i < 200 {
                i as f64 * 0.05
            } else {
                10.0 + (i - 199) as f64 * 1.9
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| (i as f64 * 0.13).sin() + 0.4 * (i as f64 * 0.47).cos())
        .collect();
    (x, y)
}

#[test]
fn golden_parity_base_series() {
    let (x, y) = base_series();
    let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let y32: Vec<f32> = y.iter().map(|&v| v as f32).collect();

    for opts in [Options::serial(), Options::parallel()] {
        assert_eq!(
            lttb(Some(&x), &y, 20, &opts).unwrap(),
            [
                0, 26, 42, 60, 105, 115, 139, 178, 194, 233, 252, 278, 312, 351, 385, 396, 416,
                459, 485, 499
            ]
        );
        assert_eq!(
            lttb::<f64, f64>(None, &y, 20, &opts).unwrap(),
            [
                0, 26, 42, 60, 105, 115, 139, 178, 194, 233, 252, 278, 312, 351, 385, 396, 416,
                459, 485, 499
            ]
        );
        assert_eq!(
            minmax(Some(&x), &y, 20, &opts).unwrap(),
            [
                16, 31, 55, 97, 134, 149, 160, 199, 207, 247, 262, 278, 312, 348, 385, 396, 414,
                430, 459, 498
            ]
        );
        assert_eq!(
            minmax::<f64, f64>(None, &y, 20, &opts).unwrap(),
            [
                16, 31, 55, 97, 134, 149, 160, 199, 207, 247, 262, 278, 312, 348, 385, 396, 414,
                430, 459, 498
            ]
        );
        assert_eq!(
            m4(Some(&x), &y, 24, &opts).unwrap(),
            [
                0, 31, 74, 82, 83, 89, 134, 166, 167, 168, 207, 249, 250, 262, 312, 332, 333, 336,
                385, 416, 417, 419, 459, 499
            ]
        );
        assert_eq!(
            m4::<f64, f64>(None, &y, 24, &opts).unwrap(),
            [
                0, 31, 74, 83, 84, 89, 134, 166, 167, 168, 207, 249, 250, 262, 312, 332, 333, 336,
                385, 415, 416, 416, 459, 499
            ]
        );
        assert_eq!(
            minmax_lttb(Some(&x), &y, 20, &opts).unwrap(),
            [
                0, 16, 31, 55, 105, 115, 139, 178, 207, 223, 262, 278, 325, 336, 359, 411, 430,
                459, 469, 499
            ]
        );
        assert_eq!(
            minmax_lttb::<f64, f64>(None, &y, 20, &opts).unwrap(),
            [
                0, 16, 31, 55, 105, 115, 139, 178, 207, 223, 262, 278, 325, 341, 359, 411, 430,
                459, 469, 499
            ]
        );
        assert_eq!(
            minmax(Some(&x32), &y32, 20, &opts).unwrap(),
            [
                16, 31, 55, 97, 134, 149, 160, 199, 207, 247, 262, 278, 312, 348, 385, 396, 414,
                430, 459, 498
            ]
        );
        assert_eq!(
            m4(Some(&x32), &y32, 24, &opts).unwrap(),
            [
                0, 31, 74, 82, 83, 89, 134, 166, 167, 168, 207, 249, 250, 262, 312, 332, 333, 336,
                385, 416, 417, 419, 459, 499
            ]
        );
        assert_eq!(
            minmax_lttb(Some(&x32), &y32, 20, &opts).unwrap(),
            [
                0, 16, 31, 55, 105, 115, 139, 178, 207, 223, 262, 278, 325, 336, 359, 411, 430,
                459, 469, 499
            ]
        );
    }
}

#[test]
fn golden_parity_skewed_x() {
    let (x, y) = skewed_series();
    for opts in [Options::serial(), Options::parallel()] {
        assert_eq!(
            lttb(Some(&x), &y, 16, &opts).unwrap(),
            [0, 13, 34, 54, 85, 106, 127, 148, 160, 181, 201, 233, 254, 274, 294, 299]
        );
        assert_eq!(
            minmax(Some(&x), &y, 16, &opts).unwrap(),
            [13, 181, 213, 220, 227, 233, 234, 242, 247, 254, 260, 272, 275, 281, 286, 295]
        );
        assert_eq!(
            m4(Some(&x), &y, 20, &opts).unwrap(),
            [
                0, 13, 181, 214, 215, 215, 233, 235, 236, 236, 254, 256, 257, 257, 275, 277, 278,
                278, 295, 299
            ]
        );
        assert_eq!(
            minmax_lttb(Some(&x), &y, 16, &opts).unwrap(),
            [0, 181, 201, 214, 220, 227, 233, 240, 252, 255, 262, 275, 281, 288, 294, 299]
        );
    }
}

/// Epoch-scale x and offset y, where an expanded triangle area cancels and picks other rows.
fn offset_series(n: usize, f: fn(f64) -> f64) -> (Vec<f64>, Vec<f64>) {
    let x = (0..n).map(|i| 1.7e12 + i as f64).collect();
    let y = (0..n).map(|i| f(i as f64)).collect();
    (x, y)
}

#[test]
fn golden_minmax_lttb_offset_data() {
    // Golden outputs from tsdownsample 0.1.5.1 `MinMaxLTTBDownsampler` (minmax_ratio=4).
    let (x, y) = offset_series(13, |i| 1e5 + i.sin());
    let (x2, y2) = offset_series(400, |i| 1e5 + (0.37 * i).sin() + 0.5 * (0.051 * i).sin());
    let want2 = [
        0, 4, 38, 47, 72, 98, 123, 131, 157, 183, 208, 233, 242, 267, 293, 318, 329, 369, 378, 399,
    ];
    for opts in [Options::serial(), Options::parallel()] {
        let opts = Options {
            minmax_ratio: 4,
            ..opts
        };
        assert_eq!(minmax_lttb(Some(&x), &y, 4, &opts).unwrap(), [0, 5, 8, 12]);
        assert_eq!(minmax_lttb(Some(&x2), &y2, 20, &opts).unwrap(), want2);
        assert_eq!(
            minmax_lttb::<f64, f64>(None, &y2, 20, &opts).unwrap(),
            want2
        );
    }
}

#[test]
fn algorithm_parse_and_display() {
    for (s, alg) in [
        ("lttb", Algorithm::Lttb),
        ("minmax", Algorithm::MinMax),
        ("m4", Algorithm::M4),
        ("minmax-lttb", Algorithm::MinMaxLttb),
        ("minmax_lttb", Algorithm::MinMaxLttb),
    ] {
        assert_eq!(s.parse::<Algorithm>().unwrap(), alg);
    }
    assert_eq!(Algorithm::MinMaxLttb.to_string(), "minmax-lttb");
    assert!("unknown".parse::<Algorithm>().is_err());

    let (x, y) = base_series();
    assert_eq!(
        downsample(Algorithm::Lttb, Some(&x), &y, 20, &Options::default()).unwrap(),
        lttb(Some(&x), &y, 20, &Options::default()).unwrap()
    );

    // minmax_ratio == 0 is rejected consistently across all algorithms.
    let zero_ratio = Options::default().with_minmax_ratio(0);
    for alg in [
        Algorithm::Lttb,
        Algorithm::MinMax,
        Algorithm::M4,
        Algorithm::MinMaxLttb,
    ] {
        assert!(downsample(alg, Some(&x), &y, 10, &zero_ratio).is_err());
    }
}

#[test]
fn golden_reference_precision_and_documented_exceptions() {
    // 1. Collinear LTTB matches HoloViews' numpy `_lttb` area expression: [0, 3, 4, 7].
    let x8: Vec<f64> = (0..8).map(|i| i as f64).collect();
    let y8: Vec<f64> = x8.iter().map(|&v| v * 0.1).collect();
    assert_eq!(
        lttb(Some(&x8), &y8, 4, &Options::serial()).unwrap(),
        [0, 3, 4, 7]
    );

    // 2. Float32 x_bins round bin edges to f32, matching tsdownsample on MinMax (9, 8) and M4 (17, 16).
    let x9: Vec<f32> = (0..9).map(|i| (i as f64 * 0.1) as f32).collect();
    let y9: Vec<f64> = (0..9).map(|i| (i as f64).sin()).collect();
    assert_eq!(
        minmax(Some(&x9), &y9, 8, &Options::serial()).unwrap(),
        [0, 2, 3, 4, 5, 6, 7, 8]
    );

    let x17: Vec<f32> = (0..17).map(|i| (i as f64 * 0.1) as f32).collect();
    let y17: Vec<f64> = (0..17).map(|i| (i as f64).sin()).collect();
    assert_eq!(
        m4(Some(&x17), &y17, 16, &Options::serial()).unwrap(),
        [0, 2, 4, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    );

    // 3. Explicit-x MinMaxLTTB retains the final pre-selection bin (row 39) rather than
    // replicating tsdownsample 0.1.5.1's `x_max + 1e-12` drop when `x_max >= 16384`.
    let x41: Vec<f64> = (0..41).map(|i| (i as f64).powi(4)).collect();
    let y41: Vec<f64> = (0..41).map(|i| (i as f64).sin()).collect();
    assert_eq!(
        minmax_lttb(Some(&x41), &y41, 8, &Options::serial()).unwrap(),
        [0, 20, 23, 27, 30, 33, 36, 40]
    );
}
