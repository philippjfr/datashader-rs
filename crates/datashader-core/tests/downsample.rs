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
}
