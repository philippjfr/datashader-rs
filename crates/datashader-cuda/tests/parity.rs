mod common;

use datashader_core::{Error as CoreError, Options, Output};
use datashader_cuda::{set_chunk, Canvas, Error, Reduction};

use common::{gpu, points};

fn assert_matches(red: Reduction, got: &Output, want: &Output) {
    match (got, want) {
        (Output::U32(g), Output::U32(w)) => assert!(g == w, "{red}: counts differ"),
        (Output::F64(g), Output::F64(w)) => {
            assert_eq!(g.len(), w.len());
            for (i, (a, b)) in g.iter().zip(w).enumerate() {
                let ok = match red {
                    // Atomic adds sum in a different order than the core.
                    Reduction::Sum | Reduction::Mean => {
                        (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-9 * b.abs().max(1.0)
                    }
                    _ => a == b || (a.is_nan() && b.is_nan()),
                };
                assert!(ok, "{red}: cell {i} is {a}, core has {b}");
            }
        }
        _ => panic!("{red}: output types differ"),
    }
}

fn check<T: datashader_cuda::Float>(x: &[T], y: &[T], v: &[T], canvas: &Canvas) {
    let gpu = gpu().unwrap();
    let opts = Options::parallel();
    let with_values = gpu.upload(x, y, Some(v)).unwrap();
    let without = gpu.upload(x, y, None).unwrap();
    for red in Reduction::ALL {
        let want = datashader_core::aggregate(red, x, y, Some(v), canvas, &opts).unwrap();
        let (got, _) = gpu.aggregate(red, &with_values, canvas).unwrap();
        assert_eq!(got.shape(), want.shape());
        assert_matches(red, &got.data, &want.data);
    }
    let want = datashader_core::aggregate(Reduction::Count, x, y, None, canvas, &opts).unwrap();
    let (got, _) = gpu.aggregate(Reduction::Count, &without, canvas).unwrap();
    assert_matches(Reduction::Count, &got.data, &want.data);
}

#[test]
fn reductions_match_core() {
    if gpu().is_none() {
        return;
    }
    let (x, y, v, _) = points(200_000, 64, 1);
    for (w, h) in [(64, 48), (800, 600), (1, 1), (3, 1000)] {
        let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), w, h).unwrap();
        check(&x, &y, &v, &canvas);
        let to32 = |a: &[f64]| a.iter().map(|&f| f as f32).collect::<Vec<_>>();
        check(&to32(&x), &to32(&y), &to32(&v), &canvas);
    }
    // A range away from zero, where scale and translate are large.
    let xs: Vec<f64> = x.iter().map(|a| 1e6 + a * 1e-3).collect();
    let canvas = Canvas::new((1e6, 1e6 + 1e-3), (0.0, 1.0), 640, 480).unwrap();
    check(&xs, &y, &v, &canvas);
}

#[test]
fn count_cat_matches_core() {
    let Some(gpu) = gpu() else { return };
    let (x, y, _, c) = points(200_000, 100, 2);
    for ncat in [1, 5, 6] {
        let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 100, 80).unwrap();
        let want =
            datashader_core::count_cat(&x, &y, &c, ncat, &canvas, &Options::parallel()).unwrap();
        let points = gpu.upload(&x, &y, None).unwrap();
        let codes = gpu.upload_codes(&c).unwrap();
        let (got, _) = gpu.count_cat(&points, &codes, ncat, &canvas).unwrap();
        assert_eq!(got, want);
    }
}

#[test]
fn small_chunks_and_empty_input() {
    if gpu().is_none() {
        return;
    }
    let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 50, 40).unwrap();
    let (x, y, v, c) = points(10_007, 50, 3);
    set_chunk(1000);
    let result = std::panic::catch_unwind(|| check(&x, &y, &v, &canvas));
    let cat = datashader_cuda::count_cat(&x, &y, &c, 6, &canvas);
    set_chunk(1 << 24);
    result.unwrap();
    let want = datashader_core::count_cat(&x, &y, &c, 6, &canvas, &Options::serial()).unwrap();
    assert_eq!(cat.unwrap(), want);

    let empty: [f64; 0] = [];
    for red in Reduction::ALL {
        let got = datashader_cuda::aggregate(red, &empty, &empty, Some(&empty), &canvas).unwrap();
        let want = datashader_core::aggregate(
            red,
            &empty,
            &empty,
            Some(&empty),
            &canvas,
            &Options::serial(),
        )
        .unwrap();
        assert_matches(red, &got.data, &want.data);
    }
}

#[test]
fn input_errors() {
    let Some(gpu) = gpu() else { return };
    assert!(matches!(
        gpu.upload(&[0.0f64; 3], &[0.0; 2], None),
        Err(Error::Core(CoreError::LengthMismatch { name: "y", .. }))
    ));
    let points = gpu.upload(&[0.5f64], &[0.5], None).unwrap();
    let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 2, 2).unwrap();
    assert!(matches!(
        gpu.aggregate(Reduction::Mean, &points, &canvas),
        Err(Error::Core(CoreError::MissingValues(Reduction::Mean)))
    ));
    let codes = gpu.upload_codes(&[0, 1]).unwrap();
    assert!(matches!(
        gpu.count_cat(&points, &codes, 2, &canvas),
        Err(Error::Core(CoreError::LengthMismatch { name: "codes", .. }))
    ));
}
