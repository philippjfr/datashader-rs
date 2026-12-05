use datashader_core::{
    aggregate, auto_strategy, count_cat, Axis, Canvas, Error, Float, Options, Output, Reduction,
    Strategy,
};

fn canvas() -> Canvas {
    Canvas::new((0.0, 10.0), (0.0, 10.0), 10, 5).unwrap()
}

fn same(a: &Output, b: &Output) -> bool {
    match (a, b) {
        (Output::U32(a), Output::U32(b)) => a == b,
        (Output::F64(a), Output::F64(b)) => a
            .iter()
            .zip(b)
            .all(|(p, q)| p == q || (p.is_nan() && q.is_nan())),
        _ => false,
    }
}

#[test]
fn upper_bound_folds_into_last_bin() {
    let ax = Axis::new(0.0, 10.0, 10).unwrap();
    assert_eq!(ax.pixel(0.0), Some(0));
    assert_eq!(ax.pixel(9.999), Some(9));
    assert_eq!(ax.pixel(10.0), Some(9));
    assert_eq!(ax.pixel(10.0 + 1e-12), None);
    assert_eq!(ax.pixel(f64::NAN), None);
}

#[test]
fn invalid_axes() {
    assert_eq!(Axis::new(0.0, 1.0, 0), Err(Error::NoBins));
    for (lo, hi) in [
        (1.0, 1.0),
        (2.0, 1.0),
        (0.0, f64::INFINITY),
        (f64::NAN, 1.0),
    ] {
        assert!(matches!(
            Axis::new(lo, hi, 4),
            Err(Error::InvalidRange { .. })
        ));
    }
}

const STRATEGIES: [&str; 11] = [
    "grid",
    "grid_interleaved",
    "grid_packed",
    "grid_u16",
    "grid_u8",
    "tiled",
    "tiled_interleaved",
    "tiled_u8",
    // Tiny rounds and stripes exercise multi-round binning and many stripes.
    "tiled:stripes=1000,round=1000",
    "tiled_u16:stripes=3,tile_bytes=1,round=7",
    "auto",
];

#[test]
fn strategies_agree() {
    let c = canvas();
    // More than three minimum-size parallel chunks.
    let n = 3 * (1 << 16) + 17;
    let xs: Vec<f64> = (0..n).map(|i| (i % 1000) as f64 / 90.0).collect();
    let ys: Vec<f64> = (0..n).map(|i| (i % 777) as f64 / 70.0).collect();
    let vs: Vec<f64> = (0..n).map(|i| (i % 13) as f64).collect();
    for red in Reduction::ALL {
        let want = aggregate(red, &xs, &ys, Some(&vs), &c, &Options::serial()).unwrap();
        for name in STRATEGIES {
            let strategy = Strategy::parse(name).unwrap();
            for parallel in [false, true] {
                let opts = Options { parallel, strategy };
                let got = aggregate(red, &xs, &ys, Some(&vs), &c, &opts).unwrap();
                assert_eq!(got.shape(), [5, 10]);
                // Small integer values keep float sums exact.
                assert!(same(&want.data, &got.data), "{name} {red:?} {parallel}");
            }
        }
    }
}

#[test]
fn count_cat_strategies_agree() {
    let n = 3 * (1 << 16) + 17;
    // Sorted x and clustered y, so stripes fill unevenly and some stay empty.
    let xs: Vec<f64> = (0..n).map(|i| i as f64 / n as f64 * 11.0 - 0.5).collect();
    let ys: Vec<f64> = (0..n)
        .map(|i| {
            if i % 3 == 0 {
                7.3
            } else {
                (i % 997) as f64 / 99.0
            }
        })
        .collect();
    let codes: Vec<i32> = (0..n).map(|i| i % 13 - 2).collect();
    for (w, h) in [(10, 5), (1, 1), (37, 129), (300, 7)] {
        let c = Canvas::new((0.0, 10.0), (0.0, 10.0), w, h).unwrap();
        for ncat in [0, 1, 3, 10] {
            let want = count_cat(&xs, &ys, &codes, ncat, &c, &Options::serial()).unwrap();
            assert_eq!(want.data.len(), w * h * ncat);
            for name in [
                "grid",
                "tiled",
                "tiled:stripes=1000,round=1000",
                "tiled:stripes=3,tile_bytes=1,round=7",
                "auto",
            ] {
                let strategy = Strategy::parse(name).unwrap();
                for parallel in [false, true] {
                    let opts = Options { parallel, strategy };
                    let got = count_cat(&xs, &ys, &codes, ncat, &c, &opts).unwrap();
                    assert_eq!(got, want, "{name} {w}x{h} ncat={ncat} {parallel}");
                }
            }
        }
    }
}

#[test]
fn f32_matches_f64() {
    let c = canvas();
    let n = 5000;
    let xs: Vec<f32> = (0..n).map(|i| (i % 101) as f32 / 10.0).collect();
    let ys: Vec<f32> = (0..n).map(|i| (i % 37) as f32 / 3.6).collect();
    let vs: Vec<f32> = (0..n).map(|i| (i % 5) as f32).collect();
    let up = |s: &[f32]| s.iter().map(|v| v.to_f64()).collect::<Vec<f64>>();
    let (xd, yd, vd) = (up(&xs), up(&ys), up(&vs));
    for red in Reduction::ALL {
        let a = aggregate(red, &xs, &ys, Some(&vs), &c, &Options::serial()).unwrap();
        let b = aggregate(red, &xd, &yd, Some(&vd), &c, &Options::serial()).unwrap();
        assert!(same(&a.data, &b.data), "{red:?}");
    }
    let codes: Vec<i32> = (0..n).map(|i| i % 4 - 1).collect();
    let a = count_cat(&xs, &ys, &codes, 3, &c, &Options::serial()).unwrap();
    let b = count_cat(&xd, &yd, &codes, 3, &c, &Options::serial()).unwrap();
    assert_eq!(a, b);
}

#[test]
fn reductions_by_hand() {
    let c = Canvas::new((0.0, 2.0), (0.0, 1.0), 2, 1).unwrap();
    let x = [0.5, 0.5, 0.5, 1.5, 3.0, f64::NAN];
    let y = [0.5; 6];
    let v = [1.0, f64::NAN, 3.0, -2.0, 9.0, 9.0];
    let run = |red| {
        aggregate(red, &x, &y, Some(&v), &c, &Options::serial())
            .unwrap()
            .data
    };
    assert_eq!(run(Reduction::Count), Output::U32(vec![2, 1]));
    assert_eq!(run(Reduction::Sum), Output::F64(vec![4.0, -2.0]));
    assert_eq!(run(Reduction::Min), Output::F64(vec![1.0, -2.0]));
    assert_eq!(run(Reduction::Max), Output::F64(vec![3.0, -2.0]));
    assert_eq!(run(Reduction::Mean), Output::F64(vec![2.0, -2.0]));
    let all = aggregate(Reduction::Count, &x, &y, None, &c, &Options::serial()).unwrap();
    assert_eq!(all.data, Output::U32(vec![3, 1]));
}

#[test]
fn count_cat_skips_out_of_range_codes() {
    let c = Canvas::new((0.0, 2.0), (0.0, 1.0), 2, 1).unwrap();
    let x = [0.5, 0.5, 1.5, 1.5, 1.5];
    let y = [0.5; 5];
    let codes = [0, 1, 1, -1, 2];
    for parallel in [false, true] {
        let opts = Options {
            parallel,
            ..Options::default()
        };
        let g = count_cat(&x, &y, &codes, 2, &c, &opts).unwrap();
        assert_eq!(g.shape(), [1, 2, 2]);
        assert_eq!(g.data, vec![1, 1, 0, 1]);
    }
}

#[test]
fn empty_input() {
    let c = canvas();
    let e: [f64; 0] = [];
    for red in Reduction::ALL {
        for name in STRATEGIES {
            let opts = Options::parallel().with_strategy(name.parse().unwrap());
            let g = aggregate(red, &e, &e, Some(&e), &c, &opts).unwrap();
            assert_eq!(g.data.len(), 50);
        }
    }
}

#[test]
fn narrow_counters_carry_exactly() {
    let c = canvas();
    // Far more points in one cell than a u16 holds, plus a few elsewhere.
    let mut xs = vec![0.5; 200_000];
    let mut ys = vec![0.5; 200_000];
    xs.extend([5.5, 9.5, 10.0]);
    ys.extend([2.5, 4.5, 10.0]);
    for name in ["grid_u8", "grid_u16", "tiled_u8", "tiled_u16"] {
        for parallel in [false, true] {
            let opts = Options {
                parallel,
                strategy: name.parse().unwrap(),
            };
            let g = aggregate(Reduction::Count, &xs, &ys, None, &c, &opts).unwrap();
            let counts = g.data.as_u32().unwrap();
            assert_eq!(counts[0], 200_000, "{name}");
            assert_eq!(counts.iter().sum::<u32>(), 200_003, "{name}");
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn tiled_buffer_limit_is_an_error() {
    let xs = vec![1.0; 1000];
    let opts = Options::parallel()
        .with_strategy("tiled:round=1000000,max_buffer_bytes=1000".parse().unwrap());
    let err = aggregate(Reduction::Count, &xs, &xs, None, &canvas(), &opts).unwrap_err();
    assert!(matches!(err, Error::BufferLimit { .. }));
    assert!(err.to_string().contains("limit"));
    let err = count_cat(&xs, &xs, &[0; 1000], 2, &canvas(), &opts).unwrap_err();
    assert!(matches!(err, Error::BufferLimit { .. }));
}

#[test]
fn input_errors() {
    let c = canvas();
    let x = [1.0, 2.0];
    let o = Options::default();
    assert_eq!(
        aggregate(Reduction::Sum, &x, &x, None, &c, &o),
        Err(Error::MissingValues(Reduction::Sum))
    );
    let err = aggregate(Reduction::Count, &x, &x[..1], None, &c, &o).unwrap_err();
    assert_eq!(err.to_string(), "y has length 1, expected 2");
    let err = aggregate(Reduction::Mean, &x, &x, Some(&x[..1]), &c, &o).unwrap_err();
    assert_eq!(err.to_string(), "values has length 1, expected 2");
    assert!(count_cat(&x, &x, &[0], 1, &c, &o).is_err());
    assert_eq!(
        "median".parse::<Reduction>(),
        Err(Error::UnknownReduction("median".into()))
    );
}

#[test]
fn parse_rejects_garbage() {
    for bad in [
        "fast",
        "grid_wide",
        "tiled:stripes",
        "tiled:foo=1",
        "tiled:round=x",
    ] {
        let err = Strategy::parse(bad).unwrap_err();
        assert!(err.to_string().contains("strategy"), "{bad}");
    }
}

#[test]
fn strategy_round_trips() {
    for s in [
        "auto",
        "grid_separate",
        "tiled_u8",
        "tiled_packed:stripes=7,round=777",
    ] {
        assert_eq!(Strategy::parse(s).unwrap().to_string(), s);
    }
}

#[test]
fn auto_picks_grids_for_small_canvases() {
    let xs: Vec<f64> = (0..1000).map(|i| i as f64 / 100.0).collect();
    let s = auto_strategy(Reduction::Mean, &xs, &xs, &canvas(), true).unwrap();
    assert_eq!(s.to_string(), "grid_packed");
}

/// Runs `red` on `vs`, all in one cell, with every strategy, serial and parallel.
fn one_cell(red: Reduction, vs: &[f64]) -> Vec<f64> {
    let c = Canvas::new((0.0, 1.0), (0.0, 1.0), 1, 1).unwrap();
    let xs = vec![0.5; vs.len()];
    let mut out = vec![];
    for name in STRATEGIES {
        let strategy = Strategy::parse(name).unwrap();
        for parallel in [false, true] {
            let opts = Options { parallel, strategy };
            match aggregate(red, &xs, &xs, Some(vs), &c, &opts).unwrap().data {
                Output::F64(g) => out.push(g[0]),
                Output::U32(_) => unreachable!(),
            }
        }
    }
    out
}

/// Enough points for several parallel chunks, with `head` first, `tail` last and `fill` between.
fn spread(head: &[f64], fill: f64, tail: &[f64]) -> Vec<f64> {
    let mut v = head.to_vec();
    v.extend(std::iter::repeat_n(fill, 3 * (1 << 16)));
    v.extend_from_slice(tail);
    v
}

#[test]
fn sum_of_both_infinities_is_nan_in_any_order() {
    let inf = f64::INFINITY;
    for vs in [
        spread(&[inf, -inf], 2.0, &[]),
        spread(&[inf], 2.0, &[-inf]),
        spread(&[], 2.0, &[-inf, inf]),
        vec![inf, -inf, 2.0],
        vec![2.0, -inf, f64::NAN, inf, 5.0],
    ] {
        for red in [Reduction::Sum, Reduction::Mean] {
            for got in one_cell(red, &vs) {
                assert!(got.is_nan(), "{red:?} {got}");
            }
        }
        assert!(one_cell(Reduction::Min, &vs).iter().all(|&g| g == -inf));
        assert!(one_cell(Reduction::Max, &vs).iter().all(|&g| g == inf));
    }
    for got in one_cell(Reduction::Sum, &spread(&[inf], 2.0, &[inf])) {
        assert_eq!(got, inf);
    }
}

#[test]
fn min_max_rank_negative_zero_below_zero() {
    for vs in [
        spread(&[-0.0], 0.0, &[]),
        spread(&[0.0], -0.0, &[]),
        spread(&[], 0.0, &[-0.0]),
        vec![0.0, -0.0],
        vec![-0.0, 0.0],
    ] {
        for got in one_cell(Reduction::Min, &vs) {
            assert!(got == 0.0 && got.is_sign_negative(), "min {got}");
        }
        for got in one_cell(Reduction::Max, &vs) {
            assert!(got == 0.0 && got.is_sign_positive(), "max {got}");
        }
    }
    for red in [Reduction::Min, Reduction::Max, Reduction::Sum] {
        for got in one_cell(red, &[-0.0, -0.0]) {
            assert!(got == 0.0 && got.is_sign_negative(), "{red:?} {got}");
        }
    }
}
