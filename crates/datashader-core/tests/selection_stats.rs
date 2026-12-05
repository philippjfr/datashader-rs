use datashader_core::selection::{
    aggregate_selected, category_counts, column_stats, count_cat_selected, count_split, histogram,
    Selection,
};
use datashader_core::{aggregate, count_cat, Canvas, Options, Output, Reduction};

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

struct Data {
    x: Vec<f64>,
    y: Vec<f64>,
    v: Vec<f64>,
    codes: Vec<i32>,
}

fn data(n: usize, seed: u64) -> Data {
    let mut r = Rng(seed);
    let mut d = Data {
        x: Vec::with_capacity(n),
        y: Vec::with_capacity(n),
        v: Vec::with_capacity(n),
        codes: Vec::with_capacity(n),
    };
    for i in 0..n {
        // Some points off the canvas, some NaN coordinates and values, some missing codes.
        d.x.push(if i % 97 == 0 {
            f64::NAN
        } else {
            r.unit() * 1.2 - 0.1
        });
        d.y.push(r.unit());
        d.v.push(if i % 13 == 0 {
            f64::NAN
        } else {
            r.unit() * 10.0 - 5.0
        });
        d.codes.push((r.next() % 7) as i32 - 1);
    }
    d
}

/// Masks with runs of full words, empty words and scattered bits, plus the edge cases.
fn selections(n: usize, seed: u64) -> Vec<Selection> {
    let mut r = Rng(seed);
    let mut sparse = Selection::new(n);
    let mut dense = Selection::new(n);
    for i in 0..n {
        if r.unit() < 0.01 {
            sparse.insert(i);
        }
        if r.unit() < 0.3 {
            dense.insert(i);
        }
    }
    let mut runs = Selection::new(n);
    let mut i = 0;
    while i < n {
        let len = (r.next() % 3000) as usize;
        runs.set_range(i..(i + len).min(n), true);
        i += len + (r.next() % 3000) as usize;
    }
    vec![
        Selection::new(n),
        Selection::full(n),
        sparse,
        dense,
        runs,
        Selection::from_indices(n, &[0, n as u32 - 1]).unwrap(),
    ]
}

fn gather<T: Copy>(v: &[T], s: &Selection) -> Vec<T> {
    s.iter().map(|i| v[i as usize]).collect()
}

fn same_f64(a: &[f64], b: &[f64], tol: f64) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(&a, &b)| {
            (a.is_nan() && b.is_nan()) || a == b || (a - b).abs() <= tol * a.abs().max(1.0)
        })
}

const SIZES: [usize; 4] = [1, 63, 1000, 300_007];

#[test]
fn aggregates_match_gathered_columns() {
    let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 37, 23).unwrap();
    for n in SIZES {
        let d = data(n, n as u64 + 1);
        for (k, s) in selections(n, 7).iter().enumerate() {
            let (gx, gy, gv) = (gather(&d.x, s), gather(&d.y, s), gather(&d.v, s));
            for red in Reduction::ALL {
                for values in [true, false] {
                    if !values && red.needs_values() {
                        continue;
                    }
                    let (v, g) = if values {
                        (Some(&d.v[..]), Some(&gv[..]))
                    } else {
                        (None, None)
                    };
                    let want = aggregate(red, &gx, &gy, g, &canvas, &Options::serial()).unwrap();
                    for opts in [Options::serial(), Options::parallel()] {
                        let got =
                            aggregate_selected(red, &d.x, &d.y, v, s, &canvas, &opts).unwrap();
                        assert_eq!(got.shape(), want.shape());
                        let ctx = format!("n={n} sel={k} {red} values={values} {opts:?}");
                        match (&got.data, &want.data) {
                            (Output::U32(a), Output::U32(b)) => assert_eq!(a, b, "{ctx}"),
                            (Output::F64(a), Output::F64(b)) => {
                                // Serial visits rows in the same order: bit for bit.
                                let tol = if opts.parallel { 1e-9 } else { 0.0 };
                                assert!(same_f64(a, b, tol), "{ctx}");
                            }
                            _ => panic!("{ctx}: output types differ"),
                        }
                    }
                }
            }
            let want = count_cat(
                &gx,
                &gy,
                &gather(&d.codes, s),
                6,
                &canvas,
                &Options::serial(),
            )
            .unwrap();
            for opts in [Options::serial(), Options::parallel()] {
                let got = count_cat_selected(&d.x, &d.y, &d.codes, 6, s, &canvas, &opts).unwrap();
                assert_eq!(got, want, "count_cat n={n} sel={k}");
            }
        }
    }
}

#[test]
fn count_split_counts_both_sides() {
    let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 13, 7).unwrap();
    for n in SIZES {
        let d = data(n, n as u64 + 5);
        for (k, s) in selections(n, 3).iter().enumerate() {
            let count = |sel: &Selection| {
                let g = aggregate_selected(
                    Reduction::Count,
                    &d.x,
                    &d.y,
                    None,
                    sel,
                    &canvas,
                    &Options::serial(),
                );
                g.unwrap().data.as_u32().unwrap().to_vec()
            };
            let (off, on) = (count(&s.not()), count(s));
            for opts in [Options::serial(), Options::parallel()] {
                let got = count_split(&d.x, &d.y, s, &canvas, &opts).unwrap();
                assert_eq!(got.shape(), [7, 13, 2]);
                let side = |j: usize| {
                    got.data
                        .iter()
                        .skip(j)
                        .step_by(2)
                        .copied()
                        .collect::<Vec<_>>()
                };
                assert_eq!(side(0), off, "n={n} sel={k}");
                assert_eq!(side(1), on, "n={n} sel={k}");
            }
        }
    }
    let s = Selection::new(3);
    assert!(count_split(&[0.0; 2], &[0.0; 2], &s, &canvas, &Options::serial()).is_err());
}

#[test]
fn column_stats_match_gathered_columns() {
    for n in SIZES {
        let d = data(n, n as u64 + 3);
        for (k, s) in selections(n, 11).iter().enumerate() {
            let g = gather(&d.v, s);
            let finite: Vec<f64> = g.iter().copied().filter(|v| !v.is_nan()).collect();
            let serial = column_stats(&d.v, s, false).unwrap();
            assert_eq!(serial.count as usize, finite.len(), "n={n} sel={k}");
            assert_eq!(serial.count + serial.nan_count, s.count() as u64);
            assert_eq!(serial.sum, finite.iter().sum::<f64>(), "n={n} sel={k}");
            let min = finite.iter().copied().fold(f64::NAN, f64::min);
            let max = finite.iter().copied().fold(f64::NAN, f64::max);
            assert!(same_f64(&[serial.min, serial.max], &[min, max], 0.0));
            if finite.is_empty() {
                assert!(serial.mean().is_nan());
            }
            let par = column_stats(&d.v, s, true).unwrap();
            assert_eq!(
                (
                    par.count,
                    par.nan_count,
                    par.min.to_bits(),
                    par.max.to_bits()
                ),
                (
                    serial.count,
                    serial.nan_count,
                    serial.min.to_bits(),
                    serial.max.to_bits()
                )
            );
            assert!(same_f64(&[par.sum], &[serial.sum], 1e-9));
        }
    }
}

#[test]
fn integer_and_float32_columns() {
    let s = Selection::from_indices(6, &[0, 2, 3, 5]).unwrap();
    let ints = [-4_i64, 100, 7, 1 << 40, 0, -1];
    let st = column_stats(&ints, &s, false).unwrap();
    assert_eq!((st.count, st.nan_count), (4, 0));
    assert_eq!((st.min, st.max), (-4.0, (1u64 << 40) as f64));
    assert_eq!(st.sum, (-4 + 7 + (1i64 << 40) - 1) as f64);
    let f = [1.5_f32, 2.0, f32::NAN, 0.25, 9.0, -1.0];
    let st = column_stats(&f, &s, true).unwrap();
    assert_eq!((st.count, st.nan_count, st.sum), (3, 1, 0.75));
    assert_eq!(st.mean(), 0.25);
}

#[test]
fn category_counts_skip_out_of_range_codes() {
    for n in SIZES {
        let d = data(n, n as u64 + 5);
        for s in selections(n, 13) {
            let mut want = vec![0u64; 6];
            for c in gather(&d.codes, &s) {
                if (0..6).contains(&c) {
                    want[c as usize] += 1;
                }
            }
            assert_eq!(category_counts(&d.codes, 6, &s, false).unwrap(), want);
            assert_eq!(category_counts(&d.codes, 6, &s, true).unwrap(), want);
        }
    }
    let s = Selection::full(6);
    let u8s = [0_u8, 1, 1, 255, 2, 3];
    assert_eq!(category_counts(&u8s, 3, &s, false).unwrap(), [1, 2, 1]);
    let floats = [0.0_f64, 1.0, 1.5, f64::NAN, -1.0, 2.0];
    assert_eq!(category_counts(&floats, 3, &s, false).unwrap(), [1, 1, 1]);
    assert!(category_counts(&u8s, 0, &s, false).unwrap().is_empty());
}

#[test]
fn histograms() {
    for n in SIZES {
        let d = data(n, n as u64 + 9);
        for s in selections(n, 17) {
            let mut want = [0u64; 16];
            for v in gather(&d.v, &s) {
                if (-4.0..=4.0).contains(&v) {
                    want[(((v + 4.0) / 8.0 * 16.0) as usize).min(15)] += 1;
                }
            }
            let got = histogram(&d.v, &s, 16, (-4.0, 4.0), false).unwrap();
            // The edge correction can move a value that rounds onto an edge; the
            // fixed values below pin that down, so here only totals need to agree closely.
            assert_eq!(got.iter().sum::<u64>(), want.iter().sum());
            assert_eq!(histogram(&d.v, &s, 16, (-4.0, 4.0), true).unwrap(), got);
        }
    }
    // numpy.histogram([0, .1, .2, .3, .9, 1, 1.1], 10, (0, 1)): 0.3 falls below the edge
    // 3 * 0.1 = 0.30000000000000004.
    let s = Selection::full(7);
    let v = [0.0_f64, 0.1, 0.2, 0.3, 0.9, 1.0, 1.1];
    assert_eq!(
        histogram(&v, &s, 10, (0.0, 1.0), false).unwrap(),
        [1, 1, 2, 0, 0, 0, 0, 0, 0, 2]
    );
    assert!(histogram(&v, &s, 0, (0.0, 1.0), false).is_err());
    assert!(histogram(&v, &s, 3, (1.0, 0.0), false).is_err());
}

#[test]
fn length_mismatches_fail() {
    let s = Selection::full(3);
    let a = [1.0_f64; 4];
    assert!(column_stats(&a, &s, false).is_err());
    assert!(category_counts(&[0_i32; 2], 2, &s, false).is_err());
    assert!(histogram(&a, &s, 2, (0.0, 1.0), false).is_err());
    let c = Canvas::new((0.0, 1.0), (0.0, 1.0), 2, 2).unwrap();
    let o = Options::serial();
    assert!(aggregate_selected(Reduction::Count, &a, &a, None, &s, &c, &o).is_err());
    assert!(aggregate_selected(Reduction::Sum, &a[..3], &a[..3], None, &s, &c, &o).is_err());
    assert!(count_cat_selected(&a[..3], &a[..3], &[0; 4], 1, &s, &c, &o).is_err());
}

#[test]
fn empty_dataset_gives_a_full_size_grid() {
    let c = Canvas::new((0.0, 1.0), (0.0, 1.0), 4, 3).unwrap();
    let s = Selection::new(0);
    let e: [f64; 0] = [];
    for parallel in [false, true] {
        let o = Options {
            parallel,
            ..Options::default()
        };
        for r in Reduction::ALL {
            let g = aggregate_selected(r, &e, &e, Some(&e), &s, &c, &o).unwrap();
            let n = match &g.data {
                Output::U32(v) => v.len(),
                Output::F64(v) => v.len(),
            };
            assert_eq!(n, 12, "parallel={parallel} {r}");
        }
        let g = count_cat_selected(&e, &e, &[], 2, &s, &c, &o).unwrap();
        assert_eq!(g.data, vec![0; 24], "parallel={parallel}");
        assert_eq!(
            category_counts(&[0_i32; 0], 3, &s, parallel).unwrap(),
            vec![0; 3]
        );
        assert_eq!(
            histogram(&e, &s, 4, (0.0, 1.0), parallel).unwrap(),
            vec![0; 4]
        );
    }
}
