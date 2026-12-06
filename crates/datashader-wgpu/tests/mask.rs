//! Masked aggregation against datashader-core's selection aggregates. Skips without a GPU.

use std::sync::{Mutex, MutexGuard, OnceLock};

use datashader_core::selection::{aggregate_selected, count_cat_selected, Selection};
use datashader_core::{self as core, Options};
use datashader_wgpu::{
    aggregate, aggregate_filtered, count_cat_filtered, count_split, mixing_filtered, Canvas,
    Context, Error, Filter, Mask, Mixing, Points, Reduction,
};

/// The shared context, or `None` (the tests return early) without a usable adapter. GitHub's
/// macOS runners expose an "Apple Paravirtual device" that is not a real GPU; it is skipped
/// unless DATASHADER_WGPU_FORCE_TESTS is set.
/// The tests share one device, and `updating_the_mask_reuses_the_points` reads its allocation
/// counter, so they run one at a time.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn ctx() -> Option<&'static Context> {
    static CTX: OnceLock<Option<Context>> = OnceLock::new();
    CTX.get_or_init(|| match Context::new() {
        Ok(c) => {
            eprintln!("adapter: {:?}", c.adapter_info());
            let forced = std::env::var_os("DATASHADER_WGPU_FORCE_TESTS").is_some();
            if c.adapter_info().name.contains("Paravirtual") && !forced {
                eprintln!("skipping GPU tests on a paravirtual device");
                return None;
            }
            Some(c)
        }
        Err(e) => {
            eprintln!("skipping GPU tests: {e}");
            None
        }
    })
    .as_ref()
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Distance in bins from `v` to the nearest bin edge of `axis`, in f64.
fn edge_distance(axis: &core::Axis, v: f64) -> f64 {
    let f = v * axis.scale() + axis.translate();
    (f - f.round()).abs()
}

/// Points spread over a canvas offset far from zero, with values exact in f32 and some NaN
/// coordinates, NaN values and out-of-range points. Points within 1e-3 bins of an edge are
/// dropped, since the GPU maps in f32 and may put them one bin away.
fn dataset(n: usize, canvas: &Canvas, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<i32>) {
    let mut rng = Rng(seed);
    let (cx, cy) = (canvas.x(), canvas.y());
    let (mut x, mut y, mut v, mut c) = (vec![], vec![], vec![], vec![]);
    while x.len() < n {
        // 5% outside the range on each side.
        let px = cx.lo() + (rng.next() * 1.1 - 0.05) * (cx.hi() - cx.lo());
        let py = cy.lo() + (rng.next() * 1.1 - 0.05) * (cy.hi() - cy.lo());
        let r = rng.next();
        if edge_distance(cx, px) < 1e-3 || edge_distance(cy, py) < 1e-3 {
            continue;
        }
        let (px, py) = if r < 0.01 { (f64::NAN, py) } else { (px, py) };
        let val = ((rng.next() - 0.3) * 100.0) as f32 as f64;
        x.push(px);
        y.push(py);
        v.push(if r > 0.99 { f64::NAN } else { val });
        c.push((rng.next() * 12.0) as i32 - 1);
    }
    // Points exactly on the upper bounds fold into the last bin.
    x.push(cx.hi());
    y.push(cy.hi());
    v.push(1.0);
    c.push(0);
    (x, y, v, c)
}

fn canvases() -> Vec<Canvas> {
    vec![
        Canvas::new((0.0, 1.0), (0.0, 1.0), 64, 48).unwrap(),
        Canvas::new((1000.0, 1010.0), (-5.0, 3.0), 300, 200).unwrap(),
        Canvas::new((-1.0e6, 2.0e6), (40.0, 41.0), 801, 599).unwrap(),
    ]
}

/// Empty, full, a contiguous range, sparse and dense random selections of `n` rows.
fn selections(n: usize, seed: u64) -> Vec<Selection> {
    let mut rng = Rng(seed);
    let mut range = Selection::new(n);
    range.set_range(n / 3..2 * n / 3 + 7, true);
    let flags = |p: f64, rng: &mut Rng| (0..n).map(|_| rng.next() < p).collect::<Vec<_>>();
    vec![
        Selection::new(n),
        Selection::full(n),
        range,
        Selection::from_bools(&flags(0.01, &mut rng)),
        Selection::from_bools(&flags(0.6, &mut rng)),
    ]
}

fn check(red: Reduction, got: &core::Grid, want: &core::Grid, step: f64, what: &str) {
    assert_eq!(got.shape(), want.shape(), "{what}");
    match red {
        Reduction::Count => assert_eq!(got.data, want.data, "{what}"),
        Reduction::Min | Reduction::Max => {
            let bits = |g: &core::Grid| {
                g.data
                    .as_f64()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(got), bits(want), "{what}");
        }
        _ => {
            let tol = if red == Reduction::Sum {
                200_001.0 * step
            } else {
                step
            };
            let (g, w) = (got.data.as_f64().unwrap(), want.data.as_f64().unwrap());
            for (i, (a, b)) in g.iter().zip(w).enumerate() {
                if b.is_nan() {
                    assert!(a.is_nan(), "{what} cell {i}: gpu {a}, core NaN");
                } else {
                    assert!((a - b).abs() <= tol, "{what} cell {i}: gpu {a}, core {b}");
                }
            }
        }
    }
}

#[test]
fn filtered_reductions_match_core() {
    let _serial = serial();
    let Some(ctx) = ctx() else { return };
    for (i, canvas) in canvases().iter().enumerate() {
        let (x, y, v, _) = dataset(200_000, canvas, 31 + i as u64);
        let pts = Points::new(ctx, &x, &y, Some(&v)).unwrap();
        let step = v
            .iter()
            .filter(|v| v.is_finite())
            .fold(0.0_f64, |m, v| m.max(v.abs()))
            / 2f64.powi(61);
        for (k, sel) in selections(x.len(), 7 + i as u64).iter().enumerate() {
            let mask = Mask::new(ctx, sel).unwrap();
            for (side, filter, rows) in [
                ("selected", Filter::Selected(&mask), sel.clone()),
                ("unselected", Filter::Unselected(&mask), sel.not()),
            ] {
                for red in Reduction::ALL {
                    let want = aggregate_selected(
                        red,
                        &x,
                        &y,
                        Some(&v),
                        &rows,
                        canvas,
                        &Options::parallel(),
                    );
                    let (got, _) = aggregate_filtered(ctx, &pts, red, canvas, filter).unwrap();
                    let what = format!("{red} {side} sel={k} canvas={i}");
                    check(red, &got, &want.unwrap(), step, &what);
                }
            }
        }
    }
}

#[test]
fn filtered_count_cat_mixing_and_split_match_core() {
    let _serial = serial();
    let Some(ctx) = ctx() else { return };
    for (i, canvas) in canvases().iter().enumerate() {
        let (x, y, _, c) = dataset(200_000, canvas, 41 + i as u64);
        let plain = Points::new(ctx, &x, &y, None).unwrap();
        let pts = Points::new(ctx, &x, &y, None)
            .unwrap()
            .with_codes(ctx, &c)
            .unwrap();
        for (k, sel) in selections(x.len(), 17 + i as u64).iter().enumerate() {
            let mask = Mask::new(ctx, sel).unwrap();
            let o = Options::parallel();
            for (filter, rows) in [
                (Filter::Selected(&mask), sel.clone()),
                (Filter::Unselected(&mask), sel.not()),
            ] {
                let (got, _) = count_cat_filtered(ctx, &pts, 10, canvas, filter).unwrap();
                let want = count_cat_selected(&x, &y, &c, 10, &rows, canvas, &o).unwrap();
                assert_eq!(got, want, "count_cat {filter:?} sel={k} canvas={i}");
                for m in Mixing::ALL {
                    let (got, _) = mixing_filtered(ctx, &pts, 10, canvas, m, filter).unwrap();
                    let got = got.data.into_f64();
                    let want = want.mixing(m).data.into_f64();
                    assert_eq!(got.len(), want.len());
                    for (j, (a, b)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (a - b).abs() <= 2e-6 || (a.is_nan() && b.is_nan()),
                            "{m} {filter:?} sel={k} canvas={i} [{j}]: {a} != {b}"
                        );
                    }
                }
            }
            let want = core::selection::count_split(&x, &y, sel, canvas, &o).unwrap();
            // The split needs no codes, and ignores them when the points have some.
            for p in [&plain, &pts] {
                let (got, _) = count_split(ctx, p, canvas, &mask).unwrap();
                assert_eq!(got, want, "count_split sel={k} canvas={i}");
            }
        }
    }
}

#[test]
fn updating_the_mask_reuses_the_points() {
    let _serial = serial();
    let Some(ctx) = ctx() else { return };
    let canvas = &canvases()[0];
    let (x, y, _, _) = dataset(10_000, canvas, 3);
    let n = x.len();
    let pts = Points::new(ctx, &x, &y, None).unwrap();
    let mut mask = Mask::new(ctx, &Selection::new(n)).unwrap();
    let count = |m: &Mask| {
        let r = aggregate_filtered(ctx, &pts, Reduction::Count, canvas, Filter::Selected(m));
        r.unwrap().0.data.as_u32().unwrap().iter().sum::<u32>()
    };
    assert_eq!(count(&mask), 0);
    let allocated = ctx.allocated();
    mask.update(ctx, &Selection::full(n)).unwrap();
    assert_eq!(ctx.allocated(), allocated);
    let (all, _) = aggregate(ctx, &pts, Reduction::Count, canvas).unwrap();
    assert_eq!(count(&mask), all.data.as_u32().unwrap().iter().sum::<u32>());
    assert!(mask.update(ctx, &Selection::new(n + 1)).is_err());
}

#[test]
fn mask_length_must_match_points() {
    let _serial = serial();
    let Some(ctx) = ctx() else { return };
    let canvas = &canvases()[0];
    let pts = Points::new(ctx, &[0.5_f64; 40], &[0.5_f64; 40], None).unwrap();
    let mask = Mask::new(ctx, &Selection::full(39)).unwrap();
    let r = aggregate_filtered(ctx, &pts, Reduction::Count, canvas, Filter::Selected(&mask));
    assert!(matches!(r, Err(Error::Core(_))), "{r:?}");
    assert!(count_split(ctx, &pts, canvas, &mask).is_err());
    // An empty mask over no points is fine.
    let none = Points::new(ctx, &[] as &[f64], &[], None).unwrap();
    let mask = Mask::new(ctx, &Selection::new(0)).unwrap();
    let (g, _) = count_split(ctx, &none, canvas, &mask).unwrap();
    assert!(g.data.iter().all(|&c| c == 0));
}

#[test]
fn mixing_needs_codes_and_a_valid_ncat() {
    let _serial = serial();
    let Some(ctx) = ctx() else { return };
    let canvas = &canvases()[0];
    let plain = Points::new(ctx, &[0.5_f64; 4], &[0.5_f64; 4], None).unwrap();
    let r = mixing_filtered(ctx, &plain, 2, canvas, Mixing::Entropy, Filter::All);
    assert!(matches!(r, Err(Error::Unsupported(_))), "{r:?}");
    let pts = plain.with_codes(ctx, &[0, 1, 1, 1]).unwrap();
    for ncat in [0, datashader_wgpu::MAX_CATEGORIES + 1] {
        let r = mixing_filtered(ctx, &pts, ncat, canvas, Mixing::Purity, Filter::All);
        assert!(
            matches!(r, Err(Error::Unsupported(_))),
            "ncat {ncat}: {r:?}"
        );
    }
}
