//! Parity with datashader-core. Skips when there is no GPU adapter (as on CI runners).

use std::sync::OnceLock;

use datashader_core::{self as core, Options};
use datashader_wgpu::{aggregate, count_cat, Canvas, Context, Error, Points, Reduction, SumMode};

/// The shared context, or `None` (the tests return early) without a usable adapter. GitHub's
/// macOS runners expose an "Apple Paravirtual device" that is not a real GPU; it is skipped
/// unless DATASHADER_WGPU_FORCE_TESTS is set.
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

fn max_abs(v: &[f64]) -> f64 {
    v.iter()
        .filter(|v| v.is_finite())
        .fold(0.0, |m, v| m.max(v.abs()))
}

fn assert_same(got: &core::Grid, want: &core::Grid, what: &str) {
    assert_eq!(got.shape(), want.shape(), "{what}");
    let (g, w) = (got.data.as_u32().unwrap(), want.data.as_u32().unwrap());
    let bad = g.iter().zip(w).filter(|(a, b)| a != b).count();
    let first = g.iter().zip(w).position(|(a, b)| a != b);
    assert_eq!(bad, 0, "{what}: {bad} cells differ, first at {first:?}");
}

fn assert_close(red: &str, gpu: &[f64], cpu: &[f64], tol: f64) {
    assert_eq!(gpu.len(), cpu.len());
    for (i, (g, c)) in gpu.iter().zip(cpu).enumerate() {
        if c.is_nan() {
            assert!(g.is_nan(), "{red} cell {i}: gpu {g}, core NaN");
        } else {
            assert!(
                (g - c).abs() <= tol,
                "{red} cell {i}: gpu {g}, core {c}, tol {tol}"
            );
        }
    }
}

#[test]
fn count_matches_core() {
    let Some(ctx) = ctx() else { return };
    for (i, canvas) in canvases().iter().enumerate() {
        let (x, y, v, _) = dataset(200_000, canvas, 1 + i as u64);
        let pts = Points::new(ctx, &x, &y, None).unwrap();
        let (grid, _) = aggregate(ctx, &pts, Reduction::Count, canvas, SumMode::Fixed).unwrap();
        let want = core::aggregate(Reduction::Count, &x, &y, None, canvas, &Options::parallel());
        assert_same(&grid, &want.unwrap(), &format!("count on canvas {i}"));

        // With values, count skips NaN values like ds.count('v').
        let pts = Points::new(ctx, &x, &y, Some(&v)).unwrap();
        let (grid, _) = aggregate(ctx, &pts, Reduction::Count, canvas, SumMode::Fixed).unwrap();
        let want = core::aggregate(
            Reduction::Count,
            &x,
            &y,
            Some(&v),
            canvas,
            &Options::parallel(),
        );
        assert_same(&grid, &want.unwrap(), &format!("count('v') on canvas {i}"));
    }
}

#[test]
fn f32_inputs_match_core() {
    let Some(ctx) = ctx() else { return };
    let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 333, 77).unwrap();
    let (x, y, _, _) = dataset(100_000, &canvas, 9);
    let x: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let y: Vec<f32> = y.iter().map(|&v| v as f32).collect();
    let pts = Points::new(ctx, &x, &y, None).unwrap();
    let (grid, _) = aggregate(ctx, &pts, Reduction::Count, &canvas, SumMode::Fixed).unwrap();
    let want = core::aggregate(
        Reduction::Count,
        &x,
        &y,
        None,
        &canvas,
        &Options::parallel(),
    );
    let want = want.unwrap();
    // The f32 casts can move a point onto an edge again, so allow a handful of misses.
    let diff: u32 = grid
        .data
        .as_u32()
        .unwrap()
        .iter()
        .zip(want.data.as_u32().unwrap())
        .map(|(a, b)| a.abs_diff(*b))
        .sum();
    assert!(diff <= 10, "{diff} points binned differently");
}

#[test]
fn sum_mean_min_max_match_core() {
    let Some(ctx) = ctx() else { return };
    for (i, canvas) in canvases().iter().enumerate() {
        let (x, y, v, _) = dataset(200_000, canvas, 11 + i as u64);
        let pts = Points::new(ctx, &x, &y, Some(&v)).unwrap();
        let step = max_abs(&v) / 2f64.powi(30);
        for red in [
            Reduction::Sum,
            Reduction::Mean,
            Reduction::Min,
            Reduction::Max,
        ] {
            let want = core::aggregate(red, &x, &y, Some(&v), canvas, &Options::parallel());
            let want = want.unwrap();
            let want = want.data.as_f64().unwrap();
            let (grid, rep) = aggregate(ctx, &pts, red, canvas, SumMode::Fixed).unwrap();
            assert_eq!(rep.dropped, 0);
            let got = grid.data.as_f64().unwrap();
            match red {
                // Values are exact in f32, so min and max are exact.
                Reduction::Min | Reduction::Max => assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{red} on canvas {i}"
                ),
                // Fixed point: each value is off by at most half a quantization step.
                Reduction::Sum => {
                    let per_cell = 200_000.0; // bound on points in any cell
                    assert_close("sum", got, want, per_cell * step);
                }
                _ => assert_close("mean", got, want, step),
            }

            if matches!(red, Reduction::Sum | Reduction::Mean) {
                let (grid, rep) = aggregate(ctx, &pts, red, canvas, SumMode::CasF32).unwrap();
                assert_eq!(rep.dropped, 0);
                let got = grid.data.as_f64().unwrap();
                // f32 accumulation: relative to the largest |value| times points per cell.
                let tol = 1e-5 * max_abs(want).max(100.0);
                assert_close(&format!("{red} (cas)"), got, want, tol);
            }
        }
    }
}

#[test]
fn fixed_sum_is_exact_under_contention() {
    let Some(ctx) = ctx() else { return };
    let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 4, 4).unwrap();
    let n = 1_000_000;
    let x = vec![0.1_f64; n];
    let y = vec![0.1_f64; n];
    // Alternating signs exercise the carry and the sign extension.
    let v: Vec<f64> = (0..n)
        .map(|i| if i % 3 == 0 { -2.5 } else { 1.25 })
        .collect();
    let pts = Points::new(ctx, &x, &y, Some(&v)).unwrap();
    let (grid, _) = aggregate(ctx, &pts, Reduction::Sum, &canvas, SumMode::Fixed).unwrap();
    let want: f64 = v.iter().sum();
    assert_eq!(grid.data.as_f64().unwrap()[0], want);
    let (grid, _) = aggregate(ctx, &pts, Reduction::Mean, &canvas, SumMode::Fixed).unwrap();
    assert_eq!(grid.data.as_f64().unwrap()[0], want / n as f64);
}

#[test]
fn count_cat_matches_core() {
    let Some(ctx) = ctx() else { return };
    for (i, canvas) in canvases().iter().enumerate() {
        let (x, y, _, c) = dataset(200_000, canvas, 21 + i as u64);
        let pts = Points::new(ctx, &x, &y, None)
            .unwrap()
            .with_codes(ctx, &c)
            .unwrap();
        let (grid, _) = count_cat(ctx, &pts, 10, canvas).unwrap();
        let want = core::count_cat(&x, &y, &c, 10, canvas, &Options::parallel()).unwrap();
        assert_eq!(grid, want, "count_cat on canvas {i}");
    }
}

#[test]
fn empty_and_missing_inputs() {
    let Some(ctx) = ctx() else { return };
    let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 3, 2).unwrap();
    let pts = Points::new::<f64>(ctx, &[], &[], None).unwrap();
    let (grid, _) = aggregate(ctx, &pts, Reduction::Count, &canvas, SumMode::Fixed).unwrap();
    assert_eq!(grid.data.as_u32(), Some(&[0; 6][..]));
    assert!(matches!(
        aggregate(ctx, &pts, Reduction::Mean, &canvas, SumMode::Fixed),
        Err(Error::Core(core::Error::MissingValues(Reduction::Mean)))
    ));
    assert!(matches!(
        Points::new(ctx, &[0.0_f64], &[0.0, 1.0], None),
        Err(Error::Core(core::Error::LengthMismatch { .. }))
    ));
    assert!(matches!(
        count_cat(ctx, &pts, 4, &canvas),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn memory_limit_refuses_before_allocating() {
    // Its own context, so the lowered limit does not affect tests running in parallel.
    if ctx().is_none() {
        return;
    }
    let ctx = &Context::new().unwrap();
    let x = vec![0.5_f64; 10_000];
    let held = ctx.allocated();
    ctx.set_memory_limit(held + 64 * 1024);
    let err = Points::new(ctx, &x, &x, Some(&x)).unwrap_err();
    ctx.set_memory_limit(datashader_wgpu::DEFAULT_MEMORY_LIMIT);
    assert!(matches!(err, Error::Memory(_)), "{err}");
    assert_eq!(ctx.allocated(), held);

    // A count_cat grid larger than the device's storage binding limit is refused too.
    let pts = Points::new(ctx, &x[..1], &x[..1], None)
        .unwrap()
        .with_codes(ctx, &[0])
        .unwrap();
    let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 16000, 12000).unwrap();
    let err = count_cat(ctx, &pts, 256, &canvas).unwrap_err();
    assert!(
        matches!(err, Error::Memory(_) | Error::Unsupported(_)),
        "{err}"
    );
}

#[test]
fn infinite_values() {
    let Some(ctx) = ctx() else { return };
    let canvas = Canvas::new((0.0, 4.0), (0.0, 1.0), 4, 1).unwrap();
    // Cell 0: finite only, 1: +inf, 2: -inf, 3: both.
    let x = [0.5, 0.5, 1.5, 1.5, 2.5, 2.5, 3.5, 3.5, 3.5];
    let y = [0.5; 9];
    let inf = f64::INFINITY;
    let v = [1.0, -3.0, 2.0, inf, -inf, 5.0, inf, -inf, 1.0];
    let pts = Points::new(ctx, &x, &y, Some(&v)).unwrap();
    for red in [Reduction::Sum, Reduction::Mean] {
        let want = core::aggregate(red, &x, &y, Some(&v), &canvas, &Options::serial()).unwrap();
        let want = want.data.as_f64().unwrap();
        for mode in [SumMode::Fixed, SumMode::CasF32] {
            let (grid, _) = aggregate(ctx, &pts, red, &canvas, mode).unwrap();
            let got = grid.data.as_f64().unwrap();
            assert_eq!(&got[..3], &want[..3], "{red} {mode:?}");
            // inf + -inf is NaN, like numpy's nansum. Core, like datashader, treats a NaN
            // accumulator as empty and restarts at the next value, so its result depends on
            // the order of the points.
            assert!(got[3].is_nan(), "{red} {mode:?}: {}", got[3]);
        }
    }
}
