//! Quantized points on the GPU: exact against datashader-core's quantized aggregates, and
//! refined views exact against the full-precision upload. Skips without a GPU.

use std::sync::OnceLock;

use datashader_core::quant::{self, Quantized, TileSet, DEFAULT_MIN_STEPS};
use datashader_core::Options;
use datashader_wgpu::{aggregate, count_cat, Context, Error, Points, Reduction};

fn ctx() -> Option<&'static Context> {
    static CTX: OnceLock<Option<Context>> = OnceLock::new();
    CTX.get_or_init(|| match Context::new() {
        Ok(c) => {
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

/// Clustered points far from zero, values exact in f32, a few NaN coordinates and values.
fn data(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<i32>) {
    let mut s = 0x2545f4914f6cdd1d_u64;
    let mut r = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut x, mut y, mut v, mut c) = (vec![], vec![], vec![], vec![]);
    for i in 0..n {
        let k = i % 5;
        x.push(3.0e5 + k as f64 * 7.0 + r() * 3.0 + r());
        y.push(-40.0 + k as f64 * 2.0 + (r() - 0.5) * 4.0);
        v.push(((r() * 200.0 - 50.0) as f32) as f64);
        c.push(k as i32);
    }
    x[7] = f64::NAN;
    y[11] = f64::NAN;
    v[13] = f64::NAN;
    (x, y, v, c)
}

const REDUCTIONS: [Reduction; 5] = [
    Reduction::Count,
    Reduction::Sum,
    Reduction::Mean,
    Reduction::Min,
    Reduction::Max,
];

fn same(a: &datashader_core::Output, b: &datashader_core::Output, exact_sums: bool, what: &str) {
    use datashader_core::Output;
    match (a, b) {
        (Output::U32(a), Output::U32(b)) => assert_eq!(a, b, "{what}"),
        (Output::F64(a), Output::F64(b)) => {
            assert_eq!(a.len(), b.len());
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                let ok = (x.is_nan() && y.is_nan())
                    || x == y
                    || (!exact_sums && (x - y).abs() <= 1e-5 * x.abs().max(y.abs()));
                assert!(ok, "{what} cell {i}: {x} vs {y}");
            }
        }
        _ => panic!("{what}: different output types"),
    }
}

#[test]
fn quantized_matches_core() {
    let Some(ctx) = ctx() else { return };
    let (x, y, v, c) = data(200_000);
    let q = quant::quantize(&x, &y).unwrap();
    let pts = Points::quantized(ctx, &q, Some(&v))
        .unwrap()
        .with_codes(ctx, &c)
        .unwrap();
    assert!(pts.is_quantized());
    let (ox, oy) = q.origin();
    let views = [
        ((ox, ox + 36.0), (oy, oy + 16.0), 1200, 800),
        ((ox + 5.0, ox + 9.0), (oy + 1.0, oy + 3.0), 640, 480),
        ((ox + 7.1, ox + 7.2), (oy + 2.4, oy + 2.5), 50, 40),
    ];
    for (xr, yr, w, h) in views {
        let canvas = q.canvas(xr, yr, w, h).unwrap();
        for red in REDUCTIONS {
            let want = quant::aggregate(red, &q, Some(&v), &canvas, &Options::default()).unwrap();
            let (got, _) = aggregate(ctx, &pts, red, &canvas).unwrap();
            // Sums are fixed point on the GPU and f64 in core.
            same(&got.data, &want.data, false, &format!("{red:?} {xr:?}"));
        }
        let want = quant::count_cat(&q, &c, 5, &canvas, &Options::default()).unwrap();
        let (got, _) = count_cat(ctx, &pts, 5, &canvas).unwrap();
        assert_eq!(got, want, "count_cat {xr:?}");
    }
}

#[test]
fn refined_views_match_full_precision_upload() {
    let Some(ctx) = ctx() else { return };
    let (x, y, v, c) = data(200_000);
    let q = quant::quantize(&x, &y).unwrap();
    let mut pts = Points::quantized(ctx, &q, Some(&v))
        .unwrap()
        .with_codes(ctx, &c)
        .unwrap();
    let full = Points::with_origin(ctx, &x, &y, Some(&v), Some(q.origin()))
        .unwrap()
        .with_codes(ctx, &c)
        .unwrap();
    let (ox, oy) = q.origin();
    // Deep zooms inside clusters (the second one straddles tile borders), one at the data
    // minimum, and one with bins narrower than the f32 spacing of the offsets, where the
    // refined rows need their residuals.
    let views = [
        ((ox + 9.0, ox + 9.01), (oy + 4.0, oy + 4.007), 300, 200),
        ((ox + 16.0, ox + 16.5), (oy + 6.0, oy + 6.25), 1200, 800),
        ((ox - 0.001, ox + 0.004), (oy - 0.001, oy + 0.004), 100, 100),
        (
            (ox + 30.0, ox + 30.00001),
            (oy + 10.0, oy + 10.00001),
            64,
            64,
        ),
    ];
    for (xr, yr, w, h) in views {
        let canvas = q.canvas(xr, yr, w, h).unwrap();
        assert!(q.needs_refinement(&canvas, DEFAULT_MIN_STEPS));
        let tiles = q.visible_tiles(&canvas);
        let rows = q.tile_rows(&tiles);
        let rx: Vec<f64> = rows.iter().map(|&r| x[r as usize]).collect();
        let ry: Vec<f64> = rows.iter().map(|&r| y[r as usize]).collect();
        pts.refine(ctx, &tiles, &rows, &rx, &ry).unwrap();
        assert_eq!(pts.refined_tiles(), tiles);
        if xr.0 > ox {
            assert!(!rows.is_empty(), "{xr:?}");
            assert_eq!(pts.precise(&canvas), full.precise(&canvas), "{xr:?}");
        }
        for red in REDUCTIONS {
            let (got, _) = aggregate(ctx, &pts, red, &canvas).unwrap();
            let (want, _) = aggregate(ctx, &full, red, &canvas).unwrap();
            same(&got.data, &want.data, true, &format!("{red:?} {xr:?}"));
        }
        let (got, _) = count_cat(ctx, &pts, 5, &canvas).unwrap();
        let (want, _) = count_cat(ctx, &full, 5, &canvas).unwrap();
        assert_eq!(got, want, "count_cat {xr:?}");
    }
    // Dropping the refinement gives the plain quantized aggregate again.
    pts.refine::<f64>(ctx, &[], &[], &[], &[]).unwrap();
    let canvas = q
        .canvas((ox + 16.0, ox + 16.5), (oy + 6.0, oy + 6.25), 1200, 800)
        .unwrap();
    // Points has values, so the GPU counts non-NaN values, as core does when given them.
    let want =
        quant::aggregate(Reduction::Count, &q, Some(&v), &canvas, &Options::default()).unwrap();
    let (got, _) = aggregate(ctx, &pts, Reduction::Count, &canvas).unwrap();
    assert_eq!(got.data, want.data);
    assert!(want.data.as_u32().unwrap().iter().sum::<u32>() > 0);
}

#[test]
fn quantized_points_take_four_bytes_a_point() {
    if ctx().is_none() {
        return;
    }
    // Its own context: other tests allocate on the shared one in parallel.
    let ctx = &Context::new().unwrap();
    let (x, y, _, _) = data(100_000);
    let q = quant::quantize(&x, &y).unwrap();
    let before = ctx.allocated();
    let pts = Points::quantized::<f64>(ctx, &q, None).unwrap();
    let bytes = ctx.allocated() - before;
    // Codes, the tile bitmask and three 4-byte placeholders.
    assert_eq!(bytes, 4 * (x.len() + TileSet::WORDS) + 12);
    drop(pts);
}

#[test]
fn refine_validates() {
    let Some(ctx) = ctx() else { return };
    let q = Quantized::from_parts((0.0, 0.0), (1.0, 1.0), vec![0, 1 | 1 << 16]).unwrap();
    let mut pts = Points::quantized::<f64>(ctx, &q, None).unwrap();
    assert!(pts.refine(ctx, &[0], &[2], &[0.0], &[0.0]).is_err());
    assert!(pts
        .refine(ctx, &[quant::TILES], &[0], &[0.0], &[0.0])
        .is_err());
    assert!(pts.refine(ctx, &[0], &[0], &[0.0, 1.0], &[0.0]).is_err());
    let mut full = Points::new(ctx, &[0.0_f64], &[0.0], None).unwrap();
    assert!(matches!(
        full.refine(ctx, &[0], &[0], &[0.0], &[0.0]),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn failed_refine_does_not_drop_points() {
    if ctx().is_none() {
        return;
    }
    let ctx = &Context::new().unwrap();
    let (x, y, _, _) = data(20_000);
    let q = quant::quantize(&x, &y).unwrap();
    let mut pts = Points::quantized::<f64>(ctx, &q, None).unwrap();
    let (ox, oy) = q.origin();
    let canvas = q
        .canvas((ox - 1.0, ox + 40.0), (oy - 1.0, oy + 20.0), 64, 64)
        .unwrap();
    let sum = |pts: &Points| -> u32 {
        aggregate(ctx, pts, Reduction::Count, &canvas)
            .unwrap()
            .0
            .data
            .as_u32()
            .unwrap()
            .iter()
            .sum()
    };
    let base = sum(&pts);
    assert!(base > 0);

    let all_tiles = q.visible_tiles(&canvas);
    let t0 = all_tiles
        .iter()
        .copied()
        .find(|&t| !q.tile_rows(&[t]).is_empty())
        .unwrap();
    let rows0 = q.tile_rows(&[t0]);
    let rx0: Vec<f64> = rows0.iter().map(|&r| x[r as usize]).collect();
    let ry0: Vec<f64> = rows0.iter().map(|&r| y[r as usize]).collect();
    pts.refine(ctx, &[t0], &rows0, &rx0, &ry0).unwrap();
    assert_eq!(sum(&pts), base);

    let rows_all = q.tile_rows(&all_tiles);
    let rx_all: Vec<f64> = rows_all.iter().map(|&r| x[r as usize]).collect();
    let ry_all: Vec<f64> = rows_all.iter().map(|&r| y[r as usize]).collect();
    ctx.set_memory_limit(ctx.allocated() + 16);
    assert!(matches!(
        pts.refine(ctx, &all_tiles, &rows_all, &rx_all, &ry_all),
        Err(Error::Memory(_))
    ));
    ctx.set_memory_limit(usize::MAX);
    assert_eq!(sum(&pts), base);
}

#[test]
fn timer_survives_run_error() {
    if ctx().is_none() {
        return;
    }
    let ctx1 = Context::new().unwrap();
    let ctx2 = Context::new().unwrap();
    let pts = Points::new(&ctx1, &[0.5_f64], &[0.5], None).unwrap();
    let canvas = datashader_core::Canvas::new((0.0, 1.0), (0.0, 1.0), 4, 4).unwrap();
    let (_, rep) = aggregate(&ctx1, &pts, Reduction::Count, &canvas).unwrap();
    if rep.kernel_ms.is_none() {
        return;
    }
    let foreign_mask =
        datashader_wgpu::Mask::new(&ctx2, &datashader_core::selection::Selection::full(1)).unwrap();
    assert!(datashader_wgpu::aggregate_filtered(
        &ctx1,
        &pts,
        Reduction::Count,
        &canvas,
        datashader_wgpu::Filter::Selected(&foreign_mask)
    )
    .is_err());
    let (_, rep_after) = aggregate(&ctx1, &pts, Reduction::Count, &canvas).unwrap();
    assert!(
        rep_after.kernel_ms.is_some(),
        "timestamp timer was lost after an error in run()"
    );
}
