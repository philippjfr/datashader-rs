//! Quantized coordinates against the float32 path: exact on the dequantized coordinates,
//! within one bin of the original ones, and exact again once the visible tiles are refined.

use datashader_core::quant::{self, Quantized, DEFAULT_MIN_STEPS};
use datashader_core::{aggregate, count_cat, Canvas, Options, Reduction};

/// Deterministic clustered points far from zero, so the f64 origin matters.
fn data(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<i32>) {
    let mut s = 0x9e3779b97f4a7c15_u64;
    let mut r = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    let mut c = Vec::with_capacity(n);
    for i in 0..n {
        let k = i % 5;
        x.push(3.0e5 + k as f64 * 7.0 + r() * 3.0 + r());
        y.push(-40.0 + k as f64 * 2.0 + (r() - 0.5) * 4.0);
        v.push(r() * 100.0 - 20.0);
        c.push(k as i32);
    }
    x[7] = f64::NAN;
    y[11] = f64::INFINITY;
    (x, y, v, c)
}

/// f32 offsets from `origin`, as datashader.js uploads them.
fn offsets(v: &[f64], origin: f64) -> Vec<f32> {
    v.iter().map(|&v| (v - origin) as f32).collect()
}

const REDUCTIONS: [Reduction; 5] = [
    Reduction::Count,
    Reduction::Sum,
    Reduction::Mean,
    Reduction::Min,
    Reduction::Max,
];

#[test]
fn quantized_matches_float32_path_on_dequantized_coordinates() {
    let (x, y, v, c) = data(20_000);
    let q = quant::quantize(&x, &y).unwrap();
    let (dx, dy) = q.dequantize();
    let vf: Vec<f32> = v.iter().map(|&v| v as f32).collect();
    let views = [
        ((3.0e5, 3.0e5 + 36.0), (-45.0, -27.0), 300, 200),
        ((3.0e5 + 5.0, 3.0e5 + 9.0), (-41.0, -39.0), 640, 480),
        ((3.0e5 + 7.1, 3.0e5 + 7.2), (-38.6, -38.5), 50, 40),
    ];
    for (xr, yr, w, h) in views {
        let canvas = q.canvas(xr, yr, w, h).unwrap();
        for red in REDUCTIONS {
            let vals = red.needs_values().then_some(&v[..]);
            let got = quant::aggregate(red, &q, vals, &canvas, &Options::default()).unwrap();
            let want = aggregate(
                red,
                &dx,
                &dy,
                red.needs_values().then_some(&vf[..]),
                &canvas,
                &Options::default(),
            )
            .unwrap();
            assert_eq!(
                format!("{:?}", got),
                format!("{:?}", want),
                "{red:?} {xr:?}"
            );
        }
        let got = quant::count_cat(&q, &c, 5, &canvas, &Options::parallel()).unwrap();
        let want = count_cat(&dx, &dy, &c, 5, &canvas, &Options::default()).unwrap();
        assert_eq!(got, want);
    }
}

/// Cell (px, py) of each point under the browser rule.
fn cells(xs: &[f32], ys: &[f32], canvas: &Canvas) -> Vec<Option<(usize, usize)>> {
    xs.iter()
        .zip(ys)
        .map(|(&x, &y)| Some((canvas.x().pixel(x as f64)?, canvas.y().pixel(y as f64)?)))
        .collect()
}

#[test]
fn quantized_moves_points_at_most_one_bin_at_full_extent() {
    let (x, y, _, _) = data(50_000);
    let q = quant::quantize(&x, &y).unwrap();
    let (ox, oy) = q.origin();
    let (dx, dy) = q.dequantize();
    let (fx, fy) = (offsets(&x, ox), offsets(&y, oy));
    let canvas = q
        .canvas((ox, ox + 36.0), (oy, oy + 16.0), 1200, 800)
        .unwrap();
    let (sx, sy) = q.steps_per_pixel(&canvas);
    assert!(!q.needs_refinement(&canvas, DEFAULT_MIN_STEPS), "{sx} {sy}");
    let (a, b) = (cells(&dx, &dy, &canvas), cells(&fx, &fy, &canvas));
    let mut moved = 0;
    for (i, (a, b)) in a.iter().zip(&b).enumerate() {
        match (a, b) {
            (Some(a), Some(b)) if a != b => {
                assert!(a.0.abs_diff(b.0) <= 1 && a.1.abs_diff(b.1) <= 1, "{i}");
                moved += 1;
            }
            (Some(_), Some(_)) | (None, None) => {}
            // Only points on the canvas edge can leave or enter it.
            _ => {}
        }
    }
    // A point changes bins only within half a step of an edge: at most 1/s per axis.
    let bound = (x.len() as f64 * (1.0 / sx + 1.0 / sy)) as usize;
    assert!(moved <= bound, "{moved} moved, bound {bound}");
}

/// Dequantized offsets with the rows of the refined tiles replaced by full precision.
fn refined(q: &Quantized, x: &[f64], y: &[f64], tiles: &[u32]) -> (Vec<f32>, Vec<f32>) {
    let (mut dx, mut dy) = q.dequantize();
    let (ox, oy) = q.origin();
    for r in q.tile_rows(tiles) {
        dx[r as usize] = (x[r as usize] - ox) as f32;
        dy[r as usize] = (y[r as usize] - oy) as f32;
    }
    (dx, dy)
}

#[test]
fn refined_views_match_full_precision_exactly() {
    let (x, y, v, _) = data(50_000);
    let q = quant::quantize(&x, &y).unwrap();
    let (ox, oy) = q.origin();
    let (fx, fy) = (offsets(&x, ox), offsets(&y, oy));
    let vf: Vec<f32> = v.iter().map(|&v| v as f32).collect();
    // Deep zooms, one straddling tile borders and one at the data edge.
    let views = [
        ((ox + 7.0, ox + 7.01), (oy + 3.0, oy + 3.007), 300, 200),
        ((ox + 14.0, ox + 14.5), (oy + 8.0, oy + 8.25), 1200, 800),
        ((ox - 0.001, ox + 0.004), (oy - 0.001, oy + 0.004), 100, 100),
    ];
    for (xr, yr, w, h) in views {
        let canvas = q.canvas(xr, yr, w, h).unwrap();
        assert!(q.needs_refinement(&canvas, DEFAULT_MIN_STEPS));
        let tiles = q.visible_tiles(&canvas);
        assert!(!tiles.is_empty() && tiles.len() < 64, "{}", tiles.len());
        let (rx, ry) = refined(&q, &x, &y, &tiles);
        for red in REDUCTIONS {
            let vals = red.needs_values().then_some(&vf[..]);
            let got = aggregate(red, &rx, &ry, vals, &canvas, &Options::default()).unwrap();
            let want = aggregate(red, &fx, &fy, vals, &canvas, &Options::default()).unwrap();
            assert_eq!(format!("{got:?}"), format!("{want:?}"), "{red:?} {xr:?}");
        }
    }
}

#[test]
fn visible_tiles_cover_every_point_in_view() {
    let (x, y, _, _) = data(20_000);
    let q = quant::quantize(&x, &y).unwrap();
    let (ox, oy) = q.origin();
    let (dx, dy) = q.dequantize();
    let (fx, fy) = (offsets(&x, ox), offsets(&y, oy));
    let canvas = q
        .canvas((ox + 21.0, ox + 21.3), (oy + 6.0, oy + 6.1), 64, 64)
        .unwrap();
    let tiles = q.visible_tiles(&canvas);
    let set = quant::TileSet::from_ids(&tiles);
    let (a, b) = (cells(&dx, &dy, &canvas), cells(&fx, &fy, &canvas));
    for i in 0..x.len() {
        if a[i].is_some() || b[i].is_some() {
            assert!(set.contains(q.tile_of(i).unwrap()), "{i}");
        }
    }
    let off = q
        .canvas((ox - 10.0, ox - 5.0), (oy, oy + 1.0), 8, 8)
        .unwrap();
    assert!(q.visible_tiles(&off).is_empty());
}

#[test]
fn from_parts_validates() {
    assert!(Quantized::from_parts((0.0, 0.0), (1.0, 1.0), vec![0]).is_ok());
    assert!(Quantized::from_parts((f64::NAN, 0.0), (1.0, 1.0), vec![]).is_err());
    assert!(Quantized::from_parts((0.0, 0.0), (0.0, 1.0), vec![]).is_err());
}
