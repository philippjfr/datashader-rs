//! The browser pixel rule (`Axis::browser`) against datashader.js's CPU loop, written here as
//! JavaScript computes it: float64 operations rounded with `Math.fround` after each step.

use datashader_core::{
    aggregate, count_cat, Axis, Canvas, Error, Options, Output, Reduction, Strategy,
};

fn fround(v: f64) -> f64 {
    v as f32 as f64
}

/// `aggregateCpu` in datashader.js for one axis: offsets `px` are float32 values.
fn js_bin(px: f32, lo: f64, hi: f64, n: usize, origin: f64) -> Option<usize> {
    let (xlo, xhi) = (fround(lo - origin), fround(hi - origin));
    let sx = fround(n as f64 / (hi - lo));
    let px = px as f64;
    if !(xlo <= px && px <= xhi) {
        return None;
    }
    let f = fround(fround(px - xlo) * sx).floor();
    Some(f.max(0.0).min((n - 1) as f64) as usize)
}

/// Offsets on, just below and just above every pixel edge of the view, plus a spread of
/// float32 neighbours, as float32 offsets from `origin`.
fn edge_offsets(lo: f64, hi: f64, n: usize, origin: f64) -> Vec<f32> {
    let mut out = Vec::new();
    for k in 0..=n {
        let e = lo + k as f64 * ((hi - lo) / n as f64) - origin;
        let base = (e as f32).to_bits().saturating_sub(3);
        out.extend((0..7).map(|d| f32::from_bits(base + d)));
    }
    out
}

const VIEWS: [(f64, f64, usize, f64); 6] = [
    (-4.0, 4.0, 500, -4.0),
    (-0.5, 2.5, 500, -3.97),
    (0.3, 3.3, 997, -4.21),
    (1.15, 1.2, 400, -4.0),
    (1e6 - 0.5, 1e6 + 2.5, 800, 1e6 - 4.1),
    (-2.7, -0.9, 3, -2.7),
];

#[test]
fn browser_axis_matches_datashader_js() {
    let mut differs_from_f64 = 0;
    for (lo, hi, n, origin) in VIEWS {
        let ax = Axis::browser(lo, hi, n, origin).unwrap();
        let exact = Axis::new(lo, hi, n).unwrap();
        assert!(ax.is_browser() && !exact.is_browser());
        for px in edge_offsets(lo, hi, n, origin) {
            let want = js_bin(px, lo, hi, n, origin);
            assert_eq!(
                ax.pixel(px as f64),
                want,
                "view ({lo}, {hi}, {n}, {origin}) offset {px:e}"
            );
            differs_from_f64 += (exact.pixel(px as f64 + origin) != want) as usize;
        }
        assert_eq!(ax.pixel(f64::NAN), None);
    }
    // The fixture is only useful if it reaches points where the two rules disagree.
    assert!(differs_from_f64 > 100, "{differs_from_f64}");
}

#[test]
fn browser_axis_errors() {
    assert_eq!(Axis::browser(0.0, 1.0, 0, 0.0), Err(Error::NoBins));
    assert!(Axis::browser(1.0, 1.0, 4, 0.0).is_err());
    assert!(Axis::browser(0.0, 1.0, 4, f64::NAN).is_err());
    // A float32 scale that overflows.
    assert!(Axis::browser(0.0, 1e-300, 4, 0.0).is_err());
}

/// Every strategy bins through the axis, so all of them give the browser rule's aggregate.
#[test]
fn browser_canvas_same_for_every_strategy() {
    let (lo, hi, w, origin) = VIEWS[1];
    let mut xs = edge_offsets(lo, hi, w, origin);
    let n = xs.len();
    // Repeat to give the parallel strategies more than one chunk.
    for _ in 0..40 {
        xs.extend_from_within(0..n);
    }
    let ys: Vec<f32> = (0..xs.len())
        .map(|i| ((i * 7919) % 1000) as f32 / 400.0)
        .collect();
    let vs: Vec<f32> = (0..xs.len()).map(|i| (i % 13) as f32 - 6.0).collect();
    let codes: Vec<i32> = (0..xs.len()).map(|i| (i % 5) as i32 - 1).collect();
    let canvas = Canvas::browser((lo, hi), (-0.4, 2.1), w, 300, (origin, -0.4)).unwrap();

    let mut want = vec![0u32; w * 300];
    for (&x, &y) in xs.iter().zip(&ys) {
        if let (Some(px), Some(py)) = (
            js_bin(x, lo, hi, w, origin),
            js_bin(y, -0.4, 2.1, 300, -0.4),
        ) {
            want[py * w + px] += 1;
        }
    }
    for strategy in [
        "grid",
        "grid_u8",
        "tiled",
        "tiled_u16:stripes=3,tile_bytes=1,round=7",
        "auto",
    ] {
        let strategy: Strategy = strategy.parse().unwrap();
        for parallel in [false, true] {
            let opts = Options { parallel, strategy };
            let out = aggregate(Reduction::Count, &xs, &ys, None, &canvas, &opts)
                .unwrap_or_else(|e| panic!("{strategy:?} parallel={parallel}: {e}"));
            assert_eq!(
                out.data,
                Output::U32(want.clone()),
                "{strategy:?} parallel={parallel}"
            );
        }
    }
    let base = aggregate(
        Reduction::Sum,
        &xs,
        &ys,
        Some(&vs),
        &canvas,
        &Options::serial(),
    )
    .unwrap();
    let par = aggregate(
        Reduction::Sum,
        &xs,
        &ys,
        Some(&vs),
        &canvas,
        &Options::parallel(),
    )
    .unwrap();
    let (Output::F64(base), Output::F64(par)) = (base.data, par.data) else {
        panic!("sum gives float64");
    };
    assert!(base
        .iter()
        .zip(&par)
        .all(|(a, b)| a == b || (a.is_nan() && b.is_nan())));
    let cats = count_cat(&xs, &ys, &codes, 3, &canvas, &Options::parallel()).unwrap();
    let total: u32 = cats.data.iter().sum();
    let valid = xs
        .iter()
        .zip(&ys)
        .zip(&codes)
        .filter(|((&x, &y), &c)| {
            (0..3).contains(&c)
                && js_bin(x, lo, hi, w, origin).is_some()
                && js_bin(y, -0.4, 2.1, 300, -0.4).is_some()
        })
        .count();
    assert_eq!(total as usize, valid);
}
