//! Parity of the GPU selection kernels with datashader-core's regions. Skips without a GPU.
//!
//! The kernels compare in f32 (with residuals), so a point may only disagree with core's f64
//! test when it is within a tiny distance of the boundary; every other row must match.
//!
//! Set DATASHADER_WGPU_REQUIRE_GPU to fail instead of skipping when there is no usable device.

use std::sync::OnceLock;

use datashader_core::index::{Circle, GridIndex, Polygon, Rect, Region};
use datashader_core::selection::Selection;
use datashader_wgpu::{Context, Points, Selector, Shape};

fn gpu() -> Option<&'static (Context, Selector)> {
    static GPU: OnceLock<Option<(Context, Selector)>> = OnceLock::new();
    let skip = |why: String| {
        assert!(
            std::env::var_os("DATASHADER_WGPU_REQUIRE_GPU").is_none(),
            "DATASHADER_WGPU_REQUIRE_GPU is set but {why}"
        );
        eprintln!("skipping GPU tests: {why}");
        None
    };
    GPU.get_or_init(|| match Context::new() {
        Ok(c) => {
            let info = c.adapter_info();
            let forced = std::env::var_os("DATASHADER_WGPU_FORCE_TESTS").is_some();
            if info.name.contains("Paravirtual") && !forced {
                return skip("the device is paravirtual".into());
            }
            eprintln!("GPU tests on {} ({:?})", info.name, info.backend);
            let s = Selector::new(&c);
            Some((c, s))
        }
        Err(e) => skip(e.to_string()),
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

/// `n` points in `[x0, x0 + w] x [y0, y0 + w]`, about 1 in 500 with a NaN coordinate.
fn points(n: usize, x0: f64, y0: f64, w: f64, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = Rng(seed);
    let (mut x, mut y) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for _ in 0..n {
        let (a, b, c) = (rng.next(), rng.next(), rng.next());
        x.push(if c < 0.001 { f64::NAN } else { x0 + a * w });
        y.push(if c > 0.999 { f64::NAN } else { y0 + b * w });
    }
    (x, y)
}

fn seg_dist(e: &[f64; 4], x: f64, y: f64) -> f64 {
    let [ax, ay, bx, by] = *e;
    let (dx, dy) = (bx - ax, by - ay);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 {
        (((x - ax) * dx + (y - ay) * dy) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    ((x - ax - t * dx).powi(2) + (y - ay - t * dy).powi(2)).sqrt()
}

/// Checks `got` against core's `contains` for every row, allowing a mismatch only where
/// `near(x, y)` says the point is within rounding of the boundary. Returns the selected count.
fn check(
    got: &Selection,
    x: &[f64],
    y: &[f64],
    region: &dyn Region,
    near: impl Fn(f64, f64) -> bool,
) -> usize {
    assert_eq!(got.len(), x.len());
    let mut bad = 0;
    let mut close = 0;
    for i in 0..x.len() {
        let want = region.contains(x[i], y[i]);
        if got.get(i) != want {
            if near(x[i], y[i]) {
                close += 1;
            } else {
                bad += 1;
                if bad < 5 {
                    eprintln!("row {i} ({}, {}): gpu {} core {want}", x[i], y[i], !want);
                }
            }
        }
    }
    eprintln!("{} selected, {close} differ near the boundary", got.count());
    assert_eq!(
        bad, 0,
        "{bad} rows disagree away from the boundary ({close} near it)"
    );
    assert!(
        close <= 2 + x.len() / 100_000,
        "{close} rows disagree near the boundary"
    );
    got.count()
}

fn select(pts: &Points, shape: Shape) -> Selection {
    let (ctx, sel) = gpu().unwrap();
    sel.select(ctx, pts, &shape).unwrap().0
}

/// Far from zero, so the f32 offsets need their residuals.
const X0: f64 = 1.0e6 + 0.123;
const Y0: f64 = -2.5e5 - 0.456;
const W: f64 = 1000.0;

fn tol() -> f64 {
    X0.abs() * 2f64.powi(-36)
}

fn star(cx: f64, cy: f64, r: f64, k: usize) -> Vec<[f64; 2]> {
    (0..2 * k)
        .map(|i| {
            let a = std::f64::consts::PI * i as f64 / k as f64;
            let rr = if i % 2 == 0 { r } else { 0.45 * r };
            [cx + rr * a.cos(), cy + rr * a.sin()]
        })
        .collect()
}

#[test]
fn box_radius_polygon_match_core() {
    if gpu().is_none() {
        return;
    }
    let (ctx, _) = gpu().unwrap();
    let n = 1_000_003;
    let (x, y) = points(n, X0, Y0, W, 7);
    let pts = Points::new(ctx, &x, &y, None).unwrap();
    let t = tol();
    let (cx, cy) = (X0 + 0.4 * W, Y0 + 0.55 * W);

    let r = Rect::new(X0 + 0.2 * W, Y0 + 0.3 * W, X0 + 0.7 * W, Y0 + 0.6 * W);
    let near = |px: f64, py: f64| {
        (px - r.x0).abs().min((px - r.x1).abs()) < t || (py - r.y0).abs().min((py - r.y1).abs()) < t
    };
    let c = check(&select(&pts, Shape::Box(r)), &x, &y, &r, near);
    assert!(c > n / 10);

    let circle = Circle::new(cx, cy, 0.3 * W).unwrap();
    let near =
        |px: f64, py: f64| (((px - cx).powi(2) + (py - cy).powi(2)).sqrt() - circle.r).abs() < t;
    let c = check(&select(&pts, Shape::Radius(circle)), &x, &y, &circle, near);
    assert!(c > n / 10);

    let polys = [
        (
            "star",
            Polygon::from_rings([star(cx, cy, 0.4 * W, 6)]).unwrap(),
        ),
        (
            "hole",
            Polygon::from_rings([star(cx, cy, 0.45 * W, 3), star(cx, cy, 0.15 * W, 5)]).unwrap(),
        ),
        (
            "bowtie",
            Polygon::from_rings([[[X0, Y0], [X0 + W, Y0 + W], [X0 + W, Y0], [X0, Y0 + W]]])
                .unwrap(),
        ),
        // Thousands of edges, so points use the strips.
        (
            "wiggly",
            Polygon::from_rings([star(cx, cy, 0.5 * W, 2500)]).unwrap(),
        ),
        (
            "two parts",
            Polygon::from_rings([
                star(X0 + 0.25 * W, Y0 + 0.25 * W, 0.2 * W, 4),
                star(X0 + 0.75 * W, Y0 + 0.75 * W, 0.2 * W, 7),
            ])
            .unwrap(),
        ),
    ];
    let idx = GridIndex::new(&x, &y).unwrap();
    for (name, p) in &polys {
        let near = |px: f64, py: f64| p.edges().iter().any(|e| seg_dist(e, px, py) < t);
        let got = select(&pts, Shape::Polygon(p));
        let c = check(&got, &x, &y, p, near);
        assert!(c > n / 50, "{name}: {c}");
        // The GPU and the index agree too, through core.
        let mut want = Selection::new(n);
        idx.select(&x, &y, p, want.words_mut()).unwrap();
        let diff = (&got ^ &want).count();
        assert!(
            diff <= 2 + n / 100_000,
            "{name}: {diff} rows differ from GridIndex"
        );
    }
}

/// Points and query bounds that are the same f32 offsets: inclusive bounds and the half-open
/// polygon rule must hold exactly, as in core.
#[test]
fn boundaries_are_exact() {
    if gpu().is_none() {
        return;
    }
    let (ctx, _) = gpu().unwrap();
    // Integer grid offset by a value exact in f32, so there are no residuals.
    let (mut x, mut y) = (vec![], vec![]);
    for i in 0..64 {
        for j in 0..64 {
            x.push(4096.0 + i as f64);
            y.push(-512.0 + j as f64);
        }
    }
    let pts = Points::new(ctx, &x, &y, None).unwrap();
    let r = Rect::new(4100.0, -500.0, 4110.0, -490.0);
    let got = select(&pts, Shape::Box(r));
    assert_eq!(got.count(), 11 * 11);
    check(&got, &x, &y, &r, |_, _| false);

    let c = Circle::new(4120.0, -480.0, 5.0).unwrap();
    let got = select(&pts, Shape::Radius(c));
    check(&got, &x, &y, &c, |_, _| false);
    // 3-4-5 triangles put 8 grid points exactly on the circle besides the 4 on the axes.
    assert_eq!(got.count(), 81);

    // A square on grid points: the left and bottom edges are in, the right and top out.
    let sq = Polygon::from_rings([[
        [4100.0, -500.0],
        [4110.0, -500.0],
        [4110.0, -490.0],
        [4100.0, -490.0],
    ]])
    .unwrap();
    let got = select(&pts, Shape::Polygon(&sq));
    check(&got, &x, &y, &sq, |_, _| false);
    assert_eq!(got.count(), 10 * 10);
}

#[test]
fn empty_and_degenerate_queries() {
    if gpu().is_none() {
        return;
    }
    let (ctx, _) = gpu().unwrap();
    let (x, y) = points(10_000, 0.0, 0.0, 1.0, 3);
    let pts = Points::new(ctx, &x, &y, None).unwrap();
    let empty = Polygon::from_rings(Vec::<Vec<[f64; 2]>>::new()).unwrap();
    assert_eq!(select(&pts, Shape::Polygon(&empty)).count(), 0);
    let flat = Polygon::from_rings([[[0.0, 0.5], [1.0, 0.5], [0.5, 0.5]]]).unwrap();
    assert_eq!(select(&pts, Shape::Polygon(&flat)).count(), 0);
    let outside = Rect::new(2.0, 2.0, 3.0, 3.0);
    assert_eq!(select(&pts, Shape::Box(outside)).count(), 0);
    let all = Rect::new(
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::INFINITY,
    );
    let finite = x
        .iter()
        .zip(&y)
        .filter(|(a, b)| !a.is_nan() && !b.is_nan())
        .count();
    assert_eq!(select(&pts, Shape::Box(all)).count(), finite);
    let none = Points::new(ctx, &[] as &[f64], &[], None).unwrap();
    assert_eq!(select(&none, Shape::Box(all)).len(), 0);
    let edges = vec![[0.0, 0.0, 1.0, 1.0]; 65537];
    let big = Polygon::from_rings([edges.iter().map(|e| [e[0], e[1]])]).unwrap();
    let (ctx, sel) = gpu().unwrap();
    assert!(sel.select(ctx, &pts, &Shape::Polygon(&big)).is_err());
}

/// More rows than one dispatch chunk (2^22), and a row count that is not a multiple of 64.
#[test]
fn several_chunks() {
    if gpu().is_none() {
        return;
    }
    let (ctx, _) = gpu().unwrap();
    let n = 4_500_017;
    let (x, y) = points(n, -3.0, 7.0, 2.0, 11);
    let pts = Points::new(ctx, &x, &y, None).unwrap();
    let p = Polygon::from_rings([star(-2.0, 8.0, 0.9, 9)]).unwrap();
    let got = select(&pts, Shape::Polygon(&p));
    let t = 2f64.powi(-40);
    let near = |px: f64, py: f64| p.edges().iter().any(|e| seg_dist(e, px, py) < t);
    check(&got, &x, &y, &p, near);
    assert!(got.get(n - 1) == p.contains(x[n - 1], y[n - 1]));
}

/// Points a fraction of an f32 ulp of their offsets from each boundary, far from the origin, so
/// only the residuals put them on the right side. Every row must match core exactly: a compiler
/// that reassociates the kernels' `(p - q) + (r - q_lo)` (Metal's fast math did) fails here.
#[test]
fn residuals_decide_sub_ulp_boundaries() {
    if gpu().is_none() {
        return;
    }
    let (ctx, _) = gpu().unwrap();
    // Offsets around 1e6 have an f32 ulp of 1/16; the points sit 1/250 to 1/50 from the boundary.
    let (ox, oy) = (-3.0e5 + 0.37, 4.0e5 - 0.61);
    let (bx0, bx1) = (ox + 1.0e6 + 0.3, ox + 1.0e6 + 200.7);
    let (by0, by1) = (oy + 1.0e6 + 0.9, oy + 1.0e6 + 150.2);
    let ds = [-0.02, -0.01, -0.004, 0.004, 0.01, 0.02];
    let (mut x, mut y) = (vec![ox], vec![oy]);
    let mut push = |px: f64, py: f64| {
        x.push(px);
        y.push(py);
    };
    let (mx, my) = ((bx0 + bx1) / 2.0, (by0 + by1) / 2.0);
    for d in ds {
        for t in [0.25, 0.5, 0.75] {
            let (px, py) = (bx0 + t * (bx1 - bx0), by0 + t * (by1 - by0));
            push(bx0 + d, py);
            push(bx1 + d, py);
            push(px, by0 + d);
            push(px, by1 + d);
        }
        push(mx + 60.0 + d, my);
        push(mx - 60.0 + d, my);
        push(mx, my + 60.0 + d);
        push(mx, my - 60.0 + d);
    }
    let pts = Points::new(ctx, &x, &y, None).unwrap();

    let r = Rect::new(bx0, by0, bx1, by1);
    let got = select(&pts, Shape::Box(r));
    check(&got, &x, &y, &r, |_, _| false);
    let c = Circle::new(mx, my, 60.0).unwrap();
    let got = select(&pts, Shape::Radius(c));
    check(&got, &x, &y, &c, |_, _| false);
    assert_eq!(got.count(), 12);
    let sq = Polygon::from_rings([[[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]]]).unwrap();
    let got = select(&pts, Shape::Polygon(&sq));
    check(&got, &x, &y, &sq, |_, _| false);
}
