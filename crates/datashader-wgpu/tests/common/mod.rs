#![allow(dead_code)]

use std::sync::OnceLock;

use datashader_core as core;
use datashader_wgpu::{Canvas, Context, Selector};

/// The shared GPU context, or `None` (the tests return early) without a usable adapter.
/// GitHub's macOS runners expose an "Apple Paravirtual device" that is not a real GPU; it is
/// skipped unless `DATASHADER_WGPU_FORCE_TESTS` is set. Set `DATASHADER_WGPU_REQUIRE_GPU` to
/// fail instead of skipping when there is no usable device.
pub fn ctx() -> Option<&'static Context> {
    static CTX: OnceLock<Option<Context>> = OnceLock::new();
    let skip = |why: String| {
        assert!(
            std::env::var_os("DATASHADER_WGPU_REQUIRE_GPU").is_none(),
            "DATASHADER_WGPU_REQUIRE_GPU is set but {why}"
        );
        eprintln!("skipping GPU tests: {why}");
        None
    };
    CTX.get_or_init(|| match Context::new() {
        Ok(c) => {
            let info = c.adapter_info();
            let forced = std::env::var_os("DATASHADER_WGPU_FORCE_TESTS").is_some();
            if info.name.contains("Paravirtual") && !forced {
                return skip("the device is paravirtual".into());
            }
            eprintln!("GPU tests on {} ({:?})", info.name, info.backend);
            Some(c)
        }
        Err(e) => skip(e.to_string()),
    })
    .as_ref()
}

/// Shared GPU context and `Selector`, or `None` without a usable adapter.
pub fn selector() -> Option<(&'static Context, &'static Selector)> {
    let ctx = ctx()?;
    static SEL: OnceLock<Selector> = OnceLock::new();
    Some((ctx, SEL.get_or_init(|| Selector::new(ctx))))
}

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Distance in bins from `v` to the nearest bin edge of `axis`, in f64.
pub fn edge_distance(axis: &core::Axis, v: f64) -> f64 {
    let f = v * axis.scale() + axis.translate();
    (f - f.round()).abs()
}

/// Points spread over a canvas offset far from zero, with values exact in f32 and some NaN
/// coordinates, NaN values and out-of-range points. Points within 1e-3 bins of an edge are
/// dropped, since the GPU maps in f32 and may put them one bin away.
pub fn dataset(n: usize, canvas: &Canvas, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<i32>) {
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

pub fn canvases() -> Vec<Canvas> {
    vec![
        Canvas::new((0.0, 1.0), (0.0, 1.0), 64, 48).unwrap(),
        Canvas::new((1000.0, 1010.0), (-5.0, 3.0), 300, 200).unwrap(),
        Canvas::new((-1.0e6, 2.0e6), (40.0, 41.0), 801, 599).unwrap(),
    ]
}

pub fn max_abs(v: &[f64]) -> f64 {
    v.iter()
        .filter(|v| v.is_finite())
        .fold(0.0, |m, v| m.max(v.abs()))
}
