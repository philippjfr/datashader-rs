//! Benchmarks GPU selection against datashader-core's GridIndex (with rayon).
//!
//! cargo run -p datashader-wgpu --release --example select_bench -- [n ...]
//!
//! Prints one markdown row per (points, shape): median milliseconds over the runs. The GPU
//! time includes the dispatch and reading the bitmask back; core's excludes the index build,
//! which is reported once per size.

use std::time::Instant;

use datashader_core::index::{Circle, GridIndex, Polygon, Rect, Region};
use datashader_core::selection::Selection;
use datashader_wgpu::{Context, Points, Selector, Shape};

const RUNS: usize = 15;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn time<T>(mut f: impl FnMut() -> T) -> f64 {
    f();
    median(
        (0..RUNS)
            .map(|_| {
                let t = Instant::now();
                std::hint::black_box(f());
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect(),
    )
}

/// Gaussian blobs, as in bench.rs, so the index has dense and empty cells.
fn data(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut u = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut x, mut y) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        let (cx, cy) = [(-1.0, -1.0), (1.0, 1.0), (1.5, -1.0)][i % 3];
        let r = (-2.0 * u().max(1e-300).ln()).sqrt() * 0.6;
        let a = std::f64::consts::TAU * u();
        x.push(cx + r * a.cos());
        y.push(cy + r * a.sin());
    }
    (x, y)
}

/// A freehand-like lasso: a wobbly loop of `k` vertices.
fn smooth(k: usize) -> Polygon {
    Polygon::from_rings([(0..k).map(|i| {
        let a = std::f64::consts::TAU * i as f64 / k as f64;
        let r = 2.2 * (1.0 + 0.15 * (5.0 * a).sin() + 0.05 * (23.0 * a).cos());
        [r * a.cos(), 0.8 * r * a.sin()]
    })])
    .unwrap()
}

/// A star of `k` spikes like the 12-vertex lasso of benchmarks/targets.py. With many spikes,
/// every row crosses dozens of edges: the worst case for testing points one by one.
fn star(k: usize, inner: f64) -> Polygon {
    Polygon::from_rings([(0..2 * k).map(|i| {
        let a = std::f64::consts::PI * i as f64 / k as f64;
        let r = if i % 2 == 0 { 2.7 } else { 2.7 * inner };
        [r * a.cos(), r * a.sin()]
    })])
    .unwrap()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sizes: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse::<f64>().map(|v| v as usize))
        .collect::<Result<_, _>>()?;
    let sizes = if sizes.is_empty() {
        vec![1_000_000, 5_000_000]
    } else {
        sizes
    };
    let ctx = Context::new()?;
    let sel = Selector::new(&ctx);
    let info = ctx.adapter_info();
    println!("adapter: {} ({:?})\n", info.name, info.backend);
    println!("| points | shape | selected | core index build ms | core ms | gpu ms | gpu/core |");
    println!("|---:|---|---:|---:|---:|---:|---:|");
    for n in sizes {
        let (x, y) = data(n);
        let pts = Points::new(&ctx, &x, &y, None)?;
        let t = Instant::now();
        let index = GridIndex::new(&x, &y)?;
        let build = t.elapsed().as_secs_f64() * 1e3;
        let rect = Rect::new(-1.5, -0.5, 1.0, 1.2);
        let circle = Circle::new(0.3, -0.2, 1.1)?;
        let (lasso, free, spiky) = (star(6, 0.55), smooth(2000), star(1000, 0.9));
        let shapes: [(&str, &dyn Region, Shape); 5] = [
            ("box", &rect, Shape::Box(rect)),
            ("radius", &circle, Shape::Radius(circle)),
            ("star, 12 vertices", &lasso, Shape::Polygon(&lasso)),
            ("freehand, 2000 vertices", &free, Shape::Polygon(&free)),
            ("star, 2000 vertices", &spiky, Shape::Polygon(&spiky)),
        ];
        for (name, region, shape) in shapes {
            let mut words = Selection::new(n);
            let core_ms = time(|| {
                words.words_mut().fill(0);
                index.select(&x, &y, region, words.words_mut()).unwrap()
            });
            let mut got = None;
            let gpu_ms = time(|| got = Some(sel.select(&ctx, &pts, &shape).unwrap().0));
            let got = got.unwrap();
            let diff = (&got ^ &words).count();
            assert!(
                diff <= 2 + n / 100_000,
                "{name}: {diff} rows differ from core"
            );
            println!(
                "| {n} | {name} | {} | {build:.1} | {core_ms:.2} | {gpu_ms:.2} | {:.2} |",
                got.count(),
                gpu_ms / core_ms
            );
        }
    }
    Ok(())
}
