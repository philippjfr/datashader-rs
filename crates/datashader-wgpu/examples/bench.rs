//! Benchmarks datashader-wgpu against datashader-core with rayon.
//!
//! cargo run -p datashader-wgpu --release --example bench -- [n ...]
//!
//! Prints one markdown row per (points, canvas, reduction): median milliseconds over the runs.

use std::time::Instant;

use datashader_core::{self as core, Options};
use datashader_wgpu::{aggregate, count_cat, Canvas, Context, Points, Reduction};

const RUNS: usize = 15;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn time<T>(runs: usize, mut f: impl FnMut() -> T) -> f64 {
    f();
    median(
        (0..runs)
            .map(|_| {
                let t = Instant::now();
                std::hint::black_box(f());
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect(),
    )
}

/// Runs `f` for at least 300 ms so the GPU is back at full clocks after the CPU runs; a
/// few short warm-up calls are not enough and leave some kernels 4x slower.
fn warm_up<E>(mut f: impl FnMut() -> Result<(), E>) -> Result<(), E> {
    let t = Instant::now();
    while t.elapsed().as_millis() < 300 {
        f()?;
    }
    Ok(())
}

struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        (-2.0 * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

/// Five gaussian blobs of different widths, like datashader's census-style benchmarks.
fn data(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<i32>) {
    let blobs = [
        (2.0, 2.0, 0.1),
        (2.0, -2.0, 0.4),
        (-2.0, -2.0, 1.0),
        (-2.0, 2.0, 2.0),
        (0.0, 0.0, 3.0),
    ];
    let mut rng = Rng(42);
    let (mut x, mut y, mut v, mut c) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    for i in 0..n {
        let k = i % blobs.len();
        let (cx, cy, s) = blobs[k];
        x.push(cx + s * rng.normal());
        y.push(cy + s * rng.normal());
        v.push(rng.normal() * 10.0 + k as f64);
        c.push(k as i32 * 2);
    }
    (x, y, v, c)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sizes: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse::<f64>().map(|v| v as usize))
        .collect::<Result<_, _>>()?;
    let sizes = if sizes.is_empty() {
        vec![1_000_000]
    } else {
        sizes
    };
    let ctx = Context::new()?;
    let info = ctx.adapter_info();
    println!(
        "adapter: {} ({:?}, driver {}), CPU threads: {}",
        info.name,
        info.backend,
        info.driver_info,
        std::thread::available_parallelism()?
    );
    println!();
    println!("| points | canvas | reduction | core rayon | wgpu kernel (GPU timer) | wgpu aggregate (wall) | wgpu readback | wgpu total | speedup |");
    println!("|---|---|---|---|---|---|---|---|---|");
    for &n in &sizes {
        let (x, y, v, c) = data(n);
        let upload = time(3, || {
            let p = Points::new(&ctx, &x, &y, Some(&v))
                .unwrap()
                .with_codes(&ctx, &c)
                .unwrap();
            ctx.finish().unwrap();
            p
        });
        let pts = Points::new(&ctx, &x, &y, Some(&v))?.with_codes(&ctx, &c)?;
        ctx.finish()?;
        println!("| {n:.0e} | | upload (f64 to f32, x y v codes) | | | | | {upload:.2} | |");
        for (w, h) in [(800, 600), (1600, 1200)] {
            let canvas = Canvas::new((-8.0, 8.0), (-8.0, 8.0), w, h)?;
            // A window 1/1600 of the data's width at the blob centre: its bins are narrower
            // than the f32 spacing of the offsets, so the kernels read the residuals.
            let zoom = Canvas::new((0.0, 0.01), (0.0, 0.01), w, h)?;
            assert!(pts.precise(&zoom) && !pts.precise(&canvas));
            let cases: [(&str, Option<Reduction>, &Canvas); 5] = [
                ("count", Some(Reduction::Count), &canvas),
                (
                    "count, deep zoom (residuals)",
                    Some(Reduction::Count),
                    &zoom,
                ),
                ("sum", Some(Reduction::Sum), &canvas),
                ("mean", Some(Reduction::Mean), &canvas),
                ("count_cat (10)", None, &canvas),
            ];
            for (name, red, canvas) in cases {
                let (mut agg, mut rb, mut tot, mut kern) = (vec![], vec![], vec![], vec![]);
                let run = || match red {
                    Some(r) => aggregate(&ctx, &pts, r, canvas).map(|g| g.1),
                    None => count_cat(&ctx, &pts, 10, canvas).map(|g| g.1),
                };
                warm_up(|| run().map(drop))?;
                for _ in 0..RUNS {
                    let t = Instant::now();
                    let rep = run()?;
                    tot.push(t.elapsed().as_secs_f64() * 1e3);
                    agg.push(rep.aggregate_ms);
                    kern.push(rep.kernel_ms.unwrap_or(f64::NAN));
                    rb.push(rep.readback_ms);
                }
                let cpu = match red {
                    Some(r) => {
                        let vals = (r != Reduction::Count).then_some(&v[..]);
                        time(RUNS, || {
                            core::aggregate(r, &x, &y, vals, canvas, &Options::parallel()).unwrap()
                        })
                    }
                    None => time(RUNS, || {
                        core::count_cat(&x, &y, &c, 10, canvas, &Options::parallel()).unwrap()
                    }),
                };
                let (agg, rb, tot, kern) = (median(agg), median(rb), median(tot), median(kern));
                println!(
                    "| {n:.0e} | {w}x{h} | {name} | {cpu:.2} | {kern:.2} | {agg:.2} | {rb:.2} | {tot:.2} | {:.1}x |",
                    cpu / tot,
                );
            }
        }
        // Worst case for contention: every point in one cell.
        let canvas = Canvas::new((-8.0, 8.0), (-8.0, 8.0), 800, 600)?;
        let x1 = vec![0.0_f64; n];
        let hot = Points::new(&ctx, &x1, &x1, Some(&v))?;
        let cpu = time(RUNS, || {
            core::aggregate(
                Reduction::Mean,
                &x1,
                &x1,
                Some(&v),
                &canvas,
                &Options::parallel(),
            )
            .unwrap()
        });
        let (mut agg, mut tot, mut kern) = (vec![], vec![], vec![]);
        warm_up(|| aggregate(&ctx, &hot, Reduction::Mean, &canvas).map(drop))?;
        for _ in 0..RUNS {
            let t = Instant::now();
            let rep = aggregate(&ctx, &hot, Reduction::Mean, &canvas)?.1;
            tot.push(t.elapsed().as_secs_f64() * 1e3);
            agg.push(rep.aggregate_ms);
            kern.push(rep.kernel_ms.unwrap_or(f64::NAN));
        }
        let (agg, tot, kern) = (median(agg), median(tot), median(kern));
        println!(
            "| {n:.0e} | 800x600 | mean, all in one cell | {cpu:.2} | {kern:.2} | {agg:.2} | | {tot:.2} | {:.1}x |",
            cpu / tot
        );
        drop(hot);
        drop(pts);
        ctx.release_scratch();
    }
    Ok(())
}
