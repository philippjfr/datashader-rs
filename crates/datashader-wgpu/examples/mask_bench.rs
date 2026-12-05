//! The cost of the selection mask: masked GPU aggregation next to the unmasked kernels and
//! datashader-core's selected aggregates.
//!
//! cargo run -p datashader-wgpu --release --example mask_bench -- [n ...]
//!
//! Prints one markdown row per (points, case): median milliseconds of the GPU kernel (timestamp
//! queries) and of the whole call, and core's parallel aggregate of the same rows.

use std::time::Instant;

use datashader_core::selection::{aggregate_selected, count_split as core_split, Selection};
use datashader_core::{self as core, Options};
use datashader_wgpu::{
    aggregate_filtered, count_split, Canvas, Context, Filter, Mask, Points, Reduction, Report,
};

const RUNS: usize = 15;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn time_ms(mut f: impl FnMut()) -> f64 {
    f();
    median(
        (0..RUNS)
            .map(|_| {
                let t = Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect(),
    )
}

/// Runs `f` for at least 300 ms so the GPU is back at full clocks after the CPU work; a few
/// short calls are not enough (see the bench example).
fn warm_up(mut f: impl FnMut()) {
    let t = Instant::now();
    while t.elapsed().as_millis() < 300 {
        f();
    }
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

/// Five gaussian blobs, as in the bench example, with values.
fn data(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let blobs = [
        (2.0, 2.0, 0.1),
        (2.0, -2.0, 0.4),
        (-2.0, -2.0, 1.0),
        (-2.0, 2.0, 2.0),
        (0.0, 0.0, 3.0),
    ];
    let mut rng = Rng(42);
    let (mut x, mut y, mut v) = (vec![], vec![], vec![]);
    for i in 0..n {
        let (cx, cy, s) = blobs[i % blobs.len()];
        x.push(cx + s * rng.normal());
        y.push(cy + s * rng.normal());
        v.push(rng.normal() * 10.0);
    }
    (x, y, v)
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
        "adapter: {} ({:?}, driver {}), CPU threads: {}, canvas 1200x800, {RUNS} runs",
        info.name,
        info.backend,
        info.driver_info,
        std::thread::available_parallelism()?
    );
    println!();
    println!("| points | case | wgpu kernel | wgpu call | core rayon |");
    println!("|---|---|---:|---:|---:|");
    let canvas = Canvas::new((-8.0, 8.0), (-8.0, 8.0), 1200, 800)?;
    let o = Options::parallel();
    for &n in &sizes {
        let (x, y, v) = data(n);
        let pts = Points::new(&ctx, &x, &y, Some(&v))?;
        // A lasso-like selection: the rows left of x = 0, about half.
        let sel = Selection::from_bools(&x.iter().map(|&x| x < 0.0).collect::<Vec<_>>());
        let not = sel.not();
        let mut mask = Mask::new(&ctx, &sel)?;
        let update = time_ms(|| {
            mask.update(&ctx, &sel).unwrap();
            ctx.finish().unwrap();
        });
        println!(
            "| {n:.0e} | mask upload ({} KB) | | {update:.2} | |",
            n.div_ceil(8) / 1024
        );
        for red in [Reduction::Count, Reduction::Mean] {
            let cases: [(&str, Filter, Option<&Selection>); 3] = [
                ("all", Filter::All, None),
                ("selected", Filter::Selected(&mask), Some(&sel)),
                ("unselected", Filter::Unselected(&mask), Some(&not)),
            ];
            for (name, filter, rows) in cases {
                warm_up(|| drop(aggregate_filtered(&ctx, &pts, red, &canvas, filter).unwrap()));
                let mut kernel = vec![];
                let call = time_ms(|| {
                    let (_, r): (_, Report) =
                        aggregate_filtered(&ctx, &pts, red, &canvas, filter).unwrap();
                    kernel.extend(r.kernel_ms);
                });
                let cpu = time_ms(|| {
                    let vs = Some(&v[..]);
                    match rows {
                        None => core::aggregate(red, &x, &y, vs, &canvas, &o).map(drop),
                        Some(s) => aggregate_selected(red, &x, &y, vs, s, &canvas, &o).map(drop),
                    }
                    .unwrap()
                });
                let k = if kernel.is_empty() {
                    f64::NAN
                } else {
                    median(kernel)
                };
                println!("| {n:.0e} | {red} {name} | {k:.2} | {call:.2} | {cpu:.2} |");
            }
        }
        warm_up(|| drop(count_split(&ctx, &pts, &canvas, &mask).unwrap()));
        let mut kernel = vec![];
        let call = time_ms(|| {
            let (_, r) = count_split(&ctx, &pts, &canvas, &mask).unwrap();
            kernel.extend(r.kernel_ms);
        });
        let cpu = time_ms(|| drop(core_split(&x, &y, &sel, &canvas, &o).unwrap()));
        let k = if kernel.is_empty() {
            f64::NAN
        } else {
            median(kernel)
        };
        println!("| {n:.0e} | count_split | {k:.2} | {call:.2} | {cpu:.2} |");
    }
    Ok(())
}
