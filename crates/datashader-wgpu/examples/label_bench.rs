//! Live labeling: assigning a label to a selection on the GPU, next to datashader-core's
//! assign_label and to uploading the points again, plus the count_cat re-render.
//!
//! cargo run -p datashader-wgpu --release --example label_bench -- [n ...]
//!
//! Prints one markdown row per (points, selection): median milliseconds of each step. Every
//! size ends by checking that the GPU label column equals core's after the same edits.

mod common;

use common::{sizes, time, Rng, RUNS};
use datashader_core::selection::{assign_label, Selection};
use datashader_wgpu::{count_cat, Canvas, Context, Labeler, Mask, Points};

const NCAT: usize = 8;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sizes = sizes(&[1_000_000])?;
    let ctx = Context::new()?;
    let labeler = Labeler::new(&ctx);
    let info = ctx.adapter_info();
    println!(
        "adapter: {} ({:?}, driver {}), CPU threads: {}, canvas 1200x800, {NCAT} labels, {RUNS} runs",
        info.name,
        info.backend,
        info.driver_info,
        std::thread::available_parallelism()?
    );
    println!();
    println!(
        "| points | selection | mask upload | wgpu assign | core assign | full re-upload | count_cat |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|");
    let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 1200, 800)?;
    for &n in &sizes {
        let mut rng = Rng(42);
        let x: Vec<f64> = (0..n).map(|_| rng.uniform()).collect();
        let y: Vec<f64> = (0..n).map(|_| rng.uniform()).collect();
        let mut codes: Vec<i32> = (0..n).map(|i| (i % NCAT) as i32).collect();
        let pts = Points::new(&ctx, &x, &y, None)?.with_codes(&ctx, &codes)?;
        let half: Vec<bool> = x.iter().map(|&v| v < 0.5).collect();
        let lasso: Vec<bool> = x
            .iter()
            .zip(&y)
            .map(|(&a, &b)| a < 0.1 && b < 0.1)
            .collect();
        let selections = [
            ("half (x < 0.5)", Selection::from_bools(&half)),
            ("lasso 1% (box)", Selection::from_bools(&lasso)),
        ];
        let mut mask = Mask::new(&ctx, &selections[0].1)?;
        for (i, (name, sel)) in selections.iter().enumerate() {
            let label = i as i32 + 1;
            let upload = time(RUNS, || {
                mask.update(&ctx, sel).unwrap();
                ctx.finish().unwrap();
            });
            let gpu = time(RUNS, || {
                labeler.assign(&ctx, &pts, &mask, label).unwrap();
            });
            let mut scratch = codes.clone();
            let cpu = time(RUNS, || {
                assign_label(&mut scratch, sel, label).unwrap();
            });
            assign_label(&mut codes, sel, label)?;
            // Without in-place labels the native host has no way to change codes but a new
            // upload of the points.
            let reupload = time(RUNS, || {
                let p = Points::new(&ctx, &x, &y, None).unwrap();
                drop(p.with_codes(&ctx, &codes).unwrap());
                ctx.finish().unwrap();
            });
            let render = time(RUNS, || drop(count_cat(&ctx, &pts, NCAT, &canvas).unwrap()));
            println!(
                "| {n:.0e} | {name}, {} rows | {upload:.2} | {gpu:.2} | {cpu:.2} | {reupload:.2} | {render:.2} |",
                sel.count()
            );
        }
        let got = pts.read_codes(&ctx)?.expect("points have codes");
        let bad: Vec<usize> = (0..n).filter(|&i| got[i] != codes[i]).collect();
        if let Some(&i) = bad.first() {
            let rows: Vec<_> = bad.iter().take(8).map(|&i| (i, got[i], codes[i])).collect();
            panic!(
                "GPU label column differs from core at n = {n}: {} rows, first (row, gpu, core) {rows:?}, row {i} is in word {}",
                bad.len(),
                i / 32
            );
        }
    }
    Ok(())
}
