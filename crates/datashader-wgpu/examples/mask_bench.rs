//! The cost of the selection mask: masked GPU aggregation next to the unmasked kernels and
//! datashader-core's selected aggregates.
//!
//! cargo run -p datashader-wgpu --release --example mask_bench -- [n ...]
//!
//! Prints one markdown row per (points, case): median milliseconds of the GPU kernel (timestamp
//! queries) and of the whole call, and core's parallel aggregate of the same rows.

mod common;

use common::{blobs, median, sizes, time, warm_up_ok as warm_up, RUNS};
use datashader_core::selection::{aggregate_selected, count_split as core_split, Selection};
use datashader_core::{self as core, Options};
use datashader_wgpu::{
    aggregate_filtered, count_split, Canvas, Context, Filter, Mask, Points, Reduction, Report,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sizes = sizes(&[1_000_000])?;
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
        let (x, y, v, _) = blobs(n, false);
        let pts = Points::new(&ctx, &x, &y, Some(&v))?;
        // A lasso-like selection: the rows left of x = 0, about half.
        let sel = Selection::from_bools(&x.iter().map(|&x| x < 0.0).collect::<Vec<_>>());
        let not = sel.not();
        let mut mask = Mask::new(&ctx, &sel)?;
        let update = time(RUNS, || {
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
                let call = time(RUNS, || {
                    let (_, r): (_, Report) =
                        aggregate_filtered(&ctx, &pts, red, &canvas, filter).unwrap();
                    kernel.extend(r.kernel_ms);
                });
                let cpu = time(RUNS, || {
                    let vs = Some(&v[..]);
                    match rows {
                        None => core::aggregate(red, &x, &y, vs, &canvas, &o).map(drop),
                        Some(s) => aggregate_selected(red, &x, &y, vs, s, &canvas, &o).map(drop),
                    }
                    .unwrap()
                });
                let k = median(kernel);
                println!("| {n:.0e} | {red} {name} | {k:.2} | {call:.2} | {cpu:.2} |");
            }
        }
        warm_up(|| drop(count_split(&ctx, &pts, &canvas, &mask).unwrap()));
        let mut kernel = vec![];
        let call = time(RUNS, || {
            let (_, r) = count_split(&ctx, &pts, &canvas, &mask).unwrap();
            kernel.extend(r.kernel_ms);
        });
        let cpu = time(RUNS, || {
            drop(core_split(&x, &y, &sel, &canvas, &o).unwrap())
        });
        let k = median(kernel);
        println!("| {n:.0e} | count_split | {k:.2} | {call:.2} | {cpu:.2} |");
    }
    Ok(())
}
