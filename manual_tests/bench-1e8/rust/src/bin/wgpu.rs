//! datashader-wgpu (native, Vulkan): upload, kernel, readback for count, mean and count_cat.

use std::time::Instant;

use bench_1e8::*;
use datashader_wgpu::{aggregate, count_cat, Canvas, Context, Float, Points, Reduction, SumMode};

fn run<T: Float>(ctx: &Context, label: &str, x: &[T], y: &[T], v: &[T], c: &[i32]) {
    println!("\n### {label}, {} points\n", x.len());
    let upload = || {
        let p = Points::new(ctx, x, y, Some(v))?.with_codes(ctx, c)?;
        ctx.finish()?;
        Ok::<_, datashader_wgpu::Error>(p)
    };
    let pts = match upload() {
        Ok(p) => p,
        Err(e) => {
            println!("upload fails: {e}");
            return;
        }
    };
    drop(pts);
    let up = time(|| upload().unwrap());
    let pts = upload().unwrap();
    println!(
        "upload x,y,v,codes (to f32) {up:.1} ms, allocated {:.0} MB",
        ctx.allocated() as f64 / 1e6
    );
    println!("\n| canvas | reduction | kernel ms (GPU timer) | aggregate ms (wall) | readback ms | aggregate+readback ms | end to end incl. upload ms |");
    println!("|---|---|---:|---:|---:|---:|---:|");
    for (w, h) in CANVASES {
        let canvas = Canvas::new(RANGE, RANGE, w, h).unwrap();
        let cases: [(&str, Option<Reduction>, SumMode); 4] = [
            ("count", Some(Reduction::Count), SumMode::Fixed),
            ("mean (fixed point)", Some(Reduction::Mean), SumMode::Fixed),
            ("mean (f32 CAS)", Some(Reduction::Mean), SumMode::CasF32),
            ("count_cat(10)", None, SumMode::Fixed),
        ];
        for (name, red, mode) in cases {
            let run = || match red {
                Some(r) => aggregate(ctx, &pts, r, &canvas, mode).map(|g| g.1),
                None => count_cat(ctx, &pts, 10, &canvas).map(|g| g.1),
            };
            if let Err(e) = run() {
                println!("| {w}x{h} | {name} | fails: {e} | | | | |");
                continue;
            }
            let (mut k, mut a, mut r, mut t, mut dropped) = (vec![], vec![], vec![], vec![], 0);
            for _ in 0..REPS {
                let s = Instant::now();
                let rep = run().unwrap();
                t.push(s.elapsed().as_secs_f64() * 1e3);
                k.push(rep.kernel_ms.unwrap_or(f64::NAN));
                a.push(rep.aggregate_ms);
                r.push(rep.readback_ms);
                dropped = dropped.max(rep.dropped);
            }
            let t = median(t);
            let extra = if dropped > 0 {
                format!(" ({dropped} values dropped)")
            } else {
                String::new()
            };
            println!(
                "| {w}x{h} | {name}{extra} | {:.2} | {:.2} | {:.2} | {t:.2} | {:.1} |",
                median(k),
                median(a),
                median(r),
                t + up
            );
        }
    }
}

fn main() {
    let n = limit_arg();
    header("wgpu (native)");
    let ctx = Context::new().unwrap();
    let info = ctx.adapter_info();
    println!(
        "adapter {} ({:?}, driver {} {}), memory limit {} MB",
        info.name,
        info.backend,
        info.driver,
        info.driver_info,
        ctx.memory_limit() >> 20
    );
    let (v, c) = (load::<f64>("v_f64", n), load::<i32>("cat_i32", n));
    {
        let (x, y) = (load::<f64>("x_f64", n), load::<f64>("y_f64", n));
        run(&ctx, "f64 input", &x, &y, &v, &c);
    }
    let (x, y) = (load::<f32>("x_f32", n), load::<f32>("y_f32", n));
    let v32: Vec<f32> = v.iter().map(|&a| a as f32).collect();
    drop(v);
    run(&ctx, "f32 input", &x, &y, &v32, &c);
    println!("\npeak RSS {:.0} MB", peak_rss_mb());
}
