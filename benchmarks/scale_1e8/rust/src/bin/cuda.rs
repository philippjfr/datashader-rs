//! datashader-cuda: upload, kernel and readback for count, mean and count_cat.
//!
//! First tries the default device memory limit and prints what fails, then raises it.

use bench_1e8::*;
use datashader_core::{Canvas, Reduction};
use datashader_cuda::{set_memory_limit, Float, Gpu};

fn run<T: Float>(gpu: &Gpu, label: &str, x: &[T], y: &[T], v: &[T], c: &[i32]) {
    println!("\n### {label}, {} points\n", x.len());
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    let up = median(
        (0..REPS)
            .map(|_| ms(gpu.upload(x, y, Some(v)).unwrap().upload_time))
            .collect(),
    );
    let pts = gpu.upload(x, y, Some(v)).unwrap();
    let codes = gpu.upload_codes(c).unwrap();
    let (total, free) = gpu.memory().unwrap();
    println!(
        "upload x,y,v {up:.1} ms, codes {:.1} ms; device memory used {:.0} MB of {:.0} MB",
        ms(codes.upload_time),
        (total - free) as f64 / 1e6,
        total as f64 / 1e6
    );
    println!("\n| canvas | reduction | kernel ms | readback ms | kernel+readback ms | end to end incl. upload ms |");
    println!("|---|---|---:|---:|---:|---:|");
    for (w, h) in CANVASES {
        let canvas = Canvas::new(RANGE, RANGE, w, h).unwrap();
        let row = |name: &str, f: &mut dyn FnMut() -> datashader_cuda::Timings, upload: f64| {
            f();
            let ts: Vec<_> = (0..REPS).map(|_| f()).collect();
            let k = median(ts.iter().map(|t| ms(t.aggregate)).collect());
            let r = median(ts.iter().map(|t| ms(t.readback)).collect());
            let kr = median(ts.iter().map(|t| ms(t.aggregate + t.readback)).collect());
            println!(
                "| {w}x{h} | {name} | {k:.2} | {r:.2} | {kr:.2} | {:.1} |",
                kr + upload
            );
        };
        for (name, red) in [("count", Reduction::Count), ("mean", Reduction::Mean)] {
            row(
                name,
                &mut || gpu.aggregate(red, &pts, &canvas).unwrap().1,
                up,
            );
        }
        row(
            "count_cat(10)",
            &mut || gpu.count_cat(&pts, &codes, 10, &canvas).unwrap().1,
            up + ms(codes.upload_time),
        );
    }
}

fn main() {
    let n = limit_arg();
    header("CUDA");
    let gpu = Gpu::get().unwrap();
    println!(
        "{} sm_{}{}",
        gpu.name, gpu.compute_capability.0, gpu.compute_capability.1
    );
    let (v, c) = (load::<f64>("v_f64", n), load::<i32>("cat_i32", n));
    let (x, y) = (load::<f64>("x_f64", n), load::<f64>("y_f64", n));
    match gpu.upload(&x, &y, Some(&v)) {
        Ok(_) => println!("f64 upload fits the default memory limit"),
        Err(e) => println!("f64 upload with the default memory limit fails: {e}"),
    }
    set_memory_limit(16 << 30);
    println!("memory limit raised to 16 GiB");
    run(gpu, "f64", &x, &y, &v, &c);
    drop((x, y));
    let (x, y) = (load::<f32>("x_f32", n), load::<f32>("y_f32", n));
    let v32: Vec<f32> = v.iter().map(|&a| a as f32).collect();
    run(gpu, "f32 (values f32)", &x, &y, &v32, &c);
    println!("\npeak RSS {:.0} MB", peak_rss_mb());
}
