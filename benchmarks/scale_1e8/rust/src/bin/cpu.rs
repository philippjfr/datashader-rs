//! Rust core on the CPU (rayon): count, mean and count_cat on f64 and f32 coordinates.

use bench_1e8::*;
use datashader_core::{aggregate, auto_strategy, count_cat, Canvas, Float, Options, Reduction};

fn run<T: Float>(label: &str, x: &[T], y: &[T], v: &[T], c: &[i32]) {
    println!("\n### {label}, {} points\n", x.len());
    println!(
        "| canvas | reduction | parallel ms | serial ms | extra peak MB (parallel) | strategy |"
    );
    println!("|---|---|---:|---:|---:|---|");
    for (w, h) in CANVASES {
        let canvas = Canvas::new(RANGE, RANGE, w, h).unwrap();
        for (name, red) in [("count", Reduction::Count), ("mean", Reduction::Mean)] {
            let vals = (red != Reduction::Count).then_some(v);
            let par = time(|| aggregate(red, x, y, vals, &canvas, &Options::parallel()).unwrap());
            let ser = time(|| aggregate(red, x, y, vals, &canvas, &Options::serial()).unwrap());
            let mem = extra_peak_mb(|| {
                aggregate(red, x, y, vals, &canvas, &Options::parallel()).unwrap()
            });
            let s = auto_strategy(red, x, y, &canvas, true).unwrap();
            let s = format!("{:?} {:?}", s.kind.unwrap(), s.layout);
            println!("| {w}x{h} | {name} | {par:.1} | {ser:.1} | {mem:.0} | {s} |");
        }
        let par = time(|| count_cat(x, y, c, 10, &canvas, &Options::parallel()).unwrap());
        let ser = time(|| count_cat(x, y, c, 10, &canvas, &Options::serial()).unwrap());
        let mem = extra_peak_mb(|| count_cat(x, y, c, 10, &canvas, &Options::parallel()).unwrap());
        println!("| {w}x{h} | count_cat(10) | {par:.1} | {ser:.1} | {mem:.0} | |");
    }
}

fn main() {
    let n = limit_arg();
    header("Rust core CPU");
    let (v, c) = (load::<f64>("v_f64", n), load::<i32>("cat_i32", n));
    {
        let (x, y) = (load::<f64>("x_f64", n), load::<f64>("y_f64", n));
        run("f64", &x, &y, &v, &c);
    }
    let (x, y) = (load::<f32>("x_f32", n), load::<f32>("y_f32", n));
    let v32: Vec<f32> = v.iter().map(|&a| a as f32).collect();
    drop(v);
    run("f32 (values f32)", &x, &y, &v32, &c);
    println!("\npeak RSS {:.0} MB", peak_rss_mb());
}
