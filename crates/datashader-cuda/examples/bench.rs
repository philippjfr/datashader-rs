//! Benchmark: CUDA upload, aggregate and readback against datashader-core on the CPU.
//!
//! cargo run --release -p datashader-cuda --example bench -- [points...] [--f32] [--reps N]
//!
//! Points default to 1e6 and 5e6; run scripts/check-mem.sh 8 first above 1e6. Data is five
//! Gaussian blobs over [0, 1]^2 (hot cells, so atomics contend) with uniform values. Times
//! are medians over the repetitions, in milliseconds.

use std::time::{Duration, Instant};

use datashader_core::{Canvas, Options, Reduction};
use datashader_cuda::{Float, Gpu};

struct Rng(u64);

impl Rng {
    fn f64(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.f64().max(1e-300), self.f64());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

fn data(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<i32>) {
    let blobs = [
        (0.2, 0.3, 0.05),
        (0.7, 0.7, 0.1),
        (0.5, 0.5, 0.2),
        (0.8, 0.2, 0.02),
        (0.3, 0.8, 0.08),
    ];
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut x, mut y, mut v, mut c) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    for i in 0..n {
        let (cx, cy, s) = blobs[i % blobs.len()];
        x.push(cx + s * r.normal());
        y.push(cy + s * r.normal());
        v.push(r.f64() * 100.0);
        c.push((i % 10) as i32);
    }
    (x, y, v, c)
}

fn median(mut t: Vec<Duration>) -> f64 {
    t.sort();
    t[t.len() / 2].as_secs_f64() * 1e3
}

fn time<R>(reps: usize, mut f: impl FnMut() -> R) -> f64 {
    f();
    median(
        (0..reps)
            .map(|_| {
                let s = Instant::now();
                std::hint::black_box(f());
                s.elapsed()
            })
            .collect(),
    )
}

fn run<T: Float>(gpu: &Gpu, n: usize, reps: usize, conv: impl Fn(&[f64]) -> Vec<T>) {
    let (x, y, v, c) = data(n);
    let (x, y, v) = (conv(&x), conv(&y), conv(&v));
    let upload = median(
        (0..reps)
            .map(|_| gpu.upload(&x, &y, Some(&v)).unwrap().upload_time)
            .collect(),
    );
    let points = gpu.upload(&x, &y, Some(&v)).unwrap();
    let codes = gpu.upload_codes(&c).unwrap();
    println!(
        "\n{n} points ({}), upload x,y,v {upload:.2} ms, codes {:.2} ms",
        std::any::type_name::<T>(),
        codes.upload_time.as_secs_f64() * 1e3
    );
    println!(
        "| canvas | reduction | CUDA aggregate | CUDA readback | CUDA total | core CPU | speedup |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|");
    let opts = Options::parallel();
    for (w, h) in [(800, 600), (1600, 1200)] {
        let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), w, h).unwrap();
        let row = |name: &str,
                   gpu_run: &mut dyn FnMut() -> datashader_cuda::Timings,
                   cpu: &mut dyn FnMut()| {
            gpu_run();
            let ts: Vec<_> = (0..reps).map(|_| gpu_run()).collect();
            let agg = median(ts.iter().map(|t| t.aggregate).collect());
            let rb = median(ts.iter().map(|t| t.readback).collect());
            let total = median(ts.iter().map(|t| t.aggregate + t.readback).collect());
            let core = time(reps, cpu);
            println!(
                "| {w}x{h} | {name} | {agg:.3} | {rb:.3} | {total:.3} | {core:.3} | {:.1}x |",
                core / total
            );
        };
        for red in Reduction::ALL {
            row(
                red.name(),
                &mut || gpu.aggregate(red, &points, &canvas).unwrap().1,
                &mut || {
                    datashader_core::aggregate(red, &x, &y, Some(&v), &canvas, &opts).unwrap();
                },
            );
        }
        row(
            "count_cat(10)",
            &mut || gpu.count_cat(&points, &codes, 10, &canvas).unwrap().1,
            &mut || {
                datashader_core::count_cat(&x, &y, &c, 10, &canvas, &opts).unwrap();
            },
        );
    }
}

fn main() {
    let mut sizes = vec![];
    let mut f32_too = false;
    let mut reps = 15;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--f32" => f32_too = true,
            "--reps" => reps = args.next().unwrap().parse().unwrap(),
            s => sizes.push(s.parse::<f64>().unwrap() as usize),
        }
    }
    if sizes.is_empty() {
        sizes = vec![1_000_000, 5_000_000];
    }
    let gpu = Gpu::get().unwrap();
    println!(
        "{} (sm_{}{}), {} CPU threads, NVRTC compile+load {:.0} ms",
        gpu.name,
        gpu.compute_capability.0,
        gpu.compute_capability.1,
        rayon_threads(),
        gpu.compile_time.as_secs_f64() * 1e3
    );
    for n in sizes {
        run::<f64>(gpu, n, reps, |a| a.to_vec());
        if f32_too {
            run::<f32>(gpu, n, reps, |a| a.iter().map(|&f| f as f32).collect());
        }
    }
}

fn rayon_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}
