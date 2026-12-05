//! count_cat times and peak extra memory per strategy.
//!
//! `cargo run -p datashader-core --release --example count_cat_bench -- 1e7 1e8`
//!
//! Data is the five Gaussian blobs of the wgpu and CUDA benches (codes 0, 2, .., 8 of 10
//! categories) on (-8, 8)^2. "extra" is the peak heap allocated during the call beyond the
//! output grid. Each size prints a checksum of the generated data and checks that every
//! strategy returns the serial grid, since bit flips in RAM have corrupted runs before.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use datashader_core::{count_cat, Canvas, Options, Strategy};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let live = LIVE.fetch_add(l.size(), Relaxed) + l.size();
        PEAK.fetch_max(live, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform().max(1e-300), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

fn data(n: usize) -> (Vec<f64>, Vec<f64>, Vec<i32>) {
    let blobs = [
        (2.0, 2.0, 0.1),
        (2.0, -2.0, 0.4),
        (-2.0, -2.0, 1.0),
        (-2.0, 2.0, 2.0),
        (0.0, 0.0, 3.0),
    ];
    let mut rng = Rng(42);
    let (mut x, mut y, mut c) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    for i in 0..n {
        let k = i % blobs.len();
        let (cx, cy, s) = blobs[k];
        x.push(cx + s * rng.normal());
        y.push(cy + s * rng.normal());
        c.push(k as i32 * 2);
    }
    (x, y, c)
}

fn checksum(x: &[f64], y: &[f64], c: &[i32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let bits = x.iter().chain(y).map(|v| v.to_bits());
    for b in bits.chain(c.iter().map(|&v| v as u64)) {
        h = (h ^ b).wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn main() {
    let mut sizes: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse::<f64>().expect("size") as usize)
        .collect();
    if sizes.is_empty() {
        sizes.push(10_000_000);
    }
    let reps = 9;
    let threads = rayon::current_num_threads();
    println!("{threads} threads, median of {reps}");
    println!("| points | canvas | strategy | ms | extra MB |");
    println!("|---|---|---|---|---|");
    for n in sizes {
        let (x, y, c) = data(n);
        eprintln!("n={n} checksum={:016x}", checksum(&x, &y, &c));
        for (w, h) in [(800, 600), (1600, 1200)] {
            let canvas = Canvas::new((-8.0, 8.0), (-8.0, 8.0), w, h).unwrap();
            let out_bytes = w * h * 10 * 4;
            let want = count_cat(&x, &y, &c, 10, &canvas, &Options::serial()).unwrap();
            for name in ["serial", "grid", "tiled", "auto"] {
                let opts = match name {
                    "serial" => Options::serial(),
                    s => Options::parallel().with_strategy(Strategy::parse(s).unwrap()),
                };
                let mut times = vec![];
                let mut extra = 0;
                for _ in 0..reps {
                    let base = LIVE.load(Relaxed);
                    PEAK.store(base, Relaxed);
                    let t = Instant::now();
                    let got = count_cat(&x, &y, &c, 10, &canvas, &opts).unwrap();
                    times.push(t.elapsed().as_secs_f64() * 1e3);
                    extra = extra.max(PEAK.load(Relaxed) - base - out_bytes);
                    assert!(got == want, "{name} differs from serial at n={n} {w}x{h}");
                }
                times.sort_by(f64::total_cmp);
                println!(
                    "| {n:.0e} | {w}x{h} | {name} | {:.1} | {:.1} |",
                    times[reps / 2],
                    extra as f64 / 1e6
                );
            }
        }
    }
}
