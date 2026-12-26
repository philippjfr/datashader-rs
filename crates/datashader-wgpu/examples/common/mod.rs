#![allow(dead_code)]

use std::time::Instant;

pub const RUNS: usize = 15;

pub fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

pub fn time<T>(runs: usize, mut f: impl FnMut() -> T) -> f64 {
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

/// Runs `f` for at least 300 ms so the GPU is back at full clocks after CPU work; a few short
/// warm-up calls are not enough and leave some kernels 4x slower.
pub fn warm_up<E>(mut f: impl FnMut() -> Result<(), E>) -> Result<(), E> {
    let t = Instant::now();
    while t.elapsed().as_millis() < 300 {
        f()?;
    }
    Ok(())
}

pub fn warm_up_ok(mut f: impl FnMut()) {
    let _ = warm_up(|| {
        f();
        Ok::<(), ()>(())
    });
}

pub struct Rng(pub u64);

impl Rng {
    pub fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        (-2.0 * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

/// Five gaussian blobs of different widths, like datashader's census-style benchmarks.
pub fn blobs(n: usize, categorical: bool) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<i32>) {
    let centers = [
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
        Vec::with_capacity(if categorical { n } else { 0 }),
    );
    for i in 0..n {
        let k = i % centers.len();
        let (cx, cy, s) = centers[k];
        x.push(cx + s * rng.normal());
        y.push(cy + s * rng.normal());
        v.push(rng.normal() * 10.0 + if categorical { k as f64 } else { 0.0 });
        if categorical {
            c.push(k as i32 * 2);
        }
    }
    (x, y, v, c)
}

pub fn sizes(default: &[usize]) -> Result<Vec<usize>, Box<dyn std::error::Error>> {
    let sizes: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse::<f64>().map(|v| v as usize))
        .collect::<Result<_, _>>()?;
    Ok(if sizes.is_empty() {
        default.to_vec()
    } else {
        sizes
    })
}
