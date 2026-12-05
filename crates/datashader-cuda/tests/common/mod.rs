#![allow(dead_code)]

use datashader_cuda::{Error, Gpu};

/// The device, or `None` (with a note on stderr) so tests skip on machines without CUDA.
pub fn gpu() -> Option<&'static Gpu> {
    match Gpu::get() {
        Ok(g) => Some(g),
        Err(Error::Unavailable(why)) => {
            eprintln!("skipping: {why}");
            None
        }
        Err(e) => panic!("CUDA init failed: {e}"),
    }
}

/// xorshift64*, so the tests need no extra dependency.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in [0, 1).
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Points over [-0.1, 1.1) with NaNs, exact bin edges and range bounds mixed in, so the
/// pixel mapping's edge cases are hit. Values are mostly positive with some NaN and negatives.
pub fn points(n: usize, width: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<i32>) {
    let mut r = Rng::new(seed);
    let (mut x, mut y, mut v, mut c) = (vec![], vec![], vec![], vec![]);
    for i in 0..n {
        let coord = |r: &mut Rng| match r.next_u64() % 50 {
            0 => f64::NAN,
            1 => 1.0,
            2 => 0.0,
            3 => (r.next_u64() % width as u64) as f64 / width as f64,
            _ => r.f64() * 1.2 - 0.1,
        };
        x.push(coord(&mut r));
        y.push(coord(&mut r));
        v.push(match i % 37 {
            0 => f64::NAN,
            1 => -r.f64() * 10.0,
            _ => r.f64() * 100.0,
        });
        c.push((r.next_u64() % 7) as i32 - 1);
    }
    (x, y, v, c)
}
