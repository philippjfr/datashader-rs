#![allow(dead_code)]

/// xorshift64*, so the tests need no dependencies and run the same everywhere.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Overlapping clusters spanning several orders of magnitude in density, with a few codes
/// outside `0..ncat` and NaN coordinates.
pub fn points(n: usize, ncat: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<i32>) {
    let mut r = Rng(seed);
    let (mut x, mut y, mut c) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let k = (r.next() % (ncat as u64 + 1)) as i32 - (i % 97 == 0) as i32;
        let spread = 0.02 + 0.3 * r.unit().powi(3);
        let cx = 0.2 + 0.6 * (k.max(0) as f64 / ncat as f64);
        let mut px = (cx + spread * (r.unit() - 0.5)) as f32;
        let py = (0.5 + spread * (r.unit() - 0.5) * 2.0) as f32;
        if i % 1001 == 0 {
            px = f32::NAN;
        }
        x.push(px);
        y.push(py);
        c.push(k);
    }
    (x, y, c)
}
