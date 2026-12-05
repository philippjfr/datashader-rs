//! GridIndex build and query times against a brute-force scan.
//!
//! `cargo run -p datashader-core --release --example index_bench -- 1000000 5000000`
//!
//! Data is embedding-like (Gaussian blobs of different sizes) or uniform; lassos are noisy
//! loops of 50 to 200 vertices scaled to cover about 1%, 10% and 30% of the points, and the
//! box covers about 30%. Index times are on one thread and on rayon's pool; the scan is the
//! parallel brute force a caller without an index would run. The data checksum shows
//! whether the generated coordinates came out the same on every run.

use std::hint::black_box;
use std::time::Instant;

use datashader_core::index::{words_for, Polygon, Rect, Region};
use datashader_core::GridIndex;
use rayon::prelude::*;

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
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform().max(1e-300), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

fn data(kind: &str, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    if kind == "uniform" {
        return (0..n)
            .map(|_| (r.range(-10.0, 10.0), r.range(-10.0, 10.0)))
            .unzip();
    }
    let centers: Vec<(f64, f64, f64)> = (0..20)
        .map(|_| {
            (
                r.range(-10.0, 10.0),
                r.range(-10.0, 10.0),
                r.range(0.05, 1.5),
            )
        })
        .collect();
    (0..n)
        .map(|_| {
            let (cx, cy, s) = centers[(r.next() % 20) as usize];
            (cx + s * r.normal(), cy + s * r.normal())
        })
        .unzip()
}

fn lasso(seed: u64, nv: usize, scale: f64) -> Vec<[f64; 2]> {
    let mut r = Rng(seed);
    (0..nv)
        .map(|i| {
            let t = std::f64::consts::TAU * i as f64 / nv as f64;
            let rr = scale * (1.0 + 0.3 * (3.0 * t).sin() + 0.03 * r.normal());
            [rr * t.cos(), 0.7 * rr * t.sin()]
        })
        .collect()
}

/// A coastline-like ring: harmonics up to `nv / 8` with amplitudes falling as 1/k, so
/// neighbouring vertices stay close as on real boundaries.
fn coastline(seed: u64, nv: usize, scale: f64, cx: f64, cy: f64) -> Vec<[f64; 2]> {
    let mut r = Rng(seed);
    let harmonics: Vec<(f64, f64)> = (1..=nv / 8)
        .map(|k| (0.15 / k as f64, r.range(0.0, std::f64::consts::TAU)))
        .collect();
    (0..nv)
        .map(|i| {
            let t = std::f64::consts::TAU * i as f64 / nv as f64;
            let w: f64 = harmonics
                .iter()
                .enumerate()
                .map(|(k, (a, p))| a * ((k + 1) as f64 * t + p).sin())
                .sum();
            let rr = scale * (1.0 + w);
            [cx + rr * t.cos(), cy + 0.7 * rr * t.sin()]
        })
        .collect()
}

/// Brute force on the pool: each task owns whole words, so no atomics.
fn par_scan<R: Region + ?Sized>(x: &[f64], y: &[f64], region: &R, words: &mut [u64]) -> usize {
    words
        .par_chunks_mut(1024)
        .enumerate()
        .map(|(c, ws)| {
            let lo = c * 1024 * 64;
            let hi = (lo + ws.len() * 64).min(x.len());
            let mut count = 0;
            for i in lo..hi {
                let (xi, yi) = (x[i], y[i]);
                if xi.is_finite() && yi.is_finite() && region.contains(xi, yi) {
                    ws[(i - lo) / 64] |= 1 << (i % 64);
                    count += 1;
                }
            }
            count
        })
        .sum()
}

fn checksum(v: &[f64]) -> u64 {
    v.iter().fold(0xcbf2_9ce4_8422_2325, |h, x| {
        (h ^ x.to_bits()).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn median_ms(reps: usize, mut f: impl FnMut()) -> f64 {
    let mut t: Vec<f64> = (0..reps)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[reps / 2]
}

fn main() {
    let sizes: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse::<f64>().expect("point counts") as usize)
        .collect();
    let sizes = if sizes.is_empty() {
        vec![1_000_000]
    } else {
        sizes
    };
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    println!("{} threads", rayon::current_num_threads());
    println!("| data | points | build ms (1 thread) | build ms | index MB | query | selected | index ms (1 thread) | index ms | parallel scan ms | vs scan |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    for &n in &sizes {
        for kind in ["clustered", "uniform"] {
            let (x, y) = data(kind, n);
            eprintln!(
                "{kind} {n:.0e}: checksum {:016x} {:016x}",
                checksum(&x),
                checksum(&y)
            );
            let reps = if n > 20_000_000 { 3 } else { 5 };
            let build1 = median_ms(reps, || {
                one.install(|| black_box(GridIndex::new(&x, &y).unwrap()));
            });
            let build = median_ms(reps, || {
                black_box(GridIndex::new(&x, &y).unwrap());
            });
            let index = GridIndex::new(&x, &y).unwrap();
            let mut words = vec![0u64; words_for(n)];
            let mut queries: Vec<(String, Box<dyn Region>)> = Vec::new();
            for (target, nv) in [(0.01, 50), (0.10, 120), (0.30, 200)] {
                // Bisect the lasso's scale until it covers about `target` of the points.
                let (mut lo, mut hi) = (0.0, 30.0);
                let mut poly = Polygon::from_rings([lasso(7, nv, hi)]).unwrap();
                for _ in 0..30 {
                    let mid = 0.5 * (lo + hi);
                    poly = Polygon::from_rings([lasso(7, nv, mid)]).unwrap();
                    words.fill(0);
                    let c = index.select_polygon(&x, &y, &poly, &mut words).unwrap();
                    if (c as f64) < target * n as f64 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                queries.push((
                    format!("lasso {:.0}% ({nv} verts)", target * 100.0),
                    Box::new(poly),
                ));
            }
            let (mut lo, mut hi) = (0.0, 30.0);
            for _ in 0..30 {
                let mid = 0.5 * (lo + hi);
                words.fill(0);
                let rect = Rect::new(-mid, -0.6 * mid, mid, 0.6 * mid);
                let c = index.select_box(&x, &y, rect, &mut words).unwrap();
                if (c as f64) < 0.3 * n as f64 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            queries.push((
                "box 30%".into(),
                Box::new(Rect::new(-hi, -0.6 * hi, hi, 0.6 * hi)),
            ));
            // An admin-boundary-like multipolygon: a 5000-vertex outline with 40 lakes.
            let mut rings = vec![coastline(11, 5000, 8.0, 0.0, 0.0)];
            let mut r = Rng(12);
            for i in 0..40 {
                let (cx, cy) = (r.range(-5.0, 5.0), r.range(-3.0, 3.0));
                rings.push(coastline(13 + i, 100, r.range(0.2, 1.0), cx, cy));
            }
            let poly = Polygon::from_rings(rings).unwrap();
            queries.push((
                format!("multipolygon ({} edges)", poly.num_edges()),
                Box::new(poly),
            ));

            for (name, region) in &queries {
                let region = region.as_ref();
                let mut selected = 0;
                let t1 = median_ms(reps, || {
                    words.fill(0);
                    one.install(|| black_box(index.select(&x, &y, region, &mut words).unwrap()));
                });
                let t = median_ms(9, || {
                    words.fill(0);
                    selected = index.select(&x, &y, region, &mut words).unwrap();
                });
                let mut check = vec![0u64; words_for(n)];
                let t_scan = median_ms(reps, || {
                    check.fill(0);
                    black_box(par_scan(&x, &y, region, &mut check));
                });
                assert!(check == words, "{name}: index and scan disagree");
                println!(
                    "| {kind} | {n:.0e} | {build1:.0} | {build:.0} | {:.0} | {name} | {selected} | {t1:.2} | {t:.2} | {t_scan:.2} | {:.1}x |",
                    index.bytes() as f64 / 1e6,
                    t_scan / t
                );
            }
            let t_knn = median_ms(101, || {
                black_box(index.nearest(&x, &y, 0.3, -0.2, 10, None).unwrap());
            });
            println!("kNN k=10 on {kind} {n:.0e}: {:.1} us", t_knn * 1e3);
        }
    }
}
