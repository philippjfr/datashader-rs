//! Timings for the selection statistics in `datashader_core::selection`.
//!
//! `cargo run -p datashader-core --release --example stats_bench -- 10000000 100000000`
//!
//! Float32 x, y and values with int32 codes (8 categories), so 1e8 rows take 1.6 GB. Each
//! size runs a random 1% and 30% selection (the worst case: every word is partly set) and a
//! clustered 30% selection (long runs, as after a lasso on Morton-ordered rows). The data is
//! deterministic and its checksum is printed, so runs on different machines can be compared.

use std::hint::black_box;
use std::time::Instant;

use datashader_core::selection::{
    aggregate_selected, category_counts, column_stats, count_cat_selected, histogram, Selection,
};
use datashader_core::{aggregate, Canvas, Options, Reduction};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Median of `reps` runs in milliseconds.
fn time<T>(reps: usize, mut f: impl FnMut() -> T) -> f64 {
    let mut t: Vec<f64> = (0..reps)
        .map(|_| {
            let s = Instant::now();
            black_box(f());
            s.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[reps / 2]
}

fn checksum(parts: &[&[u32]]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for p in parts {
        for &w in *p {
            h = (h ^ w as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

fn main() {
    let sizes: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse::<f64>().expect("size") as usize)
        .collect();
    let sizes = if sizes.is_empty() {
        vec![1_000_000]
    } else {
        sizes
    };
    let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 800, 600).unwrap();
    println!(
        "threads {}, canvas 800x600, times in ms (median)",
        rayon::current_num_threads()
    );
    for n in sizes {
        let mut r = Rng(42);
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut v = Vec::with_capacity(n);
        let mut c = Vec::with_capacity(n);
        for _ in 0..n {
            let (a, b) = (r.unit(), r.unit());
            x.push((a * a) as f32);
            y.push((0.5 + 0.3 * (b - 0.5)) as f32);
            v.push((a * 10.0 - b) as f32);
            c.push((r.next() % 8) as i32);
        }
        let bits = |s: &[f32]| s.iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
        let codes: Vec<u32> = c.iter().map(|&k| k as u32).collect();
        println!(
            "\nn = {n}, data checksum {:016x}",
            checksum(&[&bits(&x), &bits(&y), &bits(&v), &codes])
        );
        let reps = if n > 50_000_000 { 3 } else { 7 };
        let full = time(reps, || {
            aggregate(
                Reduction::Count,
                &x,
                &y,
                None,
                &canvas,
                &Options::parallel(),
            )
            .unwrap()
        });
        println!("reference: aggregate count over all rows, parallel {full:.1}");

        let mut sels = Vec::new();
        for p in [0.01, 0.3] {
            let mut s = Selection::new(n);
            for i in 0..n {
                if r.unit() < p {
                    s.insert(i);
                }
            }
            sels.push((format!("random {}%", p * 100.0), s));
        }
        let mut s = Selection::new(n);
        let mut i = 0;
        while i < n {
            let len = 3000 + (r.next() % 3000) as usize;
            s.set_range(i..(i + len).min(n), true);
            i += len * 10 / 3;
        }
        sels.push(("clustered 30%".to_owned(), s));

        println!(
            "{:<15} {:>9} | {:>17} {:>17} {:>17} {:>17} {:>17} {:>17}",
            "selection",
            "rows",
            "column_stats",
            "category_counts",
            "histogram(64)",
            "agg count",
            "agg mean",
            "count_cat"
        );
        println!("{:<15} {:>9} | {}", "", "", "   serial parallel ".repeat(6));
        for (name, s) in &sels {
            let mut row = Vec::new();
            for par in [false, true] {
                let o = if par {
                    Options::parallel()
                } else {
                    Options::serial()
                };
                row.push([
                    time(reps, || column_stats(&v, s, par).unwrap()),
                    time(reps, || category_counts(&c, 8, s, par).unwrap()),
                    time(reps, || histogram(&v, s, 64, (-1.0, 10.0), par).unwrap()),
                    time(reps, || {
                        aggregate_selected(Reduction::Count, &x, &y, None, s, &canvas, &o).unwrap()
                    }),
                    time(reps, || {
                        aggregate_selected(Reduction::Mean, &x, &y, Some(&v), s, &canvas, &o)
                            .unwrap()
                    }),
                    time(reps, || {
                        count_cat_selected(&x, &y, &c, 8, s, &canvas, &o).unwrap()
                    }),
                ]);
            }
            let cols: String = (0..6)
                .map(|k| format!(" {:>8.1} {:>8.1}", row[0][k], row[1][k]))
                .collect();
            println!("{name:<15} {:>9} |{cols}", s.count());
        }
    }
}
