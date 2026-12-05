//! Encoded selection sizes with and without a Morton row order, and the cost of the order.
//!
//! `cargo run -p datashader-core --release --example row_order_bench -- 10000000 100000000`
//!
//! Points are uniform in the unit square (f32). Lassos are 64-vertex wobbly loops whose area
//! is 1% and 30% of the square. Each lasso is selected through a `GridIndex` over the
//! original rows and over the rows reordered by `RowOrder::morton`, and both selections are
//! encoded in the v1 wire format. The two must map onto each other exactly.

use std::hint::black_box;
use std::time::Instant;

use datashader_core::index::{words_for, GridIndex, Polygon, RowOrder};
use datashader_core::selection::Selection;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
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

/// A loop around (0.5, 0.5) with a wobbling radius, scaled to `area`.
fn lasso(area: f64) -> Polygon {
    let n = 64;
    let r: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / n as f64 * std::f64::consts::TAU;
            1.0 + 0.25 * (3.0 * t).sin() + 0.1 * (7.0 * t + 1.0).cos()
        })
        .collect();
    let unit_area: f64 = (0..n)
        .map(|i| 0.5 * r[i] * r[(i + 1) % n] * (std::f64::consts::TAU / n as f64).sin())
        .sum();
    let s = (area / unit_area).sqrt();
    let ring: Vec<[f64; 2]> = (0..n)
        .map(|i| {
            let t = i as f64 / n as f64 * std::f64::consts::TAU;
            [0.5 + s * r[i] * t.cos(), 0.5 + s * r[i] * t.sin()]
        })
        .collect();
    Polygon::from_rings([ring]).unwrap()
}

fn checksum(v: &[f32]) -> u64 {
    v.iter()
        .fold(0u64, |h, x| h.rotate_left(5) ^ x.to_bits() as u64)
}

fn query(index: &GridIndex, x: &[f32], y: &[f32], p: &Polygon) -> Selection {
    let mut w = vec![0u64; words_for(x.len())];
    index.select_polygon(x, y, p, &mut w).unwrap();
    Selection::from_words(x.len(), w).unwrap()
}

fn mb(bytes: usize) -> String {
    format!("{:.3}", bytes as f64 / 1e6)
}

fn main() {
    let sizes: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("point counts"))
        .collect();
    let sizes = if sizes.is_empty() {
        vec![1_000_000]
    } else {
        sizes
    };
    println!("threads: {}", rayon::current_num_threads());
    for n in sizes {
        let mut rng = Rng(0x9e37_79b9 ^ n as u64);
        let x: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
        let y: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
        let (cx, cy) = (checksum(&x), checksum(&y));
        let reps = if n > 20_000_000 { 5 } else { 11 };
        println!("\n## n = {n}\n");
        println!("checksums x {cx:016x} y {cy:016x}\n");

        let order_ms = time(reps, || RowOrder::morton(&x, &y).unwrap());
        let order = RowOrder::morton(&x, &y).unwrap();
        let apply_ms = time(reps, || order.apply(&x).unwrap());
        let xs = order.apply(&x).unwrap();
        let ys = order.apply(&y).unwrap();
        let index_ms = time(reps, || GridIndex::new(&x, &y).unwrap());
        let index = GridIndex::new(&x, &y).unwrap();
        let sorted_index_ms = time(reps, || GridIndex::new(&xs, &ys).unwrap());
        let sorted_index = GridIndex::new(&xs, &ys).unwrap();
        println!("| step | ms |\n|---|---|");
        println!("| RowOrder::morton (x, y) | {order_ms:.1} |");
        println!("| apply, one f32 column | {apply_ms:.1} |");
        println!("| GridIndex::new, original rows | {index_ms:.1} |");
        println!("| GridIndex::new, sorted rows | {sorted_index_ms:.1} |");
        println!("| order memory | {} MB |", mb(4 * order.len()));

        println!(
            "\n| lasso | selected | raw MB | original MB | sorted MB | ratio | query orig ms | query sorted ms | encode orig ms | encode sorted ms | to_original ms | to_sorted ms |"
        );
        println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
        for area in [0.01, 0.3] {
            let p = lasso(area);
            let orig = query(&index, &x, &y, &p);
            let sorted = query(&sorted_index, &xs, &ys, &p);
            assert_eq!(orig.count(), sorted.count());
            assert_eq!(order.to_original(&sorted).unwrap(), orig, "to_original");
            assert_eq!(order.to_sorted(&orig).unwrap(), sorted, "to_sorted");
            let (eo, es) = (orig.encode(), sorted.encode());
            assert_eq!(Selection::decode(&es, n).unwrap(), sorted);
            println!(
                "| {:.0}% | {:.2}% | {} | {} | {} | {:.0}x | {:.1} | {:.1} | {:.1} | {:.2} | {:.1} | {:.1} |",
                area * 100.0,
                100.0 * orig.count() as f64 / n as f64,
                mb(8 * words_for(n)),
                mb(eo.len()),
                mb(es.len()),
                eo.len() as f64 / es.len() as f64,
                time(reps, || query(&index, &x, &y, &p)),
                time(reps, || query(&sorted_index, &xs, &ys, &p)),
                time(reps, || orig.encode()),
                time(reps, || sorted.encode()),
                time(reps, || order.to_original(&sorted).unwrap()),
                time(reps, || order.to_sorted(&orig).unwrap()),
            );
        }
        assert_eq!(
            (checksum(&x), checksum(&y)),
            (cx, cy),
            "data changed in memory"
        );
    }
}
