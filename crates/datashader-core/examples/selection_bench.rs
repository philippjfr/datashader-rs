//! Timings and encoded sizes for `datashader_core::selection`.
//!
//! `cargo run -p datashader-core --release --example selection_bench -- 1000000 5000000`
//!
//! Masks: a lasso over rows in arbitrary order (random rows at 10% and 30%), a sparse scatter
//! (0.1%), a predicate over clustered data (rows sorted by cluster, so the selection is a few
//! long runs), a point-picking selection of 100 rows, and none/all. Sizes are compared with
//! the raw bitmask and with two alternatives: run-length over 64-bit words, and the same
//! containers without the run container.

use std::hint::black_box;
use std::time::Instant;

use datashader_core::index::{GridIndex, Polygon};
use datashader_core::selection::{select, ColumnRef, Predicate, Query, Selection, Shape, Table};
use rayon::prelude::*;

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

fn random(n: usize, p: f64, rng: &mut Rng) -> Selection {
    let mut s = Selection::new(n);
    for i in 0..n {
        if rng.unit() < p {
            s.insert(i);
        }
    }
    s
}

/// Run-length over words: (u32 repeat count, u64 word) per run of identical words.
fn word_rle_size(s: &Selection) -> usize {
    let w = s.words();
    let mut runs = 0;
    let mut i = 0;
    while i < w.len() {
        let mut j = i + 1;
        while j < w.len() && w[j] == w[i] {
            j += 1;
        }
        runs += 1;
        i = j;
    }
    16 + 12 * runs
}

/// The v1 containers without the run container (plain roaring without runs).
fn no_runs_size(s: &Selection) -> usize {
    let mut size = 16;
    for chunk in s.words().chunks(1024) {
        let count: usize = chunk.iter().map(|w| w.count_ones() as usize).sum();
        let bits = chunk.len() * 64;
        size += 1 + if count == 0 || count >= bits - 63 {
            0
        } else {
            (2 + 2 * count).min(8 * chunk.len())
        };
    }
    size
}

fn par_and(a: &mut Selection, b: &Selection) {
    a.words_mut()
        .par_chunks_mut(1 << 14)
        .zip(b.words().par_chunks(1 << 14))
        .for_each(|(x, y)| x.iter_mut().zip(y).for_each(|(p, q)| *p &= q));
}

fn par_count(a: &Selection) -> usize {
    a.words()
        .par_chunks(1 << 14)
        .map(|c| c.iter().map(|w| w.count_ones() as usize).sum::<usize>())
        .sum()
}

/// Morton key of a point in the unit square, 16 bits per axis.
fn morton(x: f64, y: f64) -> u64 {
    let spread = |v: f64| {
        let mut v = (v.clamp(0.0, 1.0) * 65535.0) as u64;
        v = (v | v << 16) & 0x0000_ffff_0000_ffff;
        v = (v | v << 8) & 0x00ff_00ff_00ff_00ff;
        v = (v | v << 4) & 0x0f0f_0f0f_0f0f_0f0f;
        v = (v | v << 2) & 0x3333_3333_3333_3333;
        (v | v << 1) & 0x5555_5555_5555_5555
    };
    spread(x) | spread(y) << 1
}

/// A lasso and a value predicate as one query against computing both masks and and-ing them,
/// with rows in random order and in Morton order (as RowOrder lays them out): skipping the
/// words the lasso left empty only pays when nearby points share words.
fn query_bench(n: usize, reps: usize, rng: &mut Rng) {
    let star: Vec<f64> = (0..24)
        .flat_map(|k| {
            let a = std::f64::consts::PI * k as f64 / 12.0;
            let r = if k % 2 == 0 { 0.15 } else { 0.07 };
            [0.4 + r * a.cos(), 0.6 + r * a.sin()]
        })
        .collect();
    let lasso = Polygon::from_interleaved(&star, &[]).unwrap();
    let pred = Predicate::Gt(0.5);
    println!(
        "\n| lasso and value > 0.5 | rows | lasso rows | selected | lasso + select + and ms \
         | query ms | serial: lasso + select + and ms | serial: query ms |\n\
         |---|---|---|---|---|---|---|---|"
    );
    let mut pts: Vec<(f64, f64, f32)> = (0..n)
        .map(|_| (rng.unit(), rng.unit(), rng.unit() as f32))
        .collect();
    for order in ["random", "morton"] {
        if order == "morton" {
            pts.sort_by_key(|p| morton(p.0, p.1));
        }
        let x: Vec<f64> = pts.iter().map(|p| p.0).collect();
        let y: Vec<f64> = pts.iter().map(|p| p.1).collect();
        let v: Vec<f32> = pts.iter().map(|p| p.2).collect();
        let index = GridIndex::new(&x, &y).unwrap();
        let table = Table::new(n)
            .column("v", ColumnRef::F32(&v))
            .unwrap()
            .coords(&x, &y, &index)
            .unwrap();
        let q = Query::And(vec![
            Query::Within(Shape::Polygon(Box::new(lasso.clone()))),
            Query::r#where("v", pred.clone()),
        ]);
        let separate = |parallel| {
            let mut s = Selection::new(n);
            index.select(&x, &y, &lasso, s.words_mut()).unwrap();
            s.and_assign(&select(&v, &pred, parallel));
            s
        };
        let want = separate(true);
        let got = q.evaluate(&table, true).unwrap();
        assert_eq!(got, want);
        let mut in_lasso = Selection::new(n);
        index.select(&x, &y, &lasso, in_lasso.words_mut()).unwrap();
        println!(
            "| {order} | {n} | {} | {} | {:.3} | {:.3} | {:.3} | {:.3} |",
            in_lasso.count(),
            got.count(),
            time(reps, || separate(true)),
            time(reps, || q.evaluate(&table, true).unwrap()),
            time(reps, || separate(false)),
            time(reps, || q.evaluate(&table, false).unwrap()),
        );
    }
}

fn main() {
    let sizes: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("point counts"))
        .collect();
    let sizes = if sizes.is_empty() {
        vec![1_000_000, 5_000_000]
    } else {
        sizes
    };
    println!("threads: {}", rayon::current_num_threads());
    for n in sizes {
        let mut rng = Rng(n as u64);
        let a = random(n, 0.3, &mut rng);
        let b = random(n, 0.5, &mut rng);
        let reps = 21;
        println!("\n## n = {n}\n");
        query_bench(n, reps, &mut rng);
        println!("| op | ms |\n|---|---|");
        let row = |name: &str, ms: f64| println!("| {name} | {ms:.3} |");
        row("and (by value)", time(reps, || &a & &b));
        let mut c = a.clone();
        row("and_assign", time(reps, || c.and_assign(&b)));
        row("and_assign rayon", time(reps, || par_and(&mut c, &b)));
        row("or_assign", time(reps, || c.or_assign(&b)));
        row("xor_assign", time(reps, || c.xor_assign(&b)));
        row("andnot_assign", time(reps, || c.andnot_assign(&b)));
        row("invert", time(reps, || c.invert()));
        row("count", time(reps, || a.count()));
        row("count rayon", time(reps, || par_count(&a)));
        row("any (none set)", time(reps, || Selection::new(n).any()));
        row("to_indices (30%)", time(reps, || a.to_indices()));
        let idx = a.to_indices();
        row(
            "from_indices (30%)",
            time(reps, || Selection::from_indices(n, &idx).unwrap()),
        );

        let expr: Vec<f32> = (0..n)
            .map(|_| {
                if rng.unit() < 0.05 {
                    f32::NAN
                } else {
                    (rng.unit() * 10.0) as f32
                }
            })
            .collect();
        let expr64: Vec<f64> = expr.iter().map(|&v| v as f64).collect();
        let codes: Vec<i32> = (0..n).map(|_| (rng.unit() * 40.0) as i32).collect();
        let ints: Vec<i64> = (0..n).map(|_| (rng.unit() * 1e12) as i64).collect();
        let uints: Vec<u64> = ints.iter().map(|&v| v as u64).collect();
        let codes32: Vec<i32> = ints.iter().map(|&v| (v >> 10) as i32).collect();
        let int_gt = Predicate::Gt(7e11);
        let gt = Predicate::Gt(7.0);
        let between = Predicate::Between(2.0, 4.0);
        let cats = Predicate::In(vec![1, 5, 17, 33]);
        for parallel in [false, true] {
            let tag = if parallel { "parallel" } else { "serial" };
            row(
                &format!("select f32 gt, {tag}"),
                time(reps, || select(&expr, &gt, parallel)),
            );
            row(
                &format!("select f64 gt, {tag}"),
                time(reps, || select(&expr64, &gt, parallel)),
            );
            row(
                &format!("select f32 between, {tag}"),
                time(reps, || select(&expr, &between, parallel)),
            );
            row(
                &format!("select i32 in (4 codes), {tag}"),
                time(reps, || select(&codes, &cats, parallel)),
            );
            row(
                &format!("select i32 gt, {tag}"),
                time(reps, || select(&codes32, &Predicate::Gt(5e8), parallel)),
            );
            row(
                &format!("select i64 gt, {tag}"),
                time(reps, || select(&ints, &int_gt, parallel)),
            );
            row(
                &format!("select u64 gt, {tag}"),
                time(reps, || select(&uints, &int_gt, parallel)),
            );
        }

        let clustered = {
            // Rows sorted by cluster: a predicate on a per-cluster value selects whole
            // clusters, plus a few scattered rows from the edges of each.
            let mut s = Selection::new(n);
            let mut start = 0;
            while start < n {
                let len = 1 + (rng.unit() * (n as f64 / 50.0)) as usize;
                let end = (start + len).min(n);
                if rng.unit() < 0.4 {
                    s.set_range(start..end, true);
                }
                for _ in 0..len / 100 {
                    let i = start + (rng.unit() * len as f64) as usize;
                    if i < n {
                        s.insert(i);
                    }
                }
                start = end;
            }
            s
        };
        let pick = Selection::from_indices(
            n,
            &(0..100)
                .map(|_| (rng.unit() * n as f64) as u32)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let masks = [
            ("lasso, unordered rows, 30%", a.clone()),
            ("lasso, unordered rows, 10%", random(n, 0.1, &mut rng)),
            ("sparse scatter, 0.1%", random(n, 0.001, &mut rng)),
            ("predicate, clustered rows", clustered),
            ("100 picked rows", pick),
            ("none", Selection::new(n)),
            ("all", Selection::full(n)),
        ];
        println!(
            "\n| mask | count | raw bytes | v1 bytes | word RLE bytes | no-runs bytes | \
             encode ms | decode ms |\n|---|---|---|---|---|---|---|---|"
        );
        for (name, s) in &masks {
            let enc = s.encode();
            assert_eq!(&Selection::decode(&enc, s.len()).unwrap(), s);
            println!(
                "| {name} | {} | {} | {} | {} | {} | {:.3} | {:.3} |",
                s.count(),
                n.div_ceil(8),
                enc.len(),
                word_rle_size(s),
                no_runs_size(s),
                time(reps, || s.encode()),
                time(reps, || Selection::decode(&enc, s.len()).unwrap()),
            );
        }
    }
}
