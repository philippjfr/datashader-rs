//! Selection bitmask PR: set operations, popcount, value predicates and the wire encoding,
//! on a lasso-shaped mask (points inside an ellipse, scattered in row order), a
//! predicate-shaped mask (value > t) and a contiguous range (best case for the encoding).

use bench_1e8::*;
use core_selection::selection::{select, Predicate, Selection};
use rayon::prelude::*;

fn ellipse_mask(x: &[f64], y: &[f64], (cx, cy, rx, ry): (f64, f64, f64, f64)) -> Selection {
    let n = x.len();
    let mut words = vec![0u64; n.div_ceil(64)];
    words.par_iter_mut().enumerate().for_each(|(w, word)| {
        for i in w * 64..((w + 1) * 64).min(n) {
            let (dx, dy) = ((x[i] - cx) / rx, (y[i] - cy) / ry);
            if dx * dx + dy * dy <= 1.0 {
                *word |= 1 << (i - w * 64);
            }
        }
    });
    Selection::from_words(n, words).unwrap()
}

fn main() {
    let n = limit_arg();
    header("Selection bitmask");
    let v = load::<f64>("v_f64", n);
    let len = v.len();
    println!(
        "{len} rows, mask {:.1} MB raw",
        len.div_ceil(64) as f64 * 8.0 / 1e6
    );

    println!("\n| predicate | selected | parallel ms | serial ms |");
    println!("|---|---:|---:|---:|");
    for (name, p) in [
        ("value > 5", Predicate::Gt(5.0)),
        ("-1 <= value <= 1", Predicate::Between(-1.0, 1.0)),
    ] {
        let tp = time(|| select(&v, &p, true));
        let ts = time(|| select(&v, &p, false));
        println!(
            "| {name} | {} | {tp:.1} | {ts:.1} |",
            select(&v, &p, true).count()
        );
    }
    let pred = select(&v, &Predicate::Gt(5.0), true);
    drop(v);
    let (lasso, small) = {
        let (x, y) = (load::<f64>("x_f64", n), load::<f64>("y_f64", n));
        (
            ellipse_mask(&x, &y, (-1.0, 0.5, 3.0, 2.0)),
            ellipse_mask(&x, &y, (5.0, -5.0, 1.0, 1.0)),
        )
    };
    let mut range = Selection::new(len);
    range.set_range(0..len * 3 / 10, true);

    println!("\n| operation | ms |");
    println!("|---|---:|");
    println!("| a & b (new) | {:.2} |", time(|| lasso.and(&pred)));
    println!("| a \\| b (new) | {:.2} |", time(|| lasso.or(&pred)));
    println!("| !a (new) | {:.2} |", time(|| lasso.not()));
    let mut a = lasso.clone();
    println!(
        "| a &= b (in place) | {:.2} |",
        time(|| a.and_assign(&pred))
    );
    println!("| popcount | {:.2} |", time(|| lasso.count()));
    println!(
        "| to_indices (lasso) | {:.2} |",
        time(|| lasso.to_indices())
    );

    println!("\n| mask | selected | encoded MB | ratio to raw | encode ms | decode ms |");
    println!("|---|---:|---:|---:|---:|---:|");
    let raw = len.div_ceil(64) as f64 * 8.0;
    for (name, s) in [
        ("lasso (ellipse)", &lasso),
        ("small lasso (sparse)", &small),
        ("predicate value > 5", &pred),
        ("contiguous 30%", &range),
        ("lasso & predicate", &lasso.and(&pred)),
    ] {
        let bytes = s.encode();
        let te = time(|| s.encode());
        let td = time(|| Selection::decode(&bytes).unwrap());
        assert_eq!(&Selection::decode(&bytes).unwrap(), s);
        println!(
            "| {name} | {} | {:.2} | {:.3} | {te:.1} | {td:.1} |",
            s.count(),
            bytes.len() as f64 / 1e6,
            bytes.len() as f64 / raw
        );
    }
    println!("\npeak RSS {:.0} MB", peak_rss_mb());
}
