//! GridIndex (spatial index PR): build time and memory, lasso at 1% and 30%, box, kNN k=10.
//! The index queries are single-threaded; the scan baselines run serially and with rayon.

use bench_1e8::*;
use core_index::index::{words_for, Polygon, Rect, Region};
use core_index::{Float, GridIndex};
use rayon::prelude::*;

/// A wobbly star-shaped lasso around (cx, cy).
fn lasso(nv: usize, scale: f64, cx: f64, cy: f64) -> Vec<[f64; 2]> {
    (0..nv)
        .map(|i| {
            let t = std::f64::consts::TAU * i as f64 / nv as f64;
            let r = scale * (1.0 + 0.3 * (3.0 * t).sin() + 0.05 * (17.0 * t).cos());
            [cx + r * t.cos(), cy + 0.7 * r * t.sin()]
        })
        .collect()
}

/// Every point tested, 64-row blocks spread over rayon.
fn par_scan<T: Float, R: Region + Sync>(x: &[T], y: &[T], region: &R, words: &mut [u64]) -> usize {
    words
        .par_iter_mut()
        .enumerate()
        .map(|(w, word)| {
            let (lo, hi) = (w * 64, ((w + 1) * 64).min(x.len()));
            let mut bits = 0u64;
            for i in lo..hi {
                let (xi, yi) = (x[i].to_f64(), y[i].to_f64());
                if xi.is_finite() && yi.is_finite() && region.contains(xi, yi) {
                    bits |= 1 << (i - lo);
                }
            }
            *word |= bits;
            bits.count_ones() as usize
        })
        .sum()
}

fn run<T: Float>(label: &str, x: &[T], y: &[T]) {
    let n = x.len();
    println!("\n### {label}, {n} points\n");
    let peak = extra_peak_mb(|| GridIndex::new(x, y).unwrap());
    let build = time(|| GridIndex::new(x, y).unwrap());
    let index = GridIndex::new(x, y).unwrap();
    println!(
        "build {build:.0} ms (single thread), index {:.0} MB ({:.2} bytes/point), extra peak during build {:.0} MB, grid {:?}",
        index.bytes() as f64 / 1e6,
        index.bytes() as f64 / n as f64,
        peak,
        index.grid_shape()
    );
    let mut words = vec![0u64; words_for(n)];
    println!("\n| query | vertices | selected | index ms | scan ms (1 thread) | scan ms (rayon) |");
    println!("|---|---|---:|---:|---:|---:|");
    for (target, nv) in [(0.01, 100), (0.30, 200)] {
        let (mut lo, mut hi) = (0.0, 12.0);
        let mut poly = Polygon::from_rings([lasso(nv, hi, -1.0, 0.5)]).unwrap();
        for _ in 0..25 {
            let mid = 0.5 * (lo + hi);
            poly = Polygon::from_rings([lasso(nv, mid, -1.0, 0.5)]).unwrap();
            words.fill(0);
            let c = index.select_polygon(x, y, &poly, &mut words).unwrap();
            if (c as f64) < target * n as f64 {
                lo = mid
            } else {
                hi = mid
            }
        }
        query(
            &format!("lasso {:.0}%", target * 100.0),
            nv,
            x,
            y,
            &index,
            &poly,
            &mut words,
        );
    }
    let rect = Rect::new(1.5, -2.5, 2.5, 2.5);
    query("box", 4, x, y, &index, &rect, &mut words);
    for (px, py) in [(2.0, 2.0), (7.5, -7.5)] {
        let mut out = vec![];
        let t = time(|| out = index.nearest(x, y, px, py, 10, None).unwrap());
        println!(
            "| kNN k=10 at ({px}, {py}) | | {} | {t:.4} | | |",
            out.len()
        );
    }
}

fn query<T: Float, R: Region + Sync>(
    name: &str,
    nv: usize,
    x: &[T],
    y: &[T],
    index: &GridIndex,
    region: &R,
    words: &mut [u64],
) {
    let mut sel = 0;
    let ti = time(|| {
        words.fill(0);
        sel = index.select(x, y, region, words).unwrap();
    });
    let ts = time(|| {
        words.fill(0);
        GridIndex::select_scan(x, y, region, words).unwrap()
    });
    let tp = time(|| {
        words.fill(0);
        par_scan(x, y, region, words)
    });
    words.fill(0);
    assert_eq!(par_scan(x, y, region, words), sel);
    println!("| {name} | {nv} | {sel} | {ti:.1} | {ts:.1} | {tp:.1} |");
}

fn main() {
    let n = limit_arg();
    header("Spatial index (GridIndex)");
    {
        let (x, y) = (load::<f64>("x_f64", n), load::<f64>("y_f64", n));
        run("f64", &x, &y);
    }
    let (x, y) = (load::<f32>("x_f32", n), load::<f32>("y_f32", n));
    run("f32", &x, &y);
    println!("\npeak RSS {:.0} MB", peak_rss_mb());
}
