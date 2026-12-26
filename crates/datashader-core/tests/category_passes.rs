use datashader_core::category_passes::{
    category_cells, summary_by_category, summary_of_cells, CategoryCells, CategoryOrder,
};
use datashader_core::mixing::{summary, SummaryKind};
use datashader_core::selection::{count_cat_selected, Selection};
use datashader_core::{count_cat, Canvas, Options};

// xorshift64*, so the data is the same on every run and platform.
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

/// Overlapping clusters, so pixels range from pure to well mixed and from one point to
/// thousands, with a few codes outside `0..ncat` and NaN coordinates.
fn points(n: usize, ncat: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<i32>) {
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

const KINDS: [SummaryKind; 2] = [SummaryKind::Predominance, SummaryKind::Entropy];

#[test]
fn order_groups_rows_by_category() {
    let order = CategoryOrder::new(&[2, 0, -1, 2, 1, 7, 0], 3).unwrap();
    assert_eq!(order.starts(), &[0, 2, 3, 5]);
    assert_eq!(order.rows(), &[1, 6, 4, 0, 3]);
    assert_eq!(order.category(2), &[0, 3]);
    assert_eq!(order.len(), 7);
}

#[test]
fn matches_the_summary_of_count_cat() {
    let canvas_f64 = Canvas::new((0.0, 1.0), (0.2, 0.8), 61, 37).unwrap();
    let canvas_browser = Canvas::browser((0.0, 1.0), (0.2, 0.8), 61, 37, (0.5, 0.5)).unwrap();
    for ncat in [1, 2, 5, 77] {
        let (x, y, codes) = points(40_000, ncat, 7 + ncat as u64);
        let order = CategoryOrder::new(&codes, ncat).unwrap();
        for canvas in [&canvas_f64, &canvas_browser] {
            let cube = count_cat(&x, &y, &codes, ncat, canvas, &Options::serial()).unwrap();
            for kind in KINDS {
                let want = summary(&cube.data, ncat, kind, false).unwrap();
                let got = summary_by_category(&x, &y, &order, kind, canvas, None).unwrap();
                assert_eq!(got, want, "ncat {ncat} {kind:?}");
            }
        }
    }
}

#[test]
fn selection_and_empty_inputs() {
    let ncat = 6;
    let (x, y, codes) = points(20_000, ncat, 3);
    let canvas = Canvas::new((0.0, 1.0), (0.2, 0.8), 40, 30).unwrap();
    let mut sel = Selection::new(x.len());
    for i in (0..x.len()).filter(|i| i % 3 != 0) {
        sel.set(i, true);
    }
    let order = CategoryOrder::new(&codes, ncat).unwrap();
    let cube = count_cat_selected(&x, &y, &codes, ncat, &sel, &canvas, &Options::serial()).unwrap();
    for kind in KINDS {
        let want = summary(&cube.data, ncat, kind, false).unwrap();
        let got = summary_by_category(&x, &y, &order, kind, &canvas, Some(&sel)).unwrap();
        assert_eq!(got, want, "{kind:?}");
        let none = CategoryOrder::new(&[], ncat).unwrap();
        let empty = summary_by_category::<f32>(&[], &[], &none, kind, &canvas, None).unwrap();
        assert!(empty.iter().all(|&v| v == 0));
    }
    assert!(summary_by_category(&x, &y[1..], &order, KINDS[0], &canvas, None).is_err());
    let wide = CategoryOrder::new(&codes, 300).unwrap();
    assert!(summary_by_category(&x, &y, &wide, KINDS[0], &canvas, None).is_err());
}

#[test]
fn shards_merge_to_the_same_summary() {
    let ncat = 9;
    let (x, y, codes) = points(30_000, ncat, 11);
    let canvas = Canvas::new((0.0, 1.0), (0.2, 0.8), 50, 20).unwrap();
    let whole = CategoryOrder::new(&codes, ncat).unwrap();
    let mut merged: Option<CategoryCells> = None;
    for (a, b) in [
        (0, 7_000),
        (7_000, 7_000),
        (7_000, 19_000),
        (19_000, 30_000),
    ] {
        let order = CategoryOrder::new(&codes[a..b], ncat).unwrap();
        let part = category_cells(&x[a..b], &y[a..b], &order, &canvas, None).unwrap();
        assert!(part.counts.iter().all(|&c| c > 0));
        merged = Some(match merged {
            Some(m) => m.merge(&part).unwrap(),
            None => part,
        });
    }
    let merged = merged.unwrap();
    for kind in KINDS {
        let want = summary_by_category(&x, &y, &whole, kind, &canvas, None).unwrap();
        assert_eq!(
            summary_of_cells(&merged, canvas.cells(), kind).unwrap(),
            want
        );
    }
    let mut bad = merged.clone();
    bad.cells[0] = canvas.cells() as u32;
    assert!(summary_of_cells(&bad, canvas.cells(), KINDS[0]).is_err());
}

#[test]
fn summary_of_cells_ignores_zero_counts() {
    let with_zero = CategoryCells {
        starts: vec![0, 1, 3],
        cells: vec![0, 0, 0],
        counts: vec![1, 0, 1],
    };
    let clean = CategoryCells {
        starts: vec![0, 1, 2],
        cells: vec![0, 0],
        counts: vec![1, 1],
    };
    for kind in KINDS {
        assert_eq!(
            summary_of_cells(&with_zero, 1, kind).unwrap(),
            summary_of_cells(&clean, 1, kind).unwrap(),
            "{kind:?}"
        );
    }
    assert_eq!(
        summary_of_cells(&with_zero, 1, SummaryKind::Entropy).unwrap(),
        vec![2, 4095]
    );
}
