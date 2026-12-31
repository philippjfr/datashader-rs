mod common;

use common::points;
use datashader_core::category_passes::{
    category_cells, summary_by_category, summary_of_cells, CategoryCells, CategoryOrder,
};
use datashader_core::mixing::{summary, SummaryKind};
use datashader_core::selection::{count_cat_selected, Selection};
use datashader_core::{count_cat, Canvas, Options};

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
fn overflowing_pixels_scale_independently_after_merging_shards() {
    let max = u32::MAX;
    // One shift fits the first pixel. Keeping the last two categories in the
    // second pixel forces another shift. The third pixel fits exactly.
    let dense = [max, 3, 0, 0, max, max, 1, 1, 0, max - 1, 1, 0];
    let scaled = [
        max >> 1,
        1,
        0,
        0,
        max >> 2,
        max >> 2,
        1,
        1,
        0,
        max - 1,
        1,
        0,
    ];
    let parts = CategoryCells {
        starts: vec![0, 3, 6, 8, 9],
        cells: vec![0, 1, 0, 0, 1, 2, 1, 2, 1],
        counts: vec![max - 1, max, 1, 3, max, max - 1, 1, 1, 1],
    };
    for kind in KINDS {
        let want = summary(&scaled, 4, kind, false).unwrap();
        assert_eq!(summary(&dense, 4, kind, false).unwrap(), want);
        assert_eq!(summary_of_cells(&parts, 3, kind).unwrap(), want);
    }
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
