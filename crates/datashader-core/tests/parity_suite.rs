//! The shared parity suite (tests/fixtures/parity): every case, both coordinate views, every
//! strategy, serial and parallel, against datashader's aggregates.

#[path = "../../../tests/fixtures/parity/parity.rs"]
mod parity;

use datashader_core::{
    aggregate, count_cat, Canvas, Float, Mixing, Options, Output, Reduction, Strategy,
};
use parity::{
    cases, check_close, check_f64, check_u32, datasets, expected, is_mixing, manifest, ranges,
    size, Value,
};

fn strategies() -> Vec<Strategy> {
    [
        "auto",
        "grid",
        "grid_interleaved",
        "grid_packed",
        "grid_u16",
        "grid_u8",
        "tiled",
        "tiled_packed",
        "tiled_u8",
        // Many stripes and small rounds, so every case crosses stripe and round boundaries.
        "tiled:stripes=16,round=256",
    ]
    .iter()
    .map(|s| s.parse().unwrap())
    .collect()
}

fn run<T: Float>(
    case: &Value,
    view: &str,
    (x, y, v): (&[T], &[T], Option<&[T]>),
    codes: Option<&[i32]>,
    ncat: usize,
) -> usize {
    let id = format!("{}:{view}", case["id"].as_str().unwrap());
    let (xr, yr) = ranges(case, view, true);
    let (w, h) = size(case);
    let canvas = Canvas::new(xr, yr, w, h).unwrap();
    let (dtype, want) = expected(case, view);
    let agg = case["agg"].as_str().unwrap();
    let mut runs = 0;
    for strategy in strategies() {
        for parallel in [false, true] {
            let opts = Options { parallel, strategy };
            let tag = format!("{id} {strategy} parallel={parallel}");
            if agg == "count_cat" {
                let g = count_cat(x, y, codes.unwrap(), ncat, &canvas, &opts).unwrap();
                check_u32(&tag, &g.data, &want);
            } else if is_mixing(agg) {
                let m: Mixing = agg.parse().unwrap();
                let g = count_cat(x, y, codes.unwrap(), ncat, &canvas, &opts).unwrap();
                check_close(&tag, &g.mixing(m).data.into_f64(), &want, 1e-12);
            } else {
                let r: Reduction = agg.parse().unwrap();
                match (
                    aggregate(r, x, y, v, &canvas, &opts).unwrap().data,
                    dtype.as_str(),
                ) {
                    (Output::U32(g), "uint32") => check_u32(&tag, &g, &want),
                    (Output::F64(g), "float64") => check_f64(&tag, agg, &g, &want),
                    _ => panic!("{tag}: unexpected output type for {dtype}"),
                }
            }
            runs += 1;
        }
    }
    runs
}

#[test]
fn matches_datashader_float64() {
    let m = manifest();
    let data = datasets(&m);
    let mut runs = 0;
    for case in cases(&m) {
        let d = &data[case["dataset"].as_str().unwrap()];
        runs += run(
            case,
            "float64",
            (&d.x, &d.y, d.v.as_deref()),
            d.c.as_deref(),
            d.ncat,
        );
    }
    assert!(runs > 1000, "{runs}");
}

#[test]
fn matches_datashader_float32_offsets() {
    let m = manifest();
    let data = datasets(&m);
    for case in cases(&m) {
        let d = &data[case["dataset"].as_str().unwrap()];
        let (x, y) = d.offsets();
        let v: Option<Vec<f32>> = d.v.as_ref().map(|v| v.iter().map(|&a| a as f32).collect());
        run(
            case,
            "float32",
            (&x, &y, v.as_deref()),
            d.c.as_deref(),
            d.ncat,
        );
    }
}

#[test]
fn manifest_covers_every_reduction() {
    let m = manifest();
    let aggs: std::collections::HashSet<&str> = cases(&m)
        .iter()
        .map(|c| c["agg"].as_str().unwrap())
        .collect();
    for r in Reduction::ALL {
        assert!(aggs.contains(r.name()), "{}", r.name());
    }
    assert!(aggs.contains("count_cat"));
    for m in Mixing::ALL {
        assert!(aggs.contains(m.name()), "{}", m.name());
    }
}
