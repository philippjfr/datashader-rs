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

fn check_lines<T: Float>(case: &Value, canvas: Canvas) {
    use datashader_core::{
        glyph,
        line::{Lines, Offsets},
    };
    let rows = case["rows"].as_u64().unwrap() as usize;
    let floats = |key: &str| -> Vec<T> {
        let flat: Vec<Option<f64>> = serde_json::from_value(case[key].clone()).unwrap();
        flat.into_iter()
            .map(|n| T::from_f64(n.unwrap_or(f64::NAN)))
            .collect()
    };
    let (x, y, v) = (floats("x"), floats("y"), floats("v"));
    let codes: Vec<i32> = serde_json::from_value(case["codes"].clone()).unwrap();
    let offsets: Option<Vec<i32>> = serde_json::from_value(case["offsets"].clone()).unwrap();
    let lines = if let Some(ref offsets) = offsets {
        Lines::ragged(&x, &y, Offsets::I32(offsets))
    } else if case["axis"] == 0 {
        Lines::columns(&x, &y, rows)
    } else {
        Lines::matrix(&x, &y, rows, x.len().max(y.len()) / rows)
    }
    .unwrap();
    for options in [Options::serial(), Options::parallel()] {
        for (agg, want) in case["expected"].as_object().unwrap() {
            let out = match agg.as_str() {
                "count_cat" => Output::U32(
                    glyph::count_cat(&lines, &codes, 2, &canvas, &options, None)
                        .unwrap()
                        .data,
                ),
                name => {
                    let red = if name == "count_v" {
                        Reduction::Count
                    } else {
                        name.parse().unwrap()
                    };
                    glyph::aggregate(
                        &lines,
                        red,
                        (name != "count").then_some(v.as_slice()),
                        &canvas,
                        &options,
                        None,
                    )
                    .unwrap()
                    .data
                }
            };
            let bytes: Vec<_> = want
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|n| n.as_f64().unwrap_or(f64::NAN).to_le_bytes())
                .collect();
            check_f64(case["name"].as_str().unwrap(), agg, &out.into_f64(), &bytes);
        }
    }
}

#[test]
fn lines_match_datashader() {
    let cases: Vec<Value> = serde_json::from_slice(&parity::read("lines.json")).unwrap();
    for case in cases {
        check_lines::<f64>(&case, Canvas::new((0., 6.), (0., 5.), 6, 5).unwrap());
        check_lines::<f32>(
            &case,
            Canvas::browser((1e9, 1e9 + 6.), (-1e9, -1e9 + 5.), 6, 5, (1e9, -1e9)).unwrap(),
        );
    }
}

#[test]
fn line_chunk_boundaries() {
    use datashader_core::{glyph, line::Lines};
    let n = 2 * 65536;
    let mut x: Vec<_> = (0..n).map(|i| (i % 2) as f64).collect();
    let y = vec![0.5; n];
    let canvas = Canvas::new((0., 1.), (0., 1.), 2, 1).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    for (index, expected) in [(0, n), (n / 2 - 1, n - 1), (n / 2, n - 1)] {
        if index != 0 {
            x[index] = f64::NAN;
        }
        let lines = Lines::columns(&x, &y, n).unwrap();
        let run = |opts| {
            glyph::aggregate::<f64>(&lines, Reduction::Count, None, &canvas, &opts, None).unwrap()
        };
        let result = pool.install(|| run(Options::parallel()));
        assert_eq!(result, run(Options::serial()));
        assert_eq!(
            result.data.as_u32().unwrap().iter().sum::<u32>() as usize,
            expected
        );
        x[index] = (index % 2) as f64;
    }
}

#[test]
fn line_float_grids_match_points() {
    use datashader_core::{
        glyph,
        line::{Lines, Offsets},
    };
    // One subpixel segment per row contributes exactly one value, like a point.
    // Adding 0.1 rounds differently in two grids than in a single serial pass.
    let n = 2 * 65536;
    let coords = vec![0.25; 4 * n];
    let vertices = &coords[..2 * n];
    let points = &coords[..n];
    let offsets: Vec<_> = (0..=n).map(|i| (2 * i) as i32).collect();
    let offsets = Offsets::I32(&offsets);
    let values = vec![0.1; n];
    let canvas = Canvas::new((0., 1.), (0., 1.), 1, 1).unwrap();
    let options = Options::parallel().with_strategy("grid".parse().unwrap());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    pool.install(|| {
        for reduction in [Reduction::Sum, Reduction::Mean] {
            let want =
                aggregate(reduction, points, points, Some(&values), &canvas, &options).unwrap();
            for lines in [
                Lines::matrix(vertices, vertices, n, 2).unwrap(),
                Lines::ragged(vertices, vertices, offsets).unwrap(),
                Lines::interleaved(&coords, offsets, None).unwrap(),
            ] {
                let got =
                    glyph::aggregate(&lines, reduction, Some(&values), &canvas, &options, None)
                        .unwrap();
                assert_eq!(got, want);
            }
        }
    });
}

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
