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
            glyph::aggregate::<f64>(
                &lines,
                Reduction::Count,
                None::<&[f64]>,
                &canvas,
                &opts,
                None,
            )
            .unwrap()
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

fn json_floats<T: Float>(case: &Value, key: &str) -> Vec<T> {
    let flat: Vec<Option<f64>> = serde_json::from_value(case[key].clone()).unwrap();
    flat.into_iter()
        .map(|n| T::from_f64(n.unwrap_or(f64::NAN)))
        .collect()
}

fn json_offsets(case: &Value, key: &str) -> Vec<i64> {
    serde_json::from_value(case[key].clone()).unwrap()
}

/// Every reduction of one geometry glyph against the expected grids of one canvas.
fn check_glyph<T: Float>(
    id: &str,
    glyph: &impl datashader_core::glyph::Glyph,
    case: &Value,
    expected: &Value,
    canvas: &Canvas,
) {
    use datashader_core::glyph;
    let v = json_floats::<T>(case, "v");
    let codes: Vec<i32> = serde_json::from_value(case["codes"].clone()).unwrap();
    for options in [Options::serial(), Options::parallel()] {
        for (agg, want) in expected.as_object().unwrap() {
            let out = match agg.as_str() {
                "count_cat" => Output::U32(
                    glyph::count_cat(glyph, &codes, 3, canvas, &options, None)
                        .unwrap()
                        .data,
                ),
                name => {
                    let red = if name == "count_v" {
                        Reduction::Count
                    } else {
                        name.parse().unwrap()
                    };
                    let values = (name != "count").then_some(v.as_slice());
                    glyph::aggregate(glyph, red, values, canvas, &options, None)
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
            check_f64(id, agg, &out.into_f64(), &bytes);
        }
    }
}

/// The fixture canvases: float64 as given, and float32 offsets, from 1e9 on the canvas whose
/// bounds stay exact and from zero on the other.
fn geometry_canvases(case: &Value) -> Vec<(String, Canvas, Canvas)> {
    case["canvases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let range = |i: usize| (c[i][0].as_f64().unwrap(), c[i][1].as_f64().unwrap());
            let (xr, yr) = (range(0), range(1));
            let (w, h) = (
                c[2].as_u64().unwrap() as usize,
                c[3].as_u64().unwrap() as usize,
            );
            let label = c[4].as_str().unwrap().to_string();
            let origin = if label == "12x10" {
                (1e9, -1e9)
            } else {
                (0.0, 0.0)
            };
            let shift = |(lo, hi): (f64, f64), o: f64| (lo + o, hi + o);
            let browser =
                Canvas::browser(shift(xr, origin.0), shift(yr, origin.1), w, h, origin).unwrap();
            (label, Canvas::new(xr, yr, w, h).unwrap(), browser)
        })
        .collect()
}

fn check_polygons<T: Float>(case: &Value, f32_view: bool) {
    use datashader_core::geometry::{Offsets, Vertices};
    use datashader_core::polygon::Polygons;
    let xy = json_floats::<T>(case, "xy");
    let (x, y): (Vec<T>, Vec<T>) = xy.chunks(2).map(|p| (p[0], p[1])).unzip();
    let rings = json_offsets(case, "rings");
    let polygons = json_offsets(case, "polygons");
    let multi = json_offsets(case, "multipolygons");
    let narrow: Vec<i32> = rings.iter().map(|&o| o as i32).collect();
    for (label, canvas, browser) in geometry_canvases(case) {
        let canvas = if f32_view { browser } else { canvas };
        for (vertices, rings) in [
            (Vertices::interleaved(&xy).unwrap(), Offsets::I64(&rings)),
            (Vertices::separate(&x, &y).unwrap(), Offsets::I32(&narrow)),
        ] {
            let glyph = Polygons::multi(
                vertices,
                rings,
                Offsets::I64(&polygons),
                Offsets::I64(&multi),
            )
            .unwrap();
            check_glyph::<T>(&label, &glyph, case, &case["expected"][&label], &canvas);
        }
    }
}

#[test]
fn polygons_match_datashader() {
    let case: Value = serde_json::from_slice(&parity::read("polygons.json")).unwrap();
    check_polygons::<f64>(&case, false);
    check_polygons::<f32>(&case, true);
}

/// Edges through pixel centres, where datashader's result depends on winding: the fill gives
/// its result on the oriented rings (`expected`), not on the rings as given (`datashader`).
#[test]
fn pixel_centre_ties_match_oriented_datashader() {
    use datashader_core::geometry::{Offsets, Vertices};
    use datashader_core::{glyph, polygon::Polygons};
    let case: Value = serde_json::from_slice(&parity::read("polygons.json")).unwrap();
    let grid = |c: &Value, key: &str| -> Vec<f64> {
        c[key]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| row.as_array().unwrap().iter().map(|n| n.as_f64().unwrap()))
            .collect()
    };
    for c in case["pixel_centre_ties"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let xy = json_floats::<f64>(c, "xy");
        let rings = json_offsets(c, "rings");
        let polygons = [0, rings.len() as i64 - 1];
        let range = |key: &str| (c[key][0].as_f64().unwrap(), c[key][1].as_f64().unwrap());
        let (w, h) = (c["width"].as_u64().unwrap(), c["height"].as_u64().unwrap());
        let canvas =
            Canvas::new(range("x_range"), range("y_range"), w as usize, h as usize).unwrap();
        let glyph = Polygons::new(
            Vertices::interleaved(&xy).unwrap(),
            Offsets::I64(&rings),
            Offsets::I64(&polygons),
        )
        .unwrap();
        for options in [Options::serial(), Options::parallel()] {
            let got =
                glyph::aggregate::<f64>(&glyph, Reduction::Count, None, &canvas, &options, None)
                    .unwrap()
                    .data
                    .into_f64();
            assert_eq!(got, grid(c, "expected"), "{name}");
        }
        if name.starts_with("clockwise") {
            assert_ne!(grid(c, "datashader"), grid(c, "expected"), "{name}");
        }
    }
}

#[test]
fn multipoints_match_datashader() {
    use datashader_core::geometry::{Offsets, Vertices};
    use datashader_core::multipoint::MultiPoints;
    let cases: Vec<Value> = serde_json::from_slice(&parity::read("multipoints.json")).unwrap();
    fn check<T: Float>(case: &Value, f32_view: bool) {
        let xy = json_floats::<T>(case, "xy");
        let offsets = json_offsets(case, "offsets");
        for (label, canvas, browser) in geometry_canvases(case) {
            let canvas = if f32_view { browser } else { canvas };
            let vertices = Vertices::interleaved(&xy).unwrap();
            let expected = &case["expected"][&label];
            let multi = MultiPoints::multi(vertices, Offsets::I64(&offsets)).unwrap();
            check_glyph::<T>(&label, &multi, case, expected, &canvas);
            if case["kind"] == "point" {
                // Nulls are the only rows without a vertex; give them NaN.
                let mut points = vec![T::from_f64(f64::NAN); 2 * offsets.len() - 2];
                for (i, w) in offsets.windows(2).enumerate() {
                    if w[1] > w[0] {
                        points[2 * i..2 * i + 2]
                            .copy_from_slice(&xy[2 * w[0] as usize..2 * w[1] as usize]);
                    }
                }
                let single = MultiPoints::points(Vertices::interleaved(&points).unwrap());
                check_glyph::<T>(&label, &single, case, expected, &canvas);
            }
        }
    }
    for case in &cases {
        check::<f64>(case, false);
        check::<f32>(case, true);
    }
}

/// `copies` copies of a fixture's ragged rows, with every offset level shifted.
fn repeat_rows(case: &Value, levels: &[&str], copies: usize) -> RepeatedRows {
    let xy = json_floats::<f64>(case, "xy");
    let v = json_floats::<f64>(case, "v");
    let codes: Vec<i32> = serde_json::from_value(case["codes"].clone()).unwrap();
    let levels: Vec<Vec<i64>> = levels.iter().map(|k| json_offsets(case, k)).collect();
    let mut out = RepeatedRows {
        xy: vec![],
        v: vec![],
        codes: vec![],
        offsets: vec![vec![0i64]; levels.len()],
    };
    for _ in 0..copies {
        // Each level's offsets index the level below it, the innermost the vertices.
        let mut base = vec![out.xy.len() as i64 / 2];
        base.extend(
            out.offsets[..levels.len() - 1]
                .iter()
                .map(|o| o.len() as i64 - 1),
        );
        out.xy.extend(&xy);
        out.v.extend(&v);
        out.codes.extend(&codes);
        for (dst, (level, b)) in out.offsets.iter_mut().zip(levels.iter().zip(base)) {
            dst.extend(level[1..].iter().map(|o| o + b));
        }
    }
    out
}

struct RepeatedRows {
    xy: Vec<f64>,
    v: Vec<f64>,
    codes: Vec<i32>,
    offsets: Vec<Vec<i64>>,
}

/// Every reduction and count_cat serially and on two threads, which split enough copies of
/// the fixture rows into two grids; the counts are `copies` times the fixture's.
fn check_chunks(
    glyph: &impl datashader_core::glyph::Glyph,
    rows: &RepeatedRows,
    case: &Value,
    copies: usize,
) {
    use datashader_core::glyph;
    let (label, canvas, _) = geometry_canvases(case).remove(0);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let run = |options: Options| {
        let mut out: Vec<_> = ["count", "sum", "min", "max", "mean"]
            .iter()
            .map(|r| {
                glyph::aggregate(
                    glyph,
                    r.parse().unwrap(),
                    Some(&rows.v),
                    &canvas,
                    &options,
                    None,
                )
                .unwrap()
                .data
                .into_f64()
            })
            .collect();
        let cats = glyph::count_cat(glyph, &rows.codes, 3, &canvas, &options, None).unwrap();
        out.push(Output::U32(cats.data).into_f64());
        out
    };
    let serial = run(Options::serial());
    let parallel = pool.install(|| run(Options::parallel()));
    for (s, p) in serial.iter().zip(&parallel) {
        assert!(s
            .iter()
            .zip(p)
            .all(|(a, b)| a == b || (a.is_nan() && b.is_nan())));
    }
    let scaled = |n: &Value| n.as_f64().unwrap() * copies as f64;
    let expected = &case["expected"][&label];
    let single: Vec<f64> = expected["count_v"]
        .as_array()
        .unwrap()
        .iter()
        .map(scaled)
        .collect();
    assert_eq!(serial[0], single);
    let cats: Vec<f64> = expected["count_cat"]
        .as_array()
        .unwrap()
        .iter()
        .map(scaled)
        .collect();
    assert_eq!(serial[5], cats);
}

#[test]
fn polygon_chunks_match_serial() {
    use datashader_core::geometry::{Offsets, Vertices};
    use datashader_core::polygon::Polygons;
    let case: Value = serde_json::from_slice(&parity::read("polygons.json")).unwrap();
    let vertices = case["xy"].as_array().unwrap().len() / 2;
    let copies = 2 * 65536 / vertices + 2;
    let rows = repeat_rows(&case, &["rings", "polygons", "multipolygons"], copies);
    let polygons = Polygons::multi(
        Vertices::interleaved(&rows.xy).unwrap(),
        Offsets::I64(&rows.offsets[0]),
        Offsets::I64(&rows.offsets[1]),
        Offsets::I64(&rows.offsets[2]),
    )
    .unwrap();
    check_chunks(&polygons, &rows, &case, copies);
}

#[test]
fn multipoint_chunks_match_serial() {
    use datashader_core::geometry::{Offsets, Vertices};
    use datashader_core::multipoint::MultiPoints;
    let cases: Vec<Value> = serde_json::from_slice(&parity::read("multipoints.json")).unwrap();
    for case in &cases {
        let vertices = case["xy"].as_array().unwrap().len() / 2;
        let copies = 2 * 65536 / vertices + 2;
        let rows = repeat_rows(case, &["offsets"], copies);
        let multi = MultiPoints::multi(
            Vertices::interleaved(&rows.xy).unwrap(),
            Offsets::I64(&rows.offsets[0]),
        )
        .unwrap();
        check_chunks(&multi, &rows, case, copies);
    }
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

/// Longitude and latitude projected at ingest, serial and parallel, aggregated with every
/// strategy over ranges projected from the case's own (metres or degrees).
#[test]
fn geo_matches_datashader_lnglat_to_meters() {
    use datashader_core::Projection;
    let m = parity::geo_manifest();
    let data = datasets(&m);
    let mut runs = 0;
    for case in cases(&m) {
        let d = &data[case["dataset"].as_str().unwrap()];
        let p = Projection::WebMercator;
        let (x, y) = p.project(&d.x, &d.y, false).unwrap();
        let (px, py) = p.project(&d.x, &d.y, true).unwrap();
        let bits = |v: &[f64]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!((bits(&x), bits(&y)), (bits(&px), bits(&py)));
        let given: Projection = case["range_coordinates"].as_str().unwrap().parse().unwrap();
        let (xr, yr) = given.ranges(ranges(case, "", false).0, ranges(case, "", false).1);
        let (wx, wy) = ranges(case, "float64", true);
        for (a, b) in [(xr.0, wx.0), (xr.1, wx.1), (yr.0, wy.0), (yr.1, wy.1)] {
            assert!((a - b).abs() <= 4.0 * f64::EPSILON * b.abs(), "{a} != {b}");
        }
        runs += run(case, "float64", (&x, &y, d.v.as_deref()), None, 0);
    }
    assert!(runs > 500, "{runs}");
}

/// Aggregation of the rows inside a time window, selected by `TimeColumn` (a scan, and binary
/// search on a time-sorted copy), against datashader on the filtered rows, in float64 and as
/// float32 offsets, serial and parallel.
#[test]
fn time_windows_match_datashader_on_the_filtered_rows() {
    use datashader_core::selection::{
        aggregate_selected, count_cat_selected, Selection, TimeColumn, TimeUnit, TimeWindow,
    };
    let m = parity::time_manifest();
    let data = datasets(&m);
    let mut runs = 0;
    for case in cases(&m) {
        let id = case["id"].as_str().unwrap();
        let name = case["dataset"].as_str().unwrap();
        let d = &data[name];
        let (t, unit) = parity::times(&m, name);
        let unit = TimeUnit::parse(&unit).unwrap();
        let (start, end, wu) = parity::window(case);
        let win = TimeWindow {
            start,
            end,
            unit: TimeUnit::parse(&wu).unwrap(),
        };
        let sel = TimeColumn::new(&t, unit).select(&win, true);
        assert_eq!(sel.count() as u64, case["rows"].as_u64().unwrap(), "{id}");
        // The same rows found by binary search in a time-sorted order.
        let mut order: Vec<u32> = (0..t.len() as u32).collect();
        order.sort_by_key(|&i| t[i as usize]);
        let sorted: Vec<i64> = order.iter().map(|&i| t[i as usize]).collect();
        let col = TimeColumn::new(&sorted, unit);
        assert!(col.is_sorted());
        let rows: Vec<u32> = col
            .select(&win, false)
            .iter()
            .map(|i| order[i as usize])
            .collect();
        assert_eq!(
            Selection::from_indices(t.len(), &rows).unwrap(),
            sel,
            "{id}"
        );

        let agg = case["agg"].as_str().unwrap();
        let (xr, yr) = ranges(case, "float64", false);
        let (w, h) = size(case);
        let (_, want) = expected(case, "float64");
        let (ox, oy) = d.origin;
        let shift = |r: (f64, f64), o: f64| (((r.0 - o) as f32) as f64, ((r.1 - o) as f32) as f64);
        let (fx, fy) = d.offsets();
        let fv: Vec<f32> = d.v.as_ref().unwrap().iter().map(|&a| a as f32).collect();
        for parallel in [false, true] {
            let opts = Options {
                parallel,
                ..Default::default()
            };
            let c64 = Canvas::new(xr, yr, w, h).unwrap();
            let c32 = Canvas::new(shift(xr, ox), shift(yr, oy), w, h).unwrap();
            let tag = format!("{id} parallel={parallel}");
            if agg == "count_cat" {
                let codes = d.c.as_deref().unwrap();
                let g = count_cat_selected(&d.x, &d.y, codes, d.ncat, &sel, &c64, &opts).unwrap();
                check_u32(&tag, &g.data, &want);
                let g = count_cat_selected(&fx, &fy, codes, d.ncat, &sel, &c32, &opts).unwrap();
                check_u32(&tag, &g.data, &want);
            } else {
                let r: Reduction = agg.parse().unwrap();
                let check = |out: Output| match out {
                    Output::U32(g) => check_u32(&tag, &g, &want),
                    Output::F64(g) => check_f64(&tag, agg, &g, &want),
                    _ => panic!("{tag}: unexpected output"),
                };
                let v = d.v.as_deref();
                check(
                    aggregate_selected(r, &d.x, &d.y, v, &sel, &c64, &opts)
                        .unwrap()
                        .data,
                );
                check(
                    aggregate_selected(r, &fx, &fy, Some(&fv), &sel, &c32, &opts)
                        .unwrap()
                        .data,
                );
            }
            runs += 1;
        }
    }
    assert!(runs > 300, "{runs}");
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
