//! Tracks against tests/fixtures/parity/tracks.json: datashader's `Canvas.line` over the
//! ordered points with NaN rows at the breaks, and shapely for whole-track selections.

use datashader_core::index::{Circle, Polygon, Rect};
use datashader_core::selection::Selection;
use datashader_core::tracks::{count_tracks, TrackIds, TrackOptions, TrackTimes, Tracks};
use datashader_core::{glyph, Canvas, Options, Output, Projection, Reduction};
use serde_json::Value;

fn cases() -> Vec<Value> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/parity/tracks.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn floats(case: &Value, key: &str) -> Vec<f64> {
    case[key]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap_or(f64::NAN))
        .collect()
}

/// Ids as the Python wrapper passes them: integers, or codes of the labels in order of
/// first appearance with -1 for a missing one.
fn ids(case: &Value) -> (Vec<i64>, bool, Vec<Value>) {
    let raw = case["id"].as_array().unwrap();
    if raw.iter().all(Value::is_i64) {
        return (
            raw.iter().map(|v| v.as_i64().unwrap()).collect(),
            false,
            vec![],
        );
    }
    let mut labels: Vec<Value> = Vec::new();
    let codes = raw
        .iter()
        .map(|v| {
            if v.is_null() {
                return -1;
            }
            match labels.iter().position(|l| l == v) {
                Some(i) => i as i64,
                None => {
                    labels.push(v.clone());
                    labels.len() as i64 - 1
                }
            }
        })
        .collect();
    (codes, true, labels)
}

#[test]
fn tracks_match_datashader_and_shapely() {
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let (mut x, mut y) = (floats(&case, "x"), floats(&case, "y"));
        if case["coordinates"] == "lnglat" {
            let (px, py) = (x.clone(), y.clone());
            Projection::WebMercator.project_into(&px, false, &mut x, false);
            Projection::WebMercator.project_into(&py, true, &mut y, false);
        }
        let v = floats(&case, "v");
        let codes: Vec<i32> = serde_json::from_value(case["c"].clone()).unwrap();
        let (id, is_codes, labels) = ids(&case);
        let codes32: Vec<i32> = id.iter().map(|&i| i as i32).collect();
        let times_i: Option<Vec<i64>> = case["t"]
            .as_array()
            .filter(|t| t.iter().all(Value::is_i64))
            .map(|t| t.iter().map(|v| v.as_i64().unwrap()).collect());
        let times_f: Option<Vec<f64>> =
            (times_i.is_none() && !case["t"].is_null()).then(|| floats(&case, "t"));
        let times = match (&times_i, &times_f) {
            (Some(t), _) => Some(TrackTimes::I64(t)),
            (_, Some(t)) => Some(TrackTimes::F64(t)),
            _ => None,
        };
        let ncat = case["ncat"].as_u64().unwrap() as usize;
        let canvas = Canvas::new(
            (
                case["x_range"][0].as_f64().unwrap(),
                case["x_range"][1].as_f64().unwrap(),
            ),
            (
                case["y_range"][0].as_f64().unwrap(),
                case["y_range"][1].as_f64().unwrap(),
            ),
            case["width"].as_u64().unwrap() as usize,
            case["height"].as_u64().unwrap() as usize,
        )
        .unwrap();
        for parallel in [false, true] {
            let opts = TrackOptions {
                max_gap: case["max_gap"].as_f64(),
                max_jump: case["max_jump"].as_f64(),
                parallel,
            };
            let track_ids = if is_codes {
                TrackIds::Codes(&codes32)
            } else {
                TrackIds::I64(&id)
            };
            let tr = Tracks::build(&x, &y, track_ids, times, &opts).unwrap();
            let want_ids: Vec<Value> = case["ids"].as_array().unwrap().clone();
            let got_ids: Vec<Value> = tr
                .ids()
                .iter()
                .map(|&i| {
                    if is_codes {
                        labels[i as usize].clone()
                    } else {
                        Value::from(i)
                    }
                })
                .collect();
            assert_eq!(got_ids, want_ids, "{name}");
            for (t, rows) in case["rows"].as_array().unwrap().iter().enumerate() {
                let rows: Vec<usize> = serde_json::from_value(rows.clone()).unwrap();
                assert_eq!(tr.rows_of(t).collect::<Vec<_>>(), rows, "{name}");
            }
            let options = Options {
                parallel,
                ..Options::serial()
            };
            let lines = tr.lines(&x, &y).unwrap();
            for (agg, want) in case["expected"].as_object().unwrap() {
                let want: Vec<f64> = want
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| {
                        v.as_f64()
                            .or(v.as_bool().map(f64::from))
                            .unwrap_or(f64::NAN)
                    })
                    .collect();
                let got: Vec<f64> = match agg.as_str() {
                    "count_cat" => glyph::count_cat(&lines, &codes, ncat, &canvas, &options, None)
                        .unwrap()
                        .data
                        .iter()
                        .map(|&c| c as f64)
                        .collect(),
                    "count_tracks" => {
                        let Output::U32(g) =
                            count_tracks(&lines, &canvas, &options, None).unwrap().data
                        else {
                            panic!()
                        };
                        g.iter().map(|&c| c as f64).collect()
                    }
                    other => {
                        let red: Reduction = if other == "any" { "count" } else { other }
                            .parse()
                            .unwrap();
                        match glyph::aggregate(&lines, red, Some(&v[..]), &canvas, &options, None)
                            .unwrap()
                            .data
                        {
                            Output::U32(g) if other == "any" => {
                                g.iter().map(|&c| f64::from(c > 0)).collect()
                            }
                            Output::U32(g) => g.iter().map(|&c| c as f64).collect(),
                            Output::F64(g) => g,
                        }
                    }
                };
                assert_eq!(got.len(), want.len(), "{name} {agg}");
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    let ok = (g.is_nan() && w.is_nan()) || (g - w).abs() <= 1e-12 * w.abs();
                    assert!(ok, "{name} {agg} cell {i}: {g} != {w}");
                }
            }
            for region in case["selections"].as_array().unwrap() {
                let sel = match region["type"].as_str().unwrap() {
                    "box" => {
                        let r = Rect::new(
                            region["x_range"][0].as_f64().unwrap(),
                            region["y_range"][0].as_f64().unwrap(),
                            region["x_range"][1].as_f64().unwrap(),
                            region["y_range"][1].as_f64().unwrap(),
                        );
                        tr.select(&x, &y, &r, parallel).unwrap()
                    }
                    "polygon" => {
                        let ring: Vec<[f64; 2]> =
                            serde_json::from_value(region["polygon"].clone()).unwrap();
                        let p = Polygon::from_rings([ring]).unwrap();
                        tr.select(&x, &y, &p, parallel).unwrap()
                    }
                    "circle" => {
                        let c = Circle::new(
                            region["x"].as_f64().unwrap(),
                            region["y"].as_f64().unwrap(),
                            region["r"].as_f64().unwrap(),
                        )
                        .unwrap();
                        tr.select(&x, &y, &c, parallel).unwrap()
                    }
                    _ => {
                        let rows: Vec<u32> =
                            serde_json::from_value(region["rows"].clone()).unwrap();
                        tr.expand(&Selection::from_indices(x.len(), &rows).unwrap())
                            .unwrap()
                    }
                };
                let mut got: Vec<String> = tr
                    .selected_ids(&sel)
                    .unwrap()
                    .iter()
                    .map(|&i| {
                        if is_codes {
                            labels[i as usize].to_string()
                        } else {
                            i.to_string()
                        }
                    })
                    .collect();
                let mut want: Vec<String> = region["ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(Value::to_string)
                    .collect();
                got.sort();
                want.sort();
                assert_eq!(got, want, "{name} {}", region["type"]);
            }
        }
    }
}
