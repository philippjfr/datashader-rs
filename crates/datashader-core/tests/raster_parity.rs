//! Raster parity tests against the golden fixtures in `tests/fixtures/parity/raster`.

use std::path::PathBuf;

use datashader_core::raster::{resample, resample_f64_as_f32, Downsample, RasterOptions, Upsample};
use datashader_core::Canvas;
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/parity/raster")
}

fn read(rel: &str) -> Vec<u8> {
    std::fs::read(root().join(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"))
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn f64s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn pair(v: &Value) -> (f64, f64) {
    (v[0].as_f64().unwrap(), v[1].as_f64().unwrap())
}

fn check_slice(id: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{id}");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        if a.is_nan() && b.is_nan() {
            continue;
        }
        assert!(
            !a.is_nan() && !b.is_nan(),
            "{id}[{i}]: NaN mismatch got={a} want={b}"
        );
        if tol == 0.0 {
            assert_eq!(a, b, "{id}[{i}]: got={a:?} want={b:?}");
        } else {
            assert!(
                (a - b).abs() <= tol,
                "{id}[{i}]: got={a:?} want={b:?} diff={} > tol={tol}",
                (a - b).abs()
            );
        }
    }
}

#[test]
fn raster_fixtures_match_datashader() {
    let manifest: Value = serde_json::from_slice(&read("manifest.json")).unwrap();
    let datasets = manifest["datasets"].as_object().unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty());

    let mut runs = 0;
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let ds_name = case["dataset"].as_str().unwrap();
        let ds = &datasets[ds_name];
        let dtype = ds["dtype"].as_str().unwrap();
        let src_h = ds["shape"][0].as_u64().unwrap() as usize;
        let src_w = ds["shape"][1].as_u64().unwrap() as usize;
        let src_x = pair(&ds["src_x_range"]);
        let src_y = pair(&ds["src_y_range"]);
        let raw = read(ds["file"].as_str().unwrap());

        let width = case["width"].as_u64().unwrap() as usize;
        let height = case["height"].as_u64().unwrap() as usize;
        let x_range = pair(&case["x_range"]);
        let y_range = pair(&case["y_range"]);
        let downsample: Downsample = case["agg"].as_str().unwrap().parse().unwrap();
        let upsample: Upsample = case["interpolate"].as_str().unwrap().parse().unwrap();
        let nodata = case["nodata"].as_f64();
        let tol = case["tol"].as_f64().unwrap();

        let exp = &case["expected"];
        let exp_bytes = read(exp["file"].as_str().unwrap());
        let exp_dtype = exp["dtype"].as_str().unwrap();
        let want: Vec<f64> = match exp_dtype {
            "float32" => f32s(&exp_bytes).into_iter().map(f64::from).collect(),
            "float64" => f64s(&exp_bytes),
            other => panic!("unexpected dtype {other}"),
        };

        let canvas = Canvas::new(x_range, y_range, width, height).unwrap();
        for parallel in [false, true] {
            let opts = RasterOptions {
                downsample,
                upsample,
                nodata,
                parallel,
            };
            let tag = format!("{id} parallel={parallel}");
            match dtype {
                "float32" => {
                    let src = f32s(&raw);
                    let grid = resample(&src, src_w, src_h, src_x, src_y, &canvas, &opts).unwrap();
                    assert_eq!(grid.shape(), [height, width], "{tag}");
                    let got: Vec<f64> = grid.data.into_iter().map(f64::from).collect();
                    check_slice(&tag, &got, &want, tol);
                }
                "float64" if exp_dtype == "float32" => {
                    // datashader computes float64 var/std in float32.
                    let src = f64s(&raw);
                    let grid =
                        resample_f64_as_f32(&src, src_w, src_h, src_x, src_y, &canvas, &opts)
                            .unwrap();
                    assert_eq!(grid.shape(), [height, width], "{tag}");
                    let got: Vec<f64> = grid.data.into_iter().map(f64::from).collect();
                    check_slice(&tag, &got, &want, tol);
                }
                "float64" => {
                    let src = f64s(&raw);
                    let grid = resample(&src, src_w, src_h, src_x, src_y, &canvas, &opts).unwrap();
                    assert_eq!(grid.shape(), [height, width], "{tag}");
                    check_slice(&tag, &grid.data, &want, tol);
                }
                other => panic!("unexpected dtype {other}"),
            }
            runs += 1;
        }
    }
    assert_eq!(runs, cases.len() * 2);
}

#[test]
fn raster_fixtures_cover_all_methods() {
    let manifest: Value = serde_json::from_slice(&read("manifest.json")).unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    let aggs: std::collections::HashSet<&str> =
        cases.iter().map(|c| c["agg"].as_str().unwrap()).collect();
    let interps: std::collections::HashSet<&str> = cases
        .iter()
        .map(|c| c["interpolate"].as_str().unwrap())
        .collect();
    for m in Downsample::ALL {
        assert!(aggs.contains(m.name()), "missing downsample {}", m.name());
    }
    for m in Upsample::ALL {
        assert!(interps.contains(m.name()), "missing upsample {}", m.name());
    }
}

#[cfg(feature = "wire")]
#[test]
fn resampled_raster_wire_roundtrip() {
    use datashader_core::wire::{decode, encode, DataRef, EncodeOptions, Meta, WireReduction};

    let mut src = vec![0.0_f32; 32 * 32];
    for (i, v) in src.iter_mut().enumerate() {
        *v = if i % 13 == 0 {
            f32::NAN
        } else {
            (i % 17) as f32 * 0.25
        };
    }
    let canvas = Canvas::new((-4.0, 36.0), (0.0, 32.0), 16, 12).unwrap();
    let grid = resample(
        &src,
        32,
        32,
        (0.0, 32.0),
        (0.0, 32.0),
        &canvas,
        &RasterOptions::default(),
    )
    .unwrap();

    let meta = Meta::grid(WireReduction::Mean, 16, 12, (-4.0, 36.0), (0.0, 32.0));
    let frame = encode(&meta, DataRef::F32(&grid.data), &EncodeOptions::default()).unwrap();
    let decoded = decode(&frame).unwrap();
    let got = decoded.data.as_f32().unwrap();
    assert_eq!(got.len(), grid.data.len());
    for (a, b) in got.iter().zip(&grid.data) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!(decoded.header.span.0.is_finite() && decoded.header.span.1.is_finite());
}
