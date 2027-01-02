//! The shared GeoArrow fixtures in tests/fixtures/geoarrow (also read by the Python and
//! datashader.js tests): WKB decoding and CRS resolution.

use std::path::PathBuf;

use datashader_core::geoarrow::{crs_coordinates, decode_wkb, GeoBuffers, Json};
use serde_json::Value;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/geoarrow")
}

fn load(name: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixtures().join(name)).unwrap()).unwrap()
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|f| f.as_f64().unwrap_or(f64::NAN))
        .collect()
}

fn same(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(p, q)| p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan()))
}

pub fn check_decoded(got: &GeoBuffers, want: &Value, what: &str) {
    assert_eq!(got.kind().name(), want["type"].as_str().unwrap(), "{what}");
    assert!(same(&got.x, &floats(&want["x"])), "{what}: x {:?}", got.x);
    assert!(same(&got.y, &floats(&want["y"])), "{what}: y {:?}", got.y);
    let offsets: Vec<Vec<i64>> = want["offsets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| {
            l.as_array()
                .unwrap()
                .iter()
                .map(|o| o.as_i64().unwrap())
                .collect()
        })
        .collect();
    assert_eq!(got.offsets, offsets, "{what}: offsets");
    let valid: Option<Vec<bool>> = want["valid"]
        .as_array()
        .map(|v| v.iter().map(|b| b.as_bool().unwrap()).collect());
    assert_eq!(got.valid, valid, "{what}: valid");
}

#[test]
fn wkb_cases() {
    let cases = load("wkb.json");
    for case in cases["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let blobs: Vec<Option<Vec<u8>>> = case["wkb"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b.as_str().map(hex))
            .collect();
        for parallel in [false, true] {
            let got = decode_wkb(blobs.len(), |i| blobs[i].as_deref(), parallel);
            let want = &case["expected"];
            match want.get("error") {
                Some(e) => {
                    let msg = got.expect_err(name).to_string();
                    assert!(msg.starts_with(e.as_str().unwrap()), "{name}: {msg}");
                }
                None => check_decoded(&got.expect(name), want, name),
            }
        }
    }
}

#[test]
fn wkb_points_in_parallel() {
    // Enough rows for the parallel point decoder, with nulls and both byte orders.
    let n = 200_003;
    let blobs: Vec<Option<Vec<u8>>> = (0..n)
        .map(|i| {
            if i % 97 == 0 {
                return None;
            }
            let (x, y) = (i as f64 * 0.5, -(i as f64));
            let mut b = Vec::new();
            if i % 2 == 0 {
                b.push(1);
                b.extend(1u32.to_le_bytes());
                b.extend(x.to_le_bytes());
                b.extend(y.to_le_bytes());
            } else {
                b.push(0);
                b.extend(1u32.to_be_bytes());
                b.extend(x.to_be_bytes());
                b.extend(y.to_be_bytes());
            }
            Some(b)
        })
        .collect();
    let a = decode_wkb(n, |i| blobs[i].as_deref(), false).unwrap();
    let b = decode_wkb(n, |i| blobs[i].as_deref(), true).unwrap();
    assert!(same(&a.x, &b.x) && same(&a.y, &b.y));
    assert_eq!(a.x[2], 1.0);
    assert_eq!(a.y[3], -3.0);
    assert!(a.x[97].is_nan());
    assert!(!a.valid.as_ref().unwrap()[194]);
}

#[test]
fn crs_cases() {
    let cases = load("crs.json");
    for case in cases["cases"].as_array().unwrap() {
        let source = case["source"].as_str().unwrap();
        let crs = case
            .get("crs")
            .map(|c| Json::parse(&serde_json::to_string(c).unwrap()).unwrap());
        let crs_type = case.get("crs_type").and_then(Value::as_str);
        let got = match (&crs, source) {
            (None, "geoparquet") => Ok(datashader_core::geoarrow::Coordinates::LngLat),
            _ => crs_coordinates(crs.as_ref(), crs_type),
        };
        let what = format!("{case}");
        match &case["expected"] {
            Value::String(s) => assert_eq!(got.expect(&what).name(), s, "{what}"),
            e => {
                let msg = got.expect_err(&what).to_string();
                let want = e["error"].as_str().unwrap();
                assert!(msg.starts_with(want), "{what}: {msg}");
            }
        }
    }
}

#[cfg(feature = "arrow")]
#[test]
fn ipc_geometry() {
    use datashader_core::geoarrow::OffsetBuffer;
    let expected = load("expected.json");
    for (file, want) in expected["files"].as_object().unwrap() {
        let bytes = std::fs::read(fixtures().join(file)).unwrap();
        // An 8-byte aligned copy, as a memory map or an allocation would be.
        let words: Vec<u64> = bytes
            .chunks(8)
            .map(|c| {
                let mut w = [0u8; 8];
                w[..c.len()].copy_from_slice(c);
                u64::from_le_bytes(w)
            })
            .collect();
        let aligned =
            unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), bytes.len()) };
        let ipc = datashader_core::arrow::read_ipc(aligned).unwrap();
        let column = want["column"].as_str().unwrap();
        let got = ipc.geometry(aligned, column, false);
        if let Some(e) = want.get("error") {
            let msg = got.expect_err(file).to_string();
            assert!(msg.starts_with(e.as_str().unwrap()), "{file}: {msg}");
            continue;
        }
        let got = got.expect(file);
        assert_eq!(
            got.coordinates.name(),
            want["coordinates"].as_str().unwrap(),
            "{file}"
        );
        let (x, y) = if got.interleaved {
            got.x.chunks(2).map(|v| (v[0], v[1])).unzip()
        } else {
            (got.x.to_vec(), got.y.to_vec())
        };
        let offsets = got
            .offsets
            .iter()
            .map(|o| match o {
                OffsetBuffer::I32(v) => v.iter().map(|&i| i as i64).collect(),
                OffsetBuffer::I64(v) => v.to_vec(),
            })
            .collect();
        let decoded = GeoBuffers {
            geometry_type: Some(got.geometry_type),
            x,
            y,
            offsets,
            valid: got.valid.clone(),
        };
        check_decoded(&decoded, want, file);
        let single_batch_native = !file.contains("wkb") && !file.contains("chunked");
        if single_batch_native {
            assert!(
                matches!(got.x, std::borrow::Cow::Borrowed(_)),
                "{file}: x copied"
            );
            assert!(
                got.offsets.iter().all(OffsetBuffer::is_borrowed),
                "{file}: offsets copied"
            );
        }
        // The glyph builds over every layout.
        got.glyph().expect(file);
    }
}
