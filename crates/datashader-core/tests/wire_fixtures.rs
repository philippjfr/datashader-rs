//! Decodes the shared fixtures in tests/fixtures/aggregate-wire (also read by the Python and
//! JS tests) and checks that encoding the decoded values reproduces the same bytes.
#![cfg(feature = "wire")]

use std::path::PathBuf;

use datashader_core::wire::{decode, encode, Codec, Data, EncodeOptions, Meta};
use serde_json::Value;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/aggregate-wire")
}

fn pair(v: &Value) -> (f64, f64) {
    (v[0].as_f64().unwrap(), v[1].as_f64().unwrap())
}

fn same(a: f64, expected: &Value) -> bool {
    match expected.as_f64() {
        Some(e) => a == e,
        None => a.is_nan(),
    }
}

#[test]
fn shared_fixtures_round_trip() {
    let manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("manifest.json")).unwrap())
            .unwrap();
    let cases = manifest.as_array().unwrap();
    assert!(cases.len() >= 5);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let bytes = std::fs::read(fixtures().join(case["file"].as_str().unwrap())).unwrap();
        let d = decode(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let h = d.header;
        assert_eq!(h.reduction.name(), case["reduction"], "{name}");
        assert_eq!(h.dtype.name(), case["dtype"], "{name}");
        let shape: Vec<usize> = case["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(h.shape(), shape, "{name}");
        assert_eq!(h.id, case["id"].as_u64().unwrap());
        assert_eq!(h.x_range, pair(&case["x_range"]));
        assert_eq!(h.y_range, pair(&case["y_range"]));
        assert!(
            same(h.span.0, &case["span"][0]) && same(h.span.1, &case["span"][1]),
            "{name}"
        );

        let expected = case["values"].as_array().unwrap();
        let got: Vec<f64> = match &d.data {
            Data::U32(v) => v.iter().map(|&x| x as f64).collect(),
            Data::F32(v) => v.iter().map(|&x| x as f64).collect(),
            Data::F64(v) => v.clone(),
        };
        assert_eq!(got.len(), expected.len(), "{name}");
        for (i, (g, e)) in got.iter().zip(expected).enumerate() {
            assert!(same(*g, e), "{name}[{i}]: {g} vs {e}");
            if let Some(sb) = case["signbit"].as_array() {
                assert_eq!(
                    g.is_sign_negative(),
                    sb[i].as_bool().unwrap(),
                    "{name}[{i}]"
                );
            }
        }

        let opts = &case["options"];
        let codec = opts["codec"]
            .as_str()
            .map(|c| Codec::from_name(c).unwrap())
            .unwrap_or(Codec::Deflate);
        let options = EncodeOptions {
            codec,
            level: opts["level"]
                .as_u64()
                .map_or(codec.default_level(), |l| l as u32),
            filters: opts["filters"].as_u64().map(|f| f as u8),
        };
        let meta = Meta {
            reduction: h.reduction,
            width: h.width,
            height: h.height,
            ncat: h.ncat,
            id: h.id,
            x_range: h.x_range,
            y_range: h.y_range,
        };
        let again = encode(&meta, d.data.as_ref(), &options).unwrap();
        if case.get("frames").is_some() {
            // Several frames written by hand; a small payload re-encodes as one frame.
            assert_eq!(again[..88], bytes[..88], "{name}");
            assert_eq!(decode(&again).unwrap().data, d.data, "{name}");
        } else {
            assert_eq!(again, bytes, "{name}");
        }
        #[cfg(not(target_arch = "wasm32"))]
        if h.codec == Codec::Zstd {
            // Also verify the pure-Rust WASM zstd decoder on every zstd fixture.
            let payload = &bytes[h.header_bytes as usize..];
            let raw = datashader_core::zstd_decode::decompress_zstd(payload, h.raw_bytes as usize)
                .unwrap_or_else(|e| panic!("{name} (ruzstd): {e}"));
            let want = zstd::decode_all(payload).unwrap();
            assert_eq!(raw, want, "{name}");
        }
    }
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// Hand-built zstd frames that libzstd (`decode`) and ruzstd (`decompress_zstd`, the WASM
/// decoder) must both accept or both reject: wrong content sizes and checksums, in the first
/// or a later frame, and valid controls.
#[test]
fn shared_zstd_frames_agree() {
    let cases: Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("zstd-frames.json")).unwrap(),
    )
    .unwrap();
    for case in cases.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let valid = case["valid"].as_bool().unwrap();
        let bytes = unhex(case["frame"].as_str().unwrap());
        let native = decode(&bytes);
        let h = datashader_core::wire::read_header(&bytes).unwrap();
        let ruzstd = datashader_core::zstd_decode::decompress_zstd(
            &bytes[h.header_bytes as usize..],
            h.raw_bytes as usize,
        );
        if valid {
            let expected: Vec<u32> = case["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let d = native.unwrap_or_else(|e| panic!("{name} (libzstd): {e}"));
            assert_eq!(d.data, Data::U32(expected.clone()), "{name}");
            let raw = ruzstd.unwrap_or_else(|e| panic!("{name} (ruzstd): {e}"));
            let le: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(raw, le, "{name}");
        } else {
            assert!(native.is_err(), "{name}: libzstd accepted it");
            assert!(ruzstd.is_err(), "{name}: ruzstd accepted it");
        }
    }
}
