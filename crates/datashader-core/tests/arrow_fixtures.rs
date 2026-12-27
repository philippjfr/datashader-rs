//! Reads the shared Arrow IPC fixtures in tests/fixtures/arrow (also read by the Python and
//! datashader.js tests) and checks every readable column against what pyarrow wrote.
#![cfg(feature = "arrow")]

use std::borrow::Cow;
use std::path::PathBuf;

use datashader_core::arrow::{read_ipc, DataType};
use datashader_core::Error;
use serde_json::Value;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/arrow")
}

fn expected() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixtures().join("expected.json")).unwrap())
        .unwrap()
}

fn same(got: f64, want: &Value) -> bool {
    match want.as_f64() {
        // serde_json's default float parsing can be one ulp off the shortest repr.
        Some(w) => got == w || (got - w).abs() <= 1e-15 * w.abs(),
        None => got.is_nan(),
    }
}

#[test]
fn fixtures_match_pyarrow() {
    let exp = expected();
    for (file, case) in exp["cases"].as_object().unwrap() {
        let bytes = std::fs::read(fixtures().join(file)).unwrap();
        let ipc = read_ipc(&bytes).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(
            ipc.num_rows as u64,
            case["num_rows"].as_u64().unwrap(),
            "{file}"
        );
        for (name, col) in case["columns"].as_object().unwrap() {
            let field = &ipc.fields[ipc.position(name).unwrap()];
            match col["type"].as_str().unwrap() {
                "dictionary" => {
                    let (codes, names) = ipc.codes(&bytes, name).unwrap();
                    let want: Vec<i32> = col["codes"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|c| c.as_i64().unwrap() as i32)
                        .collect();
                    assert_eq!(&*codes, &want[..], "{file} {name}");
                    let want: Vec<&str> = col["categories"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|c| c.as_str().unwrap())
                        .collect();
                    assert_eq!(names.unwrap(), want, "{file} {name}");
                }
                "unsupported" => {
                    assert!(matches!(
                        field.data_type,
                        DataType::Other(_) | DataType::Utf8 { .. }
                    ));
                    assert!(ipc.column::<f64>(&bytes, name).is_err(), "{file} {name}");
                }
                ty => {
                    let ty = match ty {
                        "float" => "float32",
                        "double" => "float64",
                        t => t,
                    };
                    assert_eq!(field.data_type.name(), ty, "{file} {name}");
                    let values = ipc.column::<f64>(&bytes, name).unwrap();
                    let want = col["values"].as_array().unwrap();
                    assert_eq!(values.len(), want.len());
                    for (i, (g, w)) in values.iter().zip(want).enumerate() {
                        assert!(same(*g, w), "{file} {name}[{i}]: {g} vs {w}");
                    }
                }
            }
        }
    }
}

#[test]
fn single_aligned_chunks_are_borrowed() {
    let bytes = std::fs::read(fixtures().join("single.arrows")).unwrap();
    // Copy into a u64 buffer so the input is 8-byte aligned like an mmap or a fresh allocation.
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    let aligned: &mut [u8] =
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), bytes.len()) };
    aligned.copy_from_slice(&bytes);
    let ipc = read_ipc(aligned).unwrap();
    assert!(matches!(
        ipc.column::<f64>(aligned, "x").unwrap(),
        Cow::Borrowed(_)
    ));
    assert!(matches!(
        ipc.column::<f32>(aligned, "y").unwrap(),
        Cow::Borrowed(_)
    ));
    assert!(matches!(
        ipc.codes(aligned, "cat").unwrap().0,
        Cow::Borrowed(_)
    ));
    // A conversion copies.
    assert!(matches!(
        ipc.column::<f64>(aligned, "y").unwrap(),
        Cow::Owned(_)
    ));
    let chunked = std::fs::read(fixtures().join("chunked.arrows")).unwrap();
    let ipc = read_ipc(&chunked).unwrap();
    assert!(matches!(
        ipc.column::<f64>(&chunked, "x").unwrap(),
        Cow::Owned(_)
    ));
}

#[test]
fn bad_inputs_fail_with_a_message() {
    let exp = expected();
    for (file, needle) in exp["errors"].as_object().unwrap() {
        let bytes = std::fs::read(fixtures().join(file)).unwrap();
        let err = read_ipc(&bytes).unwrap_err();
        let Error::InvalidArrow(msg) = &err else {
            panic!("{file}: unexpected error {err:?}");
        };
        assert!(msg.contains(needle.as_str().unwrap()), "{file}: {msg}");
    }
    assert!(read_ipc(b"").is_err());
    assert!(read_ipc(b"ARROW1").is_err());
    assert!(read_ipc(&[0xff; 64]).is_err());
}

#[test]
fn every_truncation_and_bit_flip_is_an_error_or_ok_never_a_panic() {
    for file in ["single.arrows", "chunked.arrow", "int8_index.arrows"] {
        let bytes = std::fs::read(fixtures().join(file)).unwrap();
        for cut in 0..bytes.len() {
            let _ = read_ipc(&bytes[..cut]);
        }
        let mut b = bytes.clone();
        for i in 0..b.len() {
            for bit in [0x01u8, 0x10, 0x80] {
                b[i] ^= bit;
                if let Ok(ipc) = read_ipc(&b) {
                    for f in &ipc.fields {
                        let _ = ipc.column::<f64>(&b, &f.name);
                        let _ = ipc.codes(&b, &f.name);
                    }
                }
                b[i] ^= bit;
            }
        }
    }
}

#[test]
fn uint64_above_i64_max_reads_as_float() {
    // pyarrow stream with uint64 column "big" = [1 << 63, u64::MAX, 1, 2].
    const BYTES: &[u8] = &[
        255, 255, 255, 255, 120, 0, 0, 0, 16, 0, 0, 0, 0, 0, 10, 0, 12, 0, 6, 0, 5, 0, 8, 0, 10, 0,
        0, 0, 0, 1, 4, 0, 12, 0, 0, 0, 8, 0, 8, 0, 0, 0, 4, 0, 8, 0, 0, 0, 4, 0, 0, 0, 1, 0, 0, 0,
        20, 0, 0, 0, 16, 0, 20, 0, 8, 0, 6, 0, 7, 0, 12, 0, 0, 0, 16, 0, 16, 0, 0, 0, 0, 0, 1, 2,
        16, 0, 0, 0, 28, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 98, 105, 103, 0, 0, 0, 6, 0,
        8, 0, 4, 0, 6, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 136, 0, 0, 0, 20, 0,
        0, 0, 0, 0, 0, 0, 12, 0, 22, 0, 6, 0, 5, 0, 8, 0, 12, 0, 12, 0, 0, 0, 0, 3, 4, 0, 24, 0, 0,
        0, 32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 24, 0, 12, 0, 4, 0, 8, 0, 10, 0, 0, 0, 60, 0, 0,
        0, 16, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
        0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 255, 255, 255,
        255, 255, 255, 255, 255, 1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255,
        255, 0, 0, 0, 0,
    ];
    let ipc = read_ipc(BYTES).unwrap();
    let f64s = ipc.column::<f64>(BYTES, "big").unwrap();
    assert_eq!(&*f64s, &[(1u64 << 63) as f64, u64::MAX as f64, 1.0, 2.0]);
    let f32s = ipc.column::<f32>(BYTES, "big").unwrap();
    assert_eq!(&*f32s, &[(1u64 << 63) as f32, u64::MAX as f32, 1.0, 2.0]);
    // Category codes still map out-of-range uint64 values to -1.
    let (codes, _) = ipc.codes(BYTES, "big").unwrap();
    assert_eq!(&*codes, &[-1, -1, 1, 2]);
    // Midpoint neighbour: converting via f64 would double-round to 0x5f00_0000 instead of 0x5f00_0001.
    let mid = (1u64 << 63) + (1u64 << 39) + 1;
    let mut patched = BYTES.to_vec();
    let val0 = BYTES.len() - 40;
    patched[val0..val0 + 8].copy_from_slice(&mid.to_le_bytes());
    let ipc = read_ipc(&patched).unwrap();
    let f32s = ipc.column::<f32>(&patched, "big").unwrap();
    assert_eq!(f32s[0].to_bits(), (mid as f32).to_bits());
    assert_eq!(f32s[0].to_bits(), 0x5f00_0001);
}

#[test]
fn union_in_metadata_v4_skips_validity_buffer() {
    // pyarrow V4 streams with a sparse or dense union column "u" before float64 "x" = [1.5, 2.5, 3.5].
    const SPARSE_V4: &[u8] = &[
        255, 255, 255, 255, 16, 1, 0, 0, 16, 0, 0, 0, 0, 0, 10, 0, 12, 0, 6, 0, 5, 0, 8, 0, 10, 0,
        0, 0, 0, 1, 3, 0, 4, 0, 0, 0, 156, 255, 255, 255, 4, 0, 0, 0, 2, 0, 0, 0, 48, 0, 0, 0, 4,
        0, 0, 0, 104, 255, 255, 255, 0, 0, 1, 3, 16, 0, 0, 0, 20, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0,
        1, 0, 0, 0, 120, 0, 0, 0, 150, 255, 255, 255, 0, 0, 2, 0, 144, 255, 255, 255, 0, 0, 1, 14,
        24, 0, 0, 0, 36, 0, 0, 0, 4, 0, 0, 0, 2, 0, 0, 0, 104, 0, 0, 0, 40, 0, 0, 0, 1, 0, 0, 0,
        117, 0, 0, 0, 8, 0, 8, 0, 0, 0, 4, 0, 8, 0, 0, 0, 4, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0,
        0, 0, 212, 255, 255, 255, 0, 0, 1, 3, 16, 0, 0, 0, 24, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1,
        0, 0, 0, 49, 0, 6, 0, 8, 0, 6, 0, 6, 0, 0, 0, 0, 0, 2, 0, 16, 0, 20, 0, 8, 0, 6, 0, 7, 0,
        12, 0, 0, 0, 16, 0, 16, 0, 0, 0, 0, 0, 1, 2, 16, 0, 0, 0, 28, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0,
        0, 1, 0, 0, 0, 48, 0, 0, 0, 8, 0, 12, 0, 8, 0, 7, 0, 8, 0, 0, 0, 0, 0, 0, 1, 32, 0, 0, 0,
        0, 0, 0, 0, 255, 255, 255, 255, 24, 1, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0, 12, 0, 22, 0, 6, 0,
        5, 0, 8, 0, 12, 0, 12, 0, 0, 0, 0, 3, 3, 0, 24, 0, 0, 0, 72, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10,
        0, 24, 0, 12, 0, 4, 0, 8, 0, 10, 0, 0, 0, 156, 0, 0, 0, 16, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0,
        0, 0, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        24, 0, 0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0, 48, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 48, 0, 0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 3, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 240, 63, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 8, 64, 0, 0, 0, 0, 0, 0, 248, 63, 0,
        0, 0, 0, 0, 0, 4, 64, 0, 0, 0, 0, 0, 0, 12, 64, 255, 255, 255, 255, 0, 0, 0, 0,
    ];
    const DENSE_V4: &[u8] = &[
        255, 255, 255, 255, 24, 1, 0, 0, 16, 0, 0, 0, 0, 0, 10, 0, 12, 0, 6, 0, 5, 0, 8, 0, 10, 0,
        0, 0, 0, 1, 3, 0, 12, 0, 0, 0, 8, 0, 8, 0, 0, 0, 4, 0, 8, 0, 0, 0, 4, 0, 0, 0, 2, 0, 0, 0,
        48, 0, 0, 0, 4, 0, 0, 0, 100, 255, 255, 255, 0, 0, 1, 3, 16, 0, 0, 0, 20, 0, 0, 0, 4, 0, 0,
        0, 0, 0, 0, 0, 1, 0, 0, 0, 120, 0, 0, 0, 146, 255, 255, 255, 0, 0, 2, 0, 140, 255, 255,
        255, 0, 0, 1, 14, 24, 0, 0, 0, 36, 0, 0, 0, 4, 0, 0, 0, 2, 0, 0, 0, 108, 0, 0, 0, 44, 0, 0,
        0, 1, 0, 0, 0, 117, 0, 0, 0, 8, 0, 12, 0, 6, 0, 8, 0, 8, 0, 0, 0, 0, 0, 1, 0, 4, 0, 0, 0,
        2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 212, 255, 255, 255, 0, 0, 1, 3, 16, 0, 0, 0, 24, 0, 0,
        0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 49, 0, 6, 0, 8, 0, 6, 0, 6, 0, 0, 0, 0, 0, 2, 0, 16,
        0, 20, 0, 8, 0, 6, 0, 7, 0, 12, 0, 0, 0, 16, 0, 16, 0, 0, 0, 0, 0, 1, 2, 16, 0, 0, 0, 28,
        0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 48, 0, 0, 0, 8, 0, 12, 0, 8, 0, 7, 0, 8, 0, 0,
        0, 0, 0, 0, 1, 32, 0, 0, 0, 255, 255, 255, 255, 40, 1, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0, 12,
        0, 22, 0, 6, 0, 5, 0, 8, 0, 12, 0, 12, 0, 0, 0, 0, 3, 3, 0, 24, 0, 0, 0, 64, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 10, 0, 24, 0, 12, 0, 4, 0, 8, 0, 10, 0, 0, 0, 172, 0, 0, 0, 16, 0, 0, 0, 3, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 12, 0, 0, 0, 0, 0,
        0, 0, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0,
        0, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 0, 8, 0,
        0, 0, 0, 0, 0, 0, 40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 40, 0, 0, 0, 0, 0, 0, 0,
        24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64,
        0, 0, 0, 0, 0, 0, 248, 63, 0, 0, 0, 0, 0, 0, 4, 64, 0, 0, 0, 0, 0, 0, 12, 64, 255, 255,
        255, 255, 0, 0, 0, 0,
    ];
    for (name, bytes) in [("sparse", SPARSE_V4), ("dense", DENSE_V4)] {
        let ipc = read_ipc(bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let x = ipc.column::<f64>(bytes, "x").unwrap();
        assert_eq!(&*x, &[1.5, 2.5, 3.5], "{name}");
    }
}

#[test]
fn huge_field_length_is_an_error_not_overflow() {
    // 3-row float64 stream; i64(3) at 192 (RecordBatch.length) and 248 (FieldNode.length).
    const F64_3: &[u8] = &[
        255, 255, 255, 255, 112, 0, 0, 0, 16, 0, 0, 0, 0, 0, 10, 0, 12, 0, 6, 0, 5, 0, 8, 0, 10, 0,
        0, 0, 0, 1, 4, 0, 12, 0, 0, 0, 8, 0, 8, 0, 0, 0, 4, 0, 8, 0, 0, 0, 4, 0, 0, 0, 1, 0, 0, 0,
        20, 0, 0, 0, 16, 0, 20, 0, 8, 0, 6, 0, 7, 0, 12, 0, 0, 0, 16, 0, 16, 0, 0, 0, 0, 0, 1, 3,
        16, 0, 0, 0, 24, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 120, 0, 6, 0, 8, 0, 6, 0, 6,
        0, 0, 0, 0, 0, 2, 0, 255, 255, 255, 255, 136, 0, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0, 12, 0, 22,
        0, 6, 0, 5, 0, 8, 0, 12, 0, 12, 0, 0, 0, 0, 3, 4, 0, 24, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 10, 0, 24, 0, 12, 0, 4, 0, 8, 0, 10, 0, 0, 0, 60, 0, 0, 0, 16, 0, 0, 0, 3, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 240, 63, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0,
        0, 8, 64, 255, 255, 255, 255, 0, 0, 0, 0,
    ];
    let mut b = F64_3.to_vec();
    let bad = ((1i64 << 61) + 3).to_le_bytes();
    b[192..200].copy_from_slice(&bad);
    b[248..256].copy_from_slice(&bad);
    assert!(read_ipc(&b).is_err());

    // 3-row utf8 stream; i64(3) at 192 (RecordBatch.length) and 264 (FieldNode.length).
    const UTF8_3: &[u8] = &[
        255, 255, 255, 255, 112, 0, 0, 0, 16, 0, 0, 0, 0, 0, 10, 0, 12, 0, 6, 0, 5, 0, 8, 0, 10, 0,
        0, 0, 0, 1, 4, 0, 12, 0, 0, 0, 8, 0, 8, 0, 0, 0, 4, 0, 8, 0, 0, 0, 4, 0, 0, 0, 1, 0, 0, 0,
        20, 0, 0, 0, 16, 0, 20, 0, 8, 0, 6, 0, 7, 0, 12, 0, 0, 0, 16, 0, 16, 0, 0, 0, 0, 0, 1, 5,
        16, 0, 0, 0, 24, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 115, 0, 0, 0, 4, 0, 4, 0, 4,
        0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 152, 0, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0, 12, 0, 22,
        0, 6, 0, 5, 0, 8, 0, 12, 0, 12, 0, 0, 0, 0, 3, 4, 0, 24, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 10, 0, 24, 0, 12, 0, 4, 0, 8, 0, 10, 0, 0, 0, 76, 0, 0, 0, 16, 0, 0, 0, 3, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 1, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
        0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 97, 98, 99, 0, 0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0,
    ];
    let mut b = UTF8_3.to_vec();
    let bad = ((1i64 << 62) + 3).to_le_bytes();
    b[192..200].copy_from_slice(&bad);
    b[264..272].copy_from_slice(&bad);
    assert!(read_ipc(&b).is_err());
}
