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
