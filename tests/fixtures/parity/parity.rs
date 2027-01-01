//! Loads the shared parity fixtures for Rust tests: `#[path = ".../parity.rs"] mod parity;`.
//! Each crate's test needs `serde_json` as a dev-dependency.
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::PathBuf;

pub use serde_json::Value;

pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/parity")
}

pub fn read(file: &str) -> Vec<u8> {
    std::fs::read(root().join(file)).unwrap_or_else(|e| panic!("{file}: {e}"))
}

pub fn f64s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

pub fn u32s(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

pub fn i32s(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

pub fn pair(v: &Value) -> (f64, f64) {
    (v[0].as_f64().unwrap(), v[1].as_f64().unwrap())
}

pub struct Dataset {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub v: Option<Vec<f64>>,
    pub c: Option<Vec<i32>>,
    pub ncat: usize,
    pub origin: (f64, f64),
}

impl Dataset {
    /// Coordinates as offsets from the origin, rounded to `f32`, as the float32 view stores them.
    pub fn offsets(&self) -> (Vec<f32>, Vec<f32>) {
        let (ox, oy) = self.origin;
        (
            self.x.iter().map(|&v| (v - ox) as f32).collect(),
            self.y.iter().map(|&v| (v - oy) as f32).collect(),
        )
    }
}

pub fn manifest() -> Value {
    serde_json::from_slice(&read("manifest.json")).unwrap()
}

/// The longitude and latitude cases (`geo/manifest.json`): `x` and `y` of a dataset are
/// degrees, and each case has only a `float64` expectation, over the metre ranges of
/// `expected.float64` (`x_range` and `y_range` are given in `range_coordinates`).
pub fn geo_manifest() -> Value {
    serde_json::from_slice(&read("geo/manifest.json")).unwrap()
}

/// The time-window cases (`time/manifest.json`): each dataset has an int64 column `t` in the
/// unit its `time_unit` names, and each case a `window` and one `float64` expectation.
pub fn time_manifest() -> Value {
    serde_json::from_slice(&read("time/manifest.json")).unwrap()
}

pub fn i64s(b: &[u8]) -> Vec<i64> {
    b.chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// The time column of a dataset of [`time_manifest`] and its unit name.
pub fn times(m: &Value, dataset: &str) -> (Vec<i64>, String) {
    let d = &m["datasets"][dataset];
    (
        i64s(&read(d["columns"]["t"]["file"].as_str().unwrap())),
        d["time_unit"].as_str().unwrap().to_string(),
    )
}

/// The `[start, end)` window of a time case (None for an open side) and its unit name.
pub fn window(case: &Value) -> (Option<i64>, Option<i64>, String) {
    let w = &case["window"];
    let bound = |k: &str| w[k].as_str().map(|s| s.parse::<i64>().unwrap());
    (
        bound("start"),
        bound("end"),
        w["unit"].as_str().unwrap().to_string(),
    )
}

pub fn cases(m: &Value) -> &Vec<Value> {
    m["cases"].as_array().unwrap()
}

pub fn datasets(m: &Value) -> HashMap<String, Dataset> {
    let mut out = HashMap::new();
    for (name, d) in m["datasets"].as_object().unwrap() {
        let col = |c: &str| {
            d["columns"]
                .get(c)
                .map(|c| read(c["file"].as_str().unwrap()))
        };
        let ds = Dataset {
            x: f64s(&col("x").unwrap()),
            y: f64s(&col("y").unwrap()),
            v: col("v").map(|b| f64s(&b)),
            c: col("c").map(|b| i32s(&b)),
            ncat: d["ncat"].as_u64().unwrap() as usize,
            origin: pair(&d["origin"]),
        };
        assert_eq!(ds.x.len(), d["n"].as_u64().unwrap() as usize, "{name}");
        out.insert(name.clone(), ds);
    }
    out
}

/// The canvas of `case` in `view`: the case's own ranges, or the float32 view's shifted ones
/// when `shifted`.
pub fn ranges(case: &Value, view: &str, shifted: bool) -> ((f64, f64), (f64, f64)) {
    if shifted {
        let e = &case["expected"][view];
        (pair(&e["x_range"]), pair(&e["y_range"]))
    } else {
        (pair(&case["x_range"]), pair(&case["y_range"]))
    }
}

pub fn size(case: &Value) -> (usize, usize) {
    (
        case["width"].as_u64().unwrap() as usize,
        case["height"].as_u64().unwrap() as usize,
    )
}

/// `(dtype, bytes)` of the expected aggregate of `case` in `view`.
pub fn expected(case: &Value, view: &str) -> (String, Vec<u8>) {
    let e = &case["expected"][view];
    (
        e["dtype"].as_str().unwrap().to_string(),
        read(e["file"].as_str().unwrap()),
    )
}

pub fn check_u32(id: &str, got: &[u32], want: &[u8]) {
    assert_eq!(got, &u32s(want)[..], "{id}");
}

/// Cell-by-cell equality with NaN equal to NaN: the fixtures' values make every reduction
/// exact on every backend. Min and max also hold the sign of zero, which every backend ranks
/// -0.0 below 0.0 for.
pub fn check_f64(id: &str, agg: &str, got: &[f64], want: &[u8]) {
    let w = f64s(want);
    let signed = agg == "min" || agg == "max";
    assert_eq!(got.len(), w.len(), "{id}");
    for (i, (a, b)) in got.iter().zip(&w).enumerate() {
        assert!(
            (a == b && (!signed || a.is_sign_negative() == b.is_sign_negative()))
                || (a.is_nan() && b.is_nan()),
            "{id}[{i}]: {a:?} != {b:?}"
        );
    }
}

/// Whether `agg` is a mixing measure of the count_cat aggregate (`entropy`, `purity`).
pub fn is_mixing(agg: &str) -> bool {
    agg == "entropy" || agg == "purity"
}

/// Cell-by-cell equality within `tol`, NaN equal to NaN: for the mixing measures, whose
/// logarithms and divisions round differently across backends.
pub fn check_close(id: &str, got: &[f64], want: &[u8], tol: f64) {
    let w = f64s(want);
    assert_eq!(got.len(), w.len(), "{id}");
    for (i, (a, b)) in got.iter().zip(&w).enumerate() {
        assert!(
            (a - b).abs() <= tol || (a.is_nan() && b.is_nan()),
            "{id}[{i}]: {a} != {b}"
        );
    }
}
