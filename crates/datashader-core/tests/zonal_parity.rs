//! Zonal aggregation against the shapely oracle in tests/fixtures/zonal/zonal.json.

use datashader_core::geometry::{Offsets, Vertices};
use datashader_core::zonal::{ZonalPoints, ZonalValues, Zones};
use datashader_core::Reduction;
use serde_json::Value;

fn cases() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/zonal/zonal.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap_or(f64::NAN))
        .collect()
}

fn ints<T: TryFrom<i64>>(v: &Value) -> Vec<T>
where
    T::Error: std::fmt::Debug,
{
    v.as_array()
        .unwrap()
        .iter()
        .map(|v| T::try_from(v.as_i64().unwrap()).unwrap())
        .collect()
}

fn same_floats(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
            "{what}[{i}]: {g} != {w}"
        );
    }
}

#[test]
fn zonal_matches_shapely() {
    let cases = cases();
    for (name, case) in cases.as_object().unwrap() {
        let z = &case["zones"];
        let coords = floats(&z["coords"]);
        let (rings, polygons, multi): (Vec<i32>, Vec<i32>, Vec<i32>) = (
            ints(&z["rings"]),
            ints(&z["polygons"]),
            ints(&z["multipolygons"]),
        );
        let (x, y, v) = (
            floats(&case["x"]),
            floats(&case["y"]),
            floats(&case["values"]),
        );
        let codes: Vec<i32> = ints(&case["codes"]);
        let ncat = case["ncat"].as_u64().unwrap() as usize;
        let exp = &case["expected"];
        let units = (
            case["zone_coordinates"].as_str().unwrap(),
            case["point_coordinates"].as_str().unwrap(),
        );
        for max_cells in [1, 50, 1 << 20] {
            let zones = Zones::with_max_cells(
                Vertices::interleaved(&coords).unwrap(),
                Offsets::I32(&rings),
                Offsets::I32(&polygons),
                Some(Offsets::I32(&multi)),
                max_cells,
            )
            .unwrap();
            for parallel in [false, true] {
                let p = ZonalPoints::new(&x, &y)
                    .unwrap()
                    .units(units.0, units.1)
                    .unwrap()
                    .parallel(parallel);
                let counts: Vec<u64> = ints(&exp["count"]);
                assert_eq!(
                    zones.aggregate(&p, Reduction::Count).unwrap(),
                    ZonalValues::Count(counts),
                    "{name} count"
                );
                let pv = p.values(&v).unwrap();
                assert_eq!(
                    zones.aggregate(&pv, Reduction::Count).unwrap(),
                    ZonalValues::Count(ints(&exp["count_values"])),
                );
                for (red, key) in [
                    (Reduction::Sum, "sum"),
                    (Reduction::Min, "min"),
                    (Reduction::Max, "max"),
                    (Reduction::Mean, "mean"),
                ] {
                    let ZonalValues::Float(got) = zones.aggregate(&pv, red).unwrap() else {
                        panic!("{key} gives floats")
                    };
                    same_floats(&got, &floats(&exp[key]), &format!("{name} {key}"));
                }
                let cats: Vec<u64> = ints(&exp["count_cat"]);
                assert_eq!(zones.count_cat(&p, &codes, ncat).unwrap(), cats);
                let mut located = vec![0i64; x.len()];
                zones.locate(&p, &mut located).unwrap();
                assert_eq!(located, ints::<i64>(&exp["locate"]), "{name} locate");
            }
        }
    }
}
