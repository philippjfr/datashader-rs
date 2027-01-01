//! The shared parity suite (tests/fixtures/parity) on the GPU. Points are stored as float32
//! offsets from the data minimum and the range bounds are checked in that frame, so both
//! float64 and float32 input match the float32 view. Skips without a usable adapter.

mod common;
#[path = "../../../tests/fixtures/parity/parity.rs"]
mod parity;

use common::ctx;
use datashader_wgpu::{
    aggregate, count_cat, mixing, Canvas, Context, Float, Mixing, Output, Points, Reduction,
};
use parity::{
    cases, check_close, check_f64, check_u32, datasets, expected, is_mixing, manifest, ranges,
    size, Value,
};

fn run<T: Float>(
    ctx: &Context,
    case: &Value,
    (x, y, v): (&[T], &[T], Option<&[T]>),
    codes: Option<&[i32]>,
    ncat: usize,
    shifted: bool,
) {
    let id = format!("{} shifted={shifted}", case["id"].as_str().unwrap());
    let (xr, yr) = ranges(case, "float32", shifted);
    let (w, h) = size(case);
    let canvas = Canvas::new(xr, yr, w, h).unwrap();
    let (dtype, want) = expected(case, "float32");
    let mut pts = Points::new(ctx, x, y, v).unwrap();
    let agg = case["agg"].as_str().unwrap();
    if agg == "count_cat" {
        pts = pts.with_codes(ctx, codes.unwrap()).unwrap();
        let (g, _) = count_cat(ctx, &pts, ncat, &canvas).unwrap();
        check_u32(&id, &g.data, &want);
        return;
    }
    if is_mixing(agg) {
        pts = pts.with_codes(ctx, codes.unwrap()).unwrap();
        let m: Mixing = agg.parse().unwrap();
        let (g, _) = mixing(ctx, &pts, ncat, &canvas, m).unwrap();
        // The kernel reduces the counts in f32.
        check_close(&id, &g.data.into_f64(), &want, 2e-6);
        return;
    }
    let r: Reduction = agg.parse().unwrap();
    match (
        aggregate(ctx, &pts, r, &canvas).unwrap().0.data,
        dtype.as_str(),
    ) {
        (Output::U32(g), "uint32") => check_u32(&id, &g, &want),
        (Output::F64(g), "float64") => check_f64(&id, agg, &g, &want),
        _ => panic!("{id}: unexpected output type for {dtype}"),
    }
}

#[test]
fn matches_datashader() {
    let Some(ctx) = ctx() else { return };
    let m = manifest();
    let data = datasets(&m);
    for case in cases(&m) {
        let d = &data[case["dataset"].as_str().unwrap()];
        run(
            ctx,
            case,
            (&d.x, &d.y, d.v.as_deref()),
            d.c.as_deref(),
            d.ncat,
            false,
        );
        let (x, y) = d.offsets();
        let v: Option<Vec<f32>> = d.v.as_ref().map(|v| v.iter().map(|&a| a as f32).collect());
        run(
            ctx,
            case,
            (&x, &y, v.as_deref()),
            d.c.as_deref(),
            d.ncat,
            true,
        );
    }
}

/// Longitude and latitude projected on the host in float64 and uploaded with residuals, so
/// the street views (zoom 18 and 20 tiles of a dataset spanning the globe) bin like float64.
#[test]
fn geo_matches_datashader_lnglat_to_meters() {
    let Some(ctx) = ctx() else { return };
    let m = parity::geo_manifest();
    let data = datasets(&m);
    let mut pts = std::collections::HashMap::new();
    for case in cases(&m) {
        let name = case["dataset"].as_str().unwrap();
        let d = &data[name];
        let pts = pts
            .entry(name)
            .or_insert_with(|| Points::from_lnglat(ctx, &d.x, &d.y, d.v.as_deref(), None).unwrap());
        let given: datashader_core::Projection =
            case["range_coordinates"].as_str().unwrap().parse().unwrap();
        let (xr, yr) = ranges(case, "", false);
        let (xr, yr) = given.ranges(xr, yr);
        let (w, h) = size(case);
        let canvas = Canvas::new(xr, yr, w, h).unwrap();
        let id = case["id"].as_str().unwrap();
        let agg = case["agg"].as_str().unwrap();
        let (dtype, want) = expected(case, "float64");
        let r: Reduction = agg.parse().unwrap();
        match (
            aggregate(ctx, pts, r, &canvas).unwrap().0.data,
            dtype.as_str(),
        ) {
            (Output::U32(g), "uint32") => check_u32(id, &g, &want),
            (Output::F64(g), "float64") => check_f64(id, agg, &g, &want),
            _ => panic!("{id}: unexpected output type for {dtype}"),
        }
    }
}

/// Aggregation inside a time window: the window written into a mask on the GPU from the
/// resident int64 times, then every kernel filtered by it, against datashader on the rows
/// inside the window.
#[test]
fn time_windows_match_datashader_on_the_filtered_rows() {
    use datashader_core::selection::{Selection, TimeUnit, TimeWindow};
    use datashader_wgpu::{
        aggregate_filtered, count_cat_filtered, Combine, Filter, Mask, Windower,
    };
    let Some(ctx) = ctx() else { return };
    let windower = Windower::new(ctx);
    let m = parity::time_manifest();
    let data = datasets(&m);
    let mut pts = std::collections::HashMap::new();
    for case in cases(&m) {
        let name = case["dataset"].as_str().unwrap();
        let d = &data[name];
        let pts = pts.entry(name).or_insert_with(|| {
            let (t, unit) = parity::times(&m, name);
            Points::new(ctx, &d.x, &d.y, d.v.as_deref())
                .unwrap()
                .with_codes(ctx, d.c.as_deref().unwrap())
                .unwrap()
                .with_times(ctx, &t, TimeUnit::parse(&unit).unwrap())
                .unwrap()
        });
        let (start, end, wu) = parity::window(case);
        let win = TimeWindow {
            start,
            end,
            unit: TimeUnit::parse(&wu).unwrap(),
        };
        let mut mask = Mask::new(ctx, &Selection::new(pts.len())).unwrap();
        windower
            .apply(ctx, pts, &win, &mut mask, Combine::Replace)
            .unwrap();
        let id = case["id"].as_str().unwrap();
        assert_eq!(
            mask.read(ctx).unwrap().count() as u64,
            case["rows"].as_u64().unwrap(),
            "{id}"
        );
        let (xr, yr) = ranges(case, "float64", false);
        let (w, h) = size(case);
        let canvas = Canvas::new(xr, yr, w, h).unwrap();
        let agg = case["agg"].as_str().unwrap();
        let (_, want) = expected(case, "float64");
        let f = Filter::Selected(&mask);
        if agg == "count_cat" {
            let (g, _) = count_cat_filtered(ctx, pts, d.ncat, &canvas, f).unwrap();
            check_u32(id, &g.data, &want);
            continue;
        }
        let r: Reduction = agg.parse().unwrap();
        match aggregate_filtered(ctx, pts, r, &canvas, f).unwrap().0.data {
            Output::U32(g) => check_u32(id, &g, &want),
            Output::F64(g) => check_f64(id, agg, &g, &want),
            _ => panic!("{id}: unexpected output"),
        }
    }
}
