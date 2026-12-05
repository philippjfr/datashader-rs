//! The shared parity suite (tests/fixtures/parity) on the GPU. Points are stored as float32
//! offsets from the data minimum and the range bounds are checked in that frame, so both
//! float64 and float32 input match the float32 view. Skips without a usable adapter.

#[path = "../../../tests/fixtures/parity/parity.rs"]
mod parity;

use datashader_wgpu::{
    aggregate, count_cat, mixing, Canvas, Context, Float, Mixing, Output, Points, Reduction,
};
use parity::{
    cases, check_close, check_f64, check_u32, datasets, expected, is_mixing, manifest, ranges,
    size, Value,
};

fn ctx() -> Option<Context> {
    match Context::new() {
        Ok(c)
            if c.adapter_info().name.contains("Paravirtual")
                && std::env::var_os("DATASHADER_WGPU_FORCE_TESTS").is_none() =>
        {
            eprintln!("skipping GPU tests on a paravirtual device");
            None
        }
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skipping GPU tests: {e}");
            None
        }
    }
}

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
            &ctx,
            case,
            (&d.x, &d.y, d.v.as_deref()),
            d.c.as_deref(),
            d.ncat,
            false,
        );
        let (x, y) = d.offsets();
        let v: Option<Vec<f32>> = d.v.as_ref().map(|v| v.iter().map(|&a| a as f32).collect());
        run(
            &ctx,
            case,
            (&x, &y, v.as_deref()),
            d.c.as_deref(),
            d.ncat,
            true,
        );
    }
}
