//! Every shader parses and validates with naga (wgpu's compiler), without a GPU, and the JS
//! module datashader-js imports is up to date.

use naga::valid::{Capabilities, ValidationFlags, Validator};

fn validate(name: &str, src: &str) {
    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
}

fn entries(src: &str) -> Vec<String> {
    naga::front::wgsl::parse_str(src)
        .unwrap()
        .entry_points
        .iter()
        .map(|e| e.name.clone())
        .collect()
}

#[test]
fn shaders_validate() {
    validate("histogram.wgsl", datashader_wgsl::HISTOGRAM);
    validate("aggregate.wgsl", datashader_wgsl::AGGREGATE);
    validate("resolve.wgsl", datashader_wgsl::RESOLVE);
    validate("mixing.wgsl", datashader_wgsl::MIXING);
    validate("shade.wgsl", datashader_wgsl::SHADE);
    validate("select.wgsl", datashader_wgsl::SELECT);
    validate("where.wgsl", datashader_wgsl::WHERE);
    validate("window.wgsl", datashader_wgsl::WINDOW);
    validate("label.wgsl", datashader_wgsl::LABEL);
    for format in ["rgba8unorm", "bgra8unorm"] {
        let src = datashader_wgsl::SPREAD.replacen(
            datashader_wgsl::SPREAD_TEXTURE_DECL,
            &format!("texture_storage_2d<{format}, write>"),
            1,
        );
        validate(&format!("spread.wgsl ({format})"), &src);
    }
}

#[test]
fn entry_points() {
    use datashader_wgsl::*;
    assert_eq!(
        entries(AGGREGATE),
        [
            "count",
            "count_cat",
            "color_sum",
            "cell_cat",
            "max_key",
            "min_key",
            "sum_fixed",
            "pred_count",
            "ent_count",
            "pred_merge",
            "ent_merge",
            "pred_finish",
            "ent_finish"
        ]
    );
    assert_eq!(entries(RESOLVE), ["resolve"]);
    assert_eq!(entries(MIXING), ["mix"]);
    assert_eq!(
        entries(SHADE),
        [
            "reduce",
            "histogram",
            "scan",
            "pct_hist",
            "pct_scan",
            "pct_finish",
            "shade",
            "totals",
            "cat_shade",
            "light_shade"
        ]
    );
    assert_eq!(
        entries(SPREAD),
        ["spread", "density", "choose_px", "present"]
    );
    assert_eq!(
        entries(SELECT),
        ["select_box", "select_radius", "select_polygon"]
    );
    assert_eq!(entries(WHERE), ["select_where"]);
    assert_eq!(entries(WINDOW), ["select_window"]);
    assert_eq!(entries(LABEL), ["assign_label"]);
    assert!(SPREAD.contains(SPREAD_TEXTURE_DECL));
}

#[test]
fn constants_match_shaders() {
    use datashader_wgsl::*;
    let has = |src: &str, decl: String| assert!(src.contains(&decl), "missing `{decl}`");
    for src in [
        AGGREGATE, HISTOGRAM, RESOLVE, MIXING, SELECT, WHERE, WINDOW, LABEL,
    ] {
        has(src, format!("const WORKGROUP: u32 = {WORKGROUP}u;"));
    }
    has(SHADE, format!("const WG = {WORKGROUP};"));
    for src in [AGGREGATE, RESOLVE] {
        has(src, format!("const SUM_STRIDE: u32 = {SUM_STRIDE}u;"));
    }
    for src in [AGGREGATE, MIXING, SHADE] {
        has(src, format!("const ENTROPY_SCALE: u32 = {ENTROPY_SCALE}u;"));
    }
    has(
        MIXING,
        format!("mode: u32,      // {MIX_ENTROPY} entropy, {MIX_PURITY} purity"),
    );
    has(
        AGGREGATE,
        format!("const HAS_VALUES: u32 = {FLAG_HAS_VALUES}u;"),
    );
    has(AGGREGATE, format!("const PRECISE: u32 = {FLAG_PRECISE}u;"));
    has(SHADE, format!("const HIST_BINS = {HIST_BINS};"));
    has(
        SHADE,
        format!("const SHADE_STATS_LEN = {SHADE_STATS_LEN}u;"),
    );
    has(WHERE, format!("const RANGE: u32 = {WHERE_RANGE}u;"));
    has(WHERE, format!("const IN: u32 = {WHERE_IN}u;"));
    has(WHERE, format!("const ISNAN: u32 = {WHERE_ISNAN}u;"));
    has(WHERE, format!("const NOTNAN: u32 = {WHERE_NOTNAN}u;"));
    has(WHERE, format!("const INT: u32 = {WHERE_FLAG_INT}u;"));
    has(
        WHERE,
        format!("const MAX_MEMBERS: u32 = {WHERE_MAX_MEMBERS}u;"),
    );
    has(WINDOW, format!("const AND: u32 = {WINDOW_AND}u;"));
    has(WINDOW, format!("const AND_NOT: u32 = {WINDOW_AND_NOT}u;"));
    has(SELECT, format!("const PRECISE: u32 = {FLAG_PRECISE}u;"));
    has(
        SELECT,
        format!("const MAX_EDGES: u32 = {SELECT_MAX_EDGES}u;"),
    );
    has(SPREAD, format!("const SPREAD_MAX_PX = {SPREAD_MAX_PX};"));
}

#[test]
fn window_keys_order_like_i64() {
    use datashader_wgsl::{key_i64, window_keys};
    let vals = [
        i64::MIN,
        i64::MIN + 1,
        -(1 << 32) - 1,
        -(1 << 32),
        -1,
        0,
        1,
        (1 << 32) - 1,
        1 << 32,
        i64::MAX - 1,
        i64::MAX,
    ];
    let key = |v: i64| {
        let [lo, hi] = key_i64(v);
        (hi, lo)
    };
    for w in vals.windows(2) {
        assert!(key(w[0]) < key(w[1]), "{} {}", w[0], w[1]);
    }
    assert_eq!(window_keys(5, 4), None);
    assert_eq!(
        window_keys(i128::MIN, i128::MAX),
        Some((key_i64(i64::MIN), key_i64(i64::MAX)))
    );
    assert_eq!(window_keys(i64::MAX as i128 + 1, i128::MAX), None);
}

#[test]
fn js_module_is_current() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../js/datashader-js/src/wgsl.js"
    );
    let on_disk = std::fs::read_to_string(path).unwrap_or_default();
    assert!(
        on_disk == datashader_wgsl::js_module(),
        "{path} is stale: run `cargo run -p datashader-wgsl --bin gen_wgsl`"
    );
}
