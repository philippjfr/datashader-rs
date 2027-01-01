//! The WGSL kernels of datashader's GPU paths, written once and shared by two hosts:
//! datashader-js in the browser (WebGPU) and datashader-wgpu natively (Vulkan, Metal, DX12).
//!
//! The `.wgsl` files in `src/` are the source. datashader-js imports them from the generated
//! module `js/datashader-js/src/wgsl.js` ([`js_module`]); regenerate it with
//! `cargo run -p datashader-wgsl --bin gen_wgsl` after editing a shader. `cargo test`
//! validates every module with naga and fails when the generated module is stale.

/// Point aggregation: entry points `count`, `count_cat`, `color_sum`, `cell_cat`, `max_key`,
/// `min_key`, `sum_fixed`, `pred_count`, `ent_count`, `pred_merge`, `ent_merge`, `pred_finish`
/// and `ent_finish`, optionally restricted to the selected or unselected rows of a mask
/// (binding 7).
pub const AGGREGATE: &str = concat!(
    include_str!("aggregate.wgsl"),
    "\n",
    include_str!("common.wgsl")
);
/// Resident f64 column counts for browser histograms.
pub const HISTOGRAM: &str = include_str!("histogram.wgsl");
/// Raw accumulators of [`AGGREGATE`] to one f32 per cell: entry point `resolve`.
pub const RESOLVE: &str = concat!(
    include_str!("resolve.wgsl"),
    "\n",
    include_str!("common.wgsl")
);
/// Mixing of a `count_cat` aggregate into one f32 per cell (entropy or purity, NaN = empty):
/// entry point `mix`, modes [`MIX_ENTROPY`], [`MIX_PURITY`], [`MIX_PREDOMINANCE`] and
/// [`MIX_ENTROPY_SUMMARY`].
pub const MIXING: &str = include_str!("mixing.wgsl");
/// Shading: entry points `reduce`, `histogram`, `scan`, `pct_hist`, `pct_scan`, `pct_finish`,
/// `shade`, `totals`, `cat_shade` and `light_shade`.
pub const SHADE: &str = concat!(
    include_str!("shade.wgsl"),
    "\n",
    include_str!("common.wgsl")
);
/// Spread, dynspread and present: entry points `spread`, `density`, `choose_px` and `present`.
/// The storage texture is declared as [`SPREAD_TEXTURE_DECL`].
pub const SPREAD: &str = include_str!("spread.wgsl");
/// Spatial selection into a row bitmask: entry points `select_box`, `select_radius` and
/// `select_polygon`. Polygons are packed by [`pack_polygon`].
pub const SELECT: &str = concat!(
    include_str!("select.wgsl"),
    "\n",
    include_str!("common.wgsl")
);
/// Predicate selection on a resident f32 or i32 column into a row bitmask: entry point
/// `select_where`. Thresholds become key ranges through [`f32_key_range`] and [`i32_key_range`].
pub const WHERE: &str = include_str!("where.wgsl");
/// Time-window selection on a resident int64 timestamp column (two u32 planes) into a row
/// bitmask: entry point `select_window`. Bounds become keys through [`window_keys`].
pub const WINDOW: &str = include_str!("window.wgsl");
/// Live labeling: entry point `assign_label` writes a label into the resident category codes
/// of the rows a mask selects, like datashader-core's `selection::assign_label`.
pub const LABEL: &str = include_str!("label.wgsl");

/// The declaration of the present pass's target in [`SPREAD`]. A storage texture's format is
/// part of its type and cannot be an override, so hosts substitute the target's format.
pub const SPREAD_TEXTURE_DECL: &str = "texture_storage_2d<rgba8unorm, write>";

/// [`MIXING`] modes, in the order of datashader-core's `Mixing`.
pub const MIX_ENTROPY: u32 = 0;
pub const MIX_PURITY: u32 = 1;
/// [`MIXING`] modes writing datashader-core's `mixing::summary`: the predominance planes
/// (three words per cell) and the entropy planes (two).
pub const MIX_PREDOMINANCE: u32 = 2;
pub const MIX_ENTROPY_SUMMARY: u32 = 3;
/// Workgroup size of the 1D compute kernels (`AGGREGATE`, `HISTOGRAM`, `RESOLVE`, `MIXING`,
/// `SHADE`, `SELECT`, `WHERE` and `LABEL`).
pub const WORKGROUP: u32 = 256;
/// Quantization scale of the 12-bit entropy summary plane in [`AGGREGATE`], [`MIXING`] and
/// [`SHADE`] (matches `datashader_core::mixing::ENTROPY_SCALE`).
pub const ENTROPY_SCALE: u32 = 4095;
/// Words per cell of the `sum_fixed` accumulator: 96-bit sum, count, +-inf flags.
pub const SUM_STRIDE: u32 = 5;
/// `Params::flags` bit: `count` counts non-NaN values instead of points.
pub const FLAG_HAS_VALUES: u32 = 1;
/// `Params::flags` bit: read the coordinate residuals (binding 6).
pub const FLAG_PRECISE: u32 = 2;
/// `Params::flags` bit: skip rows whose bit in the mask (binding 7) is clear.
pub const FLAG_MASK: u32 = 4;
/// `Params::flags` bit, with [`FLAG_MASK`]: skip rows whose bit is set instead.
pub const FLAG_MASK_INVERT: u32 = 8;
/// `Params::flags` bit: `count_cat` uses the mask bit as the category (ncat = 2,
/// `[unselected, selected]`) instead of the codes.
pub const FLAG_MASK_CATEGORY: u32 = 16;
/// Coordinates are quantized codes in `aux` (see aggregate.wgsl).
pub const FLAG_QUANT: u32 = 32;
/// Coordinates are refined rows; `aux` maps each to its row.
pub const FLAG_ROWS: u32 = 64;
/// Thread `i` takes the point named by word `offset + i` of binding 4, which holds rows in
/// category order for the summary kernels instead of the codes.
pub const FLAG_ORDER: u32 = 128;
/// Bits the fixed-point sum quantizes the largest |value| to: |v| * 2^vexp < 2^FIXED_BITS.
pub const FIXED_BITS: i32 = 62;
/// Bins of the eq_hist histogram in [`SHADE`].
pub const HIST_BINS: u32 = 65536;
/// `u32` words of the stats buffer of [`SHADE`] (min / max keys, cell count and the
/// percentile-span state).
pub const SHADE_STATS_LEN: u32 = 20;
/// Largest spread radius in [`SPREAD`].
pub const SPREAD_MAX_PX: u32 = 16;
/// Most polygon edges [`SELECT`] accepts.
pub const SELECT_MAX_EDGES: u32 = 65536;
/// Most y strips [`pack_polygon`] buckets edges into.
pub const SELECT_MAX_STRIPS: u32 = 4096;
/// [`WHERE`] modes: keys in `lo..=hi`, keys in the sorted members, f32 NaN, f32 not NaN.
pub const WHERE_RANGE: u32 = 0;
pub const WHERE_IN: u32 = 1;
pub const WHERE_ISNAN: u32 = 2;
pub const WHERE_NOTNAN: u32 = 3;
/// [`WHERE`] flags bit: the column holds i32 codes rather than f32 values.
pub const WHERE_FLAG_INT: u32 = 1;
/// Most members of an `in` test [`WHERE`] accepts.
pub const WHERE_MAX_MEMBERS: u32 = 65536;
/// [`WINDOW`] flags: keep only rows already set in the mask, or only rows clear in it.
pub const WINDOW_AND: u32 = 1;
pub const WINDOW_AND_NOT: u32 = 2;

/// The key [`WINDOW`] compares an int64 timestamp by: `(low word, high word ^ 0x80000000)`,
/// ordered lexicographically (high word first) like the signed values.
pub fn key_i64(v: i64) -> [u32; 2] {
    [v as u32, ((v >> 32) as u32) ^ 0x8000_0000]
}

/// The [`WINDOW`] keys of the inclusive bounds `lo..=hi` (clamped to the int64 range), or
/// `None` when no int64 is in it. A half-open window `[t0, t1)` is `lo = t0`, `hi = t1 - 1`.
pub fn window_keys(lo: i128, hi: i128) -> Option<([u32; 2], [u32; 2])> {
    let lo = lo.max(i64::MIN as i128);
    let hi = hi.min(i64::MAX as i128);
    (lo <= hi).then(|| (key_i64(lo as i64), key_i64(hi as i64)))
}

/// The low and high u32 words of each timestamp: the two planes [`WINDOW`] reads.
pub fn split_i64(values: &[i64]) -> (Vec<u32>, Vec<u32>) {
    values.iter().map(|&v| (v as u32, (v >> 32) as u32)).unzip()
}

/// The order-preserving key [`WHERE`] compares an f32 by: `a < b` iff `key(a) < key(b)` for
/// non-NaN values, with `-0` and `+0` sharing a key and NaNs outside the range of the rest.
pub fn key_f32(v: f32) -> u32 {
    let w = v.to_bits();
    if w == 0x8000_0000 {
        0x8000_0000
    } else if w & 0x8000_0000 != 0 {
        !w
    } else {
        w | 0x8000_0000
    }
}

/// The order-preserving key [`WHERE`] compares an i32 code by.
pub fn key_i32(v: i32) -> u32 {
    v as u32 ^ 0x8000_0000
}

/// The inclusive key range of the f32 values `v` with `lo <= v` (`lo < v` if `lo_open`) and
/// `v <= hi` (`v < hi` if `hi_open`), compared exactly as f64 like datashader-core does, or
/// `None` when no f32 passes. Pass `-inf` and `+inf` (closed) for a missing bound.
pub fn f32_key_range(lo: f64, lo_open: bool, hi: f64, hi_open: bool) -> Option<(u32, u32)> {
    const INF: u32 = 0xff80_0000; // key_f32(+inf)
    const NEG_INF: u32 = 0x007f_ffff; // key_f32(-inf)
    if lo.is_nan() || hi.is_nan() {
        return None;
    }
    // Nearest f32, then one step past it if it fails the bound.
    let c = lo as f32;
    let mut klo = key_f32(c);
    if (c as f64) < lo || (lo_open && c as f64 == lo) {
        if klo >= INF {
            return None;
        }
        klo += 1;
    }
    let c = hi as f32;
    let mut khi = key_f32(c);
    if (c as f64) > hi || (hi_open && c as f64 == hi) {
        if khi <= NEG_INF {
            return None;
        }
        khi -= 1;
    }
    (klo <= khi).then_some((klo, khi))
}

/// The key range of the i32 codes in `lo..=hi`, or `None` when none are.
pub fn i32_key_range(lo: i128, hi: i128) -> Option<(u32, u32)> {
    let lo = lo.max(i32::MIN as i128);
    let hi = hi.min(i32::MAX as i128);
    (lo <= hi).then(|| (key_i32(lo as i32), key_i32(hi as i32)))
}

/// Exponent `k` of the fixed-point sum for values with largest finite `|v| = max` (as f32):
/// `max * 2^k < 2^FIXED_BITS`, as large as that allows, clamped so `ldexp(v, k)` and
/// `ldexp(s, -k)` stay valid WGSL (|k| <= 126).
pub fn fixed_exponent(max: f32) -> i32 {
    if max.is_nan() || max <= 0.0 || max.is_infinite() {
        return 0;
    }
    let max = max as f64;
    let mut k = (FIXED_BITS - 1 - max.log2().floor() as i32).clamp(-126, 126);
    while k > -126 && max * 2f64.powi(k) >= 2f64.powi(FIXED_BITS) {
        k -= 1;
    }
    while k < 126 && max * 2f64.powi(k + 1) < 2f64.powi(FIXED_BITS) {
        k += 1;
    }
    k
}

/// Decodes one `sum_fixed` cell `[w0, w1, w2, count, flags]` accumulated with exponent `k`
/// (pass `scale = 2^-k`, see [`sum_scale`]): `(sum, count)` with NaN for an empty cell or one
/// with both infinities. The 96-bit integer is converted in f64 with at most two roundings,
/// far below the f32 the kernels quantized from.
#[inline]
pub fn decode_sum(w: &[u32], scale: f64) -> (f64, u32) {
    let n = w[3];
    let s = match (n, w[4]) {
        (0, _) | (_, 3) => f64::NAN,
        (_, 1) => f64::INFINITY,
        (_, 2) => f64::NEG_INFINITY,
        _ => {
            // Convert the magnitude, so small negative sums do not cancel between words.
            let lo = (w[1] as u64) << 32 | w[0] as u64;
            let neg = w[2] & 0x8000_0000 != 0;
            let (lo, hi) = if neg {
                let l = (!lo).wrapping_add(1);
                (l, (!w[2]).wrapping_add((l == 0) as u32))
            } else {
                (lo, w[2])
            };
            let m = hi as f64 * 18446744073709551616.0 + lo as f64;
            if neg {
                -m * scale
            } else {
                m * scale
            }
        }
    };
    (s, n)
}

/// `2^-k`, the factor [`decode_sum`] applies for fixed-point exponent `k`.
pub fn sum_scale(k: i32) -> f64 {
    2f64.powi(-k)
}

/// Splits `v` (a coordinate minus the origin, in f64) into the f32 `hi` the kernels read and
/// the f32 residual `lo` they read in precise mode.
pub fn split(v: f64) -> (f32, f32) {
    let hi = v as f32;
    (hi, (v - hi as f64) as f32)
}

/// Whether a view needs the coordinate residuals: when the f32 spacing at the largest offset
/// of the data or the view is above 1/4096 of a bin, the hi part alone could move a point
/// across a bin edge noticeably more often than f64 would.
pub fn needs_precise(max_offset: f64, bin_width: f64) -> bool {
    max_offset * 2f64.powi(-24) > bin_width * 2f64.powi(-12)
}

/// A polygon in the buffers of [`SELECT`]'s `select_polygon`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PackedPolygon {
    /// Two `vec4<f32>` per edge: `(ax, ay, by, bx - ax)` and `(ax_lo, ay_lo, by_lo, by - ay)`.
    pub edges: Vec<f32>,
    /// `nstrips + 1` offsets followed by the edge ids they index.
    pub strips: Vec<u32>,
    pub nedges: u32,
    pub nstrips: u32,
    pub sy0: f32,
    pub sscale: f32,
}

/// Packs upward edges `[ax, ay, bx, by]` (`ay <= by`, absolute coordinates as datashader-core's
/// `Polygon::edges` gives them) for `select_polygon` over points stored relative to `origin`.
///
/// Edges are bucketed into horizontal strips so a point tests the edges near its y rather than
/// all of them. The kernel computes a point's strip in f32, so the strips are kept at least
/// 2^-12 of the largest |y| tall and every edge is listed in the strips within 1/64 of a strip
/// of its y range: the f32 error of the lookup stays far below that margin.
/// datashader-js has the same function in `gpu_select.js`; keep them in step.
pub fn pack_polygon(edges: &[[f64; 4]], origin: (f64, f64)) -> PackedPolygon {
    let ne = edges.len();
    let mut out = PackedPolygon {
        nedges: ne as u32,
        ..Default::default()
    };
    for e in edges {
        let (ax, ax_lo) = split(e[0] - origin.0);
        let (ay, ay_lo) = split(e[1] - origin.1);
        let (by, by_lo) = split(e[3] - origin.1);
        out.edges.extend([
            ax,
            ay,
            by,
            (e[2] - e[0]) as f32,
            ax_lo,
            ay_lo,
            by_lo,
            (e[3] - e[1]) as f32,
        ]);
    }
    if ne == 0 {
        out.strips = vec![0, 0];
        return out;
    }
    let y0 = edges.iter().map(|e| e[1]).fold(f64::INFINITY, f64::min) - origin.1;
    let y1 = edges.iter().map(|e| e[3]).fold(f64::NEG_INFINITY, f64::max) - origin.1;
    let span = y1 - y0;
    let min_height = y0.abs().max(y1.abs()) * 2f64.powi(-12);
    let mut ns = (ne as u32).min(SELECT_MAX_STRIPS);
    if span > 0.0 && min_height > 0.0 {
        ns = ns.min((span / min_height).floor().max(1.0) as u32);
    }
    if span.is_nan() || span <= 0.0 {
        ns = 1;
    }
    loop {
        let sy0 = y0 as f32;
        let sscale = if ns > 1 {
            (ns as f64 / span) as f32
        } else {
            0.0
        };
        let range = |e: &[f64; 4]| {
            let s = |y: f64, m: f64| {
                let v = ((y - origin.1 - sy0 as f64) * sscale as f64 + m).floor();
                v.clamp(0.0, (ns - 1) as f64) as usize
            };
            (s(e[1], -1.0 / 64.0), s(e[3], 1.0 / 64.0))
        };
        let total: usize = edges.iter().map(|e| range(e).1 - range(e).0 + 1).sum();
        if ns > 1 && total > 8 * ne + 1024 {
            ns = ns.div_ceil(2);
            continue;
        }
        let mut counts = vec![0u32; ns as usize + 1];
        for e in edges {
            let (a, b) = range(e);
            for s in a..=b {
                counts[s + 1] += 1;
            }
        }
        for s in 0..ns as usize {
            counts[s + 1] += counts[s];
        }
        let base = ns + 1;
        let mut strips: Vec<u32> = counts.iter().map(|c| c + base).collect();
        let mut fill = strips.clone();
        strips.resize((base + counts[ns as usize]) as usize, 0);
        for (i, e) in edges.iter().enumerate() {
            let (a, b) = range(e);
            for s in a..=b {
                strips[fill[s] as usize] = i as u32;
                fill[s] += 1;
            }
        }
        out.strips = strips;
        out.nstrips = ns;
        out.sy0 = sy0;
        out.sscale = sscale;
        return out;
    }
}

/// The ES module datashader-js imports: every shader as a string constant plus the constants
/// the JS host shares with them.
pub fn js_module() -> String {
    let mut s = String::from(
        "// Generated from crates/datashader-wgsl/src/*.wgsl by\n\
         // `cargo run -p datashader-wgsl --bin gen_wgsl`. Do not edit.\n",
    );
    for (name, src) in [
        ("AGGREGATE_WGSL", AGGREGATE),
        ("HISTOGRAM_WGSL", HISTOGRAM),
        ("RESOLVE_WGSL", RESOLVE),
        ("MIXING_WGSL", MIXING),
        ("SHADE_WGSL", SHADE),
        ("SPREAD_WGSL", SPREAD),
        ("SELECT_WGSL", SELECT),
        ("WHERE_WGSL", WHERE),
        ("WINDOW_WGSL", WINDOW),
        ("LABEL_WGSL", LABEL),
    ] {
        let body = src
            .replace('\\', "\\\\")
            .replace('`', "\\`")
            .replace("${", "\\${");
        s += &format!("\nexport const {name} = `{body}`;\n");
    }
    s += "\n";
    for (name, v) in [
        ("WORKGROUP", WORKGROUP as i64),
        ("ENTROPY_SCALE", ENTROPY_SCALE as i64),
        ("SUM_STRIDE", SUM_STRIDE as i64),
        ("MIX_ENTROPY", MIX_ENTROPY as i64),
        ("MIX_PURITY", MIX_PURITY as i64),
        ("MIX_PREDOMINANCE", MIX_PREDOMINANCE as i64),
        ("MIX_ENTROPY_SUMMARY", MIX_ENTROPY_SUMMARY as i64),
        ("FLAG_HAS_VALUES", FLAG_HAS_VALUES as i64),
        ("FLAG_PRECISE", FLAG_PRECISE as i64),
        ("FLAG_MASK", FLAG_MASK as i64),
        ("FLAG_MASK_INVERT", FLAG_MASK_INVERT as i64),
        ("FLAG_MASK_CATEGORY", FLAG_MASK_CATEGORY as i64),
        ("FLAG_QUANT", FLAG_QUANT as i64),
        ("FLAG_ROWS", FLAG_ROWS as i64),
        ("FLAG_ORDER", FLAG_ORDER as i64),
        ("FIXED_BITS", FIXED_BITS as i64),
        ("HIST_BINS", HIST_BINS as i64),
        ("SHADE_STATS_LEN", SHADE_STATS_LEN as i64),
        ("SPREAD_MAX_PX", SPREAD_MAX_PX as i64),
        ("SELECT_MAX_EDGES", SELECT_MAX_EDGES as i64),
        ("SELECT_MAX_STRIPS", SELECT_MAX_STRIPS as i64),
        ("WHERE_RANGE", WHERE_RANGE as i64),
        ("WHERE_IN", WHERE_IN as i64),
        ("WHERE_ISNAN", WHERE_ISNAN as i64),
        ("WHERE_NOTNAN", WHERE_NOTNAN as i64),
        ("WHERE_FLAG_INT", WHERE_FLAG_INT as i64),
        ("WHERE_MAX_MEMBERS", WHERE_MAX_MEMBERS as i64),
        ("WINDOW_AND", WINDOW_AND as i64),
        ("WINDOW_AND_NOT", WINDOW_AND_NOT as i64),
    ] {
        s += &format!("export const {name} = {v};\n");
    }
    s += &format!("export const SPREAD_TEXTURE_DECL = '{SPREAD_TEXTURE_DECL}';\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_exponent_bounds() {
        for max in [1e-30_f32, 0.3, 1.0, 1.5, 2.0, 1000.0, 3e9, 1e38, f32::MAX] {
            let k = fixed_exponent(max);
            let q = max as f64 * 2f64.powi(k);
            assert!(q < 2f64.powi(FIXED_BITS), "{max}: {q}");
            assert!(q >= 2f64.powi(FIXED_BITS - 1) || k == 126, "{max}: {q}");
        }
        assert_eq!(fixed_exponent(0.0), 0);
        assert_eq!(fixed_exponent(f32::NAN), 0);
    }

    #[test]
    fn decode_sum_words() {
        let words = |q: i128, n, f| {
            let u = q as u128;
            [u as u32, (u >> 32) as u32, (u >> 64) as u32, n, f]
        };
        let d = |q, n, f, k| decode_sum(&words(q, n, f), sum_scale(k));
        assert_eq!(d(-3 << 10, 2, 0, 10), (-3.0, 2));
        assert_eq!(d(5 << 70, 1, 0, 70), (5.0, 1));
        assert_eq!(
            d(-(1 << 93) - (1 << 40), 1, 0, 40),
            (-(2f64.powi(53)) - 1.0, 1)
        );
        assert_eq!(d(0, 1, 1, 0).0, f64::INFINITY);
        assert!(d(0, 2, 3, 0).0.is_nan());
        assert!(d(7, 0, 0, 0).0.is_nan());
    }

    #[test]
    fn f32_key_ranges_are_exact() {
        let vals = [
            f32::NEG_INFINITY,
            -f32::MAX,
            -1.5,
            -f32::from_bits(1),
            -0.0,
            0.0,
            f32::from_bits(1),
            0.1,
            1.0,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
            -f32::NAN,
        ];
        let bounds = [
            f64::NEG_INFINITY,
            -1e300,
            -1.5,
            -1e-50,
            0.0,
            -0.0,
            1e-50,
            0.1,
            0.1f32 as f64,
            1.0,
            3.5e38,
            1e300,
            f64::INFINITY,
        ];
        for &lo in &bounds {
            for &hi in &bounds {
                for lo_open in [false, true] {
                    for hi_open in [false, true] {
                        let r = f32_key_range(lo, lo_open, hi, hi_open);
                        for &v in &vals {
                            let f = v as f64;
                            let want = (if lo_open { f > lo } else { f >= lo })
                                && (if hi_open { f < hi } else { f <= hi });
                            let k = key_f32(v);
                            let got = r.is_some_and(|(a, b)| a <= k && k <= b);
                            assert_eq!(got, want, "{v} in {lo} {lo_open} {hi} {hi_open}");
                        }
                    }
                }
            }
        }
        assert_eq!(f32_key_range(f64::NAN, false, 1.0, false), None);
    }

    #[test]
    fn i32_key_ranges() {
        let r = i32_key_range(-1, 3).unwrap();
        for c in [i32::MIN, -2, -1, 0, 3, 4, i32::MAX] {
            let k = key_i32(c);
            assert_eq!(r.0 <= k && k <= r.1, (-1..=3).contains(&c), "{c}");
        }
        assert_eq!(i32_key_range(5, 4), None);
        assert_eq!(i32_key_range(1 << 40, i128::MAX), None);
        assert_eq!(
            i32_key_range(i128::MIN, i128::MAX),
            Some((key_i32(i32::MIN), key_i32(i32::MAX)))
        );
    }

    #[test]
    fn split_restores_f64() {
        let v = 500_000.123_456_789_f64;
        let (hi, lo) = split(v);
        assert!((hi as f64 + lo as f64 - v).abs() < 1e-9);
    }
}
