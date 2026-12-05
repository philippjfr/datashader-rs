//! The WGSL kernels of datashader's GPU paths, written once and shared by two hosts:
//! datashader-js in the browser (WebGPU) and datashader-wgpu natively (Vulkan, Metal, DX12).
//!
//! The `.wgsl` files in `src/` are the source. datashader-js imports them from the generated
//! module `js/datashader-js/src/wgsl.js` ([`js_module`]); regenerate it with
//! `cargo run -p datashader-wgsl --example generate` after editing a shader. `cargo test`
//! validates every module with naga and fails when the generated module is stale.

/// Point aggregation: entry points `count`, `count_cat`, `min_key`, `max_key` and `sum_fixed`.
pub const AGGREGATE: &str = include_str!("aggregate.wgsl");
/// Raw accumulators of [`AGGREGATE`] to one f32 per cell: entry point `resolve`.
pub const RESOLVE: &str = include_str!("resolve.wgsl");
/// Shading: entry points `reduce`, `histogram`, `scan`, `shade`, `totals` and `cat_shade`.
pub const SHADE: &str = include_str!("shade.wgsl");
/// Spread, dynspread and present: entry points `spread`, `density`, `choose_px` and `present`.
/// The storage texture is declared as [`SPREAD_TEXTURE_DECL`]; see [`spread_for_format`].
pub const SPREAD: &str = include_str!("spread.wgsl");

/// The declaration of the present pass's target in [`SPREAD`]. A storage texture's format is
/// part of its type and cannot be an override, so hosts substitute the target's format.
pub const SPREAD_TEXTURE_DECL: &str = "texture_storage_2d<rgba8unorm, write>";

/// Workgroup size of [`AGGREGATE`] and [`RESOLVE`] (the default of their `WORKGROUP` override).
pub const WORKGROUP: u32 = 256;
/// Words per cell of the `sum_fixed` accumulator: 96-bit sum, count, +-inf flags.
pub const SUM_STRIDE: u32 = 5;
/// `Params::flags` bit: `count` counts non-NaN values instead of points.
pub const FLAG_HAS_VALUES: u32 = 1;
/// `Params::flags` bit: read the coordinate residuals (binding 6).
pub const FLAG_PRECISE: u32 = 2;
/// Bits the fixed-point sum quantizes the largest |value| to: |v| * 2^vexp < 2^FIXED_BITS.
pub const FIXED_BITS: i32 = 62;
/// Bins of the eq_hist histogram in [`SHADE`].
pub const HIST_BINS: u32 = 65536;
/// Largest spread radius in [`SPREAD`].
pub const SPREAD_MAX_PX: u32 = 16;

/// [`SPREAD`] with the present pass writing a storage texture of `format` (a WGSL texel
/// format such as `bgra8unorm`).
pub fn spread_for_format(format: &str) -> String {
    SPREAD.replacen(
        SPREAD_TEXTURE_DECL,
        &format!("texture_storage_2d<{format}, write>"),
        1,
    )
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

/// The ES module datashader-js imports: every shader as a string constant plus the constants
/// the JS host shares with them.
pub fn js_module() -> String {
    let mut s = String::from(
        "// Generated from crates/datashader-wgsl/src/*.wgsl by\n\
         // `cargo run -p datashader-wgsl --example generate`. Do not edit.\n",
    );
    for (name, src) in [
        ("AGGREGATE_WGSL", AGGREGATE),
        ("RESOLVE_WGSL", RESOLVE),
        ("SHADE_WGSL", SHADE),
        ("SPREAD_WGSL", SPREAD),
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
        ("SUM_STRIDE", SUM_STRIDE as i64),
        ("FLAG_HAS_VALUES", FLAG_HAS_VALUES as i64),
        ("FLAG_PRECISE", FLAG_PRECISE as i64),
        ("FIXED_BITS", FIXED_BITS as i64),
        ("HIST_BINS", HIST_BINS as i64),
        ("SPREAD_MAX_PX", SPREAD_MAX_PX as i64),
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
    fn split_restores_f64() {
        let v = 500_000.123_456_789_f64;
        let (hi, lo) = split(v);
        assert!((hi as f64 + lo as f64 - v).abs() < 1e-9);
    }
}
