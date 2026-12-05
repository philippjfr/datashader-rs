// Turns the raw accumulators of aggregate.wgsl into one f32 per cell (NaN = empty), for hosts
// that shade or read back on the device. Count aggregates need no resolve.

struct RP {
  n: u32,         // cells
  mode: u32,      // 0 sum, 1 mean, 2 min, 3 max
  nan_bits: u32,  // 0x7fc00000: WGSL rejects NaN and infinite constants, a uniform is legal
  vexp: i32,      // the fixed-point exponent the sum was accumulated with
};

@group(0) @binding(0) var<uniform> R: RP;
// min_key / max_key: one key per cell. sum_fixed: [w0, w1, w2, count, flags] per cell.
@group(0) @binding(1) var<storage, read> raw: array<u32>;
@group(0) @binding(2) var<storage, read_write> res: array<f32>;

override WORKGROUP: u32 = 256u;
const SUM_STRIDE: u32 = 5u;

fn key2f(k: u32) -> f32 {
  return bitcast<f32>(select(~k, k ^ 0x80000000u, (k & 0x80000000u) != 0u));
}

// The 96-bit two's complement integer [w0, w1, w2] as f32. Converting the magnitude avoids the
// cancellation of summing signed words for small negative sums.
fn fixed_to_f32(w0: u32, w1: u32, w2: u32) -> f32 {
  let neg = (w2 & 0x80000000u) != 0u;
  var m0 = w0;
  var m1 = w1;
  var m2 = w2;
  if (neg) {
    m0 = ~w0 + 1u;
    let c0 = select(0u, 1u, m0 == 0u);
    m1 = ~w1 + c0;
    let c1 = select(0u, 1u, c0 == 1u && m1 == 0u);
    m2 = ~w2 + c1;
  }
  let m = (f32(m2) * 18446744073709551616.0 + f32(m1) * 4294967296.0) + f32(m0);
  return select(m, -m, neg);
}

@compute @workgroup_size(WORKGROUP)
fn resolve(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = gid.y * nw.x * WORKGROUP + gid.x;
  if (i >= R.n || i >= arrayLength(&res)) { return; }
  var v = bitcast<f32>(R.nan_bits);
  if (R.mode >= 2u) {
    if (i < arrayLength(&raw) && raw[i] != 0u) {
      v = key2f(select(raw[i], ~raw[i], R.mode == 2u));
    }
  } else {
    let b = SUM_STRIDE * i;
    if (b + 4u < arrayLength(&raw) && raw[b + 3u] != 0u) {
      let flags = raw[b + 4u];
      if (flags == 3u) {
        // +inf and -inf: v stays NaN.
      } else if (flags != 0u) {
        v = bitcast<f32>((R.nan_bits & 0x7f800000u) | select(0u, 0x80000000u, flags == 2u));
      } else {
        // Divide before scaling so a mean of values near the f32 maximum cannot overflow.
        let s = fixed_to_f32(raw[b], raw[b + 1u], raw[b + 2u]);
        v = ldexp(select(s, s / f32(raw[b + 3u]), R.mode == 1u), -R.vexp);
      }
    }
  }
  res[i] = v;
}
