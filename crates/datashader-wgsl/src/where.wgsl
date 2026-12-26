// Predicate selection on a resident column: the rows whose value passes a test, written into a
// bitmask (bit i of u32 word i / 32 is row i, as in select.wgsl). Shared by datashader-js
// (WebGPU) and datashader-wgpu (native).
//
// The column is raw 32-bit words, either f32 values or i32 category codes. Every test compares
// order-preserving u32 keys of those words (see `key`), never floats, so subnormals cannot be
// flushed to zero and -0 equals +0, as in datashader-core's f64 comparisons. Hosts turn a
// threshold into the inclusive key range of the values that pass (`f32_key_range`/`i32_key_range`
// in datashader-wgsl, `f32KeyRange`/`i32KeyRange` in gpu_select.js), which makes the result exact.
//
// One thread per mask word: it tests 32 rows and writes the word, so no atomics are needed.
// The mask is fully overwritten for the rows of the chunk.

// Layout (32 bytes) must match the hosts: `WhereParams` in datashader-wgpu, `gpu_select.js`.
struct Params {
  n: u32,       // rows in this chunk
  offset: u32,  // first row of the chunk; a multiple of 32
  mode: u32,
  flags: u32,
  lo: u32,      // inclusive key range for RANGE
  hi: u32,
  nmembers: u32,
  _p0: u32,
};

// Keys in [lo, hi].
const RANGE: u32 = 0u;
// Keys in the sorted `members` list.
const IN: u32 = 1u;
// f32 NaN.
const ISNAN: u32 = 2u;
const NOTNAN: u32 = 3u;
// `flags` bit: the column holds i32 codes rather than f32 values.
const INT: u32 = 1u;
// Most members of an IN test; also bounds the binary search to 17 steps.
const MAX_MEMBERS: u32 = 65536u;
const WORKGROUP: u32 = 256u;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> column: array<u32>;
// Sorted keys of an IN test; a placeholder otherwise.
@group(0) @binding(2) var<storage, read> members: array<u32>;
@group(0) @binding(3) var<storage, read_write> mask: array<u32>;

// Order-preserving key of an f32 (with -0 mapped to +0) or i32 bit pattern. NaNs of either
// sign land outside the keys of -inf..+inf, so no range of ordinary values contains them.
fn key(w: u32) -> u32 {
  if ((P.flags & INT) != 0u) {
    return w ^ 0x80000000u;
  }
  if (w == 0x80000000u) {
    return 0x80000000u;
  }
  if ((w & 0x80000000u) != 0u) {
    return ~w;
  }
  return w | 0x80000000u;
}

fn is_member(k: u32) -> bool {
  let m = min(min(P.nmembers, MAX_MEMBERS), arrayLength(&members));
  var lo = 0u;
  var hi = m;
  for (var step = 0u; step < 17u && lo < hi; step++) {
    let mid = (lo + hi) / 2u;
    let v = members[mid];
    if (v == k) {
      return true;
    }
    if (v < k) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  return false;
}

fn test(w: u32) -> bool {
  switch P.mode {
    case RANGE: {
      let k = key(w);
      return P.lo <= k && k <= P.hi;
    }
    case IN: {
      return is_member(key(w));
    }
    case ISNAN: {
      return (P.flags & INT) == 0u && (w & 0x7fffffffu) > 0x7f800000u;
    }
    case NOTNAN: {
      return (P.flags & INT) != 0u || (w & 0x7fffffffu) <= 0x7f800000u;
    }
    default: {
      return false;
    }
  }
}

@compute @workgroup_size(WORKGROUP)
fn select_where(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
                @builtin(local_invocation_index) lid: u32) {
  // Workgroups may be dispatched in 2D to stay under the per-dimension limit.
  let word = (wid.y * nw.x + wid.x) * WORKGROUP + lid;
  let first = word * 32u;
  if (first >= P.n) { return; }
  let out = P.offset / 32u + word;
  if (out >= arrayLength(&mask)) { return; }
  let count = min(P.n - first, 32u);
  var bits = 0u;
  for (var j = 0u; j < count; j++) {
    let g = P.offset + first + j;
    if (g < arrayLength(&column) && test(column[g])) {
      bits |= 1u << j;
    }
  }
  mask[out] = bits;
}
