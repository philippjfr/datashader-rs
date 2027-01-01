// Time-window selection on a resident timestamp column: the rows with lo <= t <= hi, written
// into a bitmask (bit i of u32 word i / 32 is row i, as in where.wgsl). Shared by datashader-js
// (WebGPU) and datashader-wgpu (native).
//
// Timestamps are int64 (a count of seconds, milliseconds, microseconds or nanoseconds since the
// Unix epoch). WGSL has no 64-bit integers, so the column is stored as two u32 planes, the low
// and the high word of each value, each the size of a coordinate column. A value compares as the
// pair (hi ^ 0x80000000, lo) in lexicographic order, which is the order of the signed 64-bit
// values, so the test is exact over the whole int64 range and agrees bit for bit with
// datashader-core's integer comparison. Hosts turn a half-open window [t0, t1) into the
// inclusive keys of t0 and t1 - 1 (`window_keys` in datashader-wgsl, `windowBounds` and
// `timeKey` in datashader-js time.js).
//
// One thread per mask word: it tests 32 rows. With AND or AND_NOT the word is combined with
// the mask already there (a selection uploaded first), so a window and a selection filter an
// aggregation together without a round trip through the CPU.

// Layout (32 bytes) must match the hosts: `WindowParams` in datashader-wgpu, gpu_window.js.
struct Params {
  n: u32,       // rows in this chunk
  offset: u32,  // first row of the chunk; a multiple of 32
  flags: u32,
  _p0: u32,
  lo: vec2<u32>,  // key of the inclusive lower bound: (low word, high word ^ 0x80000000)
  hi: vec2<u32>,  // key of the inclusive upper bound
};

// Keep only the rows whose bit is already set in the mask.
const AND: u32 = 1u;
// Keep only the rows whose bit is clear in the mask.
const AND_NOT: u32 = 2u;
const WORKGROUP: u32 = 256u;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> times_lo: array<u32>;
@group(0) @binding(2) var<storage, read> times_hi: array<u32>;
@group(0) @binding(3) var<storage, read_write> mask: array<u32>;

// a <= b for keys (low word, high word).
fn key_le(a: vec2<u32>, b: vec2<u32>) -> bool {
  return a.y < b.y || (a.y == b.y && a.x <= b.x);
}

@compute @workgroup_size(WORKGROUP)
fn select_window(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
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
    if (g < arrayLength(&times_lo) && g < arrayLength(&times_hi)) {
      let k = vec2<u32>(times_lo[g], times_hi[g] ^ 0x80000000u);
      if (key_le(P.lo, k) && key_le(k, P.hi)) {
        bits |= 1u << j;
      }
    }
  }
  if ((P.flags & AND) != 0u) {
    bits &= mask[out];
  } else if ((P.flags & AND_NOT) != 0u) {
    bits &= ~mask[out];
  }
  mask[out] = bits;
}
