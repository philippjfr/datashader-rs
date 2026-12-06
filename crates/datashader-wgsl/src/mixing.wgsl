// Per-pixel mixing of a count_cat aggregate ([cell][cat] counters, see aggregate.wgsl) into
// one f32 per cell, NaN for empty cells: the entropy of the category shares divided by
// ln(ncat), or the share of the dominant category. datashader-core's Mixing is the reference.

struct MP {
  n: u32,         // cells
  ncat: u32,
  mode: u32,      // 0 entropy, 1 purity
  nan_bits: u32,  // 0x7fc00000: WGSL rejects NaN constants, a uniform is legal
};

@group(0) @binding(0) var<uniform> M: MP;
@group(0) @binding(1) var<storage, read> counts: array<u32>;
@group(0) @binding(2) var<storage, read_write> res: array<f32>;

override WORKGROUP: u32 = 256u;
// Bound on the category loops; hosts cap ncat far below it.
const MIX_MAX_CATEGORIES: u32 = 65536u;

@compute @workgroup_size(WORKGROUP)
fn mix(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = gid.y * nw.x * WORKGROUP + gid.x;
  if (i >= M.n || i >= arrayLength(&res)) { return; }
  let ncat = min(M.ncat, MIX_MAX_CATEGORIES);
  let base = i * ncat;
  // u32 cannot wrap: hosts upload fewer than 2^32 points (Points.n is u32), so no pixel holds
  // more.
  var total = 0u;
  var top = 0u;
  for (var k = 0u; k < ncat; k++) {
    let j = base + k;
    if (j >= arrayLength(&counts)) { break; }
    total += counts[j];
    top = max(top, counts[j]);
  }
  if (total == 0u) {
    res[i] = bitcast<f32>(M.nan_bits);
    return;
  }
  let n = f32(total);
  if (M.mode == 1u) {
    res[i] = f32(top) / n;
    return;
  }
  if (ncat < 2u) {
    res[i] = 0.0;
    return;
  }
  var h = 0.0;
  for (var k = 0u; k < ncat; k++) {
    let j = base + k;
    if (j >= arrayLength(&counts)) { break; }
    let c = counts[j];
    if (c > 0u) {
      let p = f32(c) / n;
      h -= p * log(p);
    }
  }
  res[i] = clamp(h / log(f32(ncat)), 0.0, 1.0);
}
