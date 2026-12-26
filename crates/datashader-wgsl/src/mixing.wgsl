// Per-pixel mixing of a count_cat aggregate ([cell][cat] counters, see aggregate.wgsl). Modes
// 0 and 1 write one f32 per cell (as its bits), NaN for empty cells: the entropy of the
// category shares divided by ln(ncat), or the share of the dominant category. Modes 2 and 3
// write summaries, planes of n words: 2 the totals, the totals minus the largest counts and
// the dominant categories; 3 the totals and the entropies in 12 bits. datashader-core's
// Mixing and mixing::summary are the reference.

struct MP {
  n: u32,         // cells
  ncat: u32,
  mode: u32,      // 0 entropy, 1 purity, 2 predominance summary, 3 entropy summary
  nan_bits: u32,  // 0x7fc00000: WGSL rejects NaN constants, a uniform is legal
};

@group(0) @binding(0) var<uniform> M: MP;
@group(0) @binding(1) var<storage, read> counts: array<u32>;
@group(0) @binding(2) var<storage, read_write> res: array<u32>;

const WORKGROUP: u32 = 256u;
// Bound on the category loops; hosts cap ncat far below it.
const MIX_MAX_CATEGORIES: u32 = 65536u;
const ENTROPY_SCALE: u32 = 4095u;

@compute @workgroup_size(WORKGROUP)
fn mix(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = gid.y * nw.x * WORKGROUP + gid.x;
  let summary = M.mode >= 2u;
  if (i >= M.n || i >= arrayLength(&res)) { return; }
  // Planes: 3 for the predominance summary, 2 for the entropy one.
  let planes = select(2u, 3u, M.mode == 2u);
  if (summary && (planes - 1u) * M.n + i >= arrayLength(&res)) { return; }
  let ncat = min(M.ncat, MIX_MAX_CATEGORIES);
  let base = i * ncat;
  // u32 cannot wrap: hosts upload fewer than 2^32 points (Points.n is u32), so no pixel holds
  // more.
  var total = 0u;
  var top = 0u;
  var dom = 0u;
  for (var k = 0u; k < ncat; k++) {
    let j = base + k;
    if (j >= arrayLength(&counts)) { break; }
    total += counts[j];
    if (counts[j] > top) {
      top = counts[j];
      dom = k;
    }
  }
  if (total == 0u) {
    if (summary) {
      for (var p = 0u; p < planes; p++) { res[p * M.n + i] = 0u; }
    } else {
      res[i] = M.nan_bits;
    }
    return;
  }
  if (M.mode == 2u) {
    res[i] = total;
    res[M.n + i] = total - top;
    res[2u * M.n + i] = dom;
    return;
  }
  let n = f32(total);
  if (M.mode == 1u) {
    res[i] = bitcast<u32>(f32(top) / n);
    return;
  }
  var e = 0.0;
  if (ncat >= 2u) {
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
    e = clamp(h / log(f32(ncat)), 0.0, 1.0);
  }
  if (summary) {
    res[i] = total;
    res[M.n + i] = u32(floor(e * f32(ENTROPY_SCALE) + 0.5));
    return;
  }
  res[i] = bitcast<u32>(e);
}
