// Live labeling: write `label` into the resident category codes of every row a mask selects
// (bit i of u32 word i / 32 is row i, as in select.wgsl). Shared by datashader-js (WebGPU) and
// datashader-wgpu (native); datashader-core's `assign_label` is the reference.
//
// One thread per mask word: it writes up to 32 codes and touches nothing else, so no atomics
// are needed and the points are never re-uploaded.

// Layout (16 bytes) must match the hosts: `LabelParams` in datashader-wgpu, `gpu_label.js`.
struct Params {
  n: u32,       // rows in this chunk
  offset: u32,  // first row of the chunk; a multiple of 32
  label: u32,   // the i32 label's bits
  _p0: u32,
};

override WORKGROUP: u32 = 256u;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read_write> codes: array<u32>;

@compute @workgroup_size(WORKGROUP)
fn assign_label(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
                @builtin(local_invocation_index) lid: u32) {
  let word = (wid.y * nw.x + wid.x) * WORKGROUP + lid;
  let first = word * 32u;
  if (first >= P.n) { return; }
  let w = P.offset / 32u + word;
  if (w >= arrayLength(&mask)) { return; }
  let count = min(P.n - first, 32u);
  // Bits past the chunk's rows are dropped, so a stray tail bit in the last word is ignored.
  var bits = mask[w];
  if (count < 32u) { bits &= (1u << count) - 1u; }
  for (var j = 0u; j < 32u && bits != 0u; j++) {
    let b = firstTrailingBit(bits);
    let g = P.offset + first + b;
    if (g < arrayLength(&codes)) { codes[g] = P.label; }
    bits &= bits - 1u;
  }
}
