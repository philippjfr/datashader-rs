// Compare the bits of absolute f64 values to host-computed f64 edges. Rounding
// either to f32 moves rows on an edge, especially on narrow zooms.
@group(0) @binding(0) var<storage, read> x: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> codes: array<u32>;
@group(0) @binding(2) var<storage, read> edges: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> counts: array<atomic<u32>>;

fn key(v: vec2<u32>) -> vec2<u32> {
  if (v.x == 0u && v.y == 0x80000000u) { return vec2<u32>(0u, 0x80000000u); }
  if (v.y >= 0x80000000u) { return ~v; }
  return vec2<u32>(v.x, v.y | 0x80000000u);
}

fn less(a: vec2<u32>, b: vec2<u32>) -> bool {
  return a.y < b.y || (a.y == b.y && a.x < b.x);
}

const WORKGROUP: u32 = 256u;

@compute @workgroup_size(WORKGROUP)
fn rebin(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = gid.x + gid.y * nw.x * WORKGROUP;
  if (i >= arrayLength(&x) || arrayLength(&edges) < 2u) { return; }
  let bins = arrayLength(&edges) - 1u;
  let v = key(x[i]);
  if (less(v, key(edges[0])) || less(key(edges[bins]), v)) { return; }
  let ncat = arrayLength(&counts) / bins;
  var c = 0u;
  if (ncat > 1u) {
    if (i >= arrayLength(&codes)) { return; }
    c = codes[i];
    if (c >= ncat) { return; }
  }
  var a = 0u;
  var b = bins;
  for (var k = 0u; k < 24u && b - a > 1u; k++) {
    let mid = (a + b) / 2u;
    if (less(v, key(edges[mid]))) { b = mid; } else { a = mid; }
  }
  let cell = a * ncat + c;
  if (cell < arrayLength(&counts)) { atomicAdd(&counts[cell], 1u); }
}
