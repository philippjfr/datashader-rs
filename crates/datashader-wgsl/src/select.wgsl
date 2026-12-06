// Spatial selection kernels: the rows of resident points inside a box, a circle or a polygon,
// written into a bitmask (bit i of u32 word i / 32 is row i, the layout of datashader-core's
// Selection). Shared by datashader-js (WebGPU) and datashader-wgpu (native).
//
// Points are the f32 offsets from the origin of aggregate.wgsl, with their f32 residuals when
// the host has them. Query coordinates are split the same way (hi + lo, relative to the
// origin), so each comparison is (point hi - query hi) + (point lo - query lo): exact enough to
// agree with datashader-core's f64 tests except for points within f32 rounding of the boundary.
//
// One thread per row. A workgroup collects its 256 bits in workgroup memory and ORs each
// non-zero word into the mask once, so a dense selection costs 8 global atomics per workgroup
// and an empty one none. Hosts clear the mask first, or keep it to add to a selection.

// Layout (64 bytes) must match the hosts: `SelectParams` in datashader-wgpu, `gpu_select.js`.
struct Params {
  n: u32,       // rows in this chunk
  offset: u32,  // first row of the chunk; a multiple of 32
  flags: u32,
  nedges: u32,
  // box: (x0, y0, x1, y1); circle: (cx, cy, unused, r * r). Relative to the origin.
  a: vec4<f32>,
  // f32 residuals of `a`: the f64 value is a + a_lo.
  a_lo: vec4<f32>,
  // Polygon strips: strip of y is floor((y - sy0) * sscale), clamped to 0..nstrips - 1.
  nstrips: u32, sy0: f32, sscale: f32,
  zero: u32,    // always 0, see opaque()
};

// Read the point residuals in `lo`.
const PRECISE: u32 = 2u;
// Most polygon edges a query may have; also bounds the per-point loop.
const MAX_EDGES: u32 = 65536u;
override WORKGROUP: u32 = 256u;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read> ys: array<f32>;
// (x, y) residuals per point; a placeholder unless PRECISE.
@group(0) @binding(3) var<storage, read> lo: array<vec2<f32>>;
// Polygon edges, two vec4 each: (ax, ay, by, bx - ax) and (ax_lo, ay_lo, by_lo, by - ay), with
// ay <= by. A placeholder for box and circle.
@group(0) @binding(4) var<storage, read> edges: array<vec4<f32>>;
// nstrips + 1 offsets into the edge ids that follow them: strip s lists the edges whose y range
// (plus a margin) overlaps it. A placeholder for box and circle.
@group(0) @binding(5) var<storage, read> strips: array<u32>;
@group(0) @binding(6) var<storage, read_write> mask: array<atomic<u32>>;

var<workgroup> bits: array<atomic<u32>, 8>;

fn is_nan(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}

struct Point {
  ok: bool,
  p: vec2<f32>,
  r: vec2<f32>,
};

// Row g's offset and residual; not ok for rows past the chunk or the buffers and NaN points.
fn load(g: u32, i: u32) -> Point {
  var pt: Point;
  if (i >= P.n || g >= arrayLength(&xs) || g >= arrayLength(&ys)) { return pt; }
  pt.p = vec2<f32>(xs[g], ys[g]);
  if (is_nan(pt.p.x) || is_nan(pt.p.y)) { return pt; }
  if ((P.flags & PRECISE) != 0u && g < arrayLength(&lo)) {
    pt.r = lo[g];
  }
  pt.ok = true;
  return pt;
}

// `v`, hidden from the optimizer. Metal compiles with fast math, which may rewrite
// (p - q) + (r - q_lo) as (p + r) - (q + q_lo) and so drop the residuals: points up to an f32
// ulp of the offsets away from the boundary then land on the wrong side. XOR with a uniform the
// compiler cannot know is zero keeps each difference as computed.
fn opaque(v: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(v) ^ P.zero);
}

// Point minus query coordinate (hi, lo), to about 48 bits.
fn diff(p: f32, r: f32, q: f32, q_lo: f32) -> f32 {
  return opaque(p - q) + opaque(r - q_lo);
}

fn in_box(pt: Point) -> bool {
  return diff(pt.p.x, pt.r.x, P.a.x, P.a_lo.x) >= 0.0 && diff(pt.p.x, pt.r.x, P.a.z, P.a_lo.z) <= 0.0
      && diff(pt.p.y, pt.r.y, P.a.y, P.a_lo.y) >= 0.0 && diff(pt.p.y, pt.r.y, P.a.w, P.a_lo.w) <= 0.0;
}

fn in_circle(pt: Point) -> bool {
  let dx = diff(pt.p.x, pt.r.x, P.a.x, P.a_lo.x);
  let dy = diff(pt.p.y, pt.r.y, P.a.y, P.a_lo.y);
  return dx * dx + dy * dy <= P.a.w;
}

// Even-odd rule with datashader-core's half-open crossing test: the ray towards +x crosses
// upward edge (a, b) when ay <= y < by and the point is left of it.
fn in_polygon(pt: Point) -> bool {
  if (P.nstrips == 0u) { return false; }
  let s = min(u32(max(floor((pt.p.y - P.sy0) * P.sscale), 0.0)), P.nstrips - 1u);
  if (s + 1u >= arrayLength(&strips)) { return false; }
  let ne = min(min(P.nedges, MAX_EDGES), arrayLength(&edges) / 2u);
  let end = min(strips[s + 1u], arrayLength(&strips));
  let start = min(strips[s], end);
  var inside = false;
  for (var k = start; k < end && k - start < MAX_EDGES; k++) {
    let e = strips[k];
    if (e >= ne) { continue; }
    let h = edges[2u * e];
    let l = edges[2u * e + 1u];
    let ty = diff(pt.p.y, pt.r.y, h.y, l.y);
    let tb = diff(pt.p.y, pt.r.y, h.z, l.z);
    if (ty >= 0.0 && tb < 0.0) {
      let tx = diff(pt.p.x, pt.r.x, h.x, l.x);
      if (h.w * ty - tx * l.w > 0.0) { inside = !inside; }
    }
  }
  return inside;
}

// Collects the workgroup's bits and ORs them into the mask. Called in uniform control flow.
fn flush(sel: bool, lid: u32, first: u32) {
  if (sel) {
    atomicOr(&bits[lid / 32u], 1u << (lid % 32u));
  }
  workgroupBarrier();
  if (lid < WORKGROUP / 32u) {
    let w = atomicLoad(&bits[lid]);
    let word = first / 32u + lid;
    if (w != 0u && word < arrayLength(&mask)) {
      atomicOr(&mask[word], w);
    }
  }
}

// Workgroups may be dispatched in 2D to stay under the per-dimension limit.
fn first_row(wid: vec3<u32>, nw: vec3<u32>) -> u32 {
  return (wid.y * nw.x + wid.x) * WORKGROUP;
}

@compute @workgroup_size(WORKGROUP)
fn select_box(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
              @builtin(local_invocation_index) lid: u32) {
  let i0 = first_row(wid, nw);
  let pt = load(P.offset + i0 + lid, i0 + lid);
  flush(pt.ok && in_box(pt), lid, P.offset + i0);
}

@compute @workgroup_size(WORKGROUP)
fn select_radius(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
                 @builtin(local_invocation_index) lid: u32) {
  let i0 = first_row(wid, nw);
  let pt = load(P.offset + i0 + lid, i0 + lid);
  flush(pt.ok && in_circle(pt), lid, P.offset + i0);
}

@compute @workgroup_size(WORKGROUP)
fn select_polygon(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
                  @builtin(local_invocation_index) lid: u32) {
  let i0 = first_row(wid, nw);
  let pt = load(P.offset + i0 + lid, i0 + lid);
  flush(pt.ok && in_polygon(pt), lid, P.offset + i0);
}
