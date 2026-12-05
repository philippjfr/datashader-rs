// GPU spread, dynspread and the final present pass for datashader-js.
//
// Image pipeline (all on the device, no readback):
//   shade -> packed straight-alpha RGBA (u32, datashader's layout r | g << 8 | b << 16 | a << 24)
//         -> [spread] -> present (background compositing, premultiply, write the target texture)
// Datashader applies set_background after spread, so spread never sees the background.
//
// Spread is a gather: each output pixel composites the sources inside its stencil in the same
// order datashader's scatter kernel visits them (source pixels in row-major order), which makes
// the order-dependent 'over', 'saturate' and 'source' operators identical.
//
// The storage texture format cannot be an override: hosts replace `rgba8unorm` in the
// `out_tex` declaration with the target's format (see SPREAD_TEXTURE_DECL in the crate).

const SPREAD_MAX_PX = 16;
const SPREAD_WG = 256;

struct SpP {
  n: u32,
  width: u32,
  height: u32,
  px_fixed: u32,    // px used when dyn == 0
  how: u32,         // 0 over, 1 add, 2 saturate, 3 source
  square: u32,      // 1 for the square stencil
  max_px: u32,      // dynspread upper bound (<= SPREAD_MAX_PX)
  dyn: u32,         // 1: px comes from px_buf[0] (dynspread)
  threshold: f32,
  has_bg: u32,
  premul: u32,
  row0: u32,        // first image row of this band (bands keep each submission short)
  bg: vec4<f32>,
  rows: u32,        // rows in this band
  _p1: u32, _p2: u32, _p3: u32,
};
@group(0) @binding(0) var<uniform> SPP: SpP;
@group(0) @binding(1) var<storage, read_write> src_px: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_px: array<u32>;
// px_buf[0] = chosen px; px_buf[1 + 2*(px-1)] = non-empty count, [2 + 2*(px-1)] = has-neighbour
// count for candidate px = 1..max_px (radius 2*px, datashader's _rgb_density argument).
@group(0) @binding(3) var<storage, read_write> px_buf: array<atomic<u32>>;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba8unorm, write>;

fn alpha_of(p: u32) -> u32 { return (p >> 24u) & 255u; }

fn unpack(p: u32) -> vec4<f32> {
  return vec4<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u), f32((p >> 24u) & 255u)) / 255.0;
}

// combine_scaled: truncate each channel of r * 255 and clamp to 255.
fn pack(c: vec4<f32>) -> u32 {
  let q = vec4<u32>(min(c * 255.0, vec4<f32>(255.0)));
  return q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);
}

fn composite(s: u32, d: u32) -> u32 {
  let sc = unpack(s);
  let dc = unpack(d);
  let sa = sc.w;
  let da = dc.w;
  if (SPP.how == 3u) { return select(d, s, alpha_of(s) != 0u); }
  var a = 0.0;
  var rgb = vec3<f32>(0.0);
  if (SPP.how == 0u) {
    let factor = 1.0 - sa;
    a = sa + da * factor;
    if (a == 0.0) { return 0u; }
    rgb = (sc.xyz * sa + dc.xyz * da * factor) / a;
  } else if (SPP.how == 1u) {
    a = min(1.0, sa + da);
    if (a == 0.0) { return 0u; }
    rgb = (sc.xyz * sa + dc.xyz * da) / a;
  } else {
    a = min(1.0, sa + da);
    if (a == 0.0) { return 0u; }
    let factor = min(sa, 1.0 - da);
    rgb = (sc.xyz * factor + dc.xyz * da) / a;
  }
  return pack(vec4<f32>(rgb, a));
}

// Datashader's _circle_mask(r): sqrt(dx^2 + dy^2) <= r + 0.5, compared in squared form.
fn in_stencil(dx: i32, dy: i32, px: i32) -> bool {
  if (SPP.square == 1u) { return true; }
  let lim = f32(px) + 0.5;
  return f32(dx * dx + dy * dy) <= lim * lim;
}

fn cell_index(gid: vec3<u32>, nw: vec3<u32>) -> u32 {
  return gid.y * nw.x * SPREAD_WG + gid.x;
}

// Gather spread: output (X, Y) composites the sources (y, x) with |dy|, |dx| <= px in row-major
// source order, skipping transparent sources and starting from 0 (transparent), as the scatter
// kernel does against a zero-initialised buffer. The loops walk dy then dx ascending, which is
// that source order.

@compute @workgroup_size(16, 16)
fn spread(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= SPP.width || gid.y >= SPP.rows) { return; }
  let row = SPP.row0 + gid.y;
  if (row >= SPP.height) { return; }
  let i = row * SPP.width + gid.x;
  if (i >= SPP.n || i >= arrayLength(&dst_px) || i >= arrayLength(&src_px)) { return; }
  var px = i32(SPP.px_fixed);
  if (SPP.dyn == 1u) { px = i32(atomicLoad(&px_buf[0])); }
  px = min(px, SPREAD_MAX_PX);
  let X = i32(gid.x);
  let Y = i32(row);
  let W = i32(SPP.width);
  let H = i32(SPP.height);
  var acc = 0u;
  if (px <= 0) {
    dst_px[i] = src_px[i];
    return;
  }
  // Bounded: at most (2 * SPREAD_MAX_PX + 1)^2 iterations.
  for (var dy = -SPREAD_MAX_PX; dy <= SPREAD_MAX_PX; dy = dy + 1) {
    if (dy < -px || dy > px) { continue; }
    let y = Y + dy;
    if (y < 0 || y >= H) { continue; }
    for (var dx = -SPREAD_MAX_PX; dx <= SPREAD_MAX_PX; dx = dx + 1) {
      if (dx < -px || dx > px) { continue; }
      let x = X + dx;
      if (x < 0 || x >= W) { continue; }
      // The source at (y, x) writes to (Y, X) through mask[Y - y + px, X - x + px], which is
      // symmetric, so the stencil test uses the offset.
      if (!in_stencil(dx, dy, px)) { continue; }
      let s = src_px[u32(y * W + x)];
      if (alpha_of(s) == 0u) { continue; }
      acc = select(composite(s, acc), s, acc == 0u);
    }
  }
  dst_px[i] = acc;
}

// Density pass for dynspread, image form (_rgb_density(arr, px * 2)): for each candidate px,
// a non-empty pixel counts, and it has a neighbour when another non-empty pixel lies in the
// square of half-width 2 * px around it. One thread per pixel, loops bounded by 2 * max_px.

@compute @workgroup_size(16, 16)
fn density(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= SPP.width || gid.y >= SPP.rows) { return; }
  let row = SPP.row0 + gid.y;
  if (row >= SPP.height) { return; }
  let i = row * SPP.width + gid.x;
  if (i >= SPP.n || i >= arrayLength(&src_px)) { return; }
  if (alpha_of(src_px[i]) == 0u) { return; }
  let X = i32(gid.x);
  let Y = i32(row);
  let W = i32(SPP.width);
  let H = i32(SPP.height);
  let maxp = i32(min(SPP.max_px, SPREAD_MAX_PX));
  for (var px = 1; px <= SPREAD_MAX_PX; px = px + 1) {
    if (px > maxp) { break; }
    atomicAdd(&px_buf[u32(1 + 2 * (px - 1))], 1u);
    let r = 2 * px;
    var neighbors = 0u;
    // Bounded by (4 * SPREAD_MAX_PX + 1)^2; stops at the second hit like the reference.
    for (var y = max(0, Y - r); y < min(Y + r + 1, H); y = y + 1) {
      for (var x = max(0, X - r); x < min(X + r + 1, W); x = x + 1) {
        if (alpha_of(src_px[u32(y * W + x)]) != 0u) {
          neighbors = neighbors + 1u;
          if (neighbors > 1u) { break; }
        }
      }
      if (neighbors > 1u) { break; }
    }
    if (neighbors > 1u) { atomicAdd(&px_buf[u32(2 + 2 * (px - 1))], 1u); }
  }
}

// Selection: datashader's loop. density = has_neighbors / cnt (inf when cnt == 0); the first px
// with density > threshold stops the search and px - 1 is used; otherwise max_px.

@compute @workgroup_size(1)
fn choose_px() {
  var chosen = 0u;
  let maxp = min(SPP.max_px, SPREAD_MAX_PX);
  for (var px = 1u; px <= SPREAD_MAX_PX; px = px + 1u) {
    if (px > maxp) { break; }
    chosen = px;
    let cnt = atomicLoad(&px_buf[1u + 2u * (px - 1u)]);
    let nb = atomicLoad(&px_buf[2u + 2u * (px - 1u)]);
    // Empty image: density is infinity, which exceeds every threshold.
    var exceeds = true;
    if (cnt > 0u) { exceeds = f32(nb) / f32(cnt) > SPP.threshold; }
    if (exceeds) {
      chosen = px - 1u;
      break;
    }
  }
  atomicStore(&px_buf[0], chosen);
}

// Present: composite over the background (tf.set_background, 'over' onto an opaque colour),
// premultiply for the swapchain when asked, and write the target texture. Row 0 of the packed
// image is y_min, drawn at the bottom of the texture.

@compute @workgroup_size(16, 16)
fn present(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= SPP.width || gid.y >= SPP.height) { return; }
  let src_row = SPP.height - 1u - gid.y;
  let i = src_row * SPP.width + gid.x;
  if (i >= SPP.n || i >= arrayLength(&src_px)) { return; }
  let c = unpack(src_px[i]);
  var rgb = c.xyz;
  var a = c.w;
  if (SPP.has_bg == 1u) {
    // set_background composites the image over the background; an empty pixel becomes the
    // background itself, and the result is opaque.
    rgb = rgb * a + SPP.bg.xyz * (1.0 - a);
    a = 1.0;
  } else if (SPP.premul == 1u) {
    rgb = rgb * a;
  }
  textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(rgb, a));
}
