// Point aggregation kernels. Compiled at runtime (see gpu.rs), so keep this file self-contained.
#include <metal_stdlib>
using namespace metal;

// Layout must match `Params` in gpu.rs.
struct Params {
    float lo_x; float hi_x; float sx; float tx;
    float lo_y; float hi_y; float sy; float ty;
    uint width; uint height; uint n; uint mode;
    uint has_values; uint tw_shift; uint th_shift; uint tiles_x;
    uint ntiles; uint base; uint bucket_len; uint pad2;
};

constant uint INVALID = 0xFFFFFFFFu;

// Mirrors Point._build_extend: inclusive bounds, NaN fails every comparison, and the
// upper bound lands on bin `n` and is folded into the last bin.
// mode 0 computes x * s + t like datashader; mode 1 computes (x - lo) * s, which is exact
// at the origin when the coordinates were shifted by the range origin before upload.
inline bool locate(float x, float y, constant Params& p, thread uint& px, thread uint& py) {
    if (!(p.lo_x <= x && x <= p.hi_x && p.lo_y <= y && y <= p.hi_y)) {
        return false;
    }
    float fx, fy;
    if (p.mode == 0u) {
        fx = x * p.sx + p.tx;
        fy = y * p.sy + p.ty;
    } else {
        fx = (x - p.lo_x) * p.sx;
        fy = (y - p.lo_y) * p.sy;
    }
    // max() sends the tiny negatives from rounding to 0, like int() does for -0.3.
    px = min(uint(max(fx, 0.0f)), p.width - 1u);
    py = min(uint(max(fy, 0.0f)), p.height - 1u);
    return true;
}

// Order-preserving float -> uint map so atomic_min/max on integers order floats.
inline uint float_key(float f) {
    uint b = as_type<uint>(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// ---------------------------------------------------------------- strategy 1: global atomics

kernel void count_global(
    device const float* xs [[buffer(0)]], device const float* ys [[buffer(1)]],
    device const float* vs [[buffer(2)]], device atomic_uint* out [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]], uint nthreads [[threads_per_grid]])
{
    for (uint j = tid; j < p.n; j += nthreads) {
        uint i = p.base + j;
        uint px, py;
        if (!locate(xs[i], ys[i], p, px, py)) continue;
        if (p.has_values != 0u && isnan(vs[i])) continue;
        atomic_fetch_add_explicit(&out[py * p.width + px], 1u, memory_order_relaxed);  // px < width, py < height by locate()
    }
}

// Interleaved cell: out[2c] holds the f32 sum bits and out[2c + 1] the count of non-NaN values.
kernel void sum_global(
    device const float* xs [[buffer(0)]], device const float* ys [[buffer(1)]],
    device const float* vs [[buffer(2)]], device atomic_uint* out [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]], uint nthreads [[threads_per_grid]])
{
    for (uint j = tid; j < p.n; j += nthreads) {
        uint i = p.base + j;
        uint px, py;
        if (!locate(xs[i], ys[i], p, px, py)) continue;
        float v = vs[i];
        if (isnan(v)) continue;
        uint c = py * p.width + px;
        atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(out + 2u * c), v,
                                  memory_order_relaxed);
        atomic_fetch_add_explicit(out + 2u * c + 1u, 1u, memory_order_relaxed);
    }
}

kernel void min_global(
    device const float* xs [[buffer(0)]], device const float* ys [[buffer(1)]],
    device const float* vs [[buffer(2)]], device atomic_uint* out [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]], uint nthreads [[threads_per_grid]])
{
    for (uint j = tid; j < p.n; j += nthreads) {
        uint i = p.base + j;
        uint px, py;
        if (!locate(xs[i], ys[i], p, px, py)) continue;
        float v = vs[i];
        if (isnan(v)) continue;
        atomic_fetch_min_explicit(&out[py * p.width + px], float_key(v), memory_order_relaxed);
    }
}

kernel void max_global(
    device const float* xs [[buffer(0)]], device const float* ys [[buffer(1)]],
    device const float* vs [[buffer(2)]], device atomic_uint* out [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]], uint nthreads [[threads_per_grid]])
{
    for (uint j = tid; j < p.n; j += nthreads) {
        uint i = p.base + j;
        uint px, py;
        if (!locate(xs[i], ys[i], p, px, py)) continue;
        float v = vs[i];
        if (isnan(v)) continue;
        atomic_fetch_max_explicit(&out[py * p.width + px], float_key(v), memory_order_relaxed);
    }
}

// ------------------------------------------- strategy 2a: threadgroup-private histogram

// The whole canvas fits in threadgroup memory: each group counts into a private histogram
// and merges the non-empty cells into the global grid once.
kernel void count_private(
    device const float* xs [[buffer(0)]], device const float* ys [[buffer(1)]],
    device const float* vs [[buffer(2)]], device atomic_uint* out [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    threadgroup atomic_uint* hist [[threadgroup(0)]],
    uint lid [[thread_position_in_threadgroup]], uint gid [[threadgroup_position_in_grid]],
    uint ngroups [[threadgroups_per_grid]], uint tpg [[threads_per_threadgroup]])
{
    uint cells = p.width * p.height;
    for (uint c = lid; c < cells; c += tpg) {
        atomic_store_explicit(&hist[c], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stride = ngroups * tpg;
    for (uint j = gid * tpg + lid; j < p.n; j += stride) {
        uint i = p.base + j;
        uint px, py;
        if (!locate(xs[i], ys[i], p, px, py)) continue;
        if (p.has_values != 0u && isnan(vs[i])) continue;
        atomic_fetch_add_explicit(&hist[py * p.width + px], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = lid; c < cells; c += tpg) {
        uint v = atomic_load_explicit(&hist[c], memory_order_relaxed);
        if (v != 0u) atomic_fetch_add_explicit(&out[c], v, memory_order_relaxed);
    }
}

// ------------------------------------------- strategy 2b: bin points by tile, then one group per tile

// Tiles are 2^tw_shift x 2^th_shift cells (at most 8192, so a tile histogram fits in
// 32 KB). The tile-local index then fits in 16 bits.
inline uint tile_of(uint px, uint py, constant Params& p) {
    return (py >> p.th_shift) * p.tiles_x + (px >> p.tw_shift);
}

inline uint local_of(uint px, uint py, constant Params& p) {
    uint mx = (1u << p.tw_shift) - 1u;
    uint my = (1u << p.th_shift) - 1u;
    return ((py & my) << p.tw_shift) | (px & mx);
}

kernel void tile_count(
    device const float* xs [[buffer(0)]], device const float* ys [[buffer(1)]],
    device const float* vs [[buffer(2)]], device atomic_uint* tile_counts [[buffer(3)]],
    constant Params& p [[buffer(4)]],
    threadgroup atomic_uint* lh [[threadgroup(0)]],
    uint lid [[thread_position_in_threadgroup]], uint gid [[threadgroup_position_in_grid]],
    uint ngroups [[threadgroups_per_grid]], uint tpg [[threads_per_threadgroup]])
{
    for (uint t = lid; t < p.ntiles; t += tpg) {
        atomic_store_explicit(&lh[t], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stride = ngroups * tpg;
    for (uint j = gid * tpg + lid; j < p.n; j += stride) {
        uint i = p.base + j;
        uint px, py;
        if (!locate(xs[i], ys[i], p, px, py)) continue;
        if (p.has_values != 0u && isnan(vs[i])) continue;
        atomic_fetch_add_explicit(&lh[tile_of(px, py, p)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = lid; t < p.ntiles; t += tpg) {
        uint v = atomic_load_explicit(&lh[t], memory_order_relaxed);
        if (v != 0u) atomic_fetch_add_explicit(&tile_counts[t], v, memory_order_relaxed);
    }
}

// Exclusive scan of the tile counts into bucket offsets; also seeds the scatter cursors.
kernel void tile_scan(
    device const uint* counts [[buffer(0)]], device uint* offsets [[buffer(1)]],
    device atomic_uint* cursors [[buffer(2)]], constant Params& p [[buffer(3)]],
    threadgroup uint* partial [[threadgroup(0)]],
    uint lid [[thread_position_in_threadgroup]], uint tpg [[threads_per_threadgroup]])
{
    uint per = (p.ntiles + tpg - 1u) / tpg;
    uint begin = min(lid * per, p.ntiles);
    uint end = min(begin + per, p.ntiles);
    uint s = 0u;
    for (uint t = begin; t < end; t++) s += counts[t];
    partial[lid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        uint acc = 0u;
        for (uint j = 0u; j < tpg; j++) {
            uint v = partial[j];
            partial[j] = acc;
            acc += v;
        }
        offsets[p.ntiles] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint acc = partial[lid];
    for (uint t = begin; t < end; t++) {
        offsets[t] = acc;
        atomic_store_explicit(&cursors[t], acc, memory_order_relaxed);
        acc += counts[t];
    }
}

constant uint SCATTER_K = 8u;

// Each group ranks its chunk of points per tile in threadgroup memory, reserves one
// contiguous range per non-empty tile with a single global atomic, then writes the
// tile-local cell indices there.
kernel void tile_scatter(
    device const float* xs [[buffer(0)]], device const float* ys [[buffer(1)]],
    device const float* vs [[buffer(2)]], device atomic_uint* cursors [[buffer(3)]],
    device ushort* bucket [[buffer(4)]], constant Params& p [[buffer(5)]],
    threadgroup atomic_uint* lh [[threadgroup(0)]], threadgroup uint* lbase [[threadgroup(1)]],
    uint lid [[thread_position_in_threadgroup]], uint gid [[threadgroup_position_in_grid]],
    uint ngroups [[threadgroups_per_grid]], uint tpg [[threads_per_threadgroup]])
{
    uint chunk = tpg * SCATTER_K;
    uint nchunks = (p.n + chunk - 1u) / chunk;
    for (uint c = gid; c < nchunks; c += ngroups) {
        for (uint t = lid; t < p.ntiles; t += tpg) {
            atomic_store_explicit(&lh[t], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tile_k[SCATTER_K];
        uint rank_k[SCATTER_K];
        ushort loc_k[SCATTER_K];
        for (uint k = 0u; k < SCATTER_K; k++) {
            uint j = c * chunk + k * tpg + lid;
            uint i = p.base + j;
            tile_k[k] = INVALID;
            rank_k[k] = 0u;
            loc_k[k] = 0;
            uint px, py;
            if (j < p.n && locate(xs[i], ys[i], p, px, py) &&
                !(p.has_values != 0u && isnan(vs[i]))) {
                uint tile = tile_of(px, py, p);
                tile_k[k] = tile;
                loc_k[k] = ushort(local_of(px, py, p));
                rank_k[k] = atomic_fetch_add_explicit(&lh[tile], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = lid; t < p.ntiles; t += tpg) {
            uint cnt = atomic_load_explicit(&lh[t], memory_order_relaxed);
            lbase[t] = cnt != 0u ? atomic_fetch_add_explicit(&cursors[t], cnt, memory_order_relaxed) : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0u; k < SCATTER_K; k++) {
            if (tile_k[k] != INVALID) {
                uint dst = lbase[tile_k[k]] + rank_k[k];
                if (dst < p.bucket_len) bucket[dst] = loc_k[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Grid is (ntiles, slices): large tiles are split over slices that merge with atomics, so one
// crowded tile does not serialize on a single group.
kernel void tile_hist(
    device const ushort* bucket [[buffer(0)]], device const uint* offsets [[buffer(1)]],
    device atomic_uint* out [[buffer(2)]], constant Params& p [[buffer(3)]],
    threadgroup atomic_uint* hist [[threadgroup(0)]],
    uint2 lid2 [[thread_position_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]],
    uint2 ngroups [[threadgroups_per_grid]], uint2 tpg2 [[threads_per_threadgroup]])
{
    uint lid = lid2.x;
    uint tpg = tpg2.x;
    uint tile = gid.x;
    if (tile >= p.ntiles) return;
    uint cells = 1u << (p.tw_shift + p.th_shift);
    for (uint c = lid; c < cells; c += tpg) {
        atomic_store_explicit(&hist[c], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint begin = offsets[tile];
    uint end = offsets[tile + 1u];
    uint size = end - begin;
    uint per = (size + ngroups.y - 1u) / ngroups.y;
    uint s0 = begin + min(gid.y * per, size);
    uint s1 = min(s0 + per, end);
    for (uint i = s0 + lid; i < s1; i += tpg) {
        atomic_fetch_add_explicit(&hist[bucket[i] & (cells - 1u)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tx0 = (tile % p.tiles_x) << p.tw_shift;
    uint ty0 = (tile / p.tiles_x) << p.th_shift;
    uint mx = (1u << p.tw_shift) - 1u;
    for (uint c = lid; c < cells; c += tpg) {
        uint v = atomic_load_explicit(&hist[c], memory_order_relaxed);
        uint gx = tx0 + (c & mx);
        uint gy = ty0 + (c >> p.tw_shift);
        if (v != 0u && gx < p.width && gy < p.height) {
            atomic_fetch_add_explicit(&out[gy * p.width + gx], v, memory_order_relaxed);
        }
    }
}

// ------------------------------------------------------------------ debugging

// Per-point cell index (INVALID if dropped), for measuring pixel-assignment mismatches.
kernel void pixels(
    device const float* xs [[buffer(0)]], device const float* ys [[buffer(1)]],
    device uint* out [[buffer(3)]], constant Params& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.n) return;
    uint px, py;
    uint i = p.base + tid;
    out[tid] = locate(xs[i], ys[i], p, px, py) ? py * p.width + px : INVALID;
}
