// Point aggregation kernels, compiled at runtime with NVRTC (see gpu.rs). Keep this file
// self-contained: no includes, NVRTC has no standard headers.
//
// Compiled with --fmad=false so that `v * scale + translate` rounds like the Rust core
// (two roundings, no fused multiply-add) and bins match datashader-core bit for bit.

typedef unsigned int u32;
typedef unsigned long long u64;

// Layout must match `Params` in gpu.rs.
struct Params {
    double lo_x, hi_x, sx, tx;
    double lo_y, hi_y, sy, ty;
    u32 width, height, n, has_values;
    u32 ncat, pad;
};

// Mirrors Axis::pixel: inclusive bounds, NaN fails every comparison, tiny negatives from
// rounding go to 0, and the upper bound lands on bin `n` and is folded into the last bin.
__device__ __forceinline__ bool locate(double x, double y, const Params& p, u32& cell) {
    if (!(p.lo_x <= x && x <= p.hi_x && p.lo_y <= y && y <= p.hi_y)) {
        return false;
    }
    double fx = fmax(x * p.sx + p.tx, 0.0);
    double fy = fmax(y * p.sy + p.ty, 0.0);
    u32 px = (u32)fmin(fx, (double)(p.width - 1u));
    u32 py = (u32)fmin(fy, (double)(p.height - 1u));
    cell = py * p.width + px;
    return true;
}

// Order-preserving double -> u64 map, so integer atomicMin/atomicMax order doubles.
__device__ __forceinline__ u64 key_of(double v) {
    u64 b = (u64)__double_as_longlong(v);
    return (b & 0x8000000000000000ull) ? ~b : (b | 0x8000000000000000ull);
}

__device__ __forceinline__ double value_of(u64 k) {
    u64 b = (k & 0x8000000000000000ull) ? (k & 0x7FFFFFFFFFFFFFFFull) : ~k;
    return __longlong_as_double((long long)b);
}

// Every kernel is a grid-stride loop over this launch's `p.n` points, so the trip count is
// bounded by n / (blocks * threads) + 1, and cells are bounded by locate().

template <typename T>
__device__ void count_impl(const T* xs, const T* ys, const T* vs, u32* out, Params p) {
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < p.n; i += gridDim.x * blockDim.x) {
        u32 c;
        if (!locate((double)xs[i], (double)ys[i], p, c)) continue;
        if (p.has_values && isnan((double)vs[i])) continue;
        atomicAdd(out + c, 1u);
    }
}

// Sum and mean share the accumulator: per cell a double sum, then a u32 count of non-NaN
// values in the low half of the next 8 bytes. Interleaving keeps both atomics of a point in
// one 32-byte sector, which matters once the grid no longer fits in L2.
template <typename T>
__device__ void sum_impl(const T* xs, const T* ys, const T* vs, double* acc, Params p) {
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < p.n; i += gridDim.x * blockDim.x) {
        u32 c;
        if (!locate((double)xs[i], (double)ys[i], p, c)) continue;
        double v = (double)vs[i];
        if (isnan(v)) continue;
        atomicAdd(acc + 2u * (u64)c, v);
        atomicAdd((u32*)(acc + 2u * (u64)c + 1u), 1u);
    }
}

template <typename T>
__device__ void min_impl(const T* xs, const T* ys, const T* vs, u64* keys, Params p) {
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < p.n; i += gridDim.x * blockDim.x) {
        u32 c;
        if (!locate((double)xs[i], (double)ys[i], p, c)) continue;
        double v = (double)vs[i];
        if (isnan(v)) continue;
        atomicMin(keys + c, key_of(v));
    }
}

template <typename T>
__device__ void max_impl(const T* xs, const T* ys, const T* vs, u64* keys, Params p) {
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < p.n; i += gridDim.x * blockDim.x) {
        u32 c;
        if (!locate((double)xs[i], (double)ys[i], p, c)) continue;
        double v = (double)vs[i];
        if (isnan(v)) continue;
        atomicMax(keys + c, key_of(v));
    }
}

template <typename T>
__device__ void count_cat_impl(const T* xs, const T* ys, const int* codes, u32* out, Params p) {
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < p.n; i += gridDim.x * blockDim.x) {
        u32 c;
        if (!locate((double)xs[i], (double)ys[i], p, c)) continue;
        int k = codes[i];
        // Negative codes mark missing categories.
        if (k < 0 || (u32)k >= p.ncat) continue;
        atomicAdd(out + (u64)c * p.ncat + (u32)k, 1u);
    }
}

#define INSTANTIATE(T, S)                                                                    \
    extern "C" __global__ void count_##S(const T* xs, const T* ys, const T* vs, u32* out,     \
                                         Params p) {                                         \
        count_impl<T>(xs, ys, vs, out, p);                                                   \
    }                                                                                        \
    extern "C" __global__ void sum_##S(const T* xs, const T* ys, const T* vs, double* acc,    \
                                       Params p) {                                           \
        sum_impl<T>(xs, ys, vs, acc, p);                                                     \
    }                                                                                        \
    extern "C" __global__ void min_##S(const T* xs, const T* ys, const T* vs, u64* keys,      \
                                       Params p) {                                           \
        min_impl<T>(xs, ys, vs, keys, p);                                                    \
    }                                                                                        \
    extern "C" __global__ void max_##S(const T* xs, const T* ys, const T* vs, u64* keys,      \
                                       Params p) {                                           \
        max_impl<T>(xs, ys, vs, keys, p);                                                    \
    }                                                                                        \
    extern "C" __global__ void count_cat_##S(const T* xs, const T* ys, const int* codes,      \
                                             u32* out, Params p) {                           \
        count_cat_impl<T>(xs, ys, codes, out, p);                                            \
    }

INSTANTIATE(float, f32)
INSTANTIATE(double, f64)

// ---------------------------------------------------------------- init and finish, per cell
// The cell index is 64-bit: `cells` can be close to 2^32, where a u32 `c + stride` would
// wrap around and the loop would never end.

extern "C" __global__ void fill_u64(u64* out, u64 value, u32 cells) {
    for (u64 c = blockIdx.x * blockDim.x + threadIdx.x; c < cells; c += gridDim.x * blockDim.x) {
        out[c] = value;
    }
}

// The sum (mode 0) or the mean (mode 1) of each cell, NaN where no value landed.
extern "C" __global__ void finish_sum(const double* acc, double* out, u32 cells, u32 mean) {
    for (u64 c = blockIdx.x * blockDim.x + threadIdx.x; c < cells; c += gridDim.x * blockDim.x) {
        double s = acc[2u * c];
        u32 k = *(const u32*)(acc + 2u * c + 1u);
        out[c] = k == 0u ? __longlong_as_double(0x7FF8000000000000ll) : (mean ? s / (double)k : s);
    }
}

// In place: keys become doubles, NaN where the key still holds its initial value.
extern "C" __global__ void finish_minmax(u64* keys, u64 empty, u32 cells) {
    for (u64 c = blockIdx.x * blockDim.x + threadIdx.x; c < cells; c += gridDim.x * blockDim.x) {
        u64 k = keys[c];
        double v = k == empty ? __longlong_as_double(0x7FF8000000000000ll) : value_of(k);
        keys[c] = (u64)__double_as_longlong(v);
    }
}
