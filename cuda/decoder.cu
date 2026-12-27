// Real-shape BF16 cached step, one directly launched cooperative grid.
#include "decoder.h"
#include <cooperative_groups.h>
#include <math_constants.h>
#include <cstring>

namespace vx {
namespace cg = cooperative_groups;
constexpr unsigned all = 0xffffffffu;
__device__ __forceinline__ float fp(B a) {
    return __bfloat162float(a);
}
__device__ __forceinline__ B bf(float x) {
    return __float2bfloat16_rn(x);
}
__device__ __forceinline__ float round_b(float x) {
    return fp(bf(x));
}
__device__ __forceinline__ float low(unsigned x) {
    return fp(__ushort_as_bfloat16(x & 65535u));
}
__device__ __forceinline__ float high(unsigned x) {
    return fp(__ushort_as_bfloat16(x >> 16));
}
__device__ __forceinline__ int warp() {
    return int(blockIdx.x) * Warps + int(threadIdx.x) / 32;
}
__device__ __forceinline__ int stride() {
    return int(gridDim.x) * Warps;
}
__device__ __forceinline__ int lane() {
    return threadIdx.x & 31;
}
struct Local {
    alignas(16) B tmp[F]; // affine-normalized input or rounded probabilities
    float red[T];
    int ids[T];
};
struct Layer {
    const B *pre, *post, *factor, *qkv, *out, *gu, *down;
    B *keys, *values, *x, *q, *att, *act;
    Layer() = default;
    __device__ __forceinline__ Layer(const Args &a, int l) {
        pre = a.gain + l * 3 * D;
        post = pre + D;
        factor = post + D;
        qkv = a.matrices + int64_t(l) * matrices;
        out = qkv + int64_t(Q + 2 * K) * D;
        gu = out + int64_t(D) * Q;
        down = gu + int64_t(2 * F) * D;
        keys = a.kv + int64_t(l) * 2 * W * K;
        values = keys + W * K;
        x = a.scratch;
        q = x + D;
        att = q + Q + 2 * K;
        act = att + Q;
    }
};

template <bool Max = false> __device__ __forceinline__ float wr(float x) {
#pragma unroll
    for (int n = 16; n; n >>= 1) {
        float y = __shfl_down_sync(all, x, n);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}
template <bool Max = false> __device__ __forceinline__ float block_reduce(float value, float *buf) {
    int i = threadIdx.x;
    value = wr<Max>(value);
    if (!lane())
        buf[i / 32] = value;
    __syncthreads();
    float x = lane() < Warps ? buf[lane()] : (Max ? -CUDART_INF_F : 0.f);
    x = __shfl_sync(all, wr<Max>(x), 0);
    __syncthreads();
    return x;
}

// BF16 input -> FP32 reduction -> BF16 normalized value, gain and optional
// time modulation separately rounded, exactly as the eager expression orders them.
__device__ __forceinline__ int physical(int col);
__device__ __forceinline__ int head_offset(int j) {
    return (j & ~63) | ((j & 7) << 3) | ((j & 56) >> 3);
}
template <bool Dense = true>
__device__ __forceinline__ void norm(const B *x, const B *gain, const B *scale, Local &s) {
    // Mirror the observed 512-thread, four-wide mean kernel using 256
    // workers. Fold the two virtual halves before the shared-memory tree.
    float z[12], ac = 0.f, b = 0.f;
#pragma unroll
    for (int j = 0; j < 12; j += 4) {
        uint2 t = reinterpret_cast<const uint2 *>(x)[threadIdx.x + (j / 4) * T];
        z[j] = low(t.x);
        z[j + 1] = high(t.x);
        z[j + 2] = low(t.y);
        z[j + 3] = high(t.y);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ac += z[j] * z[j] + z[j + 8] * z[j + 8];
        b += z[j + 4] * z[j + 4];
    }
    s.red[threadIdx.x] = ac + b;
    __syncthreads();
    float v[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        v[r] = s.red[lane() + 32 * r] + s.red[lane() + 32 * r + 128];
    float sum = __shfl_sync(all, wr((v[0] + v[2]) + (v[1] + v[3])), 0);
    float inv = rsqrtf(__fmul_rn(sum, 1.f / D) + 1.e-5f);
#pragma unroll
    for (int j = 0; j < 12; j += 4) {
        int off = (j / 4) * 1024 + 4 * threadIdx.x;
        uint2 g = *reinterpret_cast<const uint2 *>(gain + off);
        uint2 m = scale ? *reinterpret_cast<const uint2 *>(scale + off) : uint2{};
        float gv[4] = {low(g.x), high(g.x), low(g.y), high(g.y)};
        float mv[4] = {low(m.x), high(m.x), low(m.y), high(m.y)};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            int i = off + u;
            B a = bf(round_b(z[j + u] * inv) * gv[u]);
            s.tmp[Dense ? physical(i) : head_offset(i)] = scale ? bf(fp(a) * mv[u]) : a;
        }
    }
    __syncthreads();
}

// BF16 tensor dot products with FP32 accumulators, native SM120.
__device__ __forceinline__ void mma16(float (&v)[4], unsigned x0, unsigned x1, unsigned x2, unsigned x3,
                                      unsigned y0, unsigned y1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
        : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(y0), "r"(y1));
}
#include "packet.cuh"
__device__ __forceinline__ void embedding(Args a) {
    int token = a.control[0];
    for (int j = blockIdx.x * T + threadIdx.x; j < D; j += T * gridDim.x)
        a.scratch[j] = (token >= 0 && token < V) ? bf(fp(a.head[(token / 4) * 4 * D + (j / 64) * 256 +
                                                                (token % 4) * 64 + (head_offset(j) & 63)]) +
                                                      fp(a.audio[j]))
                                                 : bf(CUDART_NAN_F);
}

// Eight-column cache stripes keep adjacent time steps for one V tile
// together. Physical time wraps at W; RoPE never uses this slot index.
__device__ __forceinline__ int value_offset(int time, int col) {
    return ((col / 8) * W + time) * 8 + (col % 8);
}

__device__ __forceinline__ void project(Args a, Layer w, Local &s, int p) {
    constexpr int pairs = (Q + K) / 2, jobs = pairs + (K / 2);
    if (blockIdx.x * Warps >= jobs)
        return;
    norm(w.x, w.pre, nullptr, s);
    const B *angles = a.rope + int64_t(p & 131071) * R;
    int slot = (p & (W - 1)) * K;
    for (int r = warp(); r < jobs; r += stride()) {
        if (r < pairs) {
            int j = r % (R / 2), first = (r / (R / 2)) * R + j;
            const B *m = w.qkv + first * D;
            float2 out = first < Q ? packets<D, 6>(m, m + (R / 2) * D, s.tmp, first, first + R / 2)
                                   : packets<D, 16>(m, m + (R / 2) * D, s.tmp, 0, 0);
            float x = out.x, y = out.y;
            if (!lane()) {
                x = round_b(x);
                y = round_b(y);
                float c = fp(angles[j]), t = fp(angles[R / 2 + j]);
                B *dest = first < Q ? w.q + first : w.keys + slot + (first - Q);
                dest[0] = bf(round_b(x * c) - round_b(y * t));
                dest[R / 2] = bf(round_b(y * c) + round_b(x * t));
            }
        } else {
            int idx = 2 * (r - pairs);
            const B *m = w.qkv + (Q + K + idx) * D;
            float2 out = packets<D, 16>(m, m + D, s.tmp, 0, 0);
            if (!lane()) {
                w.values[value_offset(p & (W - 1), idx)] = bf(out.x);
                w.values[value_offset(p & (W - 1), idx + 1)] = bf(out.y);
            }
        }
    }
}

#include "attention.cuh"

template <int N, bool Ordinary = false>
__device__ __forceinline__ void residual(const B *m, const B *u, B *x, B *tap, Local &s) {
    // Independent ordinary kernels are faster reading this activation
    // directly. Do not make the graph inherit a cooperative-only tradeoff.
    if constexpr (!Ordinary) {
        if (int(blockIdx.x) * Warps >= (D))
            return;
        for (int j = threadIdx.x; j < N / 8; j += T)
            reinterpret_cast<uint4 *>(s.tmp)[j] = reinterpret_cast<const uint4 *>(u)[j];
        __syncthreads();
        u = s.tmp;
    }
    for (int r = warp(); r < (D); r += stride()) {
        float v = packets<N, (N == F ? 8 : 6), false, false>(m + r * N, nullptr, u, r, 0).x;
        if (!lane()) {
            B z = bf(fp(x[r]) + round_b(v));
            x[r] = z;
            if (tap)
                tap[r] = z;
        }
    }
}
template <bool Ordinary = false> __device__ __forceinline__ void feedforward(Layer w, Local &s) {
    if (blockIdx.x * Warps >= F)
        return;
    norm(w.x, w.post, w.factor, s);
    // Distribute the last partial tile rather than concentrating its rows
    // in a handful of CTAs. Row ownership changes, arithmetic does not.
    constexpr bool stripe = !Ordinary;
    int worker = stripe ? blockIdx.x + (threadIdx.x / 32) * gridDim.x : warp();
    for (int r = worker; r < F; r += stride()) {
        float2 pair = packets<D, 6, true>(w.gu + r * D, w.gu + (r + F) * D, s.tmp, 0, 0);
        float gate = pair.x, up = pair.y;
        if (!lane()) {
            float g = round_b(gate);
            w.act[physical(r)] = bf(round_b(g / (1.f + expf(-g))) * round_b(up));
        }
    }
}
__device__ __forceinline__ void vocabulary(Args a, Local &s) {
    norm<false>(a.scratch, a.gain + 3 * D * L, nullptr, s);
    // Eight interleaved scalar chains and a descending eight-lane sum,
    // matching the original vocabulary GEMV. Four output rows per warp.
    for (int r = warp(); r < V / 4; r += stride()) {
        float total = 0.f;
#pragma unroll 4
        for (int k = 0; k < D / 64; ++k) {
            uint4 m = read_once(a.head + r * (4 * D) + k * 256 + lane() * 8);
            uint4 x = reinterpret_cast<const uint4 *>(s.tmp)[k * 8 + lane() % 8];
            total = fmaf(low(m.x), low(x.x), total);
            total = fmaf(high(m.x), high(x.x), total);
            total = fmaf(low(m.y), low(x.y), total);
            total = fmaf(high(m.y), high(x.y), total);
            total = fmaf(low(m.z), low(x.z), total);
            total = fmaf(high(m.z), high(x.z), total);
            total = fmaf(low(m.w), low(x.w), total);
            total = fmaf(high(m.w), high(x.w), total);
        }
#pragma unroll
        for (int n = 4; n; n >>= 1)
            total += __shfl_down_sync(all, total, n, 8);
        if (lane() % 8 == 0)
            a.logits[4 * r + lane() / 8] = bf(total);
    }
}
__device__ __forceinline__ void select(Args a, Local &s) {
    if (blockIdx.x)
        return;
    int i = threadIdx.x, id = V;
    float m = -CUDART_INF_F;
    for (int r = i; r < V; r += T) {
        float v = fp(a.logits[r]);
        if (v > m) {
            id = r;
            m = v;
        }
    }
    s.ids[i] = id;
    s.red[i] = m;
    __syncthreads();
    for (int n = T / 2; n; n >>= 1) {
        if (i < n && (s.red[i + n] > s.red[i] || (s.red[i + n] == s.red[i] && s.ids[i + n] < s.ids[i]))) {
            s.red[i] = s.red[i + n];
            s.ids[i] = s.ids[i + n];
        }
        __syncthreads();
    }
    if (!i) {
        a.control[0] = s.ids[0];
        a.control[1] += 1;
    }
}

// All workers reach the same grid barriers. Host enforces position order;
// the device counter allows graph replay without captured-by-value positions.
// A bounded prefetch between the release and acquire halves of the SAME
// cooperative barrier. The hinted weight does not depend on producer data.
__device__ __forceinline__ void hint(const B *w, int elements) {
    constexpr int lines = HintLines;
    unsigned line = blockIdx.x * lines + threadIdx.x;
    bool issue = threadIdx.x < lines;
    if (issue && line < static_cast<unsigned>(elements / 64))
        asm volatile("prefetch.global.L2 [%0];" : : "l"(w + 64 * line));
}
__device__ __forceinline__ void publish(cg::grid_group grid, const B *w, int elements) {
    auto token = grid.barrier_arrive();
    hint(w, elements);
    grid.barrier_wait(static_cast<decltype(token) &&>(token));
}
// Diagnostic builds only: use the last 28 of 3072 tap elements for one
// global timer sample per completed phase. Never use this build for proof.
__device__ __forceinline__ void stamp(Args a, int l, int phase) {
#if VOX_PHASES
    if (!blockIdx.x && !threadIdx.x && a.capture) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
        reinterpret_cast<unsigned long long *>(a.capture + l * D + D - 28)[phase] = t;
    }
#endif
}
__global__ __launch_bounds__(T, LaunchTarget) void vox_step(Args a, int first, int count) {
    auto grid = cg::this_grid();
    __shared__ Local s;
    int p = a.control[1];
    if (first == 0) {
        embedding(a);
        grid.sync();
    }
    for (int l = first; l < first + count; ++l) {
        Layer w(a, l);
        stamp(a, l, 0);
        constexpr int span = HintLines * 64;
        // Bring in disjoint portions of the output projection over three
        // releases, hiding read latency behind the score/softmax phases.
        int n = min(int(gridDim.x) * span, D * Q / 3);
        // During medium histories give the key/value stream more L2 room.
        if (p >= LocalLimit && p < 2048)
            n = n / 2 / 64 * 64;
        project(a, w, s, p);
        publish(grid, w.out, n);
        stamp(a, l, 1);
        // The shared-score policy avoids recomputing more than four
        // rounds of odd strided rows in every output tile.
        const bool share = VOX_FILE_POLICY == 1 && (p + 1) > 4 * (T / 16) && (p + 1) % 2;
        if (p < LocalLimit && !share) {
            stamp(a, l, 2);
            context<true>(a, w, s, p);
            publish(grid, w.out + n, n);
        } else {
            scores(a, w, p);
            publish(grid, w.out + n, n);
            stamp(a, l, 2);
            context(a, w, s, p);
            publish(grid, w.out + 2 * n, n);
        }
        stamp(a, l, 3);
        residual<Q>(w.out, w.att, w.x, nullptr, s);
        publish(grid, w.gu, 2 * F * D);
        stamp(a, l, 4);
        feedforward(w, s);
        publish(grid, w.down, D * F);
        stamp(a, l, 5);
        residual<F>(w.down, w.act, w.x, a.capture && !VOX_PHASES ? a.capture + l * D : nullptr, s);
        if (l + 1 < first + count || l + 1 == L) {
            publish(grid, l + 1 < L ? w.qkv + matrices : a.head, (Q + 2 * K) * D);
        } else {
            // The same next-layer hint in the direct and captured 26-launch
            // controls. The launch boundary supplies the ordering instead.
            hint(w.qkv + matrices, (Q + 2 * K) * D);
        }
        stamp(a, l, 6);
    }
    if (first + count == L) {
        vocabulary(a, s);
        grid.sync();
        select(a, s);
    }
}

// Independent graph control: ordinary kernels with per-phase grid sizing.
// This path is intentionally not limited to one resident grid of CTAs.
template <int Phase> __global__ void node(Args a, int l) {
    __shared__ Local s;
    Layer w(a, l);
    if constexpr (Phase == 0)
        embedding(a);
    if constexpr (Phase == 1)
        project(a, w, s, a.control[1]);
    if constexpr (Phase == 2)
        scores(a, w, a.control[1]);
    if constexpr (Phase == 3)
        context(a, w, s, a.control[1]);
    if constexpr (Phase == 4)
        residual<Q, true>(w.out, w.att, w.x, nullptr, s);
    if constexpr (Phase == 5)
        feedforward<true>(w, s);
    if constexpr (Phase == 6)
        residual<F, true>(w.down, w.act, w.x, a.capture ? a.capture + l * D : nullptr, s);
    if constexpr (Phase == 7)
        vocabulary(a, s);
    if constexpr (Phase == 8)
        select(a, s);
#if VOX_FILE_POLICY >= 0
    if constexpr (Phase == 9) {
        if (a.control[1] >= 0 && a.control[1] < LocalLimit)
            context<true>(a, w, s, a.control[1]);
    }
#endif
}

Capacity inspect(int factor) {
    Capacity v{};
    check(cudaGetDevice(&v.device), "cudaGetDevice");
    check(cudaGetDeviceProperties(&v.gpu, v.device), "properties");
    if (v.gpu.major != 12 || v.gpu.minor != 0 || v.gpu.warpSize != 32 || !v.gpu.cooperativeLaunch ||
        (!std::strstr(v.gpu.name, "RTX PRO 6000 Blackwell") &&
         std::strcmp(v.gpu.name, "NVIDIA GeForce RTX 5090")))
        throw std::runtime_error("unsupported device");
    check(cudaFuncGetAttributes(&v.fn, vox_step), "attributes");
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v.active, vox_step, T, 0), "occupancy");
    if (v.fn.binaryVersion != 120 || factor < 1 || factor > v.active || v.active < 1 ||
        T > v.fn.maxThreadsPerBlock)
        throw std::runtime_error("nonresident or non-native cooperative configuration");
    v.grid = v.gpu.multiProcessorCount * factor;
    if (v.grid <= 0 || v.grid > v.gpu.multiProcessorCount * v.active)
        throw std::runtime_error("nonresident grid");
    return v;
}
void invoke(Args a, int mode, int blocks, cudaStream_t stream) {
    if (mode == 2 || (VOX_FILE_POLICY >= 0 && mode == 3)) {
        node<0><<<D / T, T, 0, stream>>>(a, 0);
        for (int l = 0; l < L; ++l) {
            node<1><<<((Q + K) / 2 + (K / 2)) / Warps, T, 0, stream>>>(a, l);
#if VOX_FILE_POLICY >= 0
            if (mode == 3)
                node<9><<<Q / (T / Groups), T, 0, stream>>>(a, l);
            else
#endif
            {
                node<2><<<blocks, T, 0, stream>>>(a, l);
                node<3><<<Q / (T / Groups), T, 0, stream>>>(a, l);
            }
            node<4><<<(D) / Warps, T, 0, stream>>>(a, l);
            node<5><<<F / Warps, T, 0, stream>>>(a, l);
            node<6><<<(D) / Warps, T, 0, stream>>>(a, l);
        }
        node<7><<<(V / 4) / Warps, T, 0, stream>>>(a, 0);
        node<8><<<1, T, 0, stream>>>(a, 0);
        check(cudaGetLastError(), "graph phase launch");
        return;
    }
    // The paired control reuses the exact same range body and cursor as full.
    static_assert(L % 2 == 0);
    int count = mode == 1 ? 1 : (mode == 4 ? 2 : L);
    for (int first = 0; first < L; first += count) {
        void *args[] = {&a, &first, &count};
        check(cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(vox_step), dim3(blocks), dim3(T),
                                          args, 0, stream),
              "vox_step");
        check(cudaGetLastError(), "cooperative range");
    }
}
} // namespace vx
