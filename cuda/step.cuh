// Research prototype. NOT COMPILED OR RUN. One cooperative grid, batch=1, BF16.
#pragma once
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstddef>

namespace vox {
namespace cg = cooperative_groups;
using B = __nv_bfloat16;
constexpr int threads = 128;

// Dimensions are independent: in Voxtral heads*head_dim != residual width.
template<int L_, int D_, int H_, int G_, int R_, int F_, int V_, int W_, int P_>
struct Shape {
    static constexpr int L=L_, D=D_, H=H_, G=G_, R=R_, F=F_, V=V_, W=W_, P=P_;
    static constexpr int Q=H*R, K=G*R;
    static_assert(R % 2 == 0 && H % G == 0);
    // Counts are in elements, not bytes. Force 64-bit offsets for the 4B variant.
    static constexpr size_t head = size_t(V)*D;
    static constexpr size_t block = size_t(D)*(3 + 2*Q + 2*K + 3*F);
    static constexpr size_t weights = head + D + L*block;
    static constexpr size_t cache = size_t(L)*W*K;  // EACH of keys and values
    static constexpr size_t scratch = 2*D + (Q+2*K) + Q + 2*F;
    static constexpr size_t scores = size_t(H)*W;
};
using Tiny = Shape<2,8,4,2,4,12,37,4,128>;
using Real = Shape<26,3072,32,8,128,9216,131072,8192,131072>;
static_assert(Tiny::weights == 1696);

struct Step {
    const B *weights, *audio;        // resident model plus D projected audio values
    B *keys, *values, *scratch, *logits;
    float *scores;
    int *next;                      // device scalar, smallest ID wins ties
    int prev, pos;                  // preceding token ID and absolute input position
};

__device__ inline float fp(B x) { return __bfloat162float(x); }
__device__ inline B bf(float x) { return __float2bfloat16_rn(x); }
__device__ inline float rounded(float x) { return fp(bf(x)); }

// Each warp owns a row; called only with all 32 lanes participating.
__device__ inline float warp_dot(const B *a, const B *b, int n) {
    float sum = 0;
    for (int j = threadIdx.x % 32; j < n; j += 32)
        sum = fmaf(fp(a[j]), fp(b[j]), sum);
    for (int delta = 16; delta; delta >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, delta);
    return sum;
}

__device__ inline void project(const B *matrix, const B *x, B *y, int rows, int cols,
                               bool residual = false) {
    int warp = (blockIdx.x * threads + threadIdx.x) / 32;
    for (int r = warp; r < rows; r += gridDim.x * (threads/32)) {
        float v = warp_dot(matrix + size_t(r)*cols, x, cols);
        if (threadIdx.x % 32 == 0)
            y[r] = residual ? bf(fp(y[r]) + rounded(v)) : bf(v);
    }
}

template<bool maximum>
__device__ inline float reduce(float x, float *shared) {
    const int i = threadIdx.x;
    shared[i] = x;
    __syncthreads();
    for (int half = threads/2; half; half >>= 1) {
        if (i < half) shared[i] = maximum ? fmaxf(shared[i], shared[i+half]) : shared[i] + shared[i+half];
        __syncthreads();
    }
    float out = shared[0];
    __syncthreads();
    return out;
}

template<class S>
__device__ inline void norm(const B *x, B *y, const B *gain, const B *scale, float *shared) {
    if (blockIdx.x != 0) return;  // all other CTAs rendezvous at the caller's grid barrier
    float sum = 0;
    for (int i=threadIdx.x; i<S::D; i+=threads) sum += fp(x[i])*fp(x[i]);
    float inv = rsqrtf(reduce<false>(sum, shared)/S::D + 1e-5f);
    for (int i=threadIdx.x; i<S::D; i+=threads) {
        B h = bf(rounded(fp(x[i])*inv) * fp(gain[i]));
        y[i] = scale ? bf(fp(h)*fp(scale[i])) : h;
    }
}

template<class S>
__device__ inline void rotate_and_append(B *qkv, B *keys, B *values, int pos) {
    const int start = blockIdx.x*threads + threadIdx.x;
    const int half_dim = S::R/2;
    for (int pair=start; pair<(S::Q+S::K)/2; pair+=gridDim.x*threads) {
        int j = pair % half_dim;
        int a = pair/half_dim*S::R + j;
        int b = a + half_dim;
        float angle = float(pos) * powf(1.e6f, -2.f*j/S::R);
        float c = rounded(cosf(angle)), s = rounded(sinf(angle));
        float u = fp(qkv[a]), v = fp(qkv[b]);
        B x = bf(rounded(u*c) - rounded(v*s));
        B y = bf(rounded(v*c) + rounded(u*s));
        if (a < S::Q) {
            qkv[a] = x;
            qkv[b] = y;
        } else {
            size_t slot = size_t(pos % S::W)*S::K;
            keys[slot + a-S::Q] = x;
            keys[slot + b-S::Q] = y;
            values[slot + a-S::Q] = qkv[a+S::K];
            values[slot + b-S::Q] = qkv[b+S::K];
        }
    }
}

template<class S>
__device__ inline void attention(cg::grid_group grid, const B *q, const B *keys, const B *values,
                                 int pos, B *out, float *scores, float *shared) {
    const int n = pos < S::W ? pos+1 : S::W;
    const int first = pos+1-n;
    const int lane = threadIdx.x;
    const int i = blockIdx.x*threads + lane;
    for (int z=i/32; z<S::H*n; z+=gridDim.x*(threads/32)) {
        int h=z/n, t=z%n, g=h/(S::H/S::G);
        const B *k = keys + size_t((first+t)%S::W)*S::K + g*S::R;
        float dot = warp_dot(q+h*S::R, k, S::R);
        if (lane%32 == 0) scores[z] = rounded(rounded(dot)*rsqrtf(float(S::R)));
    }
    grid.sync();
    // Keep probabilities explicitly for easy inspection; not an optimized flash kernel.
    for (int h=blockIdx.x; h<S::H; h+=gridDim.x) {
        float *row = scores + h*n;
        float local = -CUDART_INF_F;
        for (int t=lane; t<n; t+=threads) local = fmaxf(local, row[t]);
        float peak = reduce<true>(local, shared);
        local = 0;
        for (int t=lane; t<n; t+=threads) {
            row[t] = expf(row[t]-peak);
            local += row[t];
        }
        float sum = reduce<false>(local, shared);
        for (int t=lane; t<n; t+=threads) row[t] = rounded(row[t]/sum);
    }
    grid.sync();
    for (int d=i; d<S::Q; d+=gridDim.x*threads) {
        int h = d/S::R, g = h/(S::H/S::G);
        int col = g*S::R + d%S::R;
        float acc = 0;
        for (int t=0; t<n; ++t) {
            size_t off = size_t((first+t)%S::W)*S::K + col;
            acc = fmaf(scores[h*n+t], fp(values[off]), acc);
        }
        out[d] = bf(acc);
    }
}

template<class S>
__device__ inline void greedy(const B *logits, int *next, float *top, int *ids) {
    if (blockIdx.x != 0) return;
    int i = threadIdx.x, id = S::V;
    float best = -CUDART_INF_F;
    for (int v=i; v<S::V; v+=threads) {
        if (fp(logits[v]) > best) { best = fp(logits[v]); id = v; }
    }
    top[i] = best;
    ids[i] = id;
    __syncthreads();
    for (int delta=threads/2; delta; delta >>= 1) {
        int j = i + delta;
        if (i < delta && (top[j] > top[i] || (top[j] == top[i] && ids[j] < ids[i]))) {
            top[i] = top[j];
            ids[i] = ids[j];
        }
        __syncthreads();
    }
    if (i == 0) *next = ids[0];
}

// [begin,end) = [0,L) for full; one layer per call in the layerwise control.
template<class S>
__global__ void vox_step(Step a, int begin, int end) {
    cg::grid_group grid = cg::this_grid();
    __shared__ float shared[threads];
    __shared__ int ids[threads];
    const int i = blockIdx.x*threads + threadIdx.x;
    const int stride = gridDim.x*threads;
    const B *final_gain = a.weights + S::head;
    B *x=a.scratch, *y=x+S::D, *qkv=y+S::D, *context=qkv+S::Q+2*S::K, *gu=context+S::Q;
    if (begin == 0) {
        const B *embed = a.weights + size_t(a.prev)*S::D;
        for (int j=i; j<S::D; j+=stride) x[j] = bf(fp(embed[j]) + fp(a.audio[j]));
        grid.sync();
    }
    for (int l=begin; l<end; ++l) {
        const B *pre = final_gain + S::D + l*S::block;
        const B *post = pre+S::D, *scale = post+S::D;
        const B *wqkv = scale+S::D, *wo = wqkv + (S::Q+2*S::K)*S::D;
        const B *wgu = wo + S::D*S::Q, *wd = wgu + 2*S::F*S::D;
        B *k = a.keys + size_t(l)*S::W*S::K;
        B *v = a.values + size_t(l)*S::W*S::K;
        norm<S>(x, y, pre, nullptr, shared);
        grid.sync();
        project(wqkv, y, qkv, S::Q+2*S::K, S::D);
        grid.sync();
        rotate_and_append<S>(qkv, k, v, a.pos);
        grid.sync();
        attention<S>(grid, qkv, k, v, a.pos, context, a.scores, shared);
        grid.sync();
        project(wo, context, x, S::D, S::Q, true);
        grid.sync();
        norm<S>(x, y, post, scale, shared);
        grid.sync();
        project(wgu, y, gu, 2*S::F, S::D);
        grid.sync();
        for (int j=i; j<S::F; j+=stride) {
            float g = fp(gu[j]);
            gu[j] = bf(rounded(g/(1.f+expf(-g))) * fp(gu[S::F+j]));
        }
        grid.sync();
        project(wd, gu, x, S::D, S::F, true);
        grid.sync();
    }
    if (end == S::L) {
        norm<S>(x, y, final_gain, nullptr, shared);
        grid.sync();
        project(a.weights, y, a.logits, S::V, S::D);
        grid.sync();
        greedy<S>(a.logits, a.next, shared, ids);
    }
}

// Call prepare outside timed ranges. Do not replace cooperative launch with <<<...>>>.
template<class S>
class Plan {
    int blocks = 0;
public:
    cudaError_t prepare() {
        blocks = 0;
        int device, active;
        cudaDeviceProp prop{};
        cudaError_t err = cudaGetDevice(&device);
        if (err != cudaSuccess) return err;
        err = cudaGetDeviceProperties(&prop, device);
        if (err != cudaSuccess) return err;
        if (prop.major != 12 || prop.minor != 0 || !prop.cooperativeLaunch)
            return cudaErrorNotSupported;
        err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, vox_step<S>, threads, 0);
        if (err != cudaSuccess) return err;
        if (active < 1) return cudaErrorLaunchOutOfResources;
        blocks = prop.multiProcessorCount * active;
        if (S::V <= 128 && blocks > 8) blocks = 8;
        return cudaSuccess;
    }
    cudaError_t launch(Step a, cudaStream_t stream, bool layerwise = false) const {
        if (!blocks || a.pos < 0 || a.pos >= S::P || a.prev < 0 || a.prev >= S::V)
            return cudaErrorInvalidValue;
        int interval = layerwise ? 1 : S::L;
        for (int first = 0; first < S::L; first += interval) {
            int end = first + interval;
            void *args[] = {&a, &first, &end};
            cudaError_t err = cudaLaunchCooperativeKernel(
                reinterpret_cast<const void *>(vox_step<S>), dim3(blocks), dim3(threads), args, 0, stream);
            if (err != cudaSuccess) return err;
        }
        return cudaSuccess;
    }
};
}  // namespace vox
