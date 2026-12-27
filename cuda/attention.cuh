#pragma once
// Included inside vx. See docs/native.md for the source of the length rules.
// At short lengths cuBLAS chooses a BF16-input GEMV rather than MMA.
// Share one key row across four query heads. Each subwarp computes one
// chronological score, never allowing padded positions into the softmax.
template <int Width, bool Strided = false>
__device__ __forceinline__ void score_gemv(Args a, Layer w, int length, int first) {
    constexpr int subwarps = 32 / Width;
    static_assert(G % subwarps == 0 && R % Width == 0);
    int l = lane() % Width;
    for (int i = warp() * subwarps + lane() / Width; i < G * length; i += stride() * subwarps) {
        int g = i % G, t = i / G, phys = (first + t) & (W - 1);
        const B *k = w.keys + phys * K + g * R;
        if constexpr (Strided && Width == 8) {
            constexpr int batch = 4;
#pragma unroll 1
            for (int base = 4 * g; base < 4 * g + 4; base += batch) {
                float v[batch] = {};
#pragma unroll 4
                for (int u = 0; u < R / Width; ++u) {
                    int j = l + Width * u;
                    float key = fp(k[j]);
#pragma unroll
                    for (int q = 0; q < batch; ++q)
                        v[q] = fmaf(key, fp(w.q[(base + q) * R + j]), v[q]);
                }
#pragma unroll
                for (int q = 0; q < batch; ++q) {
#pragma unroll
                    for (int d = Width / 2; d; d >>= 1)
                        v[q] += __shfl_down_sync(all, v[q], d, Width);
                    if (l == 0)
                        a.scores[(base + q) * W + t] = bf(round_b(v[q]) * 0.08838834764831844f);
                }
            }
            continue;
        }
#pragma unroll 1
        for (int h = g * 4; h < g * 4 + 4; ++h) {
            const B *q = w.q + h * R;
            float v = 0.f;
            if constexpr (!Strided) {
#pragma unroll
                for (int r = 0; r < R / Width; r += 8) {
                    int idx = l * (R / Width) + r;
                    uint4 m = *reinterpret_cast<const uint4 *>(k + idx);
                    uint4 x = *reinterpret_cast<const uint4 *>(q + idx);
                    v = fmaf(low(m.x), low(x.x), v);
                    v = fmaf(high(m.x), high(x.x), v);
                    v = fmaf(low(m.y), low(x.y), v);
                    v = fmaf(high(m.y), high(x.y), v);
                    v = fmaf(low(m.z), low(x.z), v);
                    v = fmaf(high(m.z), high(x.z), v);
                    v = fmaf(low(m.w), low(x.w), v);
                    v = fmaf(high(m.w), high(x.w), v);
                }
            } else {
#pragma unroll 8
                for (int u = 0; u < R / Width; ++u) {
                    int j = Strided ? l + Width * u : l * (R / Width) + u;
                    v = fmaf(fp(k[j]), fp(q[j]), v);
                }
            }
            if constexpr (Strided && Width == 16) {
                float t = 0;
#pragma unroll
                for (int j = 0; j < Width; ++j)
                    t += __shfl_sync(all, v, j, Width);
                v = t;
            } else {
#pragma unroll
                for (int j = Width / 2; j; j >>= 1)
                    v += __shfl_down_sync(all, v, j, Width);
            }
            if (l == 0)
                a.scores[h * W + t] = bf(round_b(v) * 0.08838834764831844f);
        }
    }
}

// Each K packet feeds four query heads. Ring slots are physical, RoPE positions
// are absolute. Buffer rows always run in chronological order even at wrap.
__device__ __forceinline__ void scores(Args a, Layer w, int p) {
    constexpr float scale = 0.08838834764831844f;
    int length = min(p + 1, W), first = p + 1 - length;
    // Normalized rules from the synthetic, length-only trace of the pinned
    // PRO 6000 library. They describe reduction order, not model behavior.
    bool aligned = length % 8 == 0;
    if (length <= 44 && !(length <= 16 && aligned))
        return score_gemv<16>(a, w, length, first);
    if ((length > 44 && length <= 565 && length % 2) || (length >= 212 && length < 338 && !aligned))
        return score_gemv<16, true>(a, w, length, first);
    if (length >= 176 && length <= 272 && aligned)
        return score_gemv<4>(a, w, length, first);
    if (length % 2)
        return score_gemv<8, true>(a, w, length, first);
    if (length < (aligned ? 1256 : 3682))
        return score_gemv<8>(a, w, length, first);
    // A = sixteen chronological keys; B = four sibling heads, repeated.
    // Match the teacher's BF16 MMA inner product; never read padded keys.
    int group = lane() / 4, col = (lane() % 4) * 2;
    for (int i = warp(); i < G * ((length + 15) / 16); i += stride()) {
        int g = i % G, t = i / G * 16 + group;
        int k0 = ((first + min(t, length - 1)) & (W - 1)) * K + g * R;
        int k1 = ((first + min(t + 8, length - 1)) & (W - 1)) * K + g * R;
        int q = (4 * g + (group & 3)) * R;
        float v[4] = {};
#pragma unroll 4
        for (int j = 0; j < R; j += 16) {
            const unsigned *a0 = reinterpret_cast<const unsigned *>(w.keys + k0 + j + col);
            const unsigned *a1 = reinterpret_cast<const unsigned *>(w.keys + k1 + j + col);
            const unsigned *b = reinterpret_cast<const unsigned *>(w.q + q + j + col);
            mma16(v, a0[0], a1[0], a0[4], a1[4], b[0], b[4]);
        }
        if (col < 4) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int u = t + (j / 2) * 8, h = 4 * g + col + j % 2;
                if (u < length)
                    a.scores[h * W + u] = bf(round_b(v[j]) * scale);
            }
        }
    }
    return;
}

#if VOX_FILE_POLICY >= 2
// The odd-width reference reduction is a serial sum of 16 partials. Instead
// of broadcasting all 16 floats back to all 16 lanes, transpose in unused
// space beyond the live BF16 scores, with one column of bank padding. Then
// one lane per key reads its 16 terms in order, without a grid barrier.
__device__ __forceinline__ void transposed_scores(Layer w, int h, int length, Local &s) {
    constexpr int fan = 16, pitch = fan + 1;
    static_assert(LocalLimit + LocalLimit * pitch * 2 <= F && LocalLimit <= T);
    auto *partials = reinterpret_cast<float *>(s.tmp + LocalLimit);
    int i = threadIdx.x, l = i % fan;
    const B *q = w.q + h * R;
    float qx[R / fan];
#pragma unroll
    for (int j = 0; j < R / fan; ++j)
        qx[j] = fp(q[l + fan * j]);
    for (int t = i / fan; t < length; t += T / fan) {
        const B *k = w.keys + t * K + (h / 4) * R;
        float v = 0;
#pragma unroll
        for (int j = 0; j < R / fan; ++j)
            v = fmaf(fp(k[l + fan * j]), qx[j], v);
        partials[t * pitch + l] = v;
    }
    __syncthreads();
    if (i < length) {
        float v = 0;
#pragma unroll
        for (int l = 0; l < fan; ++l)
            v += partials[i * pitch + l];
        s.tmp[i] = bf(round_b(v) * 0.08838834764831844f);
    }
}
#endif

// A short context fits a tile. Recompute its small QK row per output tile
// in shared storage instead of writing a score array and waiting for every
// CTA. All lanes execute every shuffle, even in the last partial group.
template <int Width, bool Strided = false>
__device__ __forceinline__ void local_scores(Layer w, int h, int length, Local &s) {
#if VOX_FILE_POLICY >= 2
    if constexpr (Strided) {
        static_assert(Width == 16);
        transposed_scores(w, h, length, s);
        return;
    }
#endif
    constexpr int count = 32 / Width;
    int sub = lane() / Width, l = lane() % Width;
    for (int lo = (threadIdx.x / 32) * count; lo < length; lo += T / Width) {
        int t = min(lo + sub, length - 1);
        const B *k = w.keys + t * K + (h / 4) * R;
        const B *q = w.q + h * R;
        float v = 0.f;
#if VOX_FILE_POLICY == 3
#pragma unroll
        for (int u = 0; u < R / Width; u += 8) {
            int j = l * (R / Width) + u;
            uint4 m = *reinterpret_cast<const uint4 *>(k + j);
            uint4 x = *reinterpret_cast<const uint4 *>(q + j);
            v = fmaf(low(m.x), low(x.x), v);
            v = fmaf(high(m.x), high(x.x), v);
            v = fmaf(low(m.y), low(x.y), v);
            v = fmaf(high(m.y), high(x.y), v);
            v = fmaf(low(m.z), low(x.z), v);
            v = fmaf(high(m.z), high(x.z), v);
            v = fmaf(low(m.w), low(x.w), v);
            v = fmaf(high(m.w), high(x.w), v);
        }
#else
#pragma unroll 8
        for (int u = 0; u < R / Width; ++u) {
            int j = Strided ? l + Width * u : l * (R / Width) + u;
            v = fmaf(fp(k[j]), fp(q[j]), v);
        }
#endif
        if constexpr (Strided) {
            float tmp = 0;
#pragma unroll
            for (int j = 0; j < Width; ++j)
                tmp += __shfl_sync(all, v, j, Width);
            v = tmp;
        } else {
#pragma unroll
            for (int j = Width / 2; j; j >>= 1)
                v += __shfl_down_sync(all, v, j, Width);
        }
        if (!l && lo + sub < length)
            s.tmp[t] = bf(round_b(v) * 0.08838834764831844f);
    }
}
// A zero result denotes the common 32 groups x 4 elements scheme. For
// other shapes return {logical reduction workers, elements per worker packet}.
__device__ __forceinline__ int2 value_schedule(int n) {
    if (n <= 8 || (n <= 40 && n >= 32 && n % 8 == 0))
        return make_int2(2, (n + 1) / 2);
    if (n <= 16)
        return make_int2(4, 1);
    if (n % 8 == 0) {
        if (n >= 1464 && n < 2656)
            return make_int2(16, 64);
    } else if (n % 2) {
        if (n >= 5721)
            return make_int2(16, 1);
        if (n >= 1457 && n < 2337)
            return make_int2(16, 64);
        if (n >= 329 && n < 921)
            return make_int2(8, min(64, (n + 7) / 8));
    } else {
        if (n >= 674)
            return make_int2(16, min(64, (n + 15) / 16));
        if (n >= 514)
            return make_int2(32, 1);
        if (n >= 226)
            return make_int2(8, 1);
        if (n >= 122 && n <= 142)
            return make_int2(4, (n + 3) / 4);
    }
    return make_int2(0, 0);
}
__device__ __forceinline__ float get_v(const Layer &w, int u, int col, int first) {
    return fp(w.values[value_offset((first + u) & (W - 1), col)]);
}
template <bool Internal = false> __device__ __forceinline__ void context(Args a, Layer w, Local &s, int p) {
    const int length = min(p + 1, W), first = p + 1 - length;
    constexpr int groups = Groups, cols = T / groups;
    static_assert(groups == 32 && cols == 8);
    int i = threadIdx.x, group = i / cols;
    for (int tile = blockIdx.x; tile < Q / cols; tile += gridDim.x) {
        int d = tile * cols + i % cols;
        int h = d / R, col = (h / 4) * R + d % R;
        const B *row = a.scores + h * W;
        if constexpr (Internal) {
            if (length <= 44 && !(length <= 16 && length % 8 == 0))
                local_scores<16>(w, h, length, s);
            else if (length > 44 && length % 2)
                local_scores<16, true>(w, h, length, s);
            else
                local_scores<8>(w, h, length, s);
            __syncthreads();
            row = s.tmp;
        }
        // PyTorch's <=2048-element warp softmax: one ordered sum per
        // lane and descending butterfly offsets. Divide the exponential
        // directly, without first rounding a reciprocal.
        if (!Internal && length > 128 && length <= 2048) {
            // All warps share the exponential work. Retain the reference's
            // 32 serial chains followed by a descending butterfly sum.
            float peak = -CUDART_INF_F;
            for (int t = i; t < length; t += T)
                peak = fmaxf(peak, fp(row[t]));
            peak = block_reduce<true>(peak, s.red);
            float *ex = reinterpret_cast<float *>(s.tmp + 2048);
            for (int t = i; t < length; t += T)
                ex[t] = expf(fp(row[t]) - peak);
            __syncthreads();
            float den = 0;
            if (i < 32) {
#pragma unroll 8
                for (int t = lane(); t < length; t += 32)
                    den += ex[t];
#pragma unroll
                for (int k = 16; k; k >>= 1)
                    den += __shfl_xor_sync(all, den, k);
                if (!i)
                    s.red[0] = den;
            }
            __syncthreads();
            den = s.red[0];
            for (int t = i; t < length; t += T)
                s.tmp[t] = bf(__fdiv_rn(ex[t], den));
        } else if (Internal || length <= 2048) {
            if (i < 32) {
                float peak = -CUDART_INF_F;
                for (int t = i; t < length; t += 32)
                    peak = fmaxf(peak, fp(row[t]));
#pragma unroll
                for (int d = 16; d; d >>= 1)
                    peak = fmaxf(peak, __shfl_xor_sync(all, peak, d));
                float den = 0;
                for (int t = i; t < length; t += 32)
                    den += expf(fp(row[t]) - peak);
#pragma unroll
                for (int d = 16; d; d >>= 1)
                    den += __shfl_xor_sync(all, den, d);
                for (int t = i; t < length; t += 32)
                    s.tmp[t] = bf(__fdiv_rn(expf(fp(row[t]) - peak), den));
            }
        } else {
            float peak = -CUDART_INF_F;
            for (int t = i; t < length; t += T)
                peak = fmaxf(peak, fp(row[t]));
            peak = block_reduce<true>(peak, s.red);
// Four virtual workers per thread reproduce the 1024-thread eager
// sum, then the 32 warp leaders reduce in a second 32-wide tree.
#pragma unroll 1
            for (int u = 0; u < 1024; u += T) {
                float local = 0;
                for (int t = i + u; t < length; t += 1024)
                    local += expf(fp(row[t]) - peak);
                local = wr(local);
                if (!lane())
                    s.red[(i + u) / 32] = local;
            }
            __syncthreads();
            float den = __shfl_sync(all, wr(s.red[lane()]), 0);
            for (int t = i; t < length; t += T)
                s.tmp[t] = bf(__fdiv_rn(expf(fp(row[t]) - peak), den));
        }
        __syncthreads();
        float acc = 0;
        // One FFMA chain per logical group. Empty groups contribute zero.
        int2 scheme = value_schedule(length);
        if (scheme.x) {
            if (group < scheme.x) {
                if (scheme.y == 1) {
#pragma unroll 4
                    for (int t = group; t < length; t += scheme.x)
                        acc = fmaf(fp(s.tmp[t]), get_v(w, t, col, first), acc);
                } else {
                    for (int t = group * scheme.y; t < length; t += scheme.x * scheme.y) {
#pragma unroll 8
                        for (int u = t; u < min(t + scheme.y, length); ++u)
                            acc = fmaf(fp(s.tmp[u]), get_v(w, u, col, first), acc);
                    }
                }
            }
        } else {
            // Every group handles consecutive four-row packets rather
            // than four strided chains. Each lane owns one serial sum.
            int t = group * 4;
            constexpr int pipe = 4;
#pragma unroll pipe
            for (; t + 3 < length; t += 4 * groups) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int u = t + j;
                    acc = fmaf(fp(s.tmp[u]), get_v(w, u, col, first), acc);
                }
            }
            for (; t < length; t += 4 * groups) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int u = t + j;
                    if (u < length)
                        acc = fmaf(fp(s.tmp[u]), get_v(w, u, col, first), acc);
                }
            }
        }
        s.red[i] = acc;
        __syncthreads();
        for (int delta = T / 2; delta >= cols; delta /= 2) {
            if (i < delta)
                s.red[i] += s.red[i + delta];
            __syncthreads();
        }
        if (!group)
            w.att[physical(d)] = bf(s.red[i]);
        __syncthreads();
    }
}
