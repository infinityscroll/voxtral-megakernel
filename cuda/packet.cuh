#pragma once
// Included inside vx after the native BF16 helpers. Each aligned 128-bit
// packet holds both halves of two consecutive k16 MMA instructions. Two
// adjacent k64 tiles interleave their packets to avoid shared bank conflicts.
__device__ __forceinline__ int physical(int col) {
    return (col & ~127) | ((col & 32) << 1) | ((col & 64) >> 1) | ((col & 6) << 2) | ((col & 24) >> 2) |
           (col & 1);
}

__device__ __forceinline__ uint4 read_once(const B *ptr) {
    uint4 p;
    asm("ld.global.L1::no_allocate.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(p.x), "=r"(p.y), "=r"(p.z), "=r"(p.w)
        : "l"(ptr));
    return p;
}

template <int S, bool Gate, int I>
__device__ __forceinline__ float collapse(float (&a)[4][4], int row, bool odd) {
    float u = odd ? a[0][I + 1] : a[0][I];
    if constexpr (Gate)
        return u;
    float v = odd ? a[1][I + 1] : a[1][I], y = odd ? a[2][I + 1] : a[2][I];
    if constexpr (S == 16)
        return (u + v) + y;
    float z = odd ? a[3][I + 1] : a[3][I];
    int m = (row / 16) % 3;
    return m == 0 ? ((u + z) + y) + v : m == 1 ? ((v + u) + z) + y : ((y + v) + u) + z;
}

// A warp covers the whole reduction of one or two rows. The eight group
// diagonals retain the disjoint split-K results. This is *not* a batch of
// eight utterances; non-diagonal entries are deliberately not consumed.
template <int N, int S, bool Gate = false, bool Dual = true>
__device__ __forceinline__ float2 packets(const B *w0, const B *w1, const B *x, int index, int other) {
    float2 sum = {0, 0};
    int g = lane() / 4;
#pragma unroll
    for (int b = 0; b < S; b += 8) {
        float acc[4][4] = {};
        int split = b + (S == 6 ? g % 6 : g);
#pragma unroll 1
        for (int t = 0; t < N; t += S * 64) {
            int u = t + (split / 2) * 128 + (split & 1) * 32 + (lane() % 4) * 8;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint4 a{}, c{}, q{};
                int i = u + j * 64;
                if (N % (S * 64) == 0 || i < N) {
                    a = read_once(w0 + i);
                    if constexpr (Dual)
                        c = read_once(w1 + i);
                    q = *reinterpret_cast<const uint4 *>(x + i);
                }
                // 0,1,2,3 for Q/O/down; 0,1,2,0 for KV; one serial chain for gate/up.
                mma16(acc[Gate ? 0 : 2 * j], a.x, c.x, a.y, c.y, q.x, q.y);
                mma16(acc[(Gate || (S == 16 && j == 1)) ? 0 : 2 * j + 1], a.z, c.z, a.w, c.w, q.z, q.w);
            }
        }
        float p = collapse<S, Gate, 0>(acc, index, g & 1);
        float r = 0.f;
        if constexpr (Dual)
            r = collapse<S, Gate, 2>(acc, other, g & 1);
#pragma unroll
        for (int j = 0; j < (S == 6 ? 6 : 8); ++j) {
            int src = j * 4 + j / 2;
            sum.x += __shfl_sync(all, p, src);
            if constexpr (Dual)
                sum.y += __shfl_sync(all, r, src);
        }
    }
    return sum;
}
