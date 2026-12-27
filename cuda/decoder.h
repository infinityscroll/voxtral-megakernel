#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>
#include <string>

// -1: frozen study. 0..3: the prospectively declared file retest only.
#ifndef VOX_FILE_POLICY
#define VOX_FILE_POLICY -1
#endif
static_assert(VOX_FILE_POLICY >= -1 && VOX_FILE_POLICY <= 3);
#ifndef VOX_PHASES
#define VOX_PHASES 0
#endif
namespace vx {
using B = __nv_bfloat16;
// Compiler resource target, not an occupancy assertion. inspect() queries
// the loaded function and clamps nothing: an impossible request is an error.
constexpr int LaunchTarget = 3, LocalLimit = 128, HintLines = 128, Groups = 32;
constexpr int L = 26, D = 3072, H = 32, R = 128, G = 8, F = 9216, V = 131072, W = 8192;
constexpr int Q = H * R, K = G * R, T = 256, Warps = T / 32;
constexpr int64_t matrices = int64_t(D) * (2 * Q + 2 * K + 3 * F);
constexpr int scratch_size = D + Q + 2 * K + Q + F;
struct Args {
    const B *head, *matrices, *gain, *rope, *audio;
    B *kv, *scratch, *scores, *logits, *capture;
    int *control; // [previous_id, absolute_position] -> [greedy_id, next_position]
};
struct Capacity {
    cudaDeviceProp gpu;
    cudaFuncAttributes fn;
    int device, grid, active;
};
inline void check(cudaError_t rc, const char *where) {
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(rc));
}
Capacity inspect(int factor);
void invoke(Args a, int mode, int blocks, cudaStream_t stream);
} // namespace vx
