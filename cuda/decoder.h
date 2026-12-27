#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>
#include <string>

#ifndef VOX_QSHARE
#define VOX_QSHARE 0
#endif
#ifndef VOX_LOOK
#define VOX_LOOK 0
#endif
#ifndef VOX_QVEC
#define VOX_QVEC 0
#endif
#ifndef VOX_SOFT
#define VOX_SOFT 0
#endif
#ifndef VOX_VCACHE
#define VOX_VCACHE 0
#endif
#ifndef VOX_VPIPES
#define VOX_VPIPES 0
#endif
#ifndef VOX_GRAPH_SHORT
#define VOX_GRAPH_SHORT 0
#endif
#ifndef VOX_SHORT
#define VOX_SHORT 0
#endif
#ifndef VOX_PACKET
#define VOX_PACKET 0
#endif
#ifndef VOX_PROB_TREE
#define VOX_PROB_TREE 0
#endif
#ifndef VOX_RMS
#define VOX_RMS 0
#endif
#ifndef VOX_MMA_QK
#define VOX_MMA_QK 0
#endif
#ifndef VOX_DOT_TREE
#define VOX_DOT_TREE 0
#endif
#ifndef VOX_WARP_ROUND
#define VOX_WARP_ROUND 0
#endif
#ifndef VOX_HEAD
#define VOX_HEAD 0
#endif
#ifndef VOX_SPILL
#define VOX_SPILL 0
#endif
#ifndef VOX_WEIGHT_POLICY
#define VOX_WEIGHT_POLICY 0
#endif
#ifndef VOX_HOIST
#define VOX_HOIST 0
#endif
#ifndef VOX_SHARED
#define VOX_SHARED 0
#endif
#ifndef VOX_PHASES
#define VOX_PHASES 0
#endif
#ifndef VOX_STRIPE
#define VOX_STRIPE 0
#endif
#ifndef VOX_DOT_UNROLL
#define VOX_DOT_UNROLL 3
#endif
#ifndef VOX_VALUE_UNROLL
#define VOX_VALUE_UNROLL 0
#endif
#ifndef VOX_MIN_CTA
#define VOX_MIN_CTA 0
#endif
#ifndef VOX_PREFETCH
#define VOX_PREFETCH 0
#endif
#ifndef VOX_VALUE_GROUPS
#define VOX_VALUE_GROUPS 32
#endif
namespace vx {
using B = __nv_bfloat16;
constexpr int L=26, D=3072, H=32, R=128, G=8, F=9216, V=131072, W=8192;
constexpr int Q=H*R, K=G*R, T=256, Warps=T/32;
constexpr int64_t matrices=int64_t(D)*(2*Q+2*K+3*F);
constexpr int scratch_size=D+Q+2*K+Q+F;
struct Args {
    const B *head,*matrices,*gain,*rope,*audio;
    B *kv,*scratch,*scores,*logits,*capture;
    int *control;   // [previous_id, absolute_position] -> [greedy_id, next_position]
};
struct Capacity {
    cudaDeviceProp gpu;
    cudaFuncAttributes fn;
    int device, grid, active;
};
inline void check(cudaError_t rc,const char *where) {
    if(rc!=cudaSuccess) throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(rc));
}
Capacity inspect(int factor);
void invoke(Args a,int mode,int blocks,cudaStream_t stream);
}
