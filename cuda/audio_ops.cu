// One four-position BF16 encoder continuation. Compile the device half with
// nvcc, the PyTorch binding below with the host C++ compiler (same ABI as torch).
#include <cuda_runtime.h>

namespace vox_audio {
constexpr int Rows = 4, Width = 1280, Heads = 32, Dim = 64, FF = 5120;
constexpr int Projection = Heads * Dim;

cudaError_t run_rms(cudaStream_t, const void *, const void *, void *, float *);
cudaError_t run_rope(cudaStream_t, const void *, const void *, const void *, const void *, void *, void *);
cudaError_t run_gate(cudaStream_t, const void *, const void *, void *);
} // namespace vox_audio

#ifdef __CUDACC__
#include <cuda_bf16.h>

namespace vox_audio {
using B = __nv_bfloat16;
__device__ __forceinline__ float fp(B x) { return __bfloat162float(x); }
__device__ __forceinline__ B bf(float x) { return __float2bfloat16_rn(x); }

// The ATen mean has 128 workers, each handling all four contiguous tokens.
// Give each worker/token its own thread: coalesced loads, same FP32 associations.
constexpr int Workers = 128, Steps = Width / Workers;
static_assert(Steps == 10 && Width % Workers == 0);
__global__ void vox_audio_rms(const B *x, const B *gain, B *out, float *stats) {
    __shared__ float partial[Rows][Workers + 8]; // skew the four interleaved writers
    __shared__ float scale[Rows];
    const int t = threadIdx.x % Rows, w = threadIdx.x / Rows;
    float value[Steps], weight[Steps], sum[4] = {};
#pragma unroll
    for (int j = 0; j < Steps; ++j) {
        int c = w + j * Workers;
        value[j] = fp(x[c * Rows + t]);
        weight[j] = fp(gain[c]);
        float square = __fmul_rn(value[j], value[j]);
        sum[j % 4] = __fadd_rn(sum[j % 4], square);
    }
    partial[t][w] = __fadd_rn(__fadd_rn(__fadd_rn(sum[0], sum[1]), sum[2]), sum[3]);
    __syncthreads();

    // One warp per token: combine worker offsets 64 then 32, then 16 ... 1.
    const int row = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row < Rows) {
        const float *p = partial[row] + lane;
        float s = __fadd_rn(__fadd_rn(p[0], p[64]), __fadd_rn(p[32], p[96]));
#pragma unroll
        for (int delta = 16; delta; delta /= 2)
            s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, delta));
        if (!lane) {
            float mean = __fmul_rn(s, 1.f / Width);
            float inv = rsqrtf(__fadd_rn(mean, 1.e-5f));
            scale[row] = inv;
            if (stats) { // untimed diagnostic: check FP32 bits even if BF16 hides an error
                stats[row] = mean;
                stats[Rows + row] = inv;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Steps; ++j) {
        B normalized = bf(__fmul_rn(value[j], scale[t]));
        out[(w + j * Workers) * Rows + t] = bf(__fmul_rn(weight[j], fp(normalized)));
    }
}

__device__ __forceinline__ B combine(float x, float other, float c, float s) {
    B a = bf(__fmul_rn(x, c)), b = bf(__fmul_rn(other, s));
    return bf(__fadd_rn(fp(a), fp(b)));
}

// A warp owns one (token,head). Both halves of each table are read, not
// presumed identical. No position selection, projection, attention or KV write.
__global__ void vox_audio_rope(const B *q, const B *k, const B *cos, const B *sin, B *qo, B *ko) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int head = pair / (Dim / 2), lane = pair % (Dim / 2);
    const int i = head * Dim + lane, j = i + Dim / 2;
    const int a = (head / Heads) * Dim + lane, b = a + Dim / 2;
    float c0 = fp(cos[a]), s0 = fp(sin[a]), c1 = fp(cos[b]), s1 = fp(sin[b]);
    float q0 = fp(q[i]), q1 = fp(q[j]), k0 = fp(k[i]), k1 = fp(k[j]);
    qo[i] = combine(q0, -q1, c0, s0);
    qo[j] = combine(q1, q0, c1, s1);
    ko[i] = combine(k0, -k1, c0, s0);
    ko[j] = combine(k1, k0, c1, s1);
}

__global__ void vox_audio_gate(const B *gate, const B *up, B *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float z = fp(gate[i]);
    B silu = bf(z / (1.f + expf(-z)));
    out[i] = bf(__fmul_rn(fp(silu), fp(up[i])));
}

constexpr int Threads = 128;
static_assert(Rows * Projection % (2 * Threads) == 0 && Rows * FF % Threads == 0);
cudaError_t run_rms(cudaStream_t stream, const void *x, const void *g, void *y, float *stats) {
    vox_audio_rms<<<1, Workers * Rows, 0, stream>>>((const B *)x, (const B *)g, (B *)y, stats);
    return cudaGetLastError();
}
cudaError_t run_rope(cudaStream_t stream, const void *q, const void *k, const void *cos, const void *sin,
                     void *qo, void *ko) {
    vox_audio_rope<<<Rows * Projection / (2 * Threads), Threads, 0, stream>>>(
        (const B *)q, (const B *)k, (const B *)cos, (const B *)sin, (B *)qo, (B *)ko);
    return cudaGetLastError();
}
cudaError_t run_gate(cudaStream_t stream, const void *g, const void *u, void *y) {
    vox_audio_gate<<<Rows * FF / Threads, Threads, 0, stream>>>((const B *)g, (const B *)u, (B *)y);
    return cudaGetLastError();
}
} // namespace vox_audio

#else
#include <pybind11/pybind11.h>
#include <torch/csrc/autograd/python_variable.h>
#include <ATen/ops/empty_strided.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAStream.h>

namespace vox_audio {
namespace py = pybind11;
using Stream = c10::cuda::CUDAStream;

Stream current() {
    if (!c10::InferenceMode::is_enabled())
        throw py::value_error("audio ops require torch.inference_mode()");
    return c10::cuda::getCurrentCUDAStream();
}

// Only the specified dense permutations, including the batch stride. Read-only
// arguments may alias. Results are always fresh, not caller-provided pointers.
const at::Tensor &input(py::handle obj, Stream stream, const char *name, at::IntArrayRef shape,
                        at::IntArrayRef stride) {
    if (!THPVariable_CheckExact(obj.ptr()))
        throw py::value_error(std::string(name) + ": expected Tensor or Parameter");
    const auto &x = THPVariable_Unpack(obj.ptr());
    if (!x.defined() || x.device() != stream.device() || x.layout() != c10::kStrided || x.is_nested() ||
        x.scalar_type() != at::kBFloat16 || x.is_neg() || x.is_conj() || !x.sizes().equals(shape) ||
        !x.strides().equals(stride))
        throw py::value_error(std::string(name) + ": wrong CUDA device, BF16 dtype, shape or strides");
    const size_t available = x.storage().nbytes() / 2;
    const size_t offset = x.storage_offset();
    if (offset > available || size_t(x.numel()) > available - offset || !x.const_data_ptr() ||
        uintptr_t(x.const_data_ptr()) % 2)
        throw py::value_error(std::string(name) + ": bad BF16 storage");
    x.record_stream(stream); // prevent premature reuse on another allocation stream
    return x;
}

at::Tensor result(const at::Tensor &x) { return at::empty_strided(x.sizes(), x.strides(), x.options()); }
py::object wrap(const at::Tensor &x) {
    auto out = py::reinterpret_steal<py::object>(THPVariable_Wrap(x));
    if (!out)
        throw py::error_already_set();
    return out;
}
void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("audio kernel: ") + cudaGetErrorString(e));
}

template <bool Inspect> py::object rms(py::handle x, py::handle gain) {
    auto stream = current();
    auto &in = input(x, stream, "x", {1, Rows, Width}, {Rows * Width, 1, Rows});
    auto &g = input(gain, stream, "gain", {Width}, {1});
    auto y = result(in);
    at::Tensor stats;
    if constexpr (Inspect)
        stats = at::empty_strided({2, Rows}, {Rows, 1}, in.options().dtype(at::kFloat));
    check(run_rms(stream, in.const_data_ptr(), g.const_data_ptr(), y.mutable_data_ptr(),
                  Inspect ? stats.mutable_data_ptr<float>() : nullptr));
    if constexpr (Inspect)
        return py::make_tuple(wrap(y), wrap(stats));
    return wrap(y);
}

py::tuple rope(py::handle q, py::handle k, py::handle cos, py::handle sin) {
    auto stream = current();
    auto projection = [&](py::handle a, const char *name) -> const at::Tensor & {
        return input(a, stream, name, {1, Heads, Rows, Dim}, {Rows * Projection, Dim, Projection, 1});
    };
    auto &qi = projection(q, "q"), &ki = projection(k, "k");
    auto &c = input(cos, stream, "cos", {1, Rows, Dim}, {Rows * Dim, Dim, 1});
    auto &s = input(sin, stream, "sin", {1, Rows, Dim}, {Rows * Dim, Dim, 1});
    auto qo = result(qi), ko = result(ki);
    check(run_rope(stream, qi.const_data_ptr(), ki.const_data_ptr(), c.const_data_ptr(), s.const_data_ptr(),
                   qo.mutable_data_ptr(), ko.mutable_data_ptr()));
    return py::make_tuple(wrap(qo), wrap(ko));
}

py::object gate(py::handle gate, py::handle up) {
    auto stream = current();
    auto &g = input(gate, stream, "gate", {1, Rows, FF}, {Rows * FF, FF, 1});
    auto &u = input(up, stream, "up", {1, Rows, FF}, {Rows * FF, FF, 1});
    auto y = result(g);
    check(run_gate(stream, g.const_data_ptr(), u.const_data_ptr(), y.mutable_data_ptr()));
    return wrap(y);
}
} // namespace vox_audio

PYBIND11_MODULE(_vox_audio_ops, m) {
    m.def("rms", &vox_audio::rms<false>);
    m.def("_rms_stats", &vox_audio::rms<true>);
    m.def("rope", &vox_audio::rope);
    m.def("gate", &vox_audio::gate);
}
#endif
