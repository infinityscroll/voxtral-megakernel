// Future sm_120 smoke test only. No checkpoint or audio file handling. NOT COMPILED OR RUN.
#include "step.cuh"
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Ensure a future build will also instantiate the large configuration, without allocating it.
template class vox::Plan<vox::Real>;
using vox::B;
using S = vox::Tiny;
static_assert(sizeof(B) == 2 && sizeof(int) == 4);

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Buffer {
    T *ptr = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(reinterpret_cast<void **>(&ptr), sizeof(T)*n)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr); }
    void upload(const std::vector<T>& data) {
        check(cudaMemcpy(ptr, data.data(), data.size()*sizeof(T), cudaMemcpyHostToDevice));
    }
};

template<class T>
static void read(std::ifstream& file, T *dst, size_t n) {
    if (!file.read(reinterpret_cast<char *>(dst), sizeof(T)*n))
        throw std::runtime_error("truncated fixture");
}

static float compare(std::ifstream& file, const B *device, size_t n, const std::string& label) {
    std::vector<B> expected(n), actual(n);
    read(file, expected.data(), n);
    check(cudaMemcpy(actual.data(), device, n*sizeof(B), cudaMemcpyDeviceToHost));
    float max_error = 0;
    for (size_t i=0; i<n; ++i) {
        float delta = std::fabs(__bfloat162float(actual[i]) - __bfloat162float(expected[i]));
        if (!std::isfinite(delta) || delta > 0.03125f)
            throw std::runtime_error(label + " mismatch at element " + std::to_string(i) +
                                     ", abs delta " + std::to_string(delta));
        max_error = std::max(max_error, delta);
    }
    return max_error;
}

int main(int argc, char **argv) try {
    if (argc != 3 || (std::strcmp(argv[2], "full") && std::strcmp(argv[2], "layer")))
        throw std::runtime_error("usage: check tiny.bin full|layer");
    bool layerwise = !std::strcmp(argv[2], "layer");
    std::ifstream file(argv[1], std::ios::binary);
    char magic[4];
    uint32_t count, steps;
    read(file, magic, 4);
    read(file, &count, 1);
    read(file, &steps, 1);
    if (std::memcmp(magic, "VXT1", 4) || count != S::weights || steps != 11)
        throw std::runtime_error("not the little-endian 11-step synthetic fixture");
    std::vector<B> host(count), frame(S::D);
    read(file, host.data(), host.size());
    vox::Plan<S> plan;
    check(plan.prepare());
    Buffer<B> weights(count), audio(S::D), keys(S::cache), values(S::cache), scratch(S::scratch), logits(S::V);
    Buffer<int> next(1);
    Buffer<float> scores(S::scores);
    weights.upload(host);
    float worst = 0;
    for (int p=0; p<int(steps); ++p) {
        int prev, expected, actual;
        read(file, &prev, 1);
        read(file, &expected, 1);
        read(file, frame.data(), frame.size());
        audio.upload(frame);
        vox::Step step{weights.ptr, audio.ptr, keys.ptr, values.ptr, scratch.ptr, logits.ptr,
                       scores.ptr, next.ptr, prev, p};
        check(cudaStreamSynchronize(nullptr));  // exclude input transfer from the proof range
        const std::string tag = "vox.step." + std::to_string(p);
        nvtxRangePushA(tag.c_str());
        check(plan.launch(step, nullptr, layerwise));
        check(cudaStreamSynchronize(nullptr));
        nvtxRangePop();
        check(cudaMemcpy(&actual, next.ptr, sizeof(int), cudaMemcpyDeviceToHost));
        if (actual != expected) throw std::runtime_error(tag + " greedy ID mismatch");
        worst = std::max(worst, compare(file, logits.ptr, S::V, tag + " logits"));
        for (int l=0; l<S::L; ++l) {
            size_t off = (size_t(l)*S::W + p%S::W)*S::K;
            auto layer = tag + " layer " + std::to_string(l);
            worst = std::max(worst, compare(file, keys.ptr + off, S::K, layer + " key"));
            worst = std::max(worst, compare(file, values.ptr + off, S::K, layer + " value"));
        }
    }
    if (file.peek() != std::char_traits<char>::eof()) throw std::runtime_error("extra fixture bytes");
    std::cout << "Tiny synthetic " << argv[2] << ": " << steps << " greedy IDs matched; max abs delta "
              << worst << " (all logits and appended K/V). Not a model benchmark.\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
