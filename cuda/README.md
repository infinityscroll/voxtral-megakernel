# Cooperative CUDA source — BLOCKED, not compiled or run

`step.cuh` contains one parameterized decoder kernel and two ways to schedule it. `Plan<S>::prepare()` checks SM 12.0 and cooperative-launch support, then caps the grid using occupancy for that specialization. `launch(..., false)` submits one direct cooperative grid spanning `[0,L)`. `launch(..., true)` submits the same compiled code per `[layer,layer+1)` in one stream; first layer adds inputs, last computes the head and ID. All CTAs must reach every grid barrier. Do not switch to ordinary launch or implement a spinning global barrier.

`check.cu` is a proposed **tiny-only** smoke executable, not a loader or performance harness. It also explicitly instantiates the real shape so a future build checks both specializations. It expects an NVIDIA CUDA toolkit supporting `sm_120`, NVTX3 headers, a little-endian Linux host and a cooperative-capable SM 12.0 device. Neither toolkit compatibility nor the Nsight export schema has been tested here.

## Data contract

Row-major BF16 `[out,in]`, HF split-half RoPE layout. `S::weights` counts **elements** in this order: tied `[V,D]`, final RMS gain `[D]`, then for each block pre/post gains and precomputed `(1+Ada)` scale (three `[D]` rows), packed `[Q;K;V]` matrix `[(Q+2K),D]`, O `[D,Q]`, `[gate;up]` `[2F,D]`, down `[D,F]`. Scale vectors use a fixed delay for this stream. No raw native interleaved rows or unvalidated converted data.

`Step` requires nonaliasing resident allocations: `weights`, projected `audio[D]`, distinct `keys` and `values` of shape `[L,W,K]`, `scratch[S::scratch]` and `logits[V]` in BF16, `scores[H*W]` in float and one integer device `next`. Pass valid previous ID and absolute position by value. The caller must supply initialized prefix state for `pos>0`, advance exactly once per input row, preserve scratch between layer calls and stop on the controller's EOS/length policy. Prepare a new plan after device changes. A bad launch or partial step invalidates the stream. No hot-path allocations, fallback or per-layer host sync are intended.

`vox.oracle --fixture` writes generated `VXT1` data, not model assets: four magic bytes, uint32 weight element count and step count, weights above; then per step uint32 input and expected greedy IDs, BF16 audio row, expected BF16 logits, and expected newly appended K then V for each layer. Little endian; **two** layers, width 8, four query and two KV heads of size 4, window 4, 37 logits, 11 teacher-forced positions. The CPU generator checks all logits against layer-major recomputation. The smoke driver checks exact greedy IDs, finite values and maximum absolute error ≤0.03125 on all logits and appended KV elements. This is an initial diagnostic tolerance, not a real-model acceptance result.

## Future smoke procedure, only on separately authorized hardware

These are proposed commands from the repo root. **None of the CUDA commands has been run.** Do not proceed to real data on a failed or unsupported step.

```sh
mkdir -p build
python3 -B -m vox.oracle --fixture build/tiny.bin
nvcc -std=c++17 -O3 -lineinfo -arch=sm_120 -Xptxas=-v cuda/check.cu -ldl -o build/check
build/check build/tiny.bin full
build/check build/tiny.bin layer
compute-sanitizer --tool memcheck --error-exitcode 1 build/check build/tiny.bin full
compute-sanitizer --tool synccheck --error-exitcode 1 build/check build/tiny.bin full
nsys profile --trace=cuda,nvtx --cuda-graph-trace=node -o build/full build/check build/tiny.bin full
nsys export --type sqlite -o build/full.sqlite build/full.nsys-rep
python3 -B -m vox.trace build/full.sqlite 0 1 2 3 4 5 6 7 8 9 10
```

Record the same trace for `layer`: it must **fail** the direct-single-launch gate. The NVTX `vox.step.<p>` ranges deliberately exclude uploads, checks and downloads and include a completion sync for proof. This is not timing instrumentation. `vox.trace` requires kernel records, graph provenance columns, runtime call correlation and NVTX ranges in a narrow SQLite schema. It fails closed on unsupported cases. Check actual Nsight names, no dropped events, all streams, surrounding copies/kernels, node tracing and valid correlations manually. No trace alone proves operators or numerical coverage.

## What is missing

- No build or sanitizer evidence, no device trace or elapsed time. No real-model packing, prefill, audio frontend, graph runner, checkpoint, endpoint, batching, quantization, WER or hardware validation.
- This correctness-first design uses warp-row GEMVs, global scratch, explicit attention scores, K/V rereads across GQA, few active CTAs in several stages, and one CTA for norm/argmax. Sequential attention over context and hundreds of barriers could make it **slower**. Measure useful and physical bandwidth and barrier stalls before optimizing. The first alternatives to test are vectorized rows, GQA-shared tiled attention, sharded head reduction and fewer barriers, preserving the declared precision and launch boundary.
- Fused multiply-add/reduction trees and trigonometry can change BF16 rounding. Compare actual outputs, including near-tied top logits, before any performance work. See the [gated comparison](../docs/experiment.md).

## What the offline trace tests establish

The checker targets the Nsight 3.24.x export convention: `ENUM_CUDA_KERNEL_LAUNCH_TYPE` must label 2 as a single-device cooperative launch. Only CPU fixture rows are tested here. It assigns API submissions to NVTX by process, thread and host interval, coalesces a nested driver wrapper, and links a GPU kernel by process-scoped correlation. GPU timestamps are used to check ordering, not host-range membership. The tests include both kernels running after their CPU ranges close. A kernel in another process with the same ID cannot qualify. Require a dedicated launch-only capture; any unscoped same-process kernel, ambiguous wrapper, graph, hidden transfer or stream switch fails. The checker does not prove a particular template specialization, weight layout or correct computation. Inspect those independently, and recheck the real schema before treating it as proof.
