# Native CUDA checks

The measured decoder is `vox_step` in [decoder.cu](decoder.cu), **not** the small template in `step.cuh`. Its [BF16 packets](packet.cuh), [attention](attention.cuh) and final greedy reduction all execute in one cooperative launch. [Implementation notes](../docs/native.md) describe the buffer ownership, rounding and graph boundaries.

## Build and run

From the repository root on the pinned Linux NVIDIA environment, with an already authorized GPU:

```bash
scripts/setup.sh
export VOX_RUN=$PWD/.runs/my-check
source scripts/env.sh
source scripts/selected.sh
python -m vox.assets model
python -m vox.assets audio
scripts/qualify.sh
```

Use a new output directory for each run. The native compiler emits an SM 120 cubin, saves resource diagnostics and disassembles the extension. The requested three blocks per SM are not assumed to fit. The binding checks device properties and the loaded kernel’s cooperative occupancy. The RTX PRO 6000 was tested; this is not a 5090 validation. The tag in `manifests/study.json` fixes the PyTorch base image; the version lock supplies the remaining Python packages. No C++ library should be built or run on macOS for this test.

The default build uses the original short-attention policy. `VOX_FILE_POLICY=3 scripts/build.sh` compiles the retested vectorized layout and PyTorch-native input checks, requiring a C++20 host compiler. Use a separate worktree for all follow-up stages. See [running the retested binary](../docs/file-retest-reproduction.md), including the frozen selection and additional 133-node graph. Only a requalified build should be used for comparisons.

`VOX_PHASES=1 scripts/build.sh` is for a **separate, intrusive** timer build. Its `bench.phases` diagnostic overwrites the ends of the hidden-state tap rows. The validation program rejects such a binary. Rebuild normally before running tests.

## What each check establishes

* `check.cu` and `step.cuh` are the two-layer mathematical smoke test. `vox.oracle --fixture` produces a little-endian `VXT1` file: weight and step counts; BF16 synthetic weights; then per step the input and expected ID, BF16 audio row, all BF16 logits and newly appended K/V in layer order. Width 8, four queries, two KV heads, four slots and 37 logits force multiple wraps and a vocabulary tail. The checker compares every output on 11 positions. It also instantiates the large shape at compile time; **that is not a model execution**.
* `bench.device_smoke` uses the actual production specialization and synthetic tensors. It covers both graph plans, changed IDs/audio/positions, ring wrap, tie-breaking, rejection cases, non-default streams and independent requests. `scripts/check.sh` and `scripts/sanitize.sh` run timed-out Compute Sanitizer memcheck and synccheck on the tiny fixture and the production shape at 39 and 8193 respectively. They are not exhaustive race checks on the full model.
* `check_ops.cu` is an independent diagnostic shared library invoked by `scripts/ops.sh`, not linked into the production extension. It exercises the actual packet primitives and all valid attention lengths against the pinned PyTorch implementation. `bench.validate` then uses the real checkpoint, verifies reversible packing, compares per-layer snapshots, untouched slots, tap/release equality, independent chains, controls and free greedy transcripts. See [the numerical investigation](../docs/optimization.md).
* `scripts/trace.sh` records actual speech, one process per arm. `vox.trace` is the strict one-launch verifier. `bench.control_inventory` also requires the positive physical inventory and ordering of each control. `count.cpp` is a separate CUPTI activity subscriber used by `scripts/count.sh` to repeat the measurement without relying on the Nsight database. [Launch verification](../docs/trace.md) describes limitations.
* `activity.cpp` measures the union of active device intervals on a separate online burst. Neither the profiler nor an activity subscriber is loaded for uninstrumented comparison or deadline timing.

All CUDA lifetimes are owned by `Native`. Each workspace has a 26-layer KV ring, audio row, scratch, score plane, logits and device control pair. `Plan.launch` is a low-level interface, not an allocator or a generation loop. Callers must not mutate a live cursor or reuse a workspace concurrently. A failed launch invalidates that request. There is no silent fallback to an ordinary launch.
