# One tick, from a speech row to the next ID

The model is the HF conversion of **Voxtral Mini 4B Realtime 2602**. This is a batch-one CUDA decoder, not a single kernel for an entire recording. An audio tick is 80 ms of *new* audio. The model’s six-token delay is 480 ms. Neither is the measured runtime.

## What crosses the launch boundary

`vox/runtime.py` verifies and loads the pinned BF16 SafeTensors checkpoint, without remote model code. The CPU processor, 32-layer audio encoder, adapter and text prefill are outside the measured cached step. A 39-ID prefix (BOS and 38 streaming pads) produces the first decision. For the next tick `p=39`, the input is **that decision and the projected audio row at index 39**. Audio is added at every text position; there is no decoder cross-attention. Absolute positions end at 131071. `p % 8192` is a physical slot, never a rotary position.

`Native` holds a single request’s CUDA buffers. The Python controller validates the host cursor; the direct binding checks the active device, exact shapes, strides, dtype, alignment and non-overlap and uses the current PyTorch stream. The device control pair `[previous ID, p]` becomes `[selected ID, p+1]`. Captures contain stable pointers, not a forever-fixed position. A 6,144-byte projected row is staged before the step. There is no token upload in the native greedy loop. After the step, the controller reads a 4-byte greedy ID, checks EOS/bounds and retains non-emitting IDs for feedback. Input staging and output readback are outside isolated device-event spans and inside file and stream timers. The forced-tape test also stages a teacher ID outside each step.

Inside `vx::vox_step`:

1. Read the tied token row, add the audio row, round to BF16.
2. For each of 26 text layers: normalize; project Q, K and V; apply split-half RoPE to Q/K; append the current K/V; compute causal GQA including that row; project and add the attention residual; normalize, apply the per-delay gain, project gate and up, apply SiLU and multiply, project down and add the residual.
3. Final RMSNorm, **all 131,072 BF16 logits** and deterministic device argmax. Lowest ID wins ties. Publish the next position. No cuBLAS call, CUDA Graph replay, child kernel, helper copy or additional sampling kernel runs inside `full`.

The time embedding and each original `1 + AdaRMS` vector depend on the chosen delay but not on the frame; they are computed with the checkpoint modules at pack time. The table of rounded RoPE cosines/sines comes from the actual text rotary module. Packing and graph capture are setup costs, not repeated per file. The stock text control recomputes the original per-layer adaptive scales. See the [model and precision contract](contract.md) for dimensions and equations.

## Ownership and ordering

| Phase | Owner and visible result |
|---|---|
| Input | Threads stride over 3,072 residual elements. One grid barrier publishes the sum. |
| QKV | Each consuming CTA repeats the small RMS reduction in shared memory. A warp computes a pair of rotary mates or adjacent V rows. Only lane 0 publishes its projection rows. |
| Attention | Four Q heads share a KV head. A warp or subwarp produces each score, with BF16 score and probability boundaries. One CTA owns an eight-column output tile, computes its FP32 softmax and chronological value reduction, and publishes eight BF16 outputs. |
| O, gate/up, down | A warp owns a residual row or a paired gate/up projection. Cooperative workers stage residual inputs in shared memory. FFN row numbering spreads the last partial tile across CTAs. |
| Head | Each warp processes four rows at a time. After a grid barrier, one CTA reduces the full logit vector and updates the cursor. |

The control flow is grid-uniform at every cooperative barrier. Inactive workers can skip local math but not a grid rendezvous. For `p < 128` the cooperative grid recomputes a small QK row in the same CTA as its value tile: repeated arithmetic in exchange for avoiding global score traffic and a barrier. Longer histories use the separate score plane. That gives `1 + 26 × 5 + 1 = 132` grid rendezvous on short steps and `1 + 26 × 6 + 1 = 158` otherwise. The 26-call version replaces 25 of these waits with stream order. A split `grid.barrier_arrive()` / `grid.barrier_wait()` is **one** dependency barrier. Between the two, workers issue bounded `prefetch.global.L2` hints for immutable weights independent of the value being published. A hint is never relied upon for correctness. No user-space spin barrier or block-to-SM identity assumption is used.

At setup `inspect` checks SM 12.0, SKU, warp size, cooperative support, native ELF version, maximum threads and occupancy of the actual compiled function. The requested grid is a factor times the runtime SM count. It is rejected rather than silently changed if it cannot reside. The tested selection was 3 × 188 = 564 CTAs of 256 threads, 80 registers per thread, 20,480 bytes static shared memory and eight local bytes per thread. These are [observations](../results/pro/environment.json) on the **RTX PRO 6000 Blackwell Server Edition**, not specifications for another GPU. The compiler launch target of three CTAs is not evidence of residency. `sm_120` support does not establish numerical or performance portability to the desktop RTX 5090.

## Why the unusual BF16 data layout?

A small local rounding difference can change a hidden state, then a future value row, then a later attention result. A mathematically equivalent FP32 reduction is not enough to guarantee the same sequence of BF16 roundings. We isolated the primitives using synthetic inputs and inspected the actual pinned library calls in Nsight Systems and the HMMA/FFMA dependencies in Nsight Compute. All implementation code is local; it does not invoke a vendor GEMM from the fused step.

* **RMS.** A 256-thread CTA reproduces the observed four-wide, 512-worker FP32 mean by folding virtual worker pairs before the shared tree. Multiplication by `1/3072` is separately rounded before adding epsilon. Gain and optional modulation each have their own BF16 boundary.
* **Hidden projections.** Each warp evaluates one or two matrix rows. BF16 `mma.sync.aligned.m16n8k16` with FP32 accumulators computes split partial products. The matching diagonals are useful; off-diagonal results are discarded. This is still batch one. Original 64-element K tiles interleave across split groups. Q and O use six groups and down eight; four accumulator chains rotate by the 16-row output fragment. K and V use sixteen groups and a three-chain pattern. Gate and up use six groups and a single chain each. Group results are added in increasing order. A single `uint4` packet carries the parts of two consecutive MMA fragments. No-allocate L1 hints apply to one-use weights. `pack_check` reverses the transformation on each real matrix and compares its bits with the original.
* **Tied vocabulary.** The same matrix supplies input embeddings and output rows. The packed head groups four adjacent vocabulary rows; eight interleaved lanes accumulate serial FP32 sums per row before an eight-way reduction. The embedding lookup uses the inverse addressing rule. Reverting to a generic 32-way dot was fast but moved some logits by up to 0.25.
* **GQA.** K remains `[slot, KV-column]`. V uses `[KV-column / 8, slot, column % 8]`, keeping a tile’s adjacent rows together. The ring holds 8,192 slots per layer, including the current row. Prefix restoration copies only the valid prior rows in one or two slices. In the real file path the copies and layout conversion are charged. All older/future locations are checked as bit patterns, including NaN sentinels.
* **Attention reductions.** The length-dependent cases in `cuda/attention.cuh` were derived from a separate synthetic shape trace of BF16 batched GEMV/GEMM and standalone tests, not from labels or hypotheses. They choose an association order, not a different model. Odd/even lengths, alignment and size can change the library’s worker count, chunking and use of MMA. Grouped strided scores load a key once for all four sibling queries. Through 2,048 entries the softmax uses 32 ordered chains and a descending butterfly. For 129–2,048 entries all worker warps calculate exponentials, with one warp aggregating them. Beyond that, four virtual workers per thread reproduce a 1,024-thread reduction. The common value path uses 32 groups of **four consecutive rows**, not four independent sums. Other library lengths use their observed packet widths. A new stack must pass the gates again; these are not universal cuBLAS rules.

## The controls are real implementations

| Arm | Device execution per cached tick | Purpose |
|---|---|---|
| `stock` | Unmodified pinned HF eager text modules and dynamic sliding cache | Numerical and high-level reference, not the strongest speed control. |
| `graph` | One replay of 159 independently sized ordinary CUDA nodes | Input + 26 × (QKV, scores, context, O, gate/up, down) + head and selection. No grid-wide residence constraint. |
| `graph-layer` | One replay of the 26 cooperative ranges | Control for host dispatch. Nsight reports regular launch type at replay; graph provenance and kernel names distinguish it. |
| `layerwise` | 26 direct cooperative launches of the same `vox_step` | First includes input and last includes head. Same position, layout, arithmetic and hints as `full`, no host sync between layers. |
| `full` | One direct cooperative grid | The candidate. No selection among kernels by file, threshold, speaker or confidence. |

The ordinary graph retained the faster independent residual schedule. A second pre-captured 133-node plan with local short attention was measured in [calibration](../results/initial/fast-graph.json); it did not improve the short graph. We kept the 159-node plan and the captured 26-call plan. The selected control is computed from the calibration speaker **before** isolated evaluation; all arms are still reported.

## Separate follow-up schedule

[`VOX_FILE_POLICY=3`](../cuda/attention.cuh) was chosen on the original calibration clip. At odd key counts 45–127, each group of 16 threads writes 16 FP32 dot partials into a row of pitch 17 in shared memory, above the live short BF16 scores. A CTA barrier publishes them. One thread per key reads its row and performs the same 16 additions in order. The 17-float pitch avoids a stride of 16 shared banks across readers. This removes 16 broadcast shuffles per dot without changing the accumulation sequence. For contiguous short dot products, aligned `uint4` loads supply eight BF16 values per packet in order. Both changes also apply to the captured and direct layer schedules and the extra compact short graph. The ordinary 159-node graph keeps separate score and context phases.

In [the follow-up binding](../cuda/bindings.cpp), native PyTorch metadata replaces repeated Python attribute access. View and alias checks remain per call. No raw device pointer is memoized across calls. The four prespecified policies had the same projected weights, precision, packing and factor. The selected policy still used 80 registers and 20,480 bytes of static shared memory per CTA on the measured device; compiler-reported local memory rose from 8 to 24 bytes per thread. The study measures a combined change. A faster file does not identify an individual instruction as the cause.

## Distinct audio paths

The offline file comparison runs the same original causal encoder once per file, then one stock text prefill and the chosen autoregressive engine. It is **not** the high-level `generate()` loop. That API incrementally encodes the convolution outputs. On this stack, all-eager incremental audio encoding raised a cuBLAS internal error even in a process without the extension. A standalone same-size GEMM check was insufficient to reproduce it. We use Transformers’ supported SDPA **audio-only** configuration for the separate `generate()` check and **every** online mode; the offline file encoder and every stock text reference remain eager. No backend is changed on error.

The online path uses actual overlapping PCM windows and retains both the Transformer audio cache and convolution padding state. It is a serial, local PCM-to-ID test; there is no network server or vLLM scheduler. The producer is preloaded public PCM released on an absolute 80 ms clock, not an independent live microphone. No reset or drain is inserted at PCM repeats. Visible text is decoded after the stream; a tick’s measured completion is availability of its ID, not screen rendering of a word.
