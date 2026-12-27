# Voxtral incremental audio graph (experimental)

`--audio graph` selects [AudioGraph](../vox/audio_graph.py) for the live client, **not** the decoder. Keep `--audio eager` as the control. CUDA capture, parity with the checkpoint, node counts, memory peaks and latency are **untested** here. The CPU checks below exercise the state algorithm, not CUDA. No fallback on a failed capture.

## What runs

The implementation uses the pinned Transformers 5.27.1 `get_audio_features` with SDPA audio and BF16, not a replacement attention implementation. Each session owns its buffers, graph and output. Construct and reset on an idle device, on the stream that will run the session. Pass the immediately preceding result to each call. Consume its tensors before advancing: replay overwrites them. The cache is private to this path, not interchangeable with HF `DynamicCache`.

| Stage | Execution and accounting |
|---|---|
| Session setup | Three synthetic warmups, one CUDA graph capture, one synthetic replay checking both device cursors. `setup_ms` includes `capture_ms`; neither is a live tick. Short sessions pay setup even when they never replay. |
| Prefix | Ordinary eager HF prefix, including its dynamic KV and convolution padding. Copy the valid history into the fixed buffers and reset both device cursors. At 480 ms: 312 mel frames, 156 encoder rows, 39 projected rows. |
| Fill | Eager HF calls with the preallocated state. Slice the fixed boolean mask into contiguous scratch; gather only valid rows. The SDPA sequence length changes each tick. Padding to full size could change the reduction; we do not capture this phase. |
| Full window | One graph submission covers both causal convolutions and tails, RoPE, 32 encoder layers including SDPA and KV updates, final norm, adapter and cursor advances. This is **many GPU kernels**, not a fused launch. |
| Outside replay | PCM handling, feature extraction, staging, host bookkeeping, projected-row staging, decoder, readback and client delivery. For CPU features, cast into pinned BF16 and copy 2,048 bytes H2D synchronously per continuation. The optional CUDA frontend instead needs a same-stream FP32→BF16 cast. |

`DynamicSlidingWindowLayer` retains `W−1 = 749` rows. Four new rows require **753** chronological columns at steady state. For query `i = 0…3`, allow columns `i…i+749`, inclusive. Before fill, use the rightmost `past+4` columns of that same mask. The first tick crossing the boundary drops three rows (748 → 752 seen); steady ticks drop four. The next four ring slots can straddle the end. Absolute RoPE positions never wrap. The graph advances both the absolute positions and the slot order on device; the host count alone is not a replay check.

The BF16 ring is 188.25 MiB per session. An additional 5.88 MiB workspace is reused across layers. A chronological gather still materializes 188.25 MiB of KV across all layers per full tick to preserve HF's ordering and contiguous SDPA layout. That is a logical payload, not measured DRAM traffic. Prefix seed KV is 39 MiB at 480 ms. These sizes exclude weights, the graph pool, decoder and reference buffers.

With the default six-tick delay, **149 of 200 continuations fill eagerly, 51 replay**, assuming no early EOS. `stats()` counts actual submissions, including any separate drain ticks supplied by the client. Exclude drain and prefill when reporting that split. Report whole-burst and post-fill effects separately: the optimized row changes cache management **and** submission, not just graph launch overhead.

## Checks

From the repo root:

```bash
python -B -m unittest -v tests.test_audio_graph
# Optional: pinned local processor metadata + public debug FLACs, no checkpoint.
# Set VOX_DATA to the directory containing model/ and audio/.
HF_HUB_OFFLINE=1 VOX_TEST_AUDIO_GRAPH_PCM=1 python -B -m unittest -v tests.test_audio_graph
```

The standard-library subset checks scheduling, ownership, failure handling and synthetic trace rejection. With PyTorch and Transformers 5.27.1, two independent, interleaved cache chains share a single random two-layer BF16 CPU model and run 352 continuations each. The opt-in fixture repeats the [debug PCM](../manifests/audio.json) cyclically and checks 352 continuations at each of 480, 400, 320 and 240 ms. On macOS arm64, PyTorch 2.9.1 CPU and Transformers 5.27.1, all ten checks passed, including the optional fixture. These are not speech recognition or device results.

On an authorized Linux desktop RTX 5090, use the [pinned setup](reproduction.md) and verified public model/audio. Run the untimed [parity check](../bench/check_audio_graph.py) first. It loads one model and two independent audio caches; it does not use the native decoder. Use a fresh output directory. Development hardware results must stay separate.

```bash
export VOX_RUN="$PWD/.runs/audio-proof"
source scripts/env.sh
python -m bench.check_audio_graph
stem="$VOX_RUN/audio-graph-profiled"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop --output="$stem" \
  python -m bench.check_audio_graph --trace
nsys export --type=sqlite --output="$stem.sqlite" "$stem.nsys-rep"
python -m bench.check_audio_graph --audit
```

`audio-graph.json` must show 149 fill and 203 replay ticks. Every tick including prefix must match the ordinary SDPA chain exactly: finite BF16 bits for final encoder hidden state, adapter, both convolution histories and all retained K and V separately. It also checks workspace addresses, replay output addresses, both device cursors and ring wrap. No timing comes from these synchronized checks.

`--trace` repeats the check, then isolates two extra calls (encoder positions 1564 and 1568) and checks their final state. `--audit` matches the run-specific labels to submissions and process-scoped correlations in the pinned Nsight export (schema 3.24.8), requires the same multi-kernel graph sequence twice and records transfers, warnings and hashes in `audio-graph-trace.json`. This narrow inventory is not decoder launch proof. Keep raw traces private: they can contain environment data. Stop on a capture exception, numerical difference or unsupported trace; preserve the failure and traceback. Only then proceed with the separate [live comparison](../manifests/live-study.json) using the processor frontend in both audio rows.
