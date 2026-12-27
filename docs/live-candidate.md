# Cutting Voxtral live service below ten milliseconds on the development GPU

**9.366 ms mean on the 200-tick warm burst; not ten milliseconds of speech latency.** The largest gain came from removing repeated host submission during audio cache fill. The decoder already consumed just under five milliseconds. Replacing a captured 26-kernel decoder with the direct one saved about 34 μs per tick after the frontend and encoder changes. No 5090 results.

## Reproduce the deployment screen

Board B, 2026-12-27 UTC. RTX PRO 6000 Blackwell Server Edition, one visible device, driver 620.70.10, CUDA Toolkit 13.2.2, torch 2.15.0+cu132. Voxtral Mini 4B Realtime 2602 `8160ae27f7475eb76809dc4ac296817a05fc60e8`, native BF16 activations/weights/KV and FP32 reductions. Batch one, six ticks / 480 ms, no VAD or audio lookahead beyond the pinned processor. See the [protocol](../manifests/live-study.json), [prior experiments](live.md), [installation](install.md) and [checksums](../results/live/board-b/chosen-index.json). The measured code is `2094ed6f84cd4c0684527b2575b03c04357b4f19`. Do not mix binaries from different source trees.

```bash
# Bash in the prepared checkout with VOX_ROLE=development, verified VOX_DATA and the pinned environment.
export VOX_STUDY="$PWD/.runs/new-candidate" VOX_FILE_POLICY=3 VOX_FACTOR=3 VOX_PHASES=0
for stage in qualify graph cells exact fused; do scripts/live-study.sh "$stage" || exit; done
scripts/live-study.sh resident --arms graph/full exact/full/cached fused/full/cached fused/graph-layer/cached
for cfg in 'exact full' 'fused full' 'fused graph-layer'; do
  read -r audio decoder <<< "$cfg"
  VOX_RUN="$VOX_STUDY/trace" scripts/live-trace.sh "$audio" "$decoder" cached || exit
 done
export VOX_CALIBRATION=resident
scripts/live-study.sh lock
scripts/live-study.sh isolation --audio fused --decoder full --frontend cached
scripts/dist-python.sh examples/live_pcm.py --audio fused --frontend cached --require-commit \
    "$VOX_DATA/audio/174-84280-0009.flac"
```

For a prepared application-only archive, build the additional primitives with `scripts/audio-ops.sh build` then call `LiveTranscriber(audio='fused', frontend='cached', decoder='full')`. `session.reset()` reuses the graph bank. The `processor`/`eager` paths remain explicit controls. Never hold an output across a replay that owns the same temporary storage. The encoder is not a cooperative multi-layer kernel.

## Paired development comparison

[First four cells on this build](../results/live/board-b/chosen/cells/summary.json) → [resident plan](../results/live/board-b/chosen/resident/plan.json) → [raw rows](../results/live/board-b/chosen/resident/bursts.jsonl) → [recomputed results](../results/live/board-b/chosen/resident/summary.json). Use `python3 -BS -m bench.resident --check --out results/live/board-b/chosen/resident`. Twelve balanced paired blocks, 200 real-audio-window cached decisions per arm per block, 9,600 timed observations. Service runs from the start of processing an available window to host delivery, including nonprinting decisions. No wait for new audio. Every run also completed prefill and drain and matched stock IDs, stop and final text.

| Audio / text decoder / features | Mean | Median block mean | First 149 | Last 51 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|
| Graph at full window / direct / processor | 14.971 | 15.033 | 16.185 | 11.526 | 17.175 | 18.224 |
| Exact shapes / direct / cached CPU | 10.813 | 10.798 | 10.613 | 11.344 | 11.422 | 11.495 |
| Fused / direct / cached CPU | **9.366** | **9.362** | **9.191** | **9.864** | **9.907** | **9.968** |
| Fused / captured 26 / cached CPU | 9.413 | 9.396 | 9.222 | 9.901 | 9.967 | 10.088 |

All entries are ms/tick. First/last columns are medians of block means for the two windows. Tails are pooled ticks, **not** independent speakers. For `fused/full/cached` the largest single block mean was 9.401 ms. The median separate first decision was 28.01 ms; drain 167.95 ms; reset 0.157 ms. Fused bank setup was 2.73 s in this resident run, after other arms had initialized shared weights. Peak sampled total use with all comparison banks was 20.18 GiB. The 12 block-start readings were 2422 MHz SM and 44.9–46.7°C, not proof of locked clocks.

- Exact shapes + cached frontend vs the full-window control: **28.17% lower** [25.36, 30.05]. The [preceding screen](live.md#resident-comparison-on-the-second-card) separated the shape and frontend effects.
- Fused vs exact at the same frontend and direct decoder: **13.29% lower** [13.20, 13.36]. Combined vs the first row: **37.72% lower** [35.31, 39.35].
- Captured 26 vs direct with fused audio: **0.36% higher** [0.25, 0.46]; direct won all 12 blocks, but the effect is smaller than the 1% materiality criterion. Intervals use 10,000 paired-block resamples, not a claim of population significance.

## What the separate traces establish

The [fused encoder proof](../results/live/board-b/chosen/fused/audio-graph.json) verifies 352 continuations through fill and wrap, every retained K and V separately, hidden states, adapter output, convolution tails and host/device positions. At 480 ms the cache has **150 graphs**: 149 exact fill widths, then the full-window graph. They share per-session scratch, not mutable history across streams. [Second check](../results/live/board-b/chosen/isolation.json): ten serially interleaved utterances matched independent HF, including reset, cancellation, noise and silence. It does not measure capacity.

| Live trace, 200 non-drain continuations | Audio GPU union | Decoder GPU union | Wall covered by GPU | Not covered | Encoder replays |
|---|---:|---:|---:|---:|---:|
| [Exact + direct](../results/live/board-b/chosen/trace/live-exact-full-cached.profile.json) | 5.307 | 4.895 | 10.203 | 0.828 | 200 |
| [Fused + direct](../results/live/board-b/chosen/trace/live-fused-full-cached.profile.json) | 4.097 | 4.911 | 9.009 | 0.580 | 200 |
| [Fused + captured 26](../results/live/board-b/chosen/trace/live-fused-graph-layer-cached.profile.json) | 4.094 | 4.948 | 9.043 | 0.617 | 200 |

Values except counts are instrumented ms/tick. Zero unassigned exported device records. Host readback overlaps the work above (9.07 ms averaged on fused/direct); adding it again would double-count the critical path. Warnings in the profile headers remain part of the evidence. The full-window audio graph fell from [1,802](../results/live/board-b/chosen/exact/audio-graph-trace.json) to [867](../results/live/board-b/chosen/fused/audio-graph-trace.json) kernel nodes. Neither is one GPU kernel. [Direct text proof](../results/live/board-b/chosen/qualification/trace-full.json) covers 48 cooperative launches on 48 speech steps, corroborated by [independent CUPTI](../results/live/board-b/chosen/qualification/cupti.json).

| Object | SHA-256 |
|---|---|
| Text extension | `de4538222dc5663dacba2ba02ff893be0df3e2cc3690331cd7f82985a5ea8431` |
| Audio extension | `71a953afec65677a2332ce45d798b9417d9d53a00aebc97cb8a7f2def6bab52d` |
| Text Nsight report | `5c07e8ec77210bb9c5e0aa9050c13466a21cfd794a58cc212f275ebb18f33712` |
| Fused encoder Nsight report | `f22f08b56622305712991e9245d9522059b642d54ecaa081e17bda606e09cb35` |

## Speech, not bursts

[One development excerpt](../results/live/board-b/chosen/development/480/report.json), 368–384 s of public AMI IN1001 A. Here the independent sender released 320 samples every 20 ms. Same final text, stops and IDs, 7 errors / 45 words and 38 usable endpoints per arm. The alignment is a proxy. Neither arm dropped a packet, missed 80 ms or built a whole-tick backlog. There is only one session, so no between-session interval.

| Same 480 ms delay | p50 / p95 / p99 word end → committed text, ms | p95 scheduled → delivery, ms | p99 scheduled → ID, ms |
|---|---:|---:|---:|
| HF text, eager SDPA audio | 873.48 / 1174.53 / 2040.15 | 36.99 | 39.60 |
| Fused audio, direct text | 861.99 / 1161.89 / 1831.62 | 19.41 | **19.89** |

The local 15 ms p99 goal was **missed** on these packets. The nominal continuation end is 120 samples (7.5 ms) before its containing packet is due. A separate cadence probe must not replace the primary packet choice. Neither the historical cyclic runs nor the early [vLLM WebSocket](vllm-live.md) and [audio.cpp CLI](audio-cpp.md) diagnostics are matched local word measurements.

### What changed when the sender delivered smaller packets?

[Matched 320- and 40-sample captures](../results/live/board-b/cadence/) were run separately on the same 16 s development excerpt. Holding the selected model, all IDs, 480 ms delay and stop fixed, the p99 scheduled-to-ID was 19.25 ms for 20 ms packets and 11.59 ms for 2.5 ms packets, with zero late ticks in either visit. The p95 committed-word latency moved only from 1161.02 to 1153.56 ms. This is a scheduling diagnostic, not a replacement for the primary 320-sample clock or evidence of a faster GPU kernel.

**Published build recheck** on B: [outside-checkout receipts](../results/live/board-b/package/) for `d6dbb708a17232048d2476b2d3917b0732c4cb13`. A fresh installation took 50.05 s from setup start through the first file check, with local model caches. The separate audio-op build, standalone streaming demo and unpaced checks completed from outside the installed tree. These are different binary hashes from the research screen.


## Further work, outside this comparison

A [separate time and traffic analysis](../experiments/direct-fill/README.md) checks a fill-only chronological view on CPU. A [text ring audit](../experiments/text-ring/README.md) checks host-side rollover and provides a patch to reject incomplete low-level prefixes. Neither changes the benchmark or establishes a speedup. The [gated scheduler](capacity.md) is for future authorized runs only; failed single-stream quality or tail latency stops admission.
