# Live speech from a resident Voxtral session

**[27-speaker PRO results and the failed 240 ms aggregate](speaker-results.md)** · Keep six ticks (480 ms). [Head-to-head with vLLM](wire-results.md): earlier network deltas but one more word error, using the same WebSocket client.

**Current development screen:** [9.366 ms mean service on the timed 200-tick tape](live-candidate.md). This is not a word-latency or 5090 claim.

**Start with `vox.application.load_live()` for words during speech.** It returns the same resident `LiveTranscriber` after checking hardware and build. The factory chooses fused audio and cached features on the tested 480 ms direct PRO path. Raw constructors and the 5090 candidate still start with eager audio and processor features. Use `vox.transcriber.Transcriber` for [completed audio](clients.md). One live application tick includes the frontend, audio encoder, adapter, decoder and host delivery. Only the cached **text decoder** has the one-direct-launch property. Neither the audio path nor a graph launch is one GPU kernel.

**Wall-paced meeting result:** [Zero missed steady deadlines, insufficient timing coverage](meeting.md). The measured service gain is not a commitment-latency guarantee. Use the [selected build instructions](live-candidate.md) for the full fused comparison. The procedure at the bottom of this page reproduces the earlier development screen.

[Outside-checkout rehearsal](installed.md): clean build of the recommended factory, actual callbacks, exact archive and the original offline API checked separately.

## Reproduce the first visible words

Use the [pinned Linux image and independent source package](install.md) or a full checkout. On the development card, with one visible RTX PRO 6000 Blackwell Server Edition and the tools in that guide:

```bash
export VOX_DATA=/absolute/path/to/vox-cache VOX_ROLE=development
export VOX_FILE_POLICY=3 VOX_FACTOR=3 VOX_PHASES=0
scripts/setup.sh && scripts/build.sh
scripts/dist-python.sh -m vox.assets model
scripts/dist-python.sh -m vox.assets audio
scripts/doctor.sh --role "$VOX_ROLE"
scripts/audio-ops.sh build
VOX_RUN="$PWD/.runs/check-ops" scripts/audio-ops.sh check --trials 32
scripts/dist-python.sh examples/live_pcm.py --require-commit "$VOX_DATA/audio/174-84280-0009.flac"
```

The last command reads a packet at its scheduled end, not the whole recording at the start. It warms on generated silence and resets before the public recording. `--cold` skips warmup. `--require-commit` fails if the first nonblank commit arrives after the **sender's** last sample, even if the consumer is backlogged. The doctor checks actual loaded code and device; the default compiler policy `-1` does **not** imply policy 3. Use `VOX_ROLE=release` and the desktop [preflight](install.md) only on an actual 5090. These PRO results do not validate it.

```python
from time import monotonic_ns
from vox.application import load_live

engine = load_live()

def receive(event):
    at = monotonic_ns()                 # application receipt, including control-token gaps
    if event.kind == "commit":          # append event.text, including its spaces
        print(at, event.audio_samples, repr(event.text), flush=True)

with engine.create_streaming_session(on_text=receive) as stream:
    for mono_float32 in packets:        # 16 kHz, small buffers (e.g. 320 samples)
        stream.accept_audio(mono_float32, 16000)
        stream.decode()
        if stream.get_result().final:
            break
    result = stream.finish()            # idempotent, right padding + drain
    print(result.text, result.stop_reason, result.unconsumed_samples)
    stream.reset()                      # reuse for the next utterance before closing
```

`partial` replaces the unfinished suffix. `commit` appends stable text. `final` carries the entire stripped transcript, **not** an extra delta. A callback runs synchronously: use a bounded downstream queue and explicitly handle a slow client. `BufferError` rejects the **entire** input chunk; decode and split/retry without dropping samples. The default queue holds 32,000 samples including overlap. Invalid rate, layout or nonfinite PCM fails before mutation. Stop feeding on EOS. Check `unconsumed_samples`, especially on cancellation. An absolute-position overflow is an error, never a rewind. One open session per engine by default. Concurrent calls into a session are rejected, except that `cancel()` may signal an in-progress step. Create and reset a session only on a healthy stream. See the [separate RealtimeSTT example](realtime-host.md) for cross-process integration.

**Clock.** An in-memory processor config binds 480/400/320/240 ms to 6/5/4/3 ticks. At 480 ms the prompt is 39 positions, first window 9,000 samples, subsequent windows 1,680 samples every 1,280. The left history, right pad, prefill, time conditioning, feedback ID, four encoder positions per tick and 8,192-position text ring all advance together. Nonprinting tokens count. UTF-8 fragments remain buffered. With no early EOS a nonempty utterance yields `ceil(samples / 1280) + 10` decisions. There is no 30 s reset. The 480 ms delay is **not** total word latency.

## Development evidence · 2026-12-27 UTC

One RTX PRO 6000 Blackwell Server Edition per visit, BF16 Voxtral Mini 4B Realtime 2602 at `8160ae27f7475eb76809dc4ac296817a05fc60e8`, Linux, driver 620.70.10, CUDA 13.2.2, torch 2.15.0+cu132. A GPU pause changed the physical device. **A and B are never pooled**. The public 3.10 s LibriSpeech debug clip is a demo, not a speaker study.

- A: [`7ab747a`, cold](../results/live/board-a/application/live.json) missed all 31 deadlines. First commit 3339 ms, already past EOF. [Warm](../results/live/board-a/application/warm.json): first partial 1237 ms, first commit 1479 ms, six commit deltas before acoustic EOF, 0/31 late, scheduled-to-ID p99 29.23 ms including packetization. Same final text: “We never planned to meet, and when we met,”. Printing enabled, 17 drain decisions separate. No under-15-ms claim.
- B: [`55e6da5`, standalone replay](../results/live/board-b/qualification/client.jsonl) with silence warmup delivered the first commit at 1475.5 ms and six before EOF. All 49 decisions and the final text are accounted for. [Direct decoder audit](../results/live/board-b/qualification/trace-full.json): 48 cached steps, separate from prefill, audio, staging and readback. [Intermediate control](../results/live/board-b/proof/paired.json): 13 pairs, direct and captured. [Separate audio trace](../results/live/board-b/proof/audio-graph-trace.json): 1,802 kernel nodes **per replay**, not one kernel.
- A: an [independent clean source archive](install.md) at `b7388420ccb455a57c34ea937a5ab8da7c0f1008`, archive SHA-256 `dcfc08abc007043ffbd44faf0fc0ec7ef3d1072cfa5e55eb090fe827d257ba7d`, was built and run from outside the checkout with preverified caches. From start of setup through the first file check: [43.21 s](../results/live/board-a/install/voxtral-times.txt). [File/PCM](../results/live/board-a/install/voxtral---transcribe.json) and [unpaced stream](../results/live/board-a/install/voxtral---stream.json) doctor entry to first final text: 9.96/10.37 s including load and verification. Peak PyTorch allocated 15.53/15.62 GiB, device used **after** checks 16.71/16.77 GiB. These are not warm, paced or current HEAD timings.

### Where the milliseconds went

[Historical reconstruction](../results/live/history.json): the 16.67 ms burst service minus 4.94 ms of decoder events left 11.73 ms, **not** an encoder measurement. The [frozen plan](../manifests/live-study.json) uses 12 paired blocks × four arms × 200 advancing ticks from identical cyclic debug PCM. Each arm matched the stock IDs and final text. No prefill, setup, or drain in tick means. Metric below: median of per-block means, milliseconds. Columns split the same 200 ticks by attention-window fill. The full-window-only graph leaves 149 eager calls.

| GPU | Audio / decoder | All 200 | First 149 | Last 51 |
|---|---|---:|---:|---:|
| A | Eager / captured 26 | 17.211 | 17.232 | 17.092 |
| A | Eager / direct | 18.034 | 17.762 | 18.705 |
| A | Graph / captured 26 | 15.977 | 17.421 | 11.852 |
| A | Graph / direct | 16.500 | 18.147 | 11.807 |
| B | Eager / captured 26 | 16.228 | 16.127 | 16.486 |
| B | Eager / direct | 15.819 | 15.759 | 16.139 |
| B | Graph / captured 26 | 15.146 | 16.326 | 11.653 |
| B | Graph / direct | 14.999 | 16.152 | 11.615 |

[Board A paired results](../results/live/board-a/cells-matrix/summary.json), `ab667aa06213910a3952ba04d8abd1ad4c08749d` with the `c0c772e` driver; [B paired results](../results/live/board-b/cells-matrix/summary.json), `55e6da59e3574533a2860ede054a357b64390757`. Positive reduction = `1 − candidate/baseline`. 95% paired-block bootstrap intervals, 10,000 draws, seed 20261227. This is development calibration, not a population estimate.

| Change | A reduction [95%] | B reduction [95%] |
|---|---:|---:|
| Direct instead of captured 26, eager audio | −4.78% [−9.32, 1.34] | +2.52% [−0.16, 6.04] |
| Direct instead of captured 26, graph audio | −3.27% [−9.04, 4.36] | +0.97% [−1.61, 2.29] |
| Graph audio, captured 26 | +7.17% [−2.86, 14.38] | +6.67% [5.03, 10.33] |
| Graph audio, direct | +8.50% [4.27, 13.12] | +5.18% [3.43, 7.61] |
| Eager/captured 26 → graph/direct | +4.13% [−4.04, 10.60] | +7.57% [4.63, 11.77] |

The reproducible opportunity was audio submission, not a demonstrated all-layer decoder win. In a **separate instrumented** A [eager/direct capture](../results/live/board-a/critical/eager-full.profile.json), host encoder scope averaged 19.31 ms vs 5.73 ms of encoder device activity. In [graph/direct](../results/live/board-a/critical/graph-full.profile.json) these were 12.39/5.57 ms and, after fill, 0.25/5.88 ms. Post-fill decoder GPU activity averaged 5.00 ms, host readback 11.19 ms, overlapping both. Do **not** sum those intervals. No exported device activity was unassigned in the four audits. Nsight reported possible partial collection and driver compatibility warnings; [CUPTI counts](../results/live/board-a/qualification/cupti.json) are independent. See [trace attribution](live-profile.md).

Padding all histories to 753 keys [failed](../results/live/board-a/probe-padded/audio-graph.json) at 160 encoder rows. It is excluded from the application. [Exact lengths](../results/live/board-a/probe-exact/audio-graph.json) passed all 352 real-PCM ticks, including every retained K and V, at the cost of 150 private captures and 5.80 seconds of one-time setup. The optional `fused` mode needs its own binary and proof. It preserves the logical key count and aligns the **mask storage stride**, not the attention length ([ATen 2.15 source](https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/transformers/attention.cpp#L594-L633)).

### Subsequent development checks on B

* A separate [200-window feature check](../results/live/board-b/retained-pilot/features.json) timed STFT through BF16 device input, including transfer and synchronization. Processor 0.250 ms mean, cached CPU 0.101 ms (all inputs identical), CUDA 0.120 ms. CUDA changed 109 BF16 bins in 75 windows and is diagnostic-only. Keeping the logical attention shape and sharing only **intra-graph scratch within one session** is permitted by [PyTorch's graph memory rules](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/notes/cuda.md#L1836-L1844). Mutable history is external to the pool, the borrowed projection is consumed before the next replay, and banks never run concurrently on the same storage. The initial attempt to keep separate complete banks for each of four serial arms failed the 30 GiB budget. Do not count that as a timing result.
* [4,096 direct and replay probes](../results/live/board-b/fused-eval/audio-ops.json) passed; the finite SiLU sweep, RMS intermediate statistics and signed zero are included. Memcheck, synccheck and racecheck reported no errors in the small diagnostic. The new [real 352-tick check](../results/live/board-b/fused-encoder/audio-graph.json) at `2487449d70e9ecc2d1dea863dcf9f85bb51e126d` used this same pinned operator. [867 kernel nodes per replay](../results/live/board-b/fused-encoder/audio-graph-trace.json), down from 1,802. This is a node count, **not** a 52% speedup. Subsequent pool changes require their own validation.
* [Real vLLM 0.36.0](../results/live/board-b/vllm/combined/) with native BF16 weights and `FULL_AND_PIECEWISE` requested, 8 GiB KV budget. [Warm FLAC over loopback](../results/live/board-b/vllm/combined/warm.json): first partial 1231.63 ms, first commit 1551.69 ms, 49 completion tokens, six commits before scheduled EOF. [Development AMI slice](../results/live/board-b/vllm/combined/slice.json), 368–384 s on IN1001 A: 7 edits / 45 words, 38 timed matches, latency p50/p95/p99 893/1244/1868 ms, 210 output deltas. This is **network** delivery with a whitespace-based commit rule. Those unprofiled requests cannot establish local service, tick-to-ID deadlines or actual graph execution by themselves. No matched win from these records.

### GPU host checks

[Board B records](../results/live/board-b/hosts/) and [provenance](../results/live/board-b/host-index.json). The proposed RealtimeSTT final-utterance factory and registered UltraEval subprocess returned the same texts on two 16 kHz debug recordings. Host and client PCM hashes matched, including WAV/FLAC round trips. UltraEval English WER: 0/59 on this small offline check. SpeechRecognition’s external `local_pcm` plugin matched native file output on the first utterance. A **separate** streaming example used the actual RealtimeSTT session types on SoundFile 0.13.1 and a 0.14.0 worker. First commit at 1481 ms, six commit deltas before 3100 ms EOF, 49 decisions. It used a synchronous feeder, not the independent study clock. No full microphone, GUI, merge or adoption claim. See [host setup](realtime-host.md) and the [shared offline verifier](https://github.com/infinityscroll/whisper-megakernel/blob/main/docs/host-integrations.md).

### Resident comparison on the second card

[All 9,600 unprofiled measurements](../results/live/board-b/resident-v3/) from the qualified `55e6da5` engine and `50d1c2d` driver. One idle device, same tape and balanced 12 blocks, all IDs and transcripts equal to stock. One bank per audio implementation **not per variant**, never in concurrent use. The earlier over-budget pilot and a compiler-loaded smoke were not timed for this comparison.

| Audio / decoder / frontend | Overall mean ms/tick | Median of block means, ms | Pooled p99, ms |
|---|---:|---:|---:|
| Full-window graph / direct / processor | 14.647 | 14.519 | 17.826 |
| Exact bank / direct / processor | 11.020 | 11.010 | 11.821 |
| Exact bank / direct / cached CPU | 10.822 | 10.804 | 11.495 |
| Exact bank / captured 26 / cached CPU | 10.854 | 10.842 | 11.529 |

Exact shapes alone cut service by 24.17% [23.65, 24.97]. Cached CPU features added 1.87% [1.65, 2.29] vs exact/processor. Combined: 25.58% [25.09, 26.38]. Switching from direct to captured 26 with both changes: −0.34% [−0.42, 0.03]. These paired-block intervals do not measure word latency and the overall means still miss 10 ms. Recheck with `python3 -B -m bench.resident --check --out results/live/board-b/resident-v3`.

With a later private shared scratch pool, a [ten-utterance isolation test](../results/live/board-b/pool-isolation/interleave.json) on `2094ed6` matched serial HF, including a one-sample buffer, noise, silence, two interleaved sessions, cancellation and reset. The sessions shared read-only weights, not mutable storage. This was not a stream-count or timing trial. No natural EOS occurred in these ten trials; cancellation and EOS are distinct cases.

The [vLLM diagnostic](../results/live/board-b/vllm/worker-trace/nodes.json) recorded 209 worker graph submissions, each containing 783 kernels and two 6,144-byte device copies, plus 13,030 kernels outside. Combined device activity across that instrumented slice was 1,745 ms. The initial audit rejected the compact copy node ordinals. In this export the kernel records encoded the graph ID in the high word; D2D records stored only 390 and 784. Assign those **only** to the unique same-process, same-correlation, same-device/context graph and require the resulting 785-node set to be complete and identical. The launch evidence stands apart from unprofiled latency and the 11 profiler warnings, including CUDA-driver compatibility and possible incomplete collection. A server flag or a graph creation log alone would not establish replay.

## Independent reproduction commands

Full checkout, pinned environment and caches as above, new directories. Never mix builds or boards. On CPU start with `scripts/cpu.sh` and `python3 -B -m bench.live_history --check`.

```bash
export VOX_STUDY="$PWD/.runs/new-live" VOX_CORPUS="$VOX_DATA/word-audio"
scripts/live-study.sh qualify         # builds, sanitizers, numerical checks, direct/graph audits
scripts/live-study.sh graph           # 352 continuations and node-level trace
scripts/live-study.sh cells           # pilot then complete predeclared 2×2
scripts/live-study.sh exact           # exact-width parity and replay
scripts/live-study.sh resident        # pilot + 12 blocks; includes frontend check
VOX_RUN="$VOX_STUDY/trace" scripts/live-trace.sh exact full cached
scripts/live-study.sh isolation --audio exact --decoder full --frontend cached
```

Optional: `scripts/live-study.sh fused` checks the new primitives, sanitizers and full encoder. Use a new study directory for a different screen. See [aligned recordings](live-corpus.md), [word scoring](word-score.md), [freezing and evaluating speakers](live-speakers.md), [external baseline coverage](competitors.md), [vLLM wire protocol](vllm-live.md), [audio.cpp](audio-cpp.md), and the [separate historical replication](replication.md). No automatic download of private data or fallback to a different engine. Raw client, block, qualification and timing records are indexed under [A](../results/live/board-a/index.json) and [B](../results/live/board-b/index.json). Full profilers and model files are not distribution inputs.
