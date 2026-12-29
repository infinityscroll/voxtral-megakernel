# Voxtral Megakernel

## Get committed words during speech

**[Sender timing on a short live replay](experiments/clocked_audio/RESULTS.md): p99 from the required sample to host token fell from 17.73 to 10.33 ms.** Six paired passes on one 15.92 s clip with the installed Ordered4 v1 client and RTX PRO 6000 Server Edition. Send 200 samples first, then 320 at a time, if you [control capture](experiments/clocked_audio/capture.md). Same audio, IDs and text. This changed packet waiting time, not kernel speed or the 480 ms model delay. It does not measure word latency on the independent speakers below.

**[Same-client vLLM comparison](docs/wire-results.md): no matched-quality win.** At 480 ms on the RTX PRO 6000, native WebSocket deltas arrived 23.51% sooner at p95. Committed words arrived just 6.15 ms sooner (1,747.35 vs 1,753.50 ms), below the required 10 ms. vLLM 0.36.0 made one fewer error: 132 vs 133 in 1,004 words. A delta may be blank.

**[27 live speakers, matched 480 ms delay](docs/speaker-results.md):** p95 committed words arrived 13.03 ms sooner than the eager Hugging Face control (1,666.79 vs 1,679.82 ms). Same IDs, text, stops and 133/1,004 word errors. P95 scheduled tick delivery fell 49.75%, but scheduled-to-ID p99 was 19.57 ms, above 15 ms. The 320 and 400 ms settings did not clear the accuracy confidence limit; the 240 ms experiment failed with two speakers lacking any timed match.

On a warm RTX PRO 6000 Blackwell Server Edition, the [selected development path](docs/live-candidate.md) used **9.366 ms per tick** on a fixed speech burst. This is processing time, not word latency. Use `from vox.application import load_live; engine = load_live()` after [building the extra operators](docs/install.md#pro-resident-speech-path). The earlier eager configuration is available without that build.

[Install on Linux](docs/install.md) · [Actual clean install](docs/installed.md) · [Run the live client](docs/live.md) · [Four-cell comparison](docs/live.md#where-the-milliseconds-went) · [Raw records](results/live/) · [Host integrations](docs/clients.md)

`vox.online.LiveTranscriber` keeps weights and session state resident and delivers `partial`, `commit` and `final` callbacks. The [paced replay](examples/live_pcm.py) received six commits before the end of real 3.1 s speech on a warmed RTX PRO 6000. The [cold run](results/live/board-a/application/live.json) missed the live boundary. The 480 ms model delay is not service latency. The original completed-file API remains available.

**Hardware:** measured on RTX PRO 6000 Blackwell Server Edition, **not** desktop RTX 5090. GPU nodes in the audio graph and host delivery are counted separately from the one-kernel text decoder. Neither a timed burst nor a file result establishes a live latency win.

**The [continuous meeting](docs/meeting.md) did not qualify.** All four 15-minute visits finished with identical text and IDs and no missed deadlines. The faster client reduced p95 tick delivery by 45.9–46.9%, yet only 75.04% of reference words were timed matches, below the required 80%. A long series of blank IDs can keep a displayed partial from becoming a committed word.

## Earlier file and decoder study

**One direct CUDA launch per cached speech tick. Lowest median file latency of seven measured engines on a fresh 32-speaker test.** On one NVIDIA RTX PRO 6000 Blackwell Server Edition, the new kernel transcribed a file in **312.86 ms** at the median, versus **313.98 ms** for the fastest CUDA Graph and **684.72 ms** for stock HF eager text. All seven engines made identical decisions and produced identical text. The gain over the closest graph was **0.36%**, much smaller than the **54.31%** reduction versus stock.

The kernel runs all 26 Voxtral Mini 4B Realtime 2602 text layers in BF16, updates the KV cache, writes all 131,072 logits and selects the next token on device. The launch is for a **single cached step**, not for an entire recording. The comparison is local, batch one and greedy, not an inference server benchmark.

[File retest](docs/file-retest.md) · [Explore 32 speakers](docs/file-retest.html) · [First study](docs/report.md) · [Explore streaming](docs/explorer.html) · [Launch proof](docs/trace.md) · [How it works](docs/native.md) · [Optimization log](docs/optimization.md) · [Source revisions](docs/source-map.md) · [Status](VALIDATION.md)

## Use from Python

After [building the vectorized extension and preparing the weights](#run-it), run `source scripts/env.sh` in the checkout. Load one model per worker, then reuse it:

```python
from vox.transcriber import Transcriber

asr = Transcriber()
text = asr.transcribe_file("clip.wav")
# For an existing mono float32 NumPy array:
# text = asr.transcribe(samples, sample_rate=16000)
```

This adapter takes a **complete** mono 16 kHz clip of at most 30 seconds. It does not expose the continuous PCM benchmark as a microphone or network server. [Setup and parity check](docs/clients.md) · [Try RealtimeSTT, UltraEval-Audio or SpeechRecognition](docs/clients.md#try-a-client-integration) · [Whisper large-v3 counterpart](https://github.com/infinityscroll/whisper-megakernel).

## Independent file retest

The first kernel won the isolated decoder test but **lost on files by 2.57 ms**. After that result, we registered a [separate test](docs/file-retest-design.md), optimized short attention and host tensor checks, and selected the binary on the original calibration speaker. The new test used 32 disjoint LibriSpeech dev-other speakers. We reloaded the actual first binary alongside the new one. No engine was chosen using these files.

| Engine | Median file to text | New kernel’s reduction | New kernel faster on |
|---|---:|---:|---:|
| **New single launch** | **312.86 ms** | — | — |
| Captured 26 kernels | 313.98 ms | 0.36% | 31/32 |
| 26 direct launches | 316.56 ms | 1.17% | 32/32 |
| Original single launch | 318.71 ms | 1.84% | 32/32 |
| Compact 133/159-node graph | 319.40 ms | 2.05% | 32/32 |
| 159-node graph (primary control) | 320.31 ms | 2.33% | 32/32 |
| Stock HF eager text | 684.72 ms | 54.31% | 32/32 |

- **Predeclared test:** versus the 159-node graph that won the first file study, the paired 95% speaker-bootstrap interval for the median latency reduction was **1.98–2.55%**. The closest control was the captured layer implementation (secondary interval 0.05–1.04%). This is not a simultaneous significance claim about every control. The one exception was `6841-88294-0033` (2.235 s of speech): the captured graph’s five-pass median was 0.48 ms lower.
- **Quality:** 210.15 s of audio, one warmup then five timed rotated passes per arm and file. All **1,120** timed requests matched token IDs, stops and text. Each arm had 26 edits in 548 reference words (**4.74% WER**). Medians are across the 32 within-file medians. The clock includes reading audio through final text, not model load, packing or graph capture.
- **Evidence:** [raw timings](results/retest/files/timings.jsonl), [replay and cache checks](results/retest/correctness.json), [physical launch counts](results/retest/control-inventory.json) and [independent CUPTI repeat](results/retest/cupti.json). Both runs recorded one direct kernel on each of 48 speech steps. The new build matched the reference at every logged hidden, key, value and logit check. The original long streams below are **not** new-build measurements.

### What changed on the same decoder inputs?

The first build used 16 ordered shuffles to sum partial dot products at certain odd key counts. The new schedule transposes the partials into padded shared rows, lets one thread sum each row in the same order, and uses vector loads for contiguous dots. It also reads PyTorch tensor metadata natively instead of issuing Python attribute calls. The binding still checks every input. This is a combined change, not a causal estimate for any one instruction.

After the files, the new build won **60/60 randomized block medians** against each of the four original controls in a separate 30,000-event replay. Its pooled decoder medians were **4.775, 4.975 and 5.777 ms** for short, medium and full-window prefixes. Its paired advantage was **2.24%** against the separately calibrated 159-node graph, **0.87%** against the captured layers, and **1.62%** against the otherwise identical 26 direct launches. The much larger gap to stock cannot be credited to removing layer boundaries.

![The original and retested single launches versus the 159-node graph on the same short tape](docs/short-attention.svg)

The first binary won **0/20** short-block sums against the 159-node graph; the new one won **20/20**. It did not win every tail: short p99 still favored that graph, 4.928 vs 4.934 ms. [Same-tape analysis](docs/short-attention.md) · [Replay numbers, scope and counters](docs/file-retest.md#secondary-five-arm-replay).

## First frozen experiment

The original build reduced paired median decoder latency by **0.70%** versus the graph selected before evaluation (95% interval **0.66–0.72%**). The first three columns are pooled CUDA-event medians in milliseconds per cached step. The last column is the median across 32 warm per-file medians in milliseconds. Same model, precision and six-token delay, but different file speakers, clip lengths and difficulty. Do not compare absolute times or WER across the two studies.

| Engine | Positions 39–138 | 1,023–1,122 | 8,192–8,291 | File to text |
|---|---:|---:|---:|---:|
| Stock HF eager text | 10.679 | 10.633 | 14.497 | 1,026.29 |
| 159-node graph | 4.893 | 5.013 | 5.913 | **471.50** |
| Captured 26 kernels | 4.919 | 5.003 | 5.805 | 475.64 |
| 26 direct launches | 4.959 | 5.043 | 5.843 | 480.77 |
| **One direct launch** | **4.880** | **4.971** | **5.762** | 474.07 |

- **Measurement:** 30,000 event timings, 20 randomized paired blocks of 100 advancing positions per engine per context. Longer prefixes repeat real speech features and teacher IDs. The primary statistic uses matched block-median ratios, not ratios of the rounded numbers above. The selected graph captured the 26 cooperative ranges. Both graphs were measured.
- **Quality:** 480 timed transcriptions, one English dev-clean clip per validation speaker, three passes per engine after warmup. Same decisions (including controls), raw text and normalized WER in all five arms: **21 edits / 727 words = 2.89%**. This is the same original causal encoder in an offline file driver, not a timed comparison against a network service or the high-level `generate()` API.
- **End to end:** one launch reduced median latency by 53.81% versus stock, but **0.55% slower** than the 159-node graph, which won 23/32 files. On the short tape the single launch won all 20 block medians against that graph and lost all 20 sums of step times. [Why those differ](docs/positions.svg).
- **Proof:** Nsight and a separate direct CUPTI activity capture each recorded 48 cooperative `vox_step` kernels for 48 cached positions on real speech, versus 1,248 direct layer launches or 7,632 ordinary graph nodes. See the [profiler-version warning and independent checks](docs/trace.md). Every logged hidden state, new key, value and logit matched the pinned reference numerically in 124 replay records and 32 consecutive steps. Earlier failures are preserved, not averaged in.

![The savings associated with one cooperative launch](docs/decoder.svg)

The result is specific to this board, version stack and workload. It is not an RTX 5090 measurement, a first-in-the-world claim, or evidence that a single launch always beats graphs. All five 15-minute paced runs met all 56,250 scheduled deadlines with no drops and identical decisions. One launch and the selected graph had similar tick-to-ID medians (18.97 and 18.99 ms), with p99 of 22.01 and 21.56 ms. These runs do not establish a serving win. [Timeline and methods](docs/report.md#sustained-online-service). A separate, [preregistered control experiment](docs/file-retest-design.md) addresses the file loss without altering this comparison.

## Run it

**Offline audit, Python 3.12 standard library:**

```bash
scripts/cpu.sh
python3 -B -m vox.oracle
python3 -B -m bench.report --check
python3 -B -m bench.retest_metrics
python3 -B -m bench.file_report --check
python3 -B -m bench.retest_explorer --check
python3 -B -m bench.short_replay --check
```

**Try the new vectorized kernel on an existing Linux NVIDIA host** (SM 120, native CUDA 13.2.2, PyTorch 2.15.0+cu132, Python 3.12, C++20 and `uv`). Use a clean checkout and a fresh result path:

```bash
export VOX_RUN="$PWD/.runs/vector-demo"
scripts/setup.sh
source scripts/env.sh
source scripts/selected.sh
python -m vox.assets model
python -m vox.assets audio
VOX_FILE_POLICY=3 scripts/build.sh
python -m bench.device_smoke
python -m bench.demo --mode full --factor "$VOX_FACTOR"
```

This is a demo, not the full suite. For calibration, requalification and the independent comparison including the original binary, follow [the second study’s commands](docs/file-retest-reproduction.md). Do not reuse a live build directory across studies.

**Reproduce the first study** on a separate prepared GPU checkout with profiling permissions:

```bash
export VOX_RUN="$PWD/.runs/independent"
scripts/reproduce.sh
```

The wrapper downloads roughly 9.3 GB of public inputs, builds and qualifies the extension, runs both comparisons and schedules four 15-minute paced streams. It does not provision hardware. For setup, a single clip, individual stages, evidence verification, versions and limitations, use [the detailed commands](docs/reproduction.md). To view the self-contained interactive report, open `docs/explorer.html` in a browser.

**Sample from the real checkpoint:** “We never planned to meet, and when we met,” ([49 decisions, including nonprinting tokens](results/pro/demo/full.json)). Prefill supplies the first ID. Each later tick consumes one projected audio row and the previous ID; it is not a single launch for an entire utterance. Audio encoding, prefill, input staging and detokenization remain outside the kernel. See [the data contract](docs/contract.md).

[MIT license for original code](LICENSE) · [Models, data and dependencies](THIRD_PARTY.md) · [Prior art and its limits](docs/prior-art.md) · [Evidence map](results/README.md)
