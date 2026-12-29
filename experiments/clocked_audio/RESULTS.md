# Can an earlier first packet fix the 15 ms tail?

**Yes on this short replay.** All six aligned visits had p99 below 15 ms, compared with none of the six ordinary visits. The pooled p99 from the time the last required sample was due to the time a token ID reached the host fell **17.726 → 10.326 ms**. The paired reduction in time was **7.401 ms [6.697, 7.906]**. The model and kernels did not change. This is not word-end latency, a microphone measurement or a long-session result.

29 December 2026 UTC · one [RTX PRO 6000 Blackwell Server Edition](../../results/clocked_audio/host.json) · Voxtral Mini 4B Realtime 2602 BF16 · 480 ms model delay · cached CPU features, installed Ordered4 **v1**, direct 26-layer decoder. PyTorch 2.15.0+cu132, CUDA 13.2.86, driver 620.70.10. **Not RTX 5090.** [Frozen sender](https://github.com/infinityscroll/voxtral-megakernel/commit/21b4beffbcf16ced943f70dba000305973bba632) · [experiment design](README.md) · [raw clocks](../../results/clocked_audio/clocked/visits.jsonl) · [all statistics](../../results/clocked_audio/clocked/summary.json).

## Why 200 samples?

At 16 kHz, ordinary 20 ms packets end at multiples of 320 samples. The first steady decision needs samples through exclusive end **10,440**. A 320-sample sender releases that sample at 10,560, waiting for another 120 samples (7.5 ms). Send 200 first, then 320: now a packet ends at 10,440. Each next decision adds 1,280 samples, so the alignment holds. Both senders wait until samples are due **before** reading them. The final aligned packet is 120 samples on this recording. Prefill, at 9,000, is separate and still incurs 10 ms of rounding after alignment.

If you control the capture clock, try the [opt-in source example](capture.md). **Do not** split or timestamp an already received 320-sample packet to fake earlier availability. That example is synchronous and was tested with real Session windows and a stub backend; the measured sender is a separate process with a bounded queue, no feedback and its own monotonic deadlines. Neither changes the normal client.

## What the client actually saw

Times in milliseconds. Each line gives nearest-rank p50 / p95 / p99 pooled by arm. Prefill and 17 post-EOF decisions per visit do not enter the steady or commit statistics. A commit is one nonempty append-only text callback, not necessarily one word.

| Clock | Count per arm | Ordinary packets | Aligned packets |
|---|---:|---:|---:|
| Required sample due → host ID | 1,146 | 16.703 / 17.376 / 17.726 | 9.164 / 9.811 / **10.326** |
| Required sample due → completed tick delivery | 1,146 | 16.727 / 17.421 / 17.747 | 9.186 / 9.834 / 10.395 |
| Required sample due → commit receipt | 288 | 16.777 / 17.385 / 17.777 | 9.159 / 9.849 / 10.517 |
| Enabling packet ready → commit receipt | 288 | 8.532 / 8.972 / 9.074 | 8.506 / 8.938 / 9.324 |
| Begin service → host ID | 1,146 | 8.382 / 8.746 / 8.904 | 8.353 / 8.722 / 9.050 |

Packet-ready to commit p95 changed by **0.034 ms [−0.219, 0.209]**, while required-sample to commit p95 improved **7.536 ms [7.344, 7.701]**. Packet-ready to commit **p99 got worse** by 0.250 ms, with the interval spanning zero. The evidence supports less packet waiting, not faster compute. The 480 ms conditioning delay was not shortened. Medians for first prefilling ID were 49.04 vs 41.27 ms from its required sample, and for finalization 142.37 vs 141.95 ms from scheduled EOF (only six observations per arm).

| Pair | First arm | Ordinary p99 (ms) | Aligned p99 (ms) |
|---:|---|---:|---:|
| 1 | Ordinary | 17.631 | 9.930 |
| 2 | Aligned | 19.350 | 9.834 |
| 3 | Aligned | 17.760 | 12.599 |
| 4 | Ordinary | 17.646 | 10.534 |
| 5 | Aligned | 17.824 | 10.026 |
| 6 | Ordinary | 17.730 | 9.778 |

Every visit had 191 steady decisions. The slowest were **23.300 ms** ordinary and **14.814 ms** aligned. No ticks at or above 80 ms; zero dropped samples. Sender jitter peaked at 11.821 vs 2.347 ms; queue handoff peaked at 11.968 vs 11.297 ms. These are component maxima, not necessarily the same tick. No outlier removal. The 95% intervals resample six whole pairs 10,000 times, recomputing pooled percentiles with multiplicity. They measure within-visit repeat variation on the **same** 15.92 s [LibriSpeech dev-clean](https://www.openslr.org/12) debug clip (Panayotov et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), not uncertainty over speakers or machines.

## What was held fixed

* One 254,720-sample PCM stream per visit, 796 or 797 packets. Two untimed bursts preceded the 12 paced visits. Same received PCM digest, 209 decisions including prefill and drain, actual ID sequence, callback content, final text and audio-cap stop. One reusable encoder graph with 208 continuation replays per visit, 149 during fill. A graph replay is not one GPU kernel.
* The runtime was the [patched frozen Voxtral export](https://github.com/infinityscroll/voxtral-megakernel/tree/d6dbb708a17232048d2476b2d3917b0732c4cb13) and [public Ordered4 wheels](https://github.com/infinityscroll/audio.sass/releases/tag/ordered4-v0.1.0.dev1), not a rebuild of the latest Voxtral checkout or the separate Next experiment. [Build and stage hashes](../../results/clocked_audio/evidence.json) · [plan](../../results/clocked_audio/clocked/plan.json).
* Before timing, the [installed encoder](../../results/clocked_audio/proof.json) again matched independent HF SDPA at BF16 bits on 480 cyclic plus 48 separate real-speech continuations, including hidden and adapter states, convolution tails and all retained K and V. On the shorter 3.10 s file the live comparison matched eager with 49 decisions and six commits before EOF. An [outside-checkout demo](../../results/clocked_audio/demo.json) passed reuse, concurrent-use rejection and reopen. In that separate process, imports to first completed burst took 13.543 s with 16,972,614,656 bytes peak CUDA allocation. Not setup/download time or a steady-state latency.

## Check or repeat

With Python 3.12 and NumPy 2.2.6, from this checkout:

```bash
python -B -m experiments.clocked_audio.verify
```

This verifies the [archive](../../results/clocked_audio/INDEX.sha256), demo and replay bindings and reconstructs packet deadlines, coverage and paired effects. It cannot re-recognize audio from hashes or authenticate a machine. To measure again use the [fresh run instructions](README.md#run), not the archived demo. The next test should compare real capture sources on independent long speech at the same delay, through text-cache wrap, including acoustic word alignment and WER. This short result cannot change the [vLLM comparison](../../docs/wire-results.md) or the earlier long-session coverage failure.
