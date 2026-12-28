# Live accented speech: the 480 ms comparison passed, the sweep did not

**13.03 ms earlier p95 committed words** versus the local Hugging Face control at 480 ms delay, with the same output for every speaker (paired 95% interval **11.77–80.58 ms**). P95 scheduled-to-delivery time fell **49.75%**. Cutting service time does not cut the model's lookahead or the time it waits for a textual boundary. This comparison is **local**, not vLLM, not a concurrent-stream test, and not a desktop result.

![Voxtral Realtime on one RTX PRO 6000: paired changes in word p95 and WER at 400 and 320 ms relative to 480 ms. Neither passes the 0.50 point WER upper limit. No paired word score at 240 ms.](speaker-curve.svg)

## Design

27–28 Dec 2026 UTC. One NVIDIA RTX PRO 6000 Blackwell Server Edition (board B). Voxtral Mini 4B Realtime 2602 `8160ae27f7475eb76809dc4ac296817a05fc60e8`, BF16 weights/cache/logits, FP32 reductions, no TF32. Batch one, English speech, Linux x86-64, driver 620.70.10, torch 2.15.0+cu132, CUDA toolkit 13.2.2. The [lock](../results/live/board-b/chosen/lock.json) pins revision `2094ed6f84cd4c0684527b2575b03c04357b4f19`, both binary digests and the [development selection](live-candidate.md). The 5090 has not been tested.

- **HF** `eager/stock`: original incremental processor, eager SDPA audio and HF decoder. **Fused** `fused/full/cached`: cached CPU mel frontend, preallocated exact-width graphs with fused primitives, direct 26-layer decoder. Both use the same marker/whitespace policy and the same scheduled input. First prefill and drain are excluded from steady ticks but included in actual receipt times.
- All 27 speaker-disjoint accented English items of the [pinned AlignBench VoxPopuli subset](live-corpus.md): 409.23 s, 11 accent labels, one speaker per clip. Each session has an independent monotonic sender: 16 kHz, 320 samples per packet, no read before its last sample. Four paired passes per delay, 108 requests per arm, **864 recorded requests**. Within each block, each arm went first 54 times; across row boundaries there were 84 Fused→HF, 83 HF→Fused and 24 of each self-transition. [Full order](../results/live/board-b/chosen/speakers/plan.json). The delay order is fixed, not randomized.
- Reconstruct each word's signed acoustic-end-to-committed-text time from the actual local callback. Take the median over four passes per timed word, then nearest-rank p95 over that arm's timed words. The 95% intervals resample paired speakers 10,000 times with seed 20261227; no token or request is an independent speaker. A difference of quantiles is not a quantile of differences. Missed words do not get invented timings. The physical launch proof comes from [separate profiles](live-candidate.md#what-the-separate-traces-establish), not an inference from these clocks.

## Committed text and recognition quality

All four repetitions of both paths produced identical IDs, text and stops **at each given delay**, including the failed configuration. Delay comparisons do not require the same text across delays. Count one transcript per speaker. WER is substitutions + insertions + deletions divided by 1,004 normalized reference words. Missing words are substitutions + deletions. There are 1,001 separately timed lexical ends, three untimed normalized pieces. Coverage uses all 1,004 reference words.

| Delay | Fused p50 / p95 / p99, ms | HF p50 / p95 / p99, ms | Edits (S / I / D) | WER | Timed (coverage) | Missing words |
|---|---|---|---|---:|---:|---:|
| [480 ms](../results/live/board-b/chosen/speakers/480/report.json) | 951.61 / 1,666.79 / 2,349.30 | 965.70 / 1,679.82 / 2,362.94 | 133 (30 / 6 / 97) | 13.25% | 876 (87.25%) | 127 |
| [400 ms](../results/live/board-b/chosen/speakers/400/report.json) | 871.80 / 1,587.21 / 2,281.25 | 885.88 / 1,602.97 / 2,294.03 | 124 (36 / 6 / 82) | 12.35% | 885 (88.15%) | 118 |
| [320 ms](../results/live/board-b/chosen/speakers/320/report.json) | 791.06 / 1,524.86 / 2,201.68 | 805.63 / 1,539.20 / 2,214.88 | 115 (31 / 5 / 79) | 11.45% | 893 (88.94%) | 110 |
| [240 ms](../results/live/board-b/chosen/speakers/failure.json) | **Unscored** | **Unscored** | 190 (30 / 5 / 155) | 18.92% | 818 (81.47%) | 185 |

**240 ms failed.** Its error and coverage counts above are post-failure descriptive totals, not a qualified aggregate. All 216 sessions reached the audio cap with no unread input, but two speakers had **no timed exact match**, in all four repetitions of both arms. `clip_019`: 33 reference words, 197 padding IDs in 197 decisions, no words. `clip_001`: 41 reference words, 129 padding IDs in 131 decisions, one unmatched word. Sixteen sessions failed the nonempty timing requirement. `word_score._unit` refused the paired estimate, exactly as registered. Overall coverage above 80% cannot cure a completely missing speaker. The original [failure receipt](../results/live/board-b/chosen/speakers/failure.json) stays in place, with no manufactured `240/report.json` or sweep `summary.json`. The three earlier blocks were already closed. No exceptions, substitutions or retries.

| Fused vs HF at equal delay | p95 saving, ms [95%] | Reduction | Speedup |
|---|---:|---:|---:|
| 480 | 13.03 [11.77, 80.58] | 0.78% | 1.008× |
| 400 | 15.75 [12.30, 64.88] | 0.98% | 1.010× |
| 320 | 14.35 [12.63, 59.60] | 0.93% | 1.009× |

**Keep 480 ms.** The 320 ms path saved 141.93 ms [59.11, 160.55] vs Fused at 480 ms; the observed WER change was −1.79 percentage points [−5.57, **+0.63**]. At 400 ms the saving was 79.58 ms [16.12, 108.10], WER change −0.90 points [−4.50, **+1.34**]. Both upper limits exceed the predeclared +0.50 point allowance. Neither delay is admitted despite fewer observed errors and deletions. This is inconclusive accuracy preservation, not evidence that either is worse. Across delays there were 871 common timed endpoints at 320 vs 480 and 868 at 400 vs 480. Do not promote a delay from the point estimate alone.

## How much was processing?

| Delay | Path | Mean service | ID p99 / max | Delivery p95 | First partial p50 | First word p50 | EOF→final p95 | Last word end→final p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 480 | Fused | 9.76 | 19.57 / 21.67 | 19.13 | 1,149.23 | 1,310.05 | 181.64 | 1,360.26 |
| 480 | HF | 23.98 | 42.29 / 57.22 | 38.07 | 1,161.70 | 1,328.50 | 466.73 | 1,590.51 |
| 400 | Fused | 9.79 | 19.54 / 20.82 | 19.15 | 1,069.14 | 1,230.14 | 172.41 | 1,351.13 |
| 400 | HF | 24.15 | 39.83 / 50.14 | 37.33 | 1,082.05 | 1,246.94 | 405.85 | 1,571.39 |
| 320 | Fused | 9.85 | 19.59 / 22.95 | 19.24 | 989.68 | 1,149.89 | 162.61 | 1,341.25 |
| 320 | HF | 24.69 | 39.09 / 48.11 | 37.28 | 1,002.39 | 1,169.01 | 400.78 | 1,528.68 |

All times in ms. ID and delivery start at nominal required sample availability, including the 7.5 ms steady packet rounding; service starts at tick entry. First events start at source origin. Delivery includes actual synchronous text handling, not publication of an unchanged string as a new word. Timed steady IDs per arm: 19,640 / 19,748 / 19,856 for 480 / 400 / 320. Zero IDs or deliveries over 80 ms in those three blocks. The p99 under 15 ms target failed. Zero backlog, zero revisions and a matched word before EOF in all 108 visits per arm at each of those settings. Completeness and packet-continuity checks passed; no independent network acknowledgement is implied.

The 480 ms delivery reduction was **49.75% [48.61, 51.47]** (1.990×). At 400 and 320 ms: 48.72% [48.28, 49.38] and 48.40% [47.94, 48.93]. These are [post-study paired speaker intervals](word-score.md#secondary-intervals-for-pooled-delivery-tails), not the external stretch comparison. At 480 ms the fused p99 packet jitter was 1.16 ms; p99 packet-ready to tick entry was 0.46 ms. Paced wall RTF from source origin through synchronized request completion was 1.012 vs 1.026. It includes real playback, not an offline throughput ratio.

The first three blocks took 3,404.26 / 3,399.38 / 3,396.84 s wall, of which 6.92 / 6.21 / 6.29 s were initialization, respectively. The shared resident harness peaked at 16.24 GiB reserved by PyTorch, not per-stream memory. At 480 ms the median pre-request clocks were 2,362 MHz SM and 12,481 MHz memory in each arm and median temperatures were 41.27 °C (Fused) and 41.65 °C (HF). These are samples, not clock locking. [The separate continuous meeting](meeting.md) failed both quality coverage and the 1.2 s capacity tail limit. No density inference.

## Rebuild the evidence

```bash
# Standard library, full checkout. No speech or checkpoint downloads.
python3 -BS scripts/check-live.py
python3 -BS -m bench.speaker_audit
python3 -BS -m bench.speaker_figure --check docs/speaker-curve.svg
root=results/live/board-b/chosen/speakers
for d in 480 400 320; do
    python3 -BS -m bench.delivery_intervals "$root" --delay "$d" || exit 1
done
```

`bench.speaker_audit` must reproduce **the same aggregate failure** after verifying the three original reports, scores, raw clocks, speaker order, stops and all admission tests. A successful *audit* never promotes the failed study. The unchanged `bench.live_speakers check` refuses a failed attempt. For the original audio checks and new hardware commands see [speaker protocol](live-speakers.md) and [input verification](live-corpus.md). [905 indexed files](../results/live/board-b/speakers-index.json), including every JSON request, all 27 reference arrays, warmups, telemetry, setup and errors.

Attribution: European Parliament audio via [VoxPopuli](https://aclanthology.org/2021.acl-long.80/) (CC0), Meta AI; Descript [AlignBench v1.0](https://huggingface.co/datasets/descript/alignbench/tree/acd5f1fda6ae5e5da29bf23bba474a0899d6ffb2), Vaidya et al., [FuseAlign](https://arxiv.org/abs/2609.33650), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Consensus word ends converted to exclusive 16 kHz offsets. No recordings, weights or private audio in this bundle.
