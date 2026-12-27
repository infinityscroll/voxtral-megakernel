# Independent retest: short attention and host checks

**Met: predeclared file test against the 159-node graph.** On 32 new LibriSpeech dev-other speakers, the retested single launch took **312.86 ms** per file versus **320.31 ms** for that graph. Its median was 2.33% lower. The paired 95% interval for **latency reduction** was [+1.98%, +2.55%]. Retested single launch had the lowest observed file median among all seven arms.

This is a **separate** experiment on the same RTX PRO 6000 Blackwell Server Edition. It does not overwrite the original [2.57 ms loss](report.md) or apply a fix retroactively to its paced results. The recordings, complexity and duration distributions differ. Compare engines within a cohort, not absolute milliseconds or WER from different cohorts.

## Fixed setup

[Study design](file-retest-design.md) · [locked protocol](../manifests/file-retest.json) · [cohort](../manifests/retest-audio.json) · [selection](../results/retest/selection.json) · [raw file rows](../results/retest/files/timings.jsonl).

The earlier diagnostic showed a loss on sums of 100 ticks despite a win on the block medians. The follow-up moved the original input checks into the native PyTorch tensor interface, preserving checks of current device, stream, shape, type, alignment, exact strides and nonaliasing. The extension does not retain raw pointers between calls. The only new mathematical scheduling choices concern small attention rows. Before holdout, the calibration speaker selected **vector** (padded transpose and vector loads for contiguous dots). The SHA-256 of the winner was fixed before qualification and evaluation.

| Calibration choice | Warm median ms | Eligibility |
|---|---:|---|
| native tensor checks only | 952.667 | Eligible |
| use global scores for longer odd rows | 952.532 | Eligible |
| padded transpose of strided dot partials | 944.904 | Eligible |
| padded transpose and vector loads for contiguous dots | 942.784 | Selected |

One common 16 kHz causal encoder pass, text prefill and greedy driver per file. Identical BF16 weights and precision. One warmup and 5 measured rotated passes per clip per arm, 1,120 timed transcriptions, 210.15 seconds of unique audio. The **incumbent** is the original, hash-checked single-launch extension reloaded with its original metadata checks. The compact graph captures 133 nodes through the 128-key short region and switches to the standard 159-node replay afterwards, without recapturing. The other 159-node graph always uses the original split.

## File-to-text results

Per-speaker medians across timed passes, then median and nearest-rank tails across speakers. RTF divides summed clip medians by total audio duration. Paired intervals resample 32 speakers 10,000 times using seed 1759. Positive percentages favor the new single launch; counts use strict wins. Intervals other than the 159-node comparison are secondary, not simultaneous inference.

| Engine | Median ms | p95 ms | p99 ms | RTF | Edits / words | WER | Full faster | Full reduction [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock HF eager | 684.72 | 2733.65 | 3045.62 | 0.1597 | 26/548 | 4.74% | 32/32 | +54.31% [+53.90, +55.13] |
| 159-node graph | 320.31 | 1252.37 | 1401.80 | 0.0739 | 26/548 | 4.74% | 32/32 | +2.33% [+1.98, +2.55] |
| Short graph (133/159 nodes) | 319.40 | 1251.68 | 1401.24 | 0.0738 | 26/548 | 4.74% | 32/32 | +2.05% [+1.78, +2.26] |
| 26-kernel graph | 313.98 | 1252.27 | 1403.33 | 0.0733 | 26/548 | 4.74% | 31/32 | +0.36% [+0.05, +1.04] |
| 26 direct launches | 316.56 | 1262.50 | 1414.33 | 0.0739 | 26/548 | 4.74% | 32/32 | +1.17% [+0.93, +1.86] |
| First single-launch binary | 318.71 | 1255.87 | 1407.34 | 0.0740 | 26/548 | 4.74% | 32/32 | +1.84% [+1.40, +2.59] |
| Retested single launch | 312.86 | 1241.94 | 1392.80 | 0.0727 | 26/548 | 4.74% | — | — |

Full-vs-incumbent reduction on these same new files: **+1.84%**. The new single launch made 2,964 decisions in a single pass. Match status: **PASS**, 0 recorded discrepancies. The reference uses the same pinned normalization and edit count as the original report. The follow-up is one combined intervention, not a causal attribution to one instruction.

## Requalification

155 real replay records and 32 consecutive own-cache steps. Largest measured absolute logit error 0; largest separate relative V error 0.000000. See [recorded numerics](../results/retest/correctness.json), [trace inventory](../results/retest/control-inventory.json), [independent counter](../results/retest/cupti.json) and [runtime](../results/retest/environment.json). The first release's Nsight version caveat also applies here.

| Engine | Kernels per cached demo tick | Recorded kernels | Speech ticks |
|---|---:|---:|---:|
| 159-node graph | 159 | 7,632 | 48 |
| 26-kernel graph | 26 | 1,248 | 48 |
| 26 direct launches | 26 | 1,248 | 48 |
| Retested single launch | 1 | 48 | 48 |
| Short graph (133/159 nodes) | 133 | 6,384 | 48 |

The retest used 564 resident CTAs of 256 threads, 80 registers per thread, 20,480 bytes static shared memory per CTA and 24 local bytes per thread. The first binary used eight local bytes per thread. A separate [Nsight Compute profile at position 39](../results/retest/profile/counters.csv) measured 6,862,665,728 bytes read and 12,167,680 bytes written at DRAM, 88.37% of peak sustained throughput. This profile is not a latency sample.

File-process PyTorch high-water marks: 15.97 GiB allocated, 16.43 GiB reserved. They include shared setup and all arms, not per-engine peaks. [Between-clip telemetry](../results/retest/files/telemetry.jsonl) has 32 samples. Clocks were not locked.

### Separate short online diagnostics

The high-level API, stock text and the new single launch agreed on 49 demo IDs with SDPA for the incremental audio encoder only. A 200-tick unpaced burst and a **separate** instrumented 200-tick CUPTI run used the five original engine types. Active s/h is the union of device kernel, copy and clear intervals across the online pipeline, scaled from 16 seconds of steady audio. It is not a wall-clock hour or a decoder event total. [Online samples](../results/retest/online-check.json) · [Activity counts](../results/retest/active.json).

| Engine | Burst decoder p50 ms | Burst service p50 ms | Active s/h |
|---|---:|---:|---:|
| Stock HF eager | 11.284 | 23.050 | 597.63 |
| 159-node graph | 4.981 | 16.677 | 497.67 |
| 26-kernel graph | 4.962 | 16.661 | 497.39 |
| 26 direct launches | 5.001 | 16.689 | 497.50 |
| Retested single launch | 4.924 | 16.671 | 495.61 |

## Secondary five-arm replay

After completing the protected file comparison, we repeated the original three-context protocol for the new build. This supplementary test does **not** add the incumbent or compact graph to the five-arm tape. Paired reduction versus the separately selected 159-node graph: **+2.24%** [+2.22, +2.25]. Same 60 randomized blocks of 100 steps per arm, 30,000 timed steps in total. All controlled IDs matched. [Event records](../results/retest/decoder/events.jsonl) · [Control selection](../results/retest/decoder/calibration.json) · [Short-step sums and host submission times](short-attention.md).

The interval above resamples paired blocks within each context, as in the [first protocol](report.md). These are **decoder CUDA events**, not file timings. The longer contexts use repeated teacher inputs. Each row pools 2,000 steps; p95 and p99 use nearest rank. Useful GB/s divides modeled BF16 traffic by event duration. Event seconds per audio hour scale the total event time to 45,000 nominal ticks, not a measured GPU busy time.

| Text positions | Engine | Median ms | p95 ms | p99 ms | Useful GB/s | Event s/h |
|---|---|---:|---:|---:|---:|---:|
| 39–138 | Stock HF eager | 10.7653 | 11.0542 | 12.6901 | 634.8 | 486.82 |
| 39–138 | 159-node graph | 4.8857 | 4.9111 | 4.9284 | 1,404.9 | 219.96 |
| 39–138 | 26-kernel graph | 4.8225 | 4.9644 | 4.9715 | 1,422.2 | 217.29 |
| 39–138 | 26 direct launches | 4.8607 | 5.0029 | 5.0166 | 1,410.5 | 219.09 |
| 39–138 | Retested single launch | 4.7754 | 4.9249 | 4.9339 | 1,435.9 | 215.22 |
| 1,023–1,122 | Stock HF eager | 10.6661 | 10.8236 | 11.8266 | 652.2 | 481.02 |
| 1,023–1,122 | 159-node graph | 5.0115 | 5.1466 | 5.1574 | 1,383.3 | 226.80 |
| 1,023–1,122 | 26-kernel graph | 5.0188 | 5.1108 | 5.1241 | 1,387.2 | 226.18 |
| 1,023–1,122 | 26 direct launches | 5.0576 | 5.1457 | 5.1597 | 1,376.8 | 227.88 |
| 1,023–1,122 | Retested single launch | 4.9754 | 5.0642 | 5.0770 | 1,399.3 | 224.22 |
| 8,192–8,291 | Stock HF eager | 14.5009 | 14.5111 | 14.5234 | 532.8 | 652.93 |
| 8,192–8,291 | 159-node graph | 5.9113 | 5.9394 | 5.9515 | 1,307.0 | 266.15 |
| 8,192–8,291 | 26-kernel graph | 5.8234 | 5.8460 | 5.8634 | 1,327.2 | 262.09 |
| 8,192–8,291 | 26 direct launches | 5.8594 | 5.8815 | 5.8931 | 1,319.2 | 263.69 |
| 8,192–8,291 | Retested single launch | 5.7774 | 5.8009 | 5.8153 | 1,337.8 | 260.02 |

| Paired control | Block medians won by one launch | Latency reduction [95%] |
|---|---:|---:|
| Stock HF eager | 60/60 | +55.61% [+55.49, +55.74] |
| 159-node graph | 60/60 | +2.24% [+2.22, +2.25] |
| 26-kernel graph | 60/60 | +0.87% [+0.85, +0.88] |
| 26 direct launches | 60/60 | +1.62% [+1.62, +1.65] |

There is no second wall-paced deployment claim. The original long-run evidence belongs only to the first engine. All results describe one device and one split, not a universal comparison with other serving stacks.

Execution revision `7f9c9db3be98c0c1d314f98d4ac9db659faddddd`. Retested extension SHA-256 `5e69bce15e9140f2a41fed4301d23a2e7389c27a90fdcb8e06bde5947356986c`; original `55ca84f6bdc83f84a21076393f91234ee3ca598641a59800e2e851ddbb86e896`.

Recheck locally: `python3 -B -m bench.retest_metrics` and `python3 -B -m bench.file_report --check`.
