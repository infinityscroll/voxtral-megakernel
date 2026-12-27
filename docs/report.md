# One cooperative launch vs a tuned CUDA Graph

**NVIDIA RTX PRO 6000 Blackwell Server Edition · Voxtral Mini 4B Realtime 2602 · BF16 · batch one.** The single launch had the lowest pooled median in all three contexts. Against the calibrated 26-kernel graph, the paired median event-time ratio was **0.99302**, a **0.70% reduction** (95% paired interval 0.66–0.72%). That is the isolated step effect, not a service, quality or hardware-independent claim.

![Matched block savings on one PRO 6000](decoder.svg)

## What was measured

Each step starts with the previous ID and an already projected audio row. It ends with the updated 26-layer KV ring, all 131,072 BF16 logits and the next greedy ID. Input staging, prefill, audio computation, host readback and detokenization are outside this isolated measurement. The same-stream event pair spans the **entire** step, including all 26 calls when applicable. Event elapsed time includes device gaps, including any starvation by the host, and is not a sum of busy intervals.

20 randomized blocks × 100 changing positions × 3 contexts × 5 arms = **30,000 timed steps**. Each block starts at its bucket's identical restored teacher prefix. Longer histories repeat real projected rows and reference IDs; they are synthetic continuations, not natural utterances. The tape is fixed across blocks. Every arm advances the position each tick. The [raw event log](../results/pro/decoder/events.jsonl) agreed on all teacher-forced IDs. The separate [calibration file](../results/pro/decoder/calibration.json) selected the graph on speaker 84 before evaluating a different speaker. Both graphs remain visible.

### Latency and traffic per tick

Each row pools 2,000 events. Median averages the middle pair, p95/p99 are nearest rank. Useful GB/s is total modeled BF16 matrix, head and unique KV bytes divided by total event time (decimal units). Event s/h = sum of decoder event seconds scaled to 45,000 nominal 80 ms ticks. It is **not** the entire audio pipeline’s GPU usage.

| Context | Engine | Median ms | p95 ms | p99 ms | Useful GB/s | Event s/h |
|---|---|---:|---:|---:|---:|---:|
| 39–138 | Stock HF eager | 10.679 | 10.868 | 11.814 | 641.4 | 481.8 |
| 39–138 | 159-node graph | 4.893 | 4.919 | 4.939 | 1,403.1 | 220.2 |
| 39–138 | 26-kernel graph | 4.919 | 5.151 | 5.174 | 1,391.0 | 222.2 |
| 39–138 | 26 direct launches | 4.959 | 5.189 | 5.213 | 1,380.4 | 223.9 |
| 39–138 | Single launch | 4.880 | 5.114 | 5.136 | 1,401.4 | 220.5 |
| 1,023–1,122 | Stock HF eager | 10.633 | 10.804 | 11.906 | 653.8 | 479.9 |
| 1,023–1,122 | 159-node graph | 5.013 | 5.150 | 5.159 | 1,382.9 | 226.9 |
| 1,023–1,122 | 26-kernel graph | 5.003 | 5.089 | 5.103 | 1,391.9 | 225.4 |
| 1,023–1,122 | 26 direct launches | 5.043 | 5.130 | 5.145 | 1,380.9 | 227.2 |
| 1,023–1,122 | Single launch | 4.971 | 5.058 | 5.069 | 1,401.1 | 223.9 |
| 8,192–8,291 | Stock HF eager | 14.497 | 14.512 | 14.530 | 532.9 | 652.8 |
| 8,192–8,291 | 159-node graph | 5.913 | 5.940 | 5.951 | 1,306.8 | 266.2 |
| 8,192–8,291 | 26-kernel graph | 5.805 | 5.827 | 5.836 | 1,331.4 | 261.3 |
| 8,192–8,291 | 26 direct launches | 5.843 | 5.866 | 5.879 | 1,322.7 | 263.0 |
| 8,192–8,291 | Single launch | 5.762 | 5.786 | 5.800 | 1,341.2 | 259.4 |

### What did removing the layer boundaries buy?

Each paired observation divides the single-launch block median by that control’s block median. We report 1 minus the median of those ratios, not a ratio of pooled medians. Intervals resample whole matched blocks **within** each context, 10,000 draws, seed 1759. Only the calibrated graph comparison is primary; other rows are explanatory. The interval measures repeatability on this machine and input, not speaker, board or model variation.

| Control | Full faster in paired blocks | Paired reduction | 95% interval |
|---|---:|---:|---:|
| Stock HF eager | 60/60 | 54.34% | 54.19–54.47% |
| 159-node graph | 60/60 | 0.84% | 0.84–0.85% |
| 26-kernel graph (primary) | 60/60 | 0.70% | 0.66–0.72% |
| 26 direct launches | 60/60 | 1.42% | 1.41–1.44% |

Absolute paired median savings relative to the selected graph: **34.5, 32.1 and 42.9 µs** in the short, medium and full-window blocks. The 26-direct-call row uses exactly the same compiled range and intra-layer fusion as `full`. The much larger stock difference also includes the entire native implementation, cache representation, precomputed delay scales and host dispatch. It cannot be credited to crossing layers.

**Exception:** short-context p99 was 5.136 ms for the single launch but 4.939 ms for the ordinary graph. Its nominal short-context event seconds per hour were also lower. The short tape crosses the 128-key local-attention boundary. A median win does not imply a tail or throughput win.

### Physical counters and run conditions

A separate, clock-unlocked Nsight Compute run at position 39 recorded **6,863,544,832 DRAM bytes read and 11,232,000 written**, 88.53% of the profiler’s peak sustained DRAM throughput and 49.64% active warps. Long-scoreboard and barrier stall metrics were 59.03% and 29.64% per active warp. These are not fractions of wall time that could simply be removed. [Counter export](../results/pro/profile/counters.csv) · [traffic definition](contract.md).

Across 60 between-block telemetry samples: SM clocks 2347–2422 MHz, memory 12481–12481 MHz, power 223–378 W, temperature 40.4–52.9 °C. No clock lock or assertion of exclusive host resources. Process-wide PyTorch high-water marks were 17.27 GiB allocated and 23.57 GiB reserved; sampled device memory reached 24.53 GiB. These are not isolated per-engine peaks or proof of desktop compatibility.

## Offline file-to-text and word errors

**PASS** on 32 validation clips from 32 distinct speakers, 256.54 seconds of English LibriSpeech dev-clean. This is a within-corpus pilot, not LibriSpeech test-clean. One warmup and three rotated timed passes per engine and clip (480 timed files). Each fresh request includes disk read, FLAC decode, feature computation, a common causal full-file encoder pass, adapter, text prefill, all greedy steps, stop checks and decoding to text. Synchronize before starting and after completion; file writes are out. Model initialization and packing are excluded. `stock` uses the original HF text modules inside this same driver, **not** the high-level streaming `generate` call.

Report the median across per-clip medians; tails use nearest rank over clips. The real-time factor is summed per-clip medians divided by summed audio time. Savings compare the two medians; brackets are exploratory paired speaker bootstrap intervals (10,000 resamples). Positive favors `full`. With 32 clips p99 is the slowest clip.

| Engine | Median ms | p95 ms | p99 ms | RTF | Word errors | WER | Full faster on | Full reduction [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock HF eager | 1,026.291 | 2,357.676 | 3,367.650 | 0.1565 | 21/727 | 2.89% | 32/32 | +53.81% [+53.39, +54.36] |
| 159-node graph | 471.500 | 1,082.774 | 1,550.399 | 0.0718 | 21/727 | 2.89% | 9/32 | -0.55% [-0.73, -0.03] |
| 26-kernel graph | 475.643 | 1,088.288 | 1,559.699 | 0.0722 | 21/727 | 2.89% | 32/32 | +0.33% [+0.22, +0.43] |
| 26 direct launches | 480.774 | 1,099.792 | 1,576.435 | 0.0730 | 21/727 | 2.89% | 32/32 | +1.39% [+1.28, +1.53] |
| Single launch | 474.071 | 1,085.514 | 1,556.547 | 0.0720 | 21/727 | 2.89% | — | — |

Exact agreement across all timed repetitions, including control IDs and raw text. The single-launch engine made 3,543 decisions across one pass. Corpus WER sums Levenshtein word edits within utterances, then divides by the total reference words after NFKC, case-folding, curly-apostrophe conversion and word extraction with internal apostrophes. No number expansion. Without normalization the case- and punctuation-sensitive full-engine edit rate is 98.90%. [Raw texts, IDs and timings](../results/pro/files/timings.jsonl) · [checks](../results/pro/files/metrics.json).

### Why the file result need not follow the median

![All short-context positions, including losses](positions.svg)

A post-hoc check of the same recorded short tape shows a reversal even **without** file I/O. `full` won the block median 20/20 times against the 159-node graph, but the sum of the 100 event spans **0/20** times. The median of those sums was 489.613 ms for `full` vs 489.170 ms for the graph. Only 54/100 individual positions had a lower median for `full`. Some losses were larger than the usual win.

In the recorded PRO 6000 experiment the expensive alternating positions coincide with a strided dot-product order for odd key counts and the repeated short-attention calculation in each output tile. At position 128 the cooperative kernel changes from local to shared global scores. These observations suggest where to test a different schedule. They do **not** partition the end-to-end difference into causes. The per-file controller also does real host checks and transfers that are absent from the isolated timer. The first evaluation was frozen before this analysis; a new speed claim would require new speakers.

## Separate online and device-activity checks

The high-level HF `generate()` call, stock controlled text and `full` agreed on all 49 IDs for the short demo: “We never planned to meet, and when we met,”. The model's incremental **audio** encoder raised a cuBLAS internal error with eager attention on this installation even without the extension. The online comparisons and separate high-level API check all use supported SDPA for the **audio encoder only**. Stock text remains eager. The offline file table instead uses one eager audio pass. These boundaries must not be mixed.

Below, burst uses 200 real online ticks (16 s of steady cyclic PCM) per arm with no sleep. A **different**, instrumented 200-tick replay unions the CUPTI kernel, copy and memset time intervals on the device, including the original frontend/encoder path, then scales their total to seconds per audio hour. This excludes the prefix, idle gaps and endpoint processing. It is neither an actual one-hour run nor a sum of overlapping event spans.

| Engine | Burst decoder p50 ms | Burst service p50 ms | Burst wall/audio | Pipeline active s/h |
|---|---:|---:|---:|---:|
| Stock HF eager | 11.227 | 22.905 | 0.2884 | 597.9 |
| 159-node graph | 4.982 | 16.647 | 0.2073 | 498.1 |
| 26-kernel graph | 5.058 | 16.753 | 0.2086 | 500.2 |
| 26 direct launches | 5.133 | 16.838 | 0.2096 | 500.2 |
| Single launch | 5.051 | 16.757 | 0.2082 | 498.7 |

The 159-node graph used slightly less GPU-active time than `full` in this separate diagnostic. [Unprofiled short trajectories](../results/pro/online-check.json) · [active intervals by frame](../results/pro/active.json).

## Sustained online service

One serial, wall-paced 15-minute replay per arm on the same device. Each has 11,250 successive 80 ms deadlines. The two public development utterances repeat as PCM, **not** as precomputed features. The real processor, convolution state, encoder cache, text KV and absolute clock continue through repeats and the 8,192-position wrap. No queue reset, silence removal, skipped ticks or client-side transport. The scheduled arrival of the first cached row is zero. An ID available later than nominal arrival + 80 ms is a miss. The first 39-token prefill, the 480 ms configured model delay and final detokenization are outside steady tick-to-ID latency. This is not time to a visible word.

![Per-minute p99 tick-to-ID latency](stream.svg)

| Engine | Tick-to-ID p50 / p95 / p99 ms | Decoder p50 / p95 / p99 ms | Missed / 11,250 | Drops | Peak backlog | Event s/h | Useful GB/s | IDs vs stock |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Single launch | 18.97 / 20.86 / 22.01 | 5.83 / 7.00 / 7.16 | 0 (0.000%) | 0 | 0 | 260.8 | 1,279.8 | Same |
| 26-kernel graph | 18.99 / 20.72 / 21.56 | 5.83 / 6.96 / 7.12 | 0 (0.000%) | 0 | 0 | 260.8 | 1,279.5 | Same |
| Stock HF eager | 25.66 / 29.52 / 30.35 | 12.13 / 15.37 / 15.46 | 0 (0.000%) | 0 | 0 | 582.4 | 573.0 | Same |
| 26 direct launches | 19.14 / 21.15 / 22.63 | 5.90 / 7.04 / 7.20 | 0 (0.000%) | 0 | 0 | 264.3 | 1,262.6 | Same |
| 159-node graph | 19.19 / 21.24 / 21.99 | 5.86 / 6.77 / 6.98 | 0 (0.000%) | 0 | 0 | 260.8 | 1,279.5 | Same |

All 11,251 decisions and text matched stock in every completed arm, without drops.

| Engine | Tick-to-ID p50: min 1 → 9 → 13 → 15 (ms) | Worst tick ms | Queue p99 ms | Host start-to-submit p50 ms | Initial work ms |
|---|---:|---:|---:|---:|---:|
| Single launch | 18.15 → 19.71 → 19.21 → 18.94 | 37.25 | 1.071 | 12.61 | 28.64 |
| 26-kernel graph | 18.45 → 19.63 → 19.33 → 19.23 | 34.06 | 1.075 | 12.56 | 28.12 |
| Stock HF eager | 24.55 → 25.35 → 28.59 → 28.60 | 43.32 | 1.066 | 23.47 | 25.93 |
| 26 direct launches | 18.63 → 19.84 → 19.40 → 18.83 | 27.56 | 1.075 | 12.74 | 27.90 |
| 159-node graph | 17.75 → 19.49 → 19.49 → 19.69 | 28.41 | 1.072 | 12.75 | 27.99 |

The PCM feed is available on schedule by construction; this cannot measure live input starvation. Host start-to-submit includes preprocessing and launch work, not just a scheduler. CUDA events are elapsed decoder spans. No GPU activity subscriber was running during these paced measurements. [Time series](../results/pro/stream/) use nearest-rank quantiles without smoothing. The figure compares the four planned arms; an additional replay, if present, is listed in the table. With one run per arm, these are observations, not confidence intervals or a general serving win. This local test does not exercise the [vLLM issue](https://github.com/vllm-project/vllm/issues/58324).

## Qualification and limits

* Nsight Systems and a separate direct CUPTI capture agreed: 48 cached positions, **48 cooperative launches**, 1,248 direct layerwise kernels, 1,248 captured layer kernels and 7,632 ordinary graph nodes. Nsight warned about tracing the 13.5-capable driver with 13.2 tooling. The second activity run reported zero drops. [How we accounted for external work](trace.md).
* 124 real replay records plus 32 own-cache steps. Worst measured absolute error: hidden 0, K 0, V 0, logit 0. Includes forced continuations, delays 6 and 30, two wraps and the last valid positions. Separate synthetic tests covered all 8,192 lengths, 1,073,872,896 attention scores and 33,554,432 weighted outputs. These samples are not a proof for arbitrary weights, inputs, compilers or other boards.
* Frozen comparison revision `e40d57a20d716ab6bf08d4491f5f0abe2b62565a`; native SHA-256 `55ca84f6bdc83f84a21076393f91234ee3ca598641a59800e2e851ddbb86e896`. [Runtime and compiler](../results/pro/environment.json) · [protocol](../manifests/study.json) · [calibration and rejected trials](optimization.md).
* Single GPU, English only, one checkpoint, greedy batch one. No data here qualifies the RTX 5090, establishes priority, compares every inference server or measures a production concurrency workload. No speed claim against unrelated published hardware or compressed models.

Rebuild from the checked-in evidence: `python3 -B -m bench.report`. The raw SQLite, profiler binaries and weights are deliberately excluded from Git.
