# Continuous meeting test: faster ticks, not a real-time quality pass

The optimized client cut p95 scheduled-to-delivery time **45.87% and 46.91%** in two process pairs. Committed word p95 improved only **13.91 ms and 11.90 ms**. All four visits met the 80 ms tick deadline throughout. All four failed the minimum 80% timing coverage and exceeded the 1,200 ms capacity threshold. Do not increase stream count on this evidence.

## What ran

27 Dec 2026 UTC, one NVIDIA RTX PRO 6000 Blackwell Server Edition (board B), **not a GeForce**. Voxtral Mini 4B Realtime 2602 `8160ae27f7475eb76809dc4ac296817a05fc60e8`, greedy BF16, FP32 reductions, six ticks (480 ms) delay. Linux x86-64, driver 620.70.10, CUDA toolkit 13.2.2 and torch 2.15.0+cu132. The [source and device lock](../results/live/board-b/chosen/lock.json) predates this evaluation; revision `2094ed6f84cd4c0684527b2575b03c04357b4f19`. No tuning on this meeting. See [launch proof and development selection](live-candidate.md) and [study protocol](../manifests/live-study.json).

- **Fused:** 149 exact-width fill graphs plus one full-window encoder graph with fused primitives, a single direct 26-layer text decoder kernel per cached step and cached CPU features. It is not one kernel for the full application.
- **HF:** eager incremental HF audio with SDPA, original processor and HF text decoder. The same local session and commit policy as Fused. This does not compare either arm to a network service.
- One **natural 900-second** AMI EN2002d headset feed, speaker C, presented once per visit at real speed with the original pauses and bleed. One process holds one model at a time. Each process loads, warms with the fixed debug tape, resets and then consumes an independent source. The paired order is fused/HF then HF/fused. No looping, accelerated upload or reset at 30 seconds. The second pair is a fresh-process repeat of the same recording, not a new speaker. No population interval is defensible here.

## Word end to client receipt

Times in milliseconds, including the model delay. Matched words get their original signed acoustic-end-to-commit time. First partial and first committed word start at input origin; the first target word ends at 70.84 seconds. Finalization here is **EOF to final callback**, including drain, not recognition time after the last spoken word. The outer return from `finish()` is logged separately.

| Visit, in order | First partial | First committed word | Word p50 | Word p95 | Word p99 | Finalization | Last target end → final |
|---|---:|---:|---:|---:|---:|---:|---:|
| [0 · Fused](../results/live/board-b/chosen/soak/0/report.json) | 71,631 | 71,712 | 852.86 | 2,213.35 | 12,831.04 | 188.98 | 1,458.98 |
| [1 · HF](../results/live/board-b/chosen/soak/1/report.json) | 71,648 | 71,729 | 868.86 | 2,227.26 | 12,848.89 | 441.68 | 1,711.68 |
| [2 · HF](../results/live/board-b/chosen/soak/2/report.json) | 71,643 | 71,725 | 868.39 | 2,225.53 | 12,847.30 | 430.65 | 1,700.65 |
| [3 · Fused](../results/live/board-b/chosen/soak/3/report.json) | 71,631 | 71,711 | 852.67 | 2,213.63 | 12,831.82 | 185.48 | 1,455.48 |

The word p95 reductions were 0.624% (1.0063×) and 0.535% (1.0054×). **The ID sequence, text and stop reason were identical for all visits.** Each scored 357 edits over 1,354 normalized reference words (**26.37% WER**): 81 substitutions, 22 insertions and 254 deletions. That leaves 335 missing exact matches, not zero-latency successes. There were 1,341 annotated lexical ends; only the final normalized component of each has a time. We matched 1,019 words and timed 1,016: 325 missed annotated ends, 75.76% of annotated ends, **75.04% of all reference words**. The latter is the gate. Zero partial revisions by the frozen rule. Automatic AMI times are proxies, not manually reviewed word ends. Ten negative matches per visit were retained.

## Tick path and resource checks

Each visit delivered 14,400,000 samples in 45,000 independently scheduled packets, no gaps, no dropped or unconsumed input. There were 11,260 decisions (prefill + 11,242 steady + 17 drain). The final cached input was at absolute position 11,297, across the 8,192-slot text ring. Steady deadline and service samples exclude prefill and drain. No late host IDs or late deliveries in 44,968 steady ticks, maximum backlog zero. The **15 ms p99 scheduled-to-ID stretch failed**. Do not substitute a short, differently packetized run or the warm burst.

| Visit | Service mean | Scheduled → ID p95 / p99 / max | Scheduled → delivery p95 | Ready → begin p99 | Packet jitter p99 / max | Peak reserved GiB | Reserved drift MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 · Fused | 11.232 | 21.00 / 21.62 / 25.73 | 21.027 | 0.547 | 1.225 / 3.387 | 15.93 | 0 |
| 1 · HF | 26.504 | 38.82 / 40.42 / 57.61 | 38.845 | 0.531 | 1.232 / 4.587 | 11.08 | +2,496 |
| 2 · HF | 26.398 | 38.95 / 41.20 / 51.72 | 38.981 | 0.534 | 1.240 / 12.117 | 11.08 | +2,496 |
| 3 · Fused | 11.092 | 20.67 / 21.33 / 23.79 | 20.694 | 0.463 | 1.174 / 4.444 | 15.93 | 0 |

All durations above in ms. Service is step entry through local synchronous delivery. Scheduling starts at the nominal last required sample, not at packet arrival; the 320-sample protocol adds 7.5 ms nominal packet wait during the steady clock. Paired p95 delivery speedups were 1.847× and 1.884×. Packet jitter includes sender wakeup and audio read. There is no one-to-one mapping from a quantile of those ticks to a quantile of matched words.

PyTorch drift from decision 0 through the last 750-decision sample (11,250): allocated −0.61 MiB for both Fused visits vs +977.33 MiB on each HF visit. Reserved growth on HF coincides with filling longer history; this is not a leak diagnosis. Setup through post-warmup readiness in order was 20.49 / 13.34 / 12.05 / 11.81 s. Fused session construction took 2.716 and 2.711 s within those totals. Before/after telemetry, not continuous clock control: 2,347–2,422 MHz SM, 12,481 MHz memory, 41.3–45.02 °C. The process-level logs contain all snapshots. Separate instrumented captures, not this run, establish the [physical launch count](../results/live/board-b/chosen/qualification/trace-full.json).

## What explains the largest delays?

A post-study [clock diagnostic](word-score.md#explaining-slow-words-post-study-local-records-only) separates the required audio cursor from processing and tests tied lexical alignments without replacing the original score. In [visit 0](../results/live/board-b/chosen/soak/0/word-clock.json), 98 timed words exceeded 1.2 seconds. For 91 of them this threshold had elapsed **before** the committing tick's required PCM was due. Twenty-seven of those 98 have another equally optimal lexical alignment. Fifty had a matching preview more than a second before a word-marker commit, with only padding IDs between. These groups overlap.

The most extreme match, “stay.”, has a reference end at 73.90 s. The exact visible partial arrived at decision 926 (~74.67 s), followed by **1,276 padding IDs** and then the word marker at decision 2,203 (~176.83 s). Commit latency was 102,931.63 ms. Of those, 19.13 ms elapsed after the committing decision's audio cursor was due and only 0.012 ms after its ID reached the host. The boundary was also delayed in HF. In the [Voxtral paper, §3.1](https://arxiv.org/html/2602.11298), `[W]` signals the onset of a group, not the end of the previous word. `[P]` can also occur during an incomplete word. This client commits at a following marker, whitespace or finalization. Identical visible text in hindsight is not a license to count partials as earlier committed words. A future turn-boundary policy needs new independently held speech and explicit revision and accuracy tests.

## Recheck or rerun

```bash
# From a full checkout: checks recorded bytes, the lock, four independent logs,
# lexical matching and post-study splits. No weights, WAV, service or GPU needed.
python3 -BS scripts/check-live.py
python3 -BS -m bench.meeting_audit

# On a new authorized, independently qualified device, after preflight, burst,
# matching new lock and original smoke, reproduce this fixed public recording:
# scripts/live-study.sh soak
```

[Original audit](../results/live/board-b/chosen/soak/audit.jsonl) · [gzip JSON attempts, reports and reference](../results/live/board-b/chosen/soak/) · [SHA-256 index](../results/live/board-b/soak-index.json) · [new-run instructions](live-speakers.md#resident-banks-and-continuous-speech) · [capacity stop](capacity.md). A CPU recheck reproduces the recorded clocks, not the hardware run. There is no density estimate or bill per successful capacity hour because no load qualified for admission.

Reference attribution: University of Edinburgh / AMI Consortium, [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Speaker C, EN2002d headset 2, first 900 s. Punctuation elements excluded; original spelling retained, automatic timing ends converted to 16 kHz sample offsets. [Derivation and pinned checksums](live-corpus.md). No audio or checkpoint distributed.
