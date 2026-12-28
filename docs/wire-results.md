# Same-client Voxtral vs vLLM: faster updates, one more word error

**No matched-quality win.** With both servers behind the same local WebSocket client, the native engine delivered committed words **6.15 ms** earlier at p95. The minimum was 10 ms. It also inserted one extra word. Scheduled-to-delta p95 fell **23.51%**, but deltas can be blank. That result describes the transport clock, not the time a person waits for a word or the time a token reaches the GPU host.

[Original report](../results/live/board-b/wire/study/report.json) · [independent reconstruction](../results/live/board-b/wire/observations.json) · [all visits and digests](../results/live/board-b/wire-index.json) · [frozen protocol](../manifests/wire-study.json) · [run the comparison](vllm-live.md#run-the-supplementary-pro-comparison-on-an-authorized-machine)

## What the client received

28 Dec 2026 UTC, one NVIDIA RTX PRO 6000 Blackwell Server Edition (board B), batch one, Voxtral Mini 4B Realtime 2602 BF16, 480 ms model delay. Four passes over the same 27 English speakers, 409.23 s of source audio per pass. All 108 sessions per implementation received a commit before scheduled EOF. No incomplete sessions, revisions or dropped producer samples. No server-side acknowledgment of sample consumption.

| Client metric (ms) | Native | vLLM 0.36.0 |
|---|---:|---:|
| First visible partial from source origin, median | 1,149.71 | 1,151.92 |
| First committed word from origin, median (including errors) | 1,389.64 | 1,392.03 |
| Acoustic end → committed word, p50 | 1,027.84 | 1,035.86 |
| **Acoustic end → committed word, p95** | **1,747.35** | **1,753.50** |
| Acoustic end → committed word, p99 | 2,430.63 | 2,435.03 |
| Real EOF → final text, p50 / p95 / p99 | 176.25 / 187.62 / 189.63 | 222.27 / 269.13 / 283.79 |
| Scheduled audio availability → delta, p50 / p95 / p99 | 18.96 / 20.41 / 20.85 | 23.85 / 26.68 / 27.71 |
| Maximum steady scheduled-to-delta | 27.48 | 47.20 |

- **Committed words:** 6.15 ms earlier, paired 95% interval **[2.66, 39.91] ms**, 0.35% lower, 1.0035×. The positive lower limit passes; the point estimate and accuracy do not. This is the difference of pooled p95s, not the p95 of paired differences.
- **Delta proxy:** 20.406 vs 26.677 ms at p95. Reduction **23.51% [22.94, 24.18]**, 1.307×, saving 6.27 ms [6.06, 6.52]. This crosses 20% for a proxy only. Neither arm exceeded 80 ms on any of its 19,640 steady delta observations. Not a host-ID deadline result, native kernel time, server execution proof, capacity test or desktop result.
- A nonprinting delta, provisional text, committed word and complete transcript are four different events. Of the **876** common exact word endpoints, **857** committed on the same client ordinal, 16 earlier in the native sequence and three earlier in vLLM's. An ordinal is not a token ID. Only 14/27 sequences of delta strings and 23/27 final strings agreed exactly across servers. Each server was stable across its own four visits.

| Normalized words | Errors / 1,004 | WER | Substitutions / insertions / deletions | Exact words missing | Timed / all reference words |
|---|---:|---:|---:|---:|---:|
| Native | 133 | 13.25% | 30 / 6 / 97 | 127 | 876 / 1,004 (87.25%) |
| vLLM | 132 | 13.15% | 30 / 5 / 97 | 127 | 876 / 1,004 (87.25%) |

The entire difference is a reproducible extra **“for”** on `clip_023`, between “Estonia” and “the Estonian government”: [reference](../results/live/board-b/chosen/references/clip_023.json), [native](../results/live/board-b/wire/study/1/wire/clip_023.json.gz), [vLLM](../results/live/board-b/wire/study/0/wire/clip_023.json.gz). Both also missed the same earlier word. Change in pooled WER, native minus vLLM: **+0.100 percentage points [0.000, +0.319]**. Neither rounding the difference away nor dropping the recording is allowed. The [separate local HF arm](speaker-results.md) made 133 errors including 97 deletions at 480 ms. Its marker-aware callback is a different boundary: do not compare those word times to this table.

## Controls, clocks and rare stalls

- The [native lock](../results/live/board-b/chosen/lock.json) binds `2094ed6f84cd4c0684527b2575b03c04357b4f19` (`fused/full/cached`, torch 2.15.0+cu132). The matched [wire driver](../bench/wire_pair.py) is from `8ad3bc4dcfce7d9e9307a68cec248604a7f2c488`. [vLLM 0.36.0](https://github.com/vllm-project/vllm/tree/770a0d5eab903ce8c34f7fd24334cb190dabae94) used torch 2.14.0, native consolidated weights from the same Mistral revision `8160ae27f7475eb76809dc4ac296817a05fc60e8`, one sequence, interactivity mode, 8 GiB KV and `FULL_AND_PIECEWISE` [selected on development audio](vllm-live.md#reproduce-the-chosen-external-mode-and-shared-transport-pilot). An independent profiled worker [replayed 209 graphs](../results/live/board-b/vllm/worker-trace/nodes.json). That does not prove the graph selected per timed request.
- Fresh server per visit, **vLLM / native / native / vLLM / vLLM / native / native / vLLM**. Each pair shared the same randomized speaker order. Blocking by server avoided simultaneous residency. The median observed SM and memory clocks were 2,362 and 12,481 MHz in both arms. Temperatures were 41.99 vs 41.50 °C. Maximum sampled device usage was 17,727 vs 18,027 MiB before or after requests, not allocator peaks. Native readiness ranged from 16.03 to **74.10 s** (first visit); vLLM 68.36–72.37 s. Readiness, health checks and a warmup were outside the latency series. No discarded slow visit.
- Each arm sent 26,190,640 mono samples in **81,896** real 20 ms or shorter packets before explicit final zero-rounding to the 1,280-sample clock. Common `s16 / 32768` conversion, same independent absolute-time sender, whitespace-or-done commits on both sides, no future audio. Source jitter p99 1.31 / 1.34 ms, queue p99 0.69 / 0.71 ms, due-to-send-complete p99 2.27 / 2.38 ms. **573 / 574 sends took over 20 ms from their deadline**, maxima 142.45 / 149.48 ms. All were in the first seven packets (last affected end at sample 2,240), before prefill needs sample 9,000. Do not read zero late steady deltas as a perfect sender.
- Each arm produced 21,592 deltas including prefill and drain. The post-check replays every cursor, packet, final send, output and application event, including the 8 warmups in addition to 216 timed sessions. Equal nominal counts and usage do not prove internal blank IDs or server-side ACKs. Per-session clocks use all 108 scored visits per arm; for each matched word take the median over four passes, then pool words within that arm and use nearest rank. Missing words retain errors but have no assigned latency. Intervals resample **27 speakers together** 10,000 times, seed 20261227; not independent ticks. The additional interval for pooled scheduled-to-delta p95 is descriptive and was computed after collection. No visit-level interval is implied.

## What passed and what did not

The original wire experiment at 480 ms completed. Its score was rebuilt on device and again off-host from the original PCM and reference files, matching SHA-256 `ca9d42368d893222730434aa62e3b9280912d53d109f8d6ec82979ea4b2fc4df`. The stronger [combined audit](wire-audit.md) verified the eight visits, then **refused stock provenance** because the local four-delay sweep retains a [240 ms failure](../results/live/board-b/chosen/speakers/failure.json). That gate is **BLOCKED**, not passed or overridden. Even ignoring that blocker, native misses the 10 ms and no-more-errors criteria. No eligibility is inferred from the standalone numbers.

```bash
# Python 3.11+, full checkout, no GPU or downloaded speech required.
python3 -BS scripts/check-live.py
python3 -BS -m bench.wire_observations --check
# Optional: independently reproduce the actual refusal (exit 2, 'stock provenance').
D=results/live/board-b
python3 -BS -m bench.wire_audit --out "$D/wire/study" --stock "$D/chosen/speakers" \
  --references "$D/chosen/references" --lock "$D/chosen/lock.json" --graph FULL_AND_PIECEWISE
```

The observation checker requires the exact failure, rejects any other audit error and reproduces all three earlier closed local blocks before reporting the secondary scores. It does not create a success summary. Full source-audio reconstruction and benchmarks need [separate preparation and authorization](vllm-live.md). Data: [AlignBench v1, Descript / Vaidya et al.](live-corpus.md) word annotations (CC BY 4.0), VoxPopuli / European Parliament source audio (CC0); word ends converted to delivered 16 kHz sample coordinates. No recordings or weights distributed.
