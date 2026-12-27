# Where a live tick spends its time

`bench.live_profile` is a **CPU-only reader** for one instrumented, single-session Voxtral stream. It answers two different questions: what did the application thread do, and what GPU work did each phase submit? It does not infer the encoder cost by subtracting decoder time from service time. The commands below are a diagnostic protocol, not measured GPU results.

## Record one trace per cell

On the provisioned Linux checkout with the release extension, model, debug PCM and Nsight Systems available, run from the repository root. The reader targets the 3.24.x SQLite schema used by the [decoder inventory](trace.md) (Nsight Systems 2025.6.3.541, schema 3.24.8). Use **node**, not whole-graph tracing. Keep the raw reports and client logs private; they can contain environment information or transcripts.

```bash
source scripts/env.sh
out=$(mktemp -d "$VOX_RUN/live-profile.XXXXXX")
for audio in eager graph; do
  for decoder in graph-layer full; do
    stem="$out/$audio-$decoder"
    args=(--burst 200 --delay-ms 480 --frontend processor --audio "$audio" --decoder "$decoder")
    nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
      --capture-range=cudaProfilerApi --capture-range-end=stop --output="$stem" \
      python -m bench.live_replay "${args[@]}" --profile trace --out "$stem.json"
    nsys export --type=sqlite --output="$stem.sqlite" "$stem.nsys-rep"
    sha256sum "$stem.nsys-rep" > "$stem.nsys-rep.sha256"
    python -m bench.live_profile "$stem.sqlite" --out "$stem.profile.json" \
      --audio "$audio" --decoder "$decoder" --ticks 200
  done
done
```

`--profile trace` warms up, then starts the profiler for the new stream, not model initialization or graph capture. The repeated public PCM is an **unpaced burst**, not a word-latency test. Run `bench.live_replay` separately with the same input and `--warmup --profile none` for unprofiled service, or `--warmup --profile events` for instrumented host and CUDA stream spans. Use fresh output paths. Do not compare profiler timings to an unprofiled baseline, or treat this four-trace loop as a randomized performance study.

## Reanalyze offline

```bash
python -B -m bench.live_profile path.sqlite --out profile.json
python -B -S -m unittest tests.test_live_profile tests.test_trace tests.test_control_inventory
```

The reader opens a closed, unfiltered SQLite export read-only and refuses to overwrite the output. It looks for `path.json` from that same `bench.live_replay --profile trace` run; pass `--replay other.json` if stored separately. It checks completion, advancing logged positions, token/decision agreement, PCM window ends, drain flags, mode and, for captured audio, host cursor/replay counts. For matched cells compare `replay_log.clock`, `frontend`, `pcm_f32le_sha256`, `binary_sha256` and `ids_sha256` (SHA-256 of the compact JSON ID array). The report omits text and environment strings. Agreement cannot prove the files came from the same process or the device caches actually advanced.

Without a log, declare `--drain-ticks K` (including `0` if capture stopped before drain), optionally `--ticks N` to require **N non-drain cached ticks**, `--audio eager|graph`, `--decoder full|graph-layer` and `--delay-ms 480|400|320|240` (default 480). `--ticks` alone requires exactly N cached ticks and no tail. NVTX labels do not encode EOF: with no log or declared boundary, all cached rows are `cached_unclassified`, `steady` is null and the report is flagged.

## Reading the JSON

- `prefill` is decision 0, including first-chunk processing, text prefill, first ID and native cache seeding. `steady` and `drain` are separate. `decisions` retains per-tick phase times and observed counts, including nonprinting ticks. In a 200-tick, 480 ms run the planned audio window split is **1–149 filling, 150–200 full**: 156 prefix encoder positions, then four more per tick until at least 749 prior positions. `steady_by_encoder_window` splits **both** arms at the same indices; only the graph arm should replay the encoder there. These are subsets, not extra time to add to `steady`.
- For example, `steady.phases.encoder.mean_ms` gives host and GPU-union milliseconds per decision. `host_ns` is NVTX wall time, **not CPU utilization**. The host sequence is frontend, encoder + adapter, stage, decoder, readback, delivery. `api` counts and times CUDA API calls, including allocation/free and explicit synchronization; it cannot see allocations satisfied entirely by a framework pool. `host_non_api_ns` includes Python work, waits and calls omitted by the profiler. `host_gap_ns` splits into gaps within and between decisions. The decision envelope runs from frontend entry through delivery exit, not from packet scheduling or ingestion; use the client log for monotonic receipt and finalization times.
- `gpu.union_ns` merges all submitted kernel, copy and memset intervals across streams. `sum_ns - union_ns` is overlap **excess** (triple concurrency counts twice). `gap_ns` is the first-to-last activity span minus the union, so phase-local gaps can include unrelated phases. `cross_phase_overlap_excess_ns` explains why phase unions need not add to the total. Counts, bytes, directions, streams, graph IDs, node executions and non-graph work are separate. A replay is never counted as one kernel.
- `wall_ns` spans the first frontend to last delivery in a section. `wall_gpu_covered_ns` is its intersection with **all** recorded GPU work in the target process, even tails from previous sections. `wall_gpu_uncovered_ns` is the complement, not proven device idle time. `sync_gpu_overlap_ns` is the intersection with explicit host sync calls. Do not add wait time to GPU time. CUPTI synchronization records are counted separately, not as GPU execution.

## Attribution and failure policy

The reader expects nonoverlapping `vox.live.<decision>.<phase>` push/pop ranges on one host thread. It assigns a CPU API only when wholly inside a range on that thread. A GPU record is assigned by **process and CUDA correlation ID**, even if it starts after that range ends. Nested matching driver wrappers count once. `outside` accounts for unscoped APIs (including profiler startup and final synchronization) and all unassigned GPU records. Check `unassigned_gpu_records == 0`, `issues`, and `metadata.diagnostics.warnings` before comparing cells.

For each cached decision, including drain, the first two decoder arms require a 6,144-byte D2D stage, either one direct cooperative `vox_step` or one graph launch with 26 ordered `vox_step` nodes, then a four-byte D2H ID. Replayed nodes can have the ordinary launch enum. Encoder replay is checked independently, including stable observed node identities; the eager fill and uncaptured transfers still count. Structural ambiguity (for example duplicate correlations), unsupported exports and malformed ranges fail without a result. A report with detectable missing, extra, misattributed or unexpected work is written as `FLAGGED` and exits nonzero. `OK` concerns **recorded activity only**. It does not waive collection warnings, establish numerical parity or replace the [dedicated direct-only qualification and CUPTI checks](trace.md). The unit tests generate synthetic SQLite rows and require neither a model nor a GPU.
