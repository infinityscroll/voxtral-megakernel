# Paced vLLM control: one loopback WebSocket

**[Completed same-client comparison and raw logs](wire-results.md)** · Eight visits, 27 speakers, 480 ms, PRO only. The client below was shared between both servers. The first development records and graph diagnostic are separate.

This is a **network** client for [vLLM 0.36.0](https://github.com/vllm-project/vllm/tree/770a0d5eab903ce8c34f7fd24334cb190dabae94), not a `vox` backend, a file-throughput test or a verified graph result. It timestamps text while audio is still arriving. `COMPLETE` means the client sent the entire source and received a consistent final transcript. It does **not** certify GPU execution, sample consumption inside the server, a quality pass or a speedup.

## Start with development audio

Use a clean Linux x86-64 shell on one authorized SM120 GPU. RTX PRO 6000 is development only; release needs the actual GeForce RTX 5090. From the checkout, **do not source `scripts/env.sh`**: the server uses PyTorch 2.14, separate from the engine's 2.15 environment. Use Python 3.12 and `uv`. Set the same absolute paths in both shells. Use a fresh `VOX_RUN` per launch, and separate results per graph mode.

```bash
export VOX_DATA="$PWD/.data" VOX_RUN="$PWD/.runs/vllm-dev-01"
export VOX_VLLM_ENV="$VOX_DATA/vllm-env" VOX_VLLM_MODEL="$VOX_DATA/vllm-native"
```

**Shell 1.** The first two commands explicitly download public dependencies and weights. Skip them if already provisioned. `install` requires a fresh environment, uses the [Linux wheel URL and SHA-256](../manifests/competitors.json) (`vllm[audio]`), pins `mistral-common[audio]==1.13.1`, `transformers==5.27.1`, `websockets==16.0` and `soundfile==0.14.0`, checks dependencies and records `installed.txt`. The model command needs ~8.9 GB plus temporary space and uses only [Mistral's native files](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/tree/8160ae27f7475eb76809dc4ac296817a05fc60e8). Never rename the HF checkpoint.

```bash
scripts/vllm-live.sh install
scripts/vllm-live.sh prepare-model
mkdir -p "$VOX_RUN"
set -o pipefail
scripts/vllm-live.sh serve --graph-mode FULL_AND_PIECEWISE --performance-mode interactivity \
  --port 8000 2>&1 | tee "$VOX_RUN/server.log"
```

`serve` verifies the installed model/transport source files, native weight, tokenizer and config hashes. It records the canonical model/revision, a fresh served alias, device, versions, binary hashes and exact requested argv in `$VOX_RUN/vllm-server.json` before replacing itself with `vllm serve`. That file is **not** a readiness signal. The command uses `127.0.0.1`, Mistral config/load/tokenizer, BF16, automatic KV dtype (verify BF16), max length 16,384, one sequence, no cross-request prefix caching and no `--enforce-eager`. The 8,192 text sliding window is not the session length limit. Leave the server resident for repeated requests; stop it before loading another GPU arm.

**Shell 2.** Wait for readiness. Use the public debug FLAC from `python3 -B -m vox.assets audio` if already [prepared](reproduction.md); that preparation command otherwise downloads the dev-clean archive. The first invocation is a visible smoke, not a warm timing run. The second uses a new session on the same process. Inspect `summary.visible_deltas_before_last_send`, `summary.commits_before_scheduled_eof`, `final_text`, and failures before continuing.

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8000/health
clip="$VOX_DATA/audio/174-84280-0009.flac"
scripts/vllm-live.sh replay --audio "$clip" --out "$VOX_RUN/smoke.json" --round-eof --show
scripts/vllm-live.sh replay --audio "$clip" --out "$VOX_RUN/warm.json" --round-eof
```

For a **separate** scored 900-second development stream, only after the smoke, on approved time:

```bash
LIVE="$VOX_DATA/live"
python3 -B -m bench.live_corpus --prepare "$LIVE" --group development
python3 -B -m bench.live_corpus --check "$LIVE" --group development
scripts/vllm-live.sh replay --audio "$LIVE/ami-IN1001-A.wav" --reference "$LIVE/ami-IN1001-A.json" \
  --round-eof --out "$VOX_RUN/ami-dev.json" --timeout 120
python3 -B -m bench.word_score --reference "$LIVE/ami-IN1001-A.json" --run "$VOX_RUN/ami-dev.json"
```

This [meeting](live-corpus.md) has long silences and proxy word ends. Do not use evaluation speakers to select settings. `--local-run /absolute/path/to/paired-local.json` checks a previous complete paced run's protocol, delay, model revision, sample count, float32 digest and, if present on both, reference hash. It does **not** make the client boundaries equivalent. Output and server-record paths must be new; `--server-record PATH` overrides the default in both commands. Preserve failure files and logs.

## What is timed and what remains hidden

- The [vLLM article](https://vllm.ai/blog/2026-01-31-streaming-realtime) distinguishes resumable `StreamingInput` from independent requests. An anchor can retain computed KV while the last newly sampled ID is not yet in KV. On [this release](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/speech_to_text/realtime/connection.py#L230-L277), the server feeds sampled IDs back to the next audio update. The client must **not** echo tokens or submit cumulative audio. It waits for `session.created`, sends `session.update` with the verified launch alias and a nonfinal `input_audio_buffer.commit`, then concurrently sends base64 PCM and receives `transcription.delta` through `transcription.done`. The article's simple file example instead uploads everything before reading.
- [The independent producer](../bench/live_replay.py) releases 320 real samples every 20 ms, the last short packet at its actual end. Absolute deadlines are `origin_ns + end_sample * 62500`. No transcript or network ACK drives the clock. The client rejects early reads, gaps, drops, non-mono/non-16 kHz audio, non-PCM16 samples and round-trip changes. It checks the sender's float32 hash against the exact inverse of [vLLM's `s16 / 32768`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/speech_to_text/realtime/connection.py#L131-L151), not `x * 32767`. No gain or resampling. `--round-eof` is an **adapter**, off by default. It appends 0–1,279 synthetic zeros only after EOF, before the final commit, to match the [ragged-tail count](competitors.md). Zeros never advance speech duration or the real-sample digest. Keep stock and rounded runs distinct.
- `packets` records due/ready/dequeue/send times. `deltas` records every wire receipt, even empty text. `events` timestamps application-visible partials, append-only commits at whitespace and the confirmed final. The unfinished suffix is not committed until a separator or exact agreement of all deltas with `done.text`. A mismatch, error, disconnect, timeout or incomplete send fails the run. `audio_samples` is the last completed send watermark, not a server ACK. `index` is the wire delta ordinal, **not** a decoder position. The [protocol](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/speech_to_text/realtime/protocol.py#L41-L69) exposes a session ID and aggregate usage, not token IDs, word marker 33, EOS, per-tick deadlines or CUDA graph IDs. The [local client](../vox/live.py) can commit at that hidden marker and accepts float32 without the socket. Match the same transport, drain and commit policy on both sides before a head-to-head claim. Report wire timing separately from local backend timing.

## First measured loopback check

See the [2026-12-27 development records](../results/live/board-b/vllm/combined/) with `2eb94c6723d52c545f3181690096fc3e6ce84b8a`. The successful server used one output sequence, 8 GiB KV, 2,048 maximum batched tokens, native weights, interactivity and `FULL_AND_PIECEWISE` requested. This supersedes the earlier installation-only status, not the replay requirement. The launcher's explicit `--trace` flag adds CUDA profiler control for a separate worker run; the normal mode does not enable it.

## Graph admission

Compare `FULL_AND_PIECEWISE`, `FULL_DECODE_ONLY` and `PIECEWISE` on development data. `FULL` is [not supported for mixed/prefill batches](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/voxtral_realtime.py#L239-L260). `--performance-mode balanced` is a separate tuning choice. For diagnostics, start a fresh server under Nsight Systems and replay the debug request in shell 2. Stop the profiled server cleanly after the replay, then export the report. Do not use profiled times as latency evidence.

```bash
export VOX_RUN="$PWD/.runs/vllm-trace-01"  # also change VOX_RUN in shell 2
mkdir -p "$VOX_RUN"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
  --output="$VOX_RUN/vllm-worker" scripts/vllm-live.sh serve --graph-mode FULL_AND_PIECEWISE --metrics
nsys export --type=sqlite --output="$VOX_RUN/vllm-worker.sqlite" "$VOX_RUN/vllm-worker.nsys-rep"
```

Require actual worker capture, graph launches and child nodes at advancing decode positions, including window fill/wrap. Record runtime mode, batch size/padding, graph/node IDs, copies, fallbacks, zero-substituted embeddings and uncaptured work; if workers are missing, repeat with a compatible server-side tracer. `--metrics`, launch flags and the WebSocket session ID do **not** prove replay. Effective mode and graph IDs are deliberately null in the client record. [Audio embedding graphs](https://github.com/vllm-project/vllm/pull/66662), [resident updates](https://github.com/vllm-project/vllm/pull/68539) and [conditioning precomputation](https://github.com/vllm-project/vllm/pull/67046) were open proposals at review, not credited to the pinned wheel.

**Offline:** `python3 -BS -m unittest -v tests.test_vllm_live`. These synthetic protocol tests require no network, model or CUDA. A host-only loopback smoke also exercised the public 49,600-sample debug clip, independent 155-packet clock, exact wire bytes, concurrent synthetic replies, optional 320-sample padding and standalone rescoring. That used websockets 15.0.1, SoundFile 0.14.0 and a mock peer, not the pinned Linux server or real recognition.

### Automated diagnostic

After setup and `bench.live_corpus --prepare`, set `VOX_CORPUS` to the prepared directory, `VOX_ROLE` to `development` or `release`, and choose new **absolute** run directories. `scripts/vllm-probe.sh` starts its own server on a free loopback port, tests a short public clip, then paces the 16-second development slice. `trace` launches under Nsight and calls the worker's CUDA profiler after warmup, separately from `warm`. Requires `curl`, `setsid`, the provider's profiler permissions, and the pinned toolkit. Never run the endpoints on a public interface.

```bash
VOX_RUN="$PWD/.runs/vllm-cold" scripts/vllm-probe.sh FULL_AND_PIECEWISE warm
VOX_RUN="$PWD/.runs/vllm-proof" scripts/vllm-probe.sh FULL_AND_PIECEWISE trace
```

The [export reader](../bench/vllm_nodes.py) checks for connected repeated physical graph children with stable identities and reports work outside graphs. This does **not** attest a one-to-one mapping to sampled tokens, prove scheduler deadlines, or imply the encoder was captured.

## Reproduce the chosen external mode and shared transport pilot

```bash
# Offline, full checkout. No model, speech, service or GPU access.
python3 -BS -m bench.wire_screen
```

Board B, NVIDIA RTX PRO 6000 Blackwell Server Edition, 2026-12-27 UTC, vLLM 0.36.0, Voxtral Mini 4B Realtime 2602 BF16 and 480 ms model delay. Each row below is **one** 16 s development excerpt, not a population result. All used the same public AMI IN1001 A headset slice from 368 to 384 s with 45 reference words ([source and CC BY 4.0 attribution](live-corpus.md)); each had seven word errors including four deletions. The [predeclared choice](../manifests/wire-study.json) requires a ≥10 ms improvement and no more word errors or deletions to switch away from the incumbent.

| vLLM graph request | p95 acoustic word end to whitespace/done receipt, ms |
|---|---:|
| [FULL_AND_PIECEWISE](../results/live/board-b/vllm/combined/slice.json), retained | 1,244.34 |
| [FULL_DECODE_ONLY](../results/live/board-b/vllm/FULL_DECODE_ONLY/slice.json) | 1,245.40 |
| [PIECEWISE](../results/live/board-b/vllm/PIECEWISE-fresh/slice.json) | 1,247.07 |

The first piecewise attempt hit an occupied port, with no usable latency; the retained complete retry used another port. Only the exact historical combined record is read by the development checker with its pre-profiler schema. It is not valid for the later timed visits. The [selection receipt](../results/live/board-b/vllm/mode-selection.json) binds the three scored results, loopback driver and live lock. A separate selected-mode [worker capture](../results/live/board-b/vllm/worker-trace/nodes.json) observed 209 recurring launches with 783 kernels and two copies each, plus activity outside those launches. Compatibility and possible partial-collection warnings remain. This proves replay in that diagnostic, not the effective graph for every token of another run.

**Separate two-server pilot** ([raw](../results/live/board-b/wire/debug/)): same excerpt and packets, same WebSocket client. The local native server's p95 committed word was 1,241.41 vs 1,244.53 ms, ~3 ms apart. Scheduled-to-wire-delta p95 was 20.001 vs 25.529 ms (192 steady ordinals per engine, none over 80 ms); both had 7/45 edits. Ordinals are neither host IDs nor server acknowledgements. Do not pool either pilot with protected measurements.

### Run the supplementary PRO comparison on an authorized machine

From a full checkout after the [Voxtral lock](live-candidate.md) and separate vLLM setup. Keep the `VOX_DATA`, `VOX_VLLM_ENV`, `VOX_VLLM_MODEL`, `VOX_STUDY`, and `VOX_CORPUS` exports absolute. `VOX_DEPLOY` points to the **same original full checkout** that produced this run's lock. The wire client uses an isolated Python with NumPy 2.2.6 and SoundFile 0.13.1; the server packages retain their own torch and SoundFile installations. The active warm cache is reset between connections. Only one GPU server is running at a time. Reserve ~70–90 minutes plus setup and archival. Never run alongside a timed local application.

```bash
set -euo pipefail
export VOX_DEPLOY="/absolute/path/to/your/locked/checkout"
work=$(mktemp -d)
uv venv --python 3.12 "$work/client"
export VOX_WIRE_CLIENT="$work/client/bin/python" VOX_WIRE_DEPS="$work/wiredeps"
uv pip install --python "$VOX_WIRE_CLIENT" numpy==2.2.6 soundfile==0.13.1
uv pip install --target "$VOX_WIRE_DEPS" --no-deps websockets==16.0
export VOX_WIRE_GRAPH=FULL_AND_PIECEWISE   # substitute the selected mode of your development screen
VOX_WIRE_ROOT="$work/debug" scripts/wire-pair.sh smoke
# Stop for any pilot, model, transport or freshness failure. Only on approved evaluation inputs:
export VOX_WIRE_ROOT="$work/paired"
scripts/wire-pair.sh run
scripts/wire-pair.sh audit > "$work/rebuilt.json"
cmp "$VOX_WIRE_ROOT/report.json" "$work/rebuilt.json"
```

The stricter [Board B wire audit](wire-audit.md) additionally checks the last input and drain, ordinal continuity, capture settings, per-visit telemetry and matched HF stock quality. It intentionally pins the original Board B lock. Carry out any new replication separately, record its new digests and preserve both outcomes.
