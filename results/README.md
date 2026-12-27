# Evidence map

`pro/` is the original frozen evaluation and `retest/` is the separately specified follow-up on **different speakers**. Do not pool them. The tests and offline reports need only the Python 3.12 standard library. From the root run `scripts/cpu.sh`, `python3 -B -m bench.report --check`, `python3 -B -m bench.retest_metrics` and `python3 -B -m bench.file_report --check`.

| Path | What it contains |
|---|---|
| `pro/environment.json` | Board, toolchain, measured occupancy, setup and graph capture costs, precision settings, source and extension hashes |
| `pro/device-smoke.json`, `pro/*check.log` | Separate synthetic request, reset, tie, stream and invalid-input tests; tiny and production-shape memory and barrier checks |
| `pro/ops.json` | Synthetic dense operator agreement and full sweep of history lengths, including errors for each length |
| `pro/correctness.json` | Real checkpoint, fixed-prefix and own-cache errors, greedy decisions, IDs, stops, tap/release checks and rejected positions |
| `pro/demo/full.json`, `pro/traces/`, `pro/trace-*.json` | Speech, token timeline, strict direct gate and three deliberately rejected controls |
| `pro/control-inventory.json`, `pro/cupti.json` | Positive inventories across all four native schedules, profiler warnings and independent activity repeat |
| `pro/profile/` | A separate Nsight Compute observation at the first cached position; **not** used for latency |
| `pro/decoder/` | Control selection, measured event arrays with block order and identical-prefix IDs, paired primary arrays, telemetry, interval and memory |
| `pro/files/` | Per-file timings, IDs, raw and normalized transcripts, exact audio hashes, per-clip metadata, memory and WER |
| `pro/online-check.json`, `pro/active.json` | API check, short paced/burst controls and a different, instrumented 200-tick GPU activity union |
| `pro/stream/` | Gzipped JSON from serial 15-minute paced runs. Gzip is for storage only. Every scheduled ID, due time, submit, completion and decoder event is present. |
| `retest/selection.json` | Randomized calibration order, four policy binaries, compared IDs and the frozen selection. Not evaluation data. |
| `retest/` | New environment, replay, per-primitive probes, memory and synchronization checks, launch proofs, counters and short online checks as above, including a separately captured compact graph in the launch audit. No second set of sustained streams. |
| `retest/files/` | Seven matched arms, including the original hash-verified single-launch binary. Speaker-level metrics are recomputed from every ordered row. |
| `retest/decoder/` | Supplemental five-arm teacher replay, after the follow-up file study. Not a rerun of the first study on its protected files. |
| `diagnostic/*-host.json` | Derived CPU range durations in µs from each set of private Nsight exports (`python3 -B -m bench.submit`). Not unprofiled device or file times. |
| `failed/` | Rejected BF16 reduction orders and logs from the insufficiently accurate value-cache implementation |
| `initial/`, `v32/` | Calibration, development traces, timing screens and pre-freeze numerics. See [optimization](../docs/optimization.md) for trial identity conventions. |
| `index.json`, `cpu-integration.json` | Public header check and random tiny CPU HF integration. Neither is a real inference result. |

All shipped transcription text derives from public English clips in `manifests/audio.json` (dev-clean) and `manifests/retest-audio.json` (dev-other). Both validation groups were held out from **Voxtral** tuning. The follow-up uses none of the original speakers, and the original file loss remains visible. These are two small English pilots, not a multilingual score or the official test set. Repeated trials are not independent new utterances.

## Recovery and raw captures

The local `.artifacts/device/` directory is deliberately ignored. It contains the compiled ELF binaries, SASS, diagnostics, `*.nsys-rep`, `*.sqlite` and `*.ncu-rep` files, and raw run data. The off-machine inventory compares each original file’s SHA-256 against tar-member bytes. Never extract an untrusted tarball into a working directory. Raw reports may include environment fields; review them before sharing. Checkpoints and downloaded audio are replaceable hashed inputs, not outputs, and are not part of the archives.

The [archive index](archives.json) identifies 20 archives covering 1,662 machine files, including both measured extensions. A full `python3 -B scripts/audit_archives.py` recheck requires the private `.artifacts/device/final.manifest`, `final.verified.json` and referenced tar/data checksums. The audit also matches all 75 reviewable records in `pro/` and `retest/`, decompressing the five stream records first. The original archive members are verified before removing the `hardware.uuid` field from the two public inventory comparisons. All other fields and records match the measured bytes. See the [publication and revision map](../docs/source-map.md). `diagnostic/` contains derived data, not additional raw measurements.

Absence of a raw capture is **not** a successful re-profiler run. The included data support redoing the statistical and consistency checks, not recapturing GPU work without a GPU. [Trace details](../docs/trace.md) · [reproduction](../docs/reproduction.md).
