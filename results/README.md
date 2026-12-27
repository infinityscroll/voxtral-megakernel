# Evidence map

`pro/` is the **one frozen evaluation**. Other directories are development history, not additional independent benchmarks. The repository is local; the included numeric results can be rechecked with the Python standard library. From the root run `scripts/cpu.sh` and `python3 -B -m bench.report --check`.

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
| `failed/` | Rejected BF16 reduction orders and logs from the insufficiently accurate value-cache implementation |
| `initial/`, `v32/` | Calibration, development traces, timing screens and pre-freeze numerics. See [optimization](../docs/optimization.md) for trial identity conventions. |
| `index.json`, `cpu-integration.json` | Public header check and random tiny CPU HF integration. Neither is a real inference result. |

All shipped transcription text derives from the public English clips in `manifests/audio.json`. The validation speakers were held out from **Voxtral** tuning; this is a small dev-clean pilot, not a multilingual score or the official test set. Repeated trials are not independent new utterances.

## Recovery and raw captures

The local `.artifacts/device/` directory is deliberately ignored. It contains the compiled ELF binaries, SASS, diagnostics, `*.nsys-rep`, `*.sqlite` and `*.ncu-rep` files, and raw run data. The off-machine inventory compares each original file’s SHA-256 against tar-member bytes. Never extract an untrusted tarball into a working directory. Raw reports may include environment fields; review them before sharing. Checkpoints and downloaded audio are replaceable hashed inputs, not outputs, and are not part of the archives.

Absence of a raw capture is **not** a successful re-profiler run. The included data support redoing the statistical and consistency checks, not recapturing GPU work without a GPU. [Trace details](../docs/trace.md) · [reproduction](../docs/reproduction.md).
