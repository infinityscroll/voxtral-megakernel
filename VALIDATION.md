# Validation ledger

The frozen main comparison used revision `e40d57a20d716ab6bf08d4491f5f0abe2b62565a` and [this environment](results/pro/environment.json). Native extension SHA-256 `55ca84f6bdc83f84a21076393f91234ee3ca598641a59800e2e851ddbb86e896`. Run dates: 2026-12-27. One NVIDIA RTX PRO 6000 Blackwell Server Edition. No consumer GPU was measured. Commands below assume the repository root and the [pinned preparation](docs/reproduction.md).

| Check | Status | Command and evidence |
|---|---|---|
| CPU correctness and evidence replay | PASS | `scripts/cpu.sh`, `python3 -B -m vox.oracle`, `python3 -B -m bench.report --check`; no GPU or downloads required. |
| Public model and audio | PASS | `python -m vox.assets model` and `python -m vox.assets audio`. SHA-256 checked before model load. [711 tensors](results/index.json), [35 FLACs](manifests/audio.json). |
| Build, memory and synchronization | PASS | `scripts/qualify.sh` includes `scripts/build.sh`, `bench.device_smoke`, `scripts/check.sh` and `scripts/sanitize.sh`. Native SM 120, memcheck and synccheck on both sizes, [stream and input checks](results/pro/device-smoke.json). |
| Synthetic primitives | PASS | `scripts/ops.sh`: [all 8192 lengths, RMS, SiLU, five matrix shapes](results/pro/ops.json). This is a primitive probe; short CTA-private fusion is also tested separately on real weights. |
| Real replay, own caches, audio | PASS | `python -m bench.validate --factor 3`: [124 replays and 32-step chain](results/pro/correctness.json), both delays and wraps, 131070/131071 and out-of-range rejection, two greedy transcripts. No difference in any logged logit, K, V or residual. |
| Single launch and controls | PASS, caveat | `scripts/trace.sh` × four modes, `python -m bench.control_inventory "$VOX_RUN/traces"`, `scripts/count.sh`. [Nsight warning and positive controls](docs/trace.md), [zero-drop CUPTI repeat](results/pro/cupti.json). |
| Real API and short online checks | PASS | `python -m bench.online_smoke --factor 3`; [full logs](results/pro/online-check.json). All-eager high-level audio generation separately **failed** with a cuBLAS error. The verified high-level path uses SDPA in the audio encoder only. |
| Frozen decoder timing | PASS | `scripts/evaluate.sh decoder`: [30,000 event samples](results/pro/decoder/events.jsonl); [ratio interval](results/pro/decoder/comparison.json) below one. |
| File experiment and quality | PASS; file-speed target MISSED | `scripts/evaluate.sh files`: [480 completed rows](results/pro/files/timings.jsonl), 21 edits / 727 reference words, identical sequences. The 159-node graph is faster on median files, not `full`. |
| Long service | PASS (five arms) | `scripts/evaluate.sh stream` equivalent per-arm commands, 11,250 paced ticks each. All 56,250 scheduled ticks on time, zero drops, identical text and all 11,251 decisions per engine. One run per arm, not a serving superiority test. [Timelines](results/pro/stream/). |
| Separate file-study selection | PASS | Preregistration `16cd904`, [cohort](manifests/retest-audio.json) and implementation `7f9c9db`. `scripts/file-retest.sh build` then `select` on the original calibration clip only. [Four candidates, vector selected](results/retest/selection.json). |
| Follow-up qualification | PASS, caveat | `scripts/file-retest.sh qualify`. [Environment](results/retest/environment.json), `sm_120`, four clean Compute Sanitizer logs, zero mismatches in [all short lengths](results/retest/ops.json) and [155 replays + 32-step chain](results/retest/correctness.json). [Nsight](results/retest/control-inventory.json) and [zero-drop CUPTI](results/retest/cupti.json) agreed on 1 / 26 / 26 / 159 / 133 physical kernels per cached demo tick. Same profiler-version warning. |
| Independent file follow-up | RUNNING | `scripts/file-retest.sh files`. The original tables and first binary remain unchanged. |
| RTX 5090 | NOT RUN | Requires independent hardware validation. No desktop claim. |

Earlier scalar and partial arithmetic failures are under `results/failed/`. Results on a separate Whisper model do not establish anything about this experiment. The launch and performance claims apply only to the measured hardware and workload.
