# Validation ledger

## Resident application follow-up

[Checked factory, independent Linux source install](docs/installed.md): **PASS on RTX PRO 6000**, not desktop validation. The selected live setup delivered six commits before EOF on a real paced clip. File and PCM agreed in the separate offline API. New install digests are not the original performance binaries.

[Measurements, commands, failures and limits](docs/live.md) · [Board A](results/live/board-a/index.json) · [Board B](results/live/board-b/index.json). Two physical RTX PRO 6000 Blackwell Server Edition GPUs used **sequentially**. Keep the visits separate. Neither is an RTX 5090. A completed application smoke is not a release pass.

[Board B real-time meeting](docs/meeting.md): four 900 s visits at 480 ms, the same IDs and text in each. The reference timing coverage of 75.04% failed. [Capacity](docs/capacity.md) is stopped at admission. The old cyclic speed studies below are different experiments. Verify the raw clock and coverage failure offline with `python3 -BS -m bench.meeting_audit`. The [external loopback screen](docs/vllm-live.md#reproduce-the-chosen-external-mode-and-shared-transport-pilot) is separately reproducible with `python3 -BS -m bench.wire_screen`.

[27-speaker live study](docs/speaker-results.md): **INCOMPLETE** across the four-delay sweep. 480 ms **PASS** vs the local control; 400 and 320 ms **FAIL** their shorter-delay confidence limits. The 240 ms comparison has no paired time estimate because two speakers had no timed words in any repetition. [All 864 attempts and reference digests](results/live/board-b/speakers-index.json) are retained. `python3 -BS -m bench.speaker_audit` verifies both the earlier blocks and the exact failure. No change to the original qualification or scoring code.

[Matched WebSocket client](docs/wire-results.md): **MEASURED, NO QUALITY WIN**. Four visits apiece and 216 scored sessions, unmodified 480 ms protocol. The off-host report matches both on-device reconstructions. The combined audit is **BLOCKED** by the preserved local sweep failure. `python3 -BS -m bench.wire_observations --check` verifies the records and that specific refusal. [Receipts](results/live/board-b/wire-index.json) include all warmups. The 23.51% p95 delta reduction is not proof of host-ID performance or an earlier correct word.

**Not run on GPU:** [packet phase and separator experiment](experiments/live_next/README.md), including its conditional 900 s development extension. The authorized observation window closed while preserving the earlier results. There are no new word scores from these proposals, and no change to the 480 ms default. The [fill-only gather](experiments/direct-fill/README.md) and [long-context layout](experiments/text-ring/README.md) are CPU diagnostics, not measured device improvements. [GeForce replication](docs/replication.md) still requires the actual desktop card.

## Historical studies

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
| Independent file follow-up | PASS | `scripts/file-retest.sh files`: [all 1,120 rows](results/retest/files/timings.jsonl), [verified report](docs/file-retest.md). Seven arms, 26/548 word errors each. New binary lowest median; 2.33% less than the prespecified 159-node graph (paired 95% 1.98–2.55%). The first file loss remains unchanged. |
| Follow-up five-arm replay | PASS | `scripts/file-retest.sh decoder`: [30,000 more events](results/retest/decoder/events.jsonl), all IDs matched and all 60 block medians lower than each of the four controls. The 159-node graph won its own calibration. Short p99 still favors that graph. [Matched tape analysis](docs/short-attention.md). |
| Follow-up sustained streaming | NOT RUN | Only short [online checks](results/retest/online-check.json) and [200-tick activity](results/retest/active.json) were repeated for this binary. |
| Evidence backup | PASS | `python3 -B scripts/audit_archives.py` with private storage. [Archive index](results/archives.json) covers 1,662 machine files and matches 38 original and 37 follow-up records. Source and data audits do not require those private archives. |
| RTX 5090 | NOT RUN | Requires independent hardware validation. No desktop claim. |

The separate follow-up ran revision `7f9c9db3be98c0c1d314f98d4ac9db659faddddd`, extension SHA-256 `5e69bce15e9140f2a41fed4301d23a2e7389c27a90fdcb8e06bde5947356986c`. Recheck its shipped tables with `python3 -B -m bench.retest_metrics`, `python3 -B -m bench.file_report --check`, `python3 -B -m bench.retest_explorer --check` and `python3 -B -m bench.short_replay --check`. [GPU replication and demo instructions](docs/file-retest-reproduction.md).

Earlier scalar and partial arithmetic failures are under `results/failed/`. Results on a separate Whisper model do not establish anything about this experiment. The launch and performance claims apply only to the measured hardware and workload.
