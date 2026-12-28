# Paired speaker replay and delay study

**Recorded result:** [Three verified comparison blocks and a failed 240 ms aggregate](speaker-results.md). Run `python3 -BS -m bench.speaker_audit` to verify this exact outcome. Do not delete the original failure marker to run the success-only checker.

`python -m bench.live_speakers` compares a frozen internal schedule with **eager HF text + eager streaming SDPA audio** at the **same delay**, on one GPU. The default is 480 ms. `--sweep` runs 480 first, then 400, 320 and 240 ms **serially**. This is local application delivery, not network service, a kernel trace, the continuous meeting test or a comparison to an external engine.

## Budget before opening the evaluation files

For two arms, these are **minimum PCM playback times**, not measured runtimes. Each extra arm adds 50% of the two-arm time. Allow extra time for model verification and packing, warmup, a new session and sender process per request, graph setup, drain, checks and logging.

| Scope | Requests per delay | 480 only | All four delays |
|---|---:|---:|---:|
| `smoke`, development only | 2 | 32 s | 2 min 08 s |
| `run --quick`, one pass, diagnostic only | 54 | 13 min 38 s | 54 min 34 s |
| `run`, four paired passes | 216 | 54 min 34 s | 3 h 38 min 15 s |

The [frozen corpus](live-corpus.md) supplies all 27 accented speakers (409.22875 s per pass per arm), one clip each. **`--quick` consumes this same evaluation cohort.** It never qualifies a schedule; do not use it for tuning. Only `smoke` uses the development AMI `ami-IN1001-A` channel, seconds `[368,384)`, with all 45 lexical ends in that interval shifted to the slice origin. A cut may bisect speech, so its score is only a plumbing check. No meeting speaker enters the paired estimates.

## Lock and run

Use the full checkout, not the client tarball. On authorized hardware first complete the [pinned environment](install.md), current `VOX_LIVE=1` decoder qualification, [audio parity and trace](audio-graph.md) and all 12 development blocks of `bench.live_matrix`. Keep the doctor, proofs, calibration and current build on one revision and binary. Use the separate `development` role for the RTX PRO 6000; never relabel it as the desktop `release` role.

```bash
# Bash, from the exact checkout that produced the proofs. Set VOX_DATA to the model cache.
source scripts/env.sh
source scripts/selected.sh
export VOX_ROLE=release VOX_FILE_POLICY=3  # development only on the PRO
LIVE="$HOME/.cache/vox-live-v1"            # already prepared with bench.live_corpus
D="$PWD/.runs/speakers-01"
mkdir "$D"                               # fresh; no overwritten evidence
python -m vox.doctor --role "$VOX_ROLE" > "$D/doctor.json"
proof=(--proof .runs/qualification --audio-proof .runs/audio-proof)
# If the 12-block matrix is already complete, point --calibration there instead.
python -m bench.live_matrix "${proof[@]}" --out "$D/cells"
evidence=(--doctor "$D/doctor.json" --calibration "$D/cells" "${proof[@]}")
python -B -S -m bench.live_speakers lock "${evidence[@]}" --out "$D/lock.json"
common=("${evidence[@]}" --lock "$D/lock.json" --corpus "$LIVE")
python -m bench.live_speakers smoke "${common[@]}" --sweep --out "$D/dev"
python -B -S -m bench.live_speakers check "${common[@]}" --out "$D/dev"
```

`lock` uses no recordings. It rechecks the decoder qualification and raw calibration, binds the doctor plan, model, binary, study, corpus and code hashes, and freezes the choice **before** evaluation. For the four cells the simpler comparator is `eager/full`; for a separate `--plan screen` it is the first native arm, which must be listed first. Choose the smallest median block mean among the comparator and schedules saving at least 1% against it with positive paired 95% lower saving. No result-based choice from speech. `lock --also eager/graph-layer` can add a distinct, calibrated control; do not repeat the selected arm. Native choices are `full`, `layerwise`, `graph`, `graph-layer` and `graph-compact`, with `eager` or `graph` audio and an optional `/processor`, `/cached` or `/cuda` frontend. In this original four-cell plan neither pair decoders nor alternative fill implementations are covered. The separate resident variant below additionally admits `exact` and `fused` with their own complete proofs. The failed `padded` implementation remains excluded. Graph audio also requires the matching parity and trace, including raw profile digests at launch.

After the smoke and time/budget review, choose **one** evaluation scope. This example runs the full curve; omit `--sweep` for the primary comparison alone. Use a new directory and retain any failed attempt. The CLI never provisions hardware or fetches a corpus.

```bash
python -m bench.live_speakers run "${common[@]}" --sweep --out "$D/paired"
python -B -S -m bench.live_speakers check "${common[@]}" --out "$D/paired"
```

## Boundaries and checks

- Each delay constructs **one** resident `LiveTranscriber` including verified model load and delay-specific packing. Switch the arm only between closed sessions. Warm each on a separate 200-tick cyclic debug burst, require matching IDs, text and stop, release the resident before the next delay. `startup.json` charges preflight and corpus verification/staging. Each delay's `setup.json` and `cost.json` report initialization, warmups, block wall time and teardown; nested durations are not additive.
- Seeded Williams rows balance positions and within-row predecessors; `plan.json` also counts actual transitions across rows. Speaker order is shuffled within each pass and repeated across delays. Every request uses a new [paced client](../bench/live_replay.py) with independent 320-sample releases. No precomputed features. Setup, prefill and padded drain are separate from steady ticks, not removed from word delivery. Graph fill and replay spans use host counters, not proof of kernel count.
- `480/0000.json.gz` etc. retain each client's packet times, ticks, IDs, receipts, [word score](word-score.md), setup, memory and telemetry. `check` is CPU-only: supply the same evidence and prepared inputs, no model or CUDA. It rebuilds the plan, binds PCM and reference hashes, checks the packet clock, decisions, stops, receipt ownership, graph counters and repeated outputs, and recomputes scores, digests and summaries. `failure.json` or incomplete records preclude verification. Keep raw logs and host paths private until reviewed.
- `summary.json` → `by_delay` → `480` etc. contains `arms`, `vs_stock` at equal delay and `vs_480` for each arm's own shorter delay. Four passes yield one median per exact timed word, then a pooled nearest-rank p95 and 10,000 paired speaker draws. Inspect `stock_mismatches`, omissions, coverage and missing telemetry. `speaker_gate` uses all normalized reference words for the 80% timed fraction, no WER or deletion increase, complete input and <0.1% late scheduled-to-ID ticks. Scheduled-to-delivery tails and late counts are reported separately. A failed full primary gate blocks the shorter sweep. `delay_gate` also requires no late ticks, at least 10 ms saving, no more deletions than 480 and upper 95% WER change ≤0.005. Both gates are `null` or absent for diagnostics. Neither is a release verdict.

**CPU evidence only:** `python3 -B -S -m unittest -v tests.test_live_speakers` exercises synthetic timing ledgers, order and lock rejection, a mocked serial delay sweep and timeout preservation. No real transcription, protected recordings or GPU measurements are involved.


## Resident banks and continuous speech

[Four 15-minute visits, including the failed coverage gate](meeting.md). The same [offline recheck](../bench/meeting_audit.py) uses the recorded proxy references, no audio or model downloads.

`VOX_CALIBRATION=resident` selects the retained-bank comparison directory rather than the initial four cells. Arm names are evaluated in declared complexity order. Move from the incumbent only for ≥1% lower median block mean and a strictly positive paired 95% lower limit. The frozen lock binds the backend, frontend, decoder, proof, feature and source hashes. Exact and fused arms reset their own already-warmed bank before each speaker. The initial setup and capture cost is in `setup.json`; per-speaker setup is the cost to reset. The 480 ms sweep gate still applies; no automatic admission of a lower delay.

```bash
# Continue the completed study folder in docs/live.md. Inspect the lock before proceeding.
export VOX_CALIBRATION=resident
python3 -B -m bench.live_corpus --prepare "$VOX_CORPUS"
scripts/live-study.sh lock
scripts/live-study.sh smoke --out "$VOX_STUDY/dev"
scripts/live-study.sh check --out "$VOX_STUDY/dev"
VOX_SOAK="$VOX_STUDY/soak-dev" scripts/live-study.sh soak --short
# Protected audio: only after BOTH engines are frozen and smoke accepted.
scripts/live-study.sh soak
scripts/live-study.sh run --sweep --out "$VOX_STUDY/speakers"
scripts/live-study.sh check --out "$VOX_STUDY/speakers"
```

`soak` uses the entire 900 s AMI meeting channel, two arms twice in fresh processes in seeded ABBA or BAAB order. Audit allocator samples every 750 decisions and the text cursor past wrap. It is one session, not a population confidence interval. The separate `--short` uses only the 16 s development slice. Four full speaker passes at just one delay cost at least 54 min 34 s in wall pacing; all four require ≥3 h 38 min, plus initialization and drain. The full soak requires another hour. Do not reclassify incomplete work or timeouts as successful sessions.
