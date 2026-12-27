# Native live capacity probe (opt-in, unmeasured)

This is a local scheduler for a separately authorized, **later** release run. It does not reopen locked recordings, change the study protocol, start a service, or raise the normal one-session limit. No GPU load, quality pass, stream count, price or comparison is claimed here. Do not run it during single-stream measurements.

## Entry conditions

Use the original pinned Linux release environment and a dedicated RTX 5090. Obtain approval for the source rights, measurement plan, full machine budget and time, including clean repeats. Recheck the release qualification, speaker study and all four long-session logs with their original auditors first. The operator must review the approved plan hash independently. A digest detects changed files; it is not proof of authorization, provenance, speaker independence or a successful audit.

Use a private, immutable local directory. Every receipt is a JSON object `{"file":"relative/path","sha256":"<64 lowercase hex digits>"}`. **All** paths, including nested receipts, resolve inside the plan's directory. The top-level JSON plan has these required fields:

| Field | Value |
|---|---|
| `authorized_for_capacity`, `audited` | Both literally `true`, only after the reviews above. |
| `lock`, `schedule`, `summary` | Receipts for the speaker lock, `plan.json` and `summary.json` of the full four-pass 27-speaker release study. The selected native arm must pass at 480 ms; no diagnostic or substituted schedule. |
| `isolation` | Receipt for a passing `bench.live_isolation` output with this exact driver, release identity, encoder, decoder, frontend and delay. |
| `soak` | Four receipts for audited `bench.live_soak` **attempt.json.gz logs** in slot order (no audio). Both selected-arm runs must pass against each stock run. The harness checks identity, order, timing, wrap and reported quality; it does not reopen any prior study recordings or repeat the protected alignment audit. |
| `sources` | Ordered array of 1, 2, 4, 8, 16 or 32 receipts, one per independent source manifest. This fixes the maximum attempted load, not a promised count. |

Each source manifest must contain:

- `authorized: true`, `fresh_speaker_disjoint: true`, `reserved: false`, a nonempty `license` string documenting permission, unique `speaker` and `recording` strings, `samples: 14400000`, and `pcm_f32le_sha256` (decoded little-endian float32 samples).
- `wav`: receipt for a fresh 900-second, mono, 16 kHz recording. No copying, cyclic extension, slicing a reserved recording, alternate encodings of the same speaker, or relabeling. Duplicate IDs, WAV hashes, PCM hashes and known study IDs or hashes are rejected. This cannot discover undisclosed overlap. Vet before staging.
- `reference`: receipt for a manually checked, complete English word array, e.g. `[{"word":"hello","end_sample":8100}]`, with exclusive acoustic end offsets in that exact PCM. Use natural sessions with representative accents, pauses, conversation and noise. Freeze selection and timing before the native run.
- `stock`: receipt for a separately authorized gzip JSON raw paced `eager/stock` attempt at 480 ms on the **same new source** and release identity, in the `bench.live_soak` record format. It needs the full packets, ticks, receipts, decoder and memory metadata, not just WER. The harness checks the clock, stop, IDs, PCM identity and recomputes word scores with `bench.word_score`. There is no source acquisition or stock generation in this command. If these records do not exist, stop.

The debug warmup needs the pinned local debug assets already used for calibration. No downloads. Keep all logs private: raw records include transcripts, events and alignment results. Allow substantial host RAM and disk for 45,000 packets and roughly 11,250 decisions per stream, plus repeated raw logs. Use a fresh output directory and an external process watchdog: Python timeouts cannot recover a wedged GPU driver.

```sh
# CPU synthetic checks only, from the repository root
python3 -BS -m unittest tests.test_capacity

# Future authorized release environment only, with an independently reviewed digest
python -m bench.capacity run --approved-plan-sha256 "$APPROVED_DIGEST" "$PLAN" "$NEW_OUTPUT"
```

## What is measured

The frozen `manifests/live-study.json` ladder starts at 1 and doubles through the supplied maximum, with synchronized then staggered starts at each load. Every phase gets one shared model/weight pack and fresh sessions on distinct CUDA streams. The harness checks writable native and graph spans, warms each session separately, then resets. The engine serializes steps. This tests local interleaved service, **not** simultaneous kernel execution, batching, network delivery or file throughput.

Each independent `vox.pcm_source` process schedules 320 samples every 20 ms from a monotonic origin, without consumer feedback. Staggering spaces origins evenly over one 80 ms tick. After the setup lead, the scheduler polls bounded 256-packet queues, servicing at most one packet per ready source per round. No sender may silently skip or retry input. Slow service, including another client's final drain, stays in measured queue wait. `results.json` records attempts before starting them, stream order, per-stream packet wait and tick tails, p99 queue spread across clients, jitter, late fraction, backlog, finalization, word tails, coverage, edits/counts, revisions and stock comparison. Per-stream gzip logs retain raw timings and edit paths. A sender stall or finalization overrun of 30 seconds is a failure.

Every stream must complete without gaps or drops, match the PCM digest, pass timeline/cursor checks, have at least 80% timed reference coverage, no extra normalized word errors or deletions versus its own stock run, strictly fewer than 0.1% late steady ticks (scheduled availability to ID >80 ms), and committed-word p95 at most 1,200 ms including model delay. No pooling to hide a slow client. VRAM must remain below 30 GiB: setup and periodic device-use samples plus allocator high-water checks, not a physical allocation cap. Session bytes are incremental allocated bytes after warmup/reset, not attributable per-stream peaks; peak allocated and reserved bytes are device-wide. External transient allocations can escape sampling.

Failure stops the ladder immediately after the failing phase; no auto-retry. A crash may leave `INCOMPLETE`; preserve it and its full bill. `highest_both_passed` is the highest observed two-phase pass in this run only. Do not extrapolate it. A release claim separately needs fresh-process repeats, matched clock/thermal and activity evidence, uncertainty estimates and tuned batched competitors under identical service levels. This harness provides none of those comparisons.

## Billing closeout

```sh
python -m bench.capacity cost "$NEW_OUTPUT/results.json" --all-in-usd "$FULL_BILL_USD"
```

Supply all distinct same-plan result files before `--all-in-usd` and all non-overlapping actual invoice amounts after it, **including** idle time, setup, failed attempts, watchdog kills and authorized retries, even when a failure produced no file. Reconcile against the provider ledger; the command cannot verify bills or detect omitted retries. The numerator is total metered host spend, not GPU busy time. A fully scored, passing stream contributes 0.25 audio hours, even if a peer fails the SLO. Interrupted or unvalidated phases receive zero credit. With no successful hours the ratio is `null`. This is campaign spend per successful audio hour, not a projected per-load rate.
