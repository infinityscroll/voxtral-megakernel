# Auditing the supplementary paced WebSocket comparison

This is an **offline consistency check**, not a measurement driver or a new selection rule. The frozen protocol is [wire-study.json](../manifests/wire-study.json). It compares one loopback client at 480 ms on the development PRO board, in separate server visits. It does not measure native host-ID delivery, acknowledge how much audio reached the model, establish effective graph mode, or support a desktop, capacity or universal speed claim.

## Recorded outcome

The [original 480 ms network report](wire-results.md) reproduced from all 216 requests. The combined check correctly exits 2 with `stock provenance`: the local four-delay sweep retains an incomplete 240 ms block. Do not remove its failure marker or treat the network pilot as a replacement. `python3 -BS -m bench.wire_observations --check` requires that refusal and separately reconstructs the clocks and reported scores. This supplemental command awards no pass, and rejects any other error.

## Run after collection

From the repository root, use Python 3.11+ (stdlib). Set `VOX_WIRE_ROOT` to the completed `run` root, `VOX_STOCK_STUDY` to the full local speaker study directory containing `plan.json`, `480/report.json` and its numbered stock receipts, and `VOX_REFERENCES` to the directory of the 27 manifest-pinned **reference JSONs**. No WAVs, model, environment activation or server are needed. Supply the previously selected graph **request**, not a mode chosen after reading results. The example uses the default request.

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
python3 -BS -m unittest tests.test_wire_audit tests.test_wire_pair tests.test_vllm_live
python3 -BS -m bench.wire_audit \
  --out "${VOX_WIRE_ROOT:?}" --stock "${VOX_STOCK_STUDY:?}" \
  --references "${VOX_REFERENCES:?}" \
  --lock results/live/board-b/chosen/lock.json \
  --graph "${VOX_WIRE_GRAPH:-FULL_AND_PIECEWISE}"
```

Exit 0 means the evidence passed and the native word thresholds were met. Exit 1 **with a JSON report** means valid evidence but a missed native word threshold. Evidence errors stop without a report (normally exit 2); never treat an error as a tie or drop failed speakers. The 20% ordinal stretch goal is separate. Read the peer coverage and quality flags before interpreting any comparison. These flags do not qualify either server under local host-ID gates.

Preserve the original root `report.json` and all eight numbered directories, including `clock.txt`, `server.json`, server logs, `wire/{plan,receipt}.json`, `wire/warm.json.gz` and every numbered visit's 27 clip logs. Keep failed attempts separately. This checker does not rewrite or regenerate evidence. The original `wire_pair.report` verifies live corpus WAVs; this supplement instead checks the recorded float PCM hashes and lengths against the pinned roster, signed-16 hash consistency across all visits, and hashes of the reference JSONs. It does not re-read audio or attest what went over the socket.

## What the clocks mean

* The handshake and start commit precede the independent producer's scheduled origin. The first packet ends at 320 samples (20 ms), **not** time zero. The first decision needs sample 9,000 (562.5 ms), first available in the 9,280-sample packet (580 ms). A blank still counts. `first_delta_from_origin_ms` is not first visible text.
* Each subsequent zero-based ordinal `i` needs `(7+i)*1280+200` samples. The frozen secondary series starts at `i=1` and stops at the last window ending on real audio. Its latency includes packetization, queuing and transport. At 16 kHz this leaves 7.5 ms between nominal availability and the usual containing packet deadline. Neither prefill nor the drain enters that series; **both** enter transcript and final-event checks. There are 5,398 nominal decisions and 4,910 secondary timings per complete pass per arm (21,592 and 19,640 over four passes), excluding warmups.
* After the last real packet (possibly short), both arms send `(-samples) % 1280` zero samples if needed, then final commit. Padding can release one more window; later windows require drain. The checker rejects receipts before the corresponding send completed, including ambiguous in-flight sends. The denominators remain real samples; finalization starts at scheduled real EOF, not the last successful write. There must be 39 prompt tokens and `ceil(samples/1280)+10` completion tokens, the latter exactly matching the number of deltas. Equal counts do not prove token-to-delta identity.
* The checker reconstructs the send cursor at every receipt, replays the frozen whitespace-or-done policy including partials, checks event indices, text, ordering, EOF state and timing, and recomputes summaries and word scores. A UTF-8 fragment, marker or blank cannot disappear from the ordinal sequence. Exact delta strings must recur within each arm, not just the stripped transcript. This is stronger than checking `final_text` alone; it cannot detect substitutions between indistinguishable blanks.

## Pairing, thresholds and operational limits

The order is vLLM/native, native/vLLM, repeated twice. Each pair uses identical shuffled speaker order. The checker replays the full frozen estimator and compares the published report, not just its headline. It takes per-word medians across four passes, pools each arm's own timed matches, and computes nearest-rank p95, resampling the **27 speakers in pairs** 10,000 times with seed 20261227. `common_endpoints` is descriptive, not an intersection filter. Signed acoustic-end-to-committed-word latency includes model delay. The interval is for the difference in pooled p95s, not the p95 of paired differences. It does not resample machine state or eliminate visit-level confounding.

Native needs at least 80% of **all reference words** timed, no additional word errors or deletions versus either matched HF stock or vLLM, no drops, at least 10 ms saved and a strictly positive lower paired limit. The supplement rescores all 108 HF stock requests at 480 ms, not just a supplied aggregate. The diagnostic `over_80ms` counts scheduled-to-wire ordinals; it is not a local late-ID count. First-delta and finalization summaries pool 108 sessions per arm, not independent speakers.

`scripts/wire-pair.sh` uses fresh directories, process groups, health/readiness checks, a cleanup trap and pipeline failure propagation. It requires Linux `setsid`, GNU nanosecond `date`, exported absolute paths and the isolated client dependencies. A native record is written after listen; vLLM's launch record alone is **not** readiness. The trap ignores shutdown status and has no hard timeout on its final `wait`; logs and process exit still need operational review. Clock envelopes and unique aliases/sessions help catch splices but cannot prove exclusive residency, hardware UUID, shutdown or continuous device health. Both telemetry samples must be below 30 GiB; the original report's maximum only covers *before* samples, while `observed_peak_mib` covers before and after, not transient peaks. Warmups have no receipt hash or telemetry. File hashes identify consistency, not authenticity; preserve an independent archive digest.

The historical `results/live/board-b/vllm/combined` receipts are useful for client-clock tests but use an older launcher hash. `worker-trace` is a profiled diagnostic. Neither can fill a visit or prove graph replay during timed requests. Development-mode choice and independent graph evidence must be documented separately; the checker verifies one fixed requested mode, not that selection or its effective execution.
