# Read one local live replay result

From the checkout root, use Python's standard library. The default is Markdown on stdout; `-o` creates a **new** file in an existing directory, never overwriting a previous card. No model, GPU, downloads or audio required.

```sh
# 16-second development example only. Not a speaker study or a meeting result.
python3 -BS -m bench.live_scorecard results/live/board-b/chosen/development/summary.json

# Set STUDY and SOAK to the respective output directories after checking the evidence.
python3 -BS -m bench.live_scorecard "$STUDY/summary.json" -o speakers.md
python3 -BS -m bench.live_scorecard "$STUDY/480/report.json" -o primary-block.md
for slot in 0 1 2 3; do
    python3 -BS -m bench.live_scorecard "$SOAK/$slot/report.json" -o "visit-$slot.md" || break
done
```

- **Speaker summary:** one hardware role, device, plan and cohort. The 16 s development slice is a plumbing check. A one-pass diagnostic uses the 27 evaluation speakers but cannot qualify a schedule. Only a full four-pass sweep lists admitted shorter delays, per arm, from the recorded gates. There is no automatic choice or release verdict. An isolated delay report lacks device and study startup; it does not prove the whole run finished.
- **Soak:** one visit per file, never pooled. The visit JSON omits device, scope label and cold-start breakdown. At the frozen 20 ms packet cadence, `packet_jitter_ms.n` distinguishes 800 packets (16 s development) from 45,000 (900 s AMI proxy alignment; requires last position ≥8192). Visit setup includes initialization and warmup, unlike per-request speaker setup. A visit is not a four-visit audit or a population estimate.
- **Failure handling:** exit 0 means rendered, not gate passed. Missing or inconsistent evidence, `INCOMPLETE` or `FAILED` yields a no-score card and exit 1. A `failure.json`, `FAILED` or `INCOMPLETE` marker beside the input or above a numbered block/slot takes precedence. Keep files in their original layout: a detached report cannot reveal missing siblings or failure markers. Exit 2 indicates usage or output error.

## Interpretation and limits

Read committed-word p95 together with substitution/insertion/deletion counts, WER and timing coverage. Unmatched words get no latency. Timed/reference includes *all* normalized reference words in the denominator; endpoint coverage includes only eligible ends. Speaker comparisons use one transcript per speaker, per-word medians across passes, and paired speaker bootstrap intervals. Compare against stock at equal delay, or against the same arm at 480 ms. Positive p95 savings are better; positive WER changes in percentage points are worse. Gates are displayed as recorded, not inferred from rounded values.

First partial and first complete word start at input origin. Scheduled-to-ID and scheduled-to-delivery tails use steady ticks, not word endpoints. Do not add warmup or block wall time to word latency. The producer checks for missing packets and unconsumed audio before scoring; pooled JSON has no independent drop counter. The card does not reconstruct raw logs, audit hardware, or compare external, network or burst performance. It checks basic report consistency and, for a summary with adjacent `plan.json`, the plan digest, arms, mode and delay set. Use the original [speaker check and soak audit](live-speakers.md) for verification, and see [word scoring](word-score.md) for definitions.

Synthetic tests: `python3 -BS -m unittest -v tests.test_live_scorecard`.
