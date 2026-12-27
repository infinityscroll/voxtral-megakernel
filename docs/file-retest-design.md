# Second experiment: can the step win become a file win?

**Prospective protocol for a separate, user-authorized follow-up.** The first comparison is archived at `e40d57a20d716ab6bf08d4491f5f0abe2b62565a`. It won on isolated median decoder latency but lost by 2.57 ms per file to the 159-node graph. Its [file data](../results/pro/files/) and [position analysis](positions.svg) remain the results of that study, not a baseline to quietly replace. This protocol is registered before the new cohort is decoded.

## Hypothesis and bounded choices

In the original short tape, one launch won the median in 20/20 blocks but the sum in 0/20 against the 159-node graph. The cost alternated at short lengths. Odd key counts above 44 need a strided, 16-lane reduction to match this cuBLAS version. The CTA-private branch used 16 serial shuffles per row, repeated in each eight-column V tile. Another potential cost was direct dispatch: several Python tensor attribute accesses per tensor per tick. These are hypotheses, not a causal decomposition of the old file gap.

Keep the original arithmetic, data layout, grid factor, audio driver, logits, KV, token policy, timers and device. Move the same per-launch metadata checks into PyTorch's native tensor interface, including device, dtype, shape, exact stride, alias, alignment and stream checks. Do not eliminate validation or hold a raw pointer across invocations. Compare four variants on **only** the original calibration speaker:

- `native`: same short attention schedule with native metadata access.
- `share`: use the existing separate score phase when strided short attention would need more than four rounds per tile.
- `transpose`: write sixteen partial sums per short strided row into padded shared storage and consume them serially in the same order. This is an intra-CTA transpose, not a global attention matrix.
- `vector`: same transpose plus aligned packet reads for contiguous short dots.

One warmup then five warm whole-file measurements per policy, randomized order with a fixed seed. Reject a variant that changes the calibration IDs or text. Freeze the lowest median before rerunning the production qualification suite. Do not replace a failed winner using validation results. For comparison include the ordinary 159-node graph, a second graph which can use a pre-captured 133-node local-attention schedule for short prefixes, the captured 26-call control, direct 26-call control, stock text and the first binary’s `full`. Graphs are instantiated before timed files, never recaptured mid-stream. The incumbent uses identical packed weights and driver with the original extension loaded from its own verified build. Test all controls even if calibration indicates an inconvenient result.

## Independent evaluation

The [machine-readable design](../manifests/file-retest.json) is authoritative. Keep the first dev-clean validation set closed to further tuning. Use 32 disjoint speakers from [LibriSpeech dev-other](https://www.openslr.org/12/), a more challenging public split. Match the original deterministic speaker and clip ranking, treating the entire chosen recording as input; do not select examples on model outputs, speech rate, transcription, errors or observed latency. Do not touch the Whisper project’s test-clean holdout. The new experiment compares engines **within** the new cohort. Different duration and speech distributions make comparisons of absolute latency or WER across the two cohorts misleading.

Use the same synchronous file-to-text boundary as the original study; one warmup plus five timed passes per file and per arm, rotating order. Require all 1,120 timed rows. Score per-speaker median latency, corpus word errors, exact control IDs, raw text, stops and cache position counts. The primary test is against the original file-winning 159-node graph. Resample paired speakers 10,000 times; test 1 minus the ratio of median latencies. Require the lower 95% endpoint above zero and no quality/coverage regression for a primary win. Report intervals for other engines separately; no simultaneous significance claim. All estimates are conditional on one board and this pilot. No quality gate, timer, sample or graph may be changed after inspecting the holdout.

The wall-paced measurements from the first study remain attached to the first binary only. A separate paired decoder replay of the new build, if time permits after the file test, is supporting evidence, not a replacement for the original experiment or a new sustained result.
