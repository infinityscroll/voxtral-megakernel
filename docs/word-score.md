# Acoustic word end to committed text

Rescore one **paced** [live replay](../bench/live_replay.py) from the checkout with Python 3.12 and the standard library. No model, network or GPU is used by the scorer.

```bash
python3 -B -S -m bench.word_score --reference words.json --run replay.json
python3 -B -S -m unittest tests.test_word_score
```

`bench.word_score.score(reference, events, origin_ns, final_text, samples)` returns the same JSON-ready metrics from the five inputs. `origin_ns` is the scheduled start of the first real sample. `samples` excludes padding. Reference ends are **exclusive**, positive, nondecreasing integer offsets into that same 16 kHz PCM; ties are allowed. Preserve alignment provenance: an approximate annotation does not become an exact acoustic measurement by scoring it.

## Synthetic example, not a timing result

`words.json`:

```json
[{"word":"check-in","end_sample":8000},{"word":"now","end_sample":14400}]
```

`replay.json`:

```json
{
  "origin_ns": 1000000000, "samples": 16000, "final_text": "Check-in now!",
  "events": [
    {"kind":"partial","text":" Check","index":0,"received_ns":1620000000,"audio_samples":9000,"draining":false},
    {"kind":"commit","text":" Check-in","index":2,"received_ns":1810000000,"audio_samples":11720,"draining":false},
    {"kind":"commit","text":" now!","index":9,"received_ns":2110000000,"audio_samples":16000,"draining":true},
    {"kind":"final","text":"Check-in now!","index":9,"received_ns":2130000000,"audio_samples":16000,"draining":true}
  ]
}
```

Record `received_ns` **at client receipt**, on the sender's monotonic clock. `index` is the triggering decision (gaps and repeats are normal); `audio_samples` is the real input consumed through that decision. Each partial replaces the current preview. Commits are append-only deltas including separators. Their concatenation, stripped **once**, must exactly equal `final_text` and the final callback, before normalization. The final callback never supplies a missing commit.

The example has three normalized matches but only two timed endpoints. The committed `in` arrived 310 ms after 8,000 samples; `now` arrived 210 ms after 14,400. Nothing was timed against an invented end for `check`.

## Reading a score

- Both sides use the existing [English normalization](../bench/metrics.py): NFKC, case folding, curly apostrophe conversion and word extraction preserving internal apostrophes. `wer = word_errors / reference_words` counts **all** normalized pieces. The exact Levenshtein alignment minimizes edits, then maximizes exact `matches`, then favors diagonal, deletion, insertion from the front. Timestamps never break ties. Traceback uses one byte per cell plus two score rows.
- `edits` locates `insertions`, `substitutions` and `deletions`. `omissions` lists deleted reference indices; `missing_words` includes substitutions too. `tail_errors` counts edits after the last exact match, or all edits if none matched. No edit receives a latency.
- Only the last normalized piece of each lexical source token has an endpoint. Earlier pieces count as `untimed_reference_words`. `coverage = timed_matches / endpoint_words`; `reference_coverage = timed_matches / reference_words` uses all normalized words. `missing_endpoints` counts unmatched eligible ends. Rates with empty denominators and unavailable timings are `null`. Silence still counts insertions.
- `pairs` gives zero-based normalized reference and hypothesis indices, source token, event and decision indices, and the signed `latency_ms = (received_ns - origin_ns - 62500 × end_sample) / 1000000`. This includes model delay and drain. Split words use the commit that completes the normalized word; later punctuation, other words and final delivery do not retime an unchanged prefix. Top-level `latency_ms` reports nearest-rank p50/p95/p99 over these pairs only. Inspect the count before quoting tails.
- `first_partial_ms` and `first_commit_ms` are first nonblank receipts since origin. `first_committed_word_ms` waits for a complete normalized word. `revisions` counts non-prefix changes to a visible preview, including replacement at commit or disappearance at final, not extensions. `finalization_ms` runs from scheduled real PCM end to the final **callback**, not return from `finish()`; `speech_end_to_final_ms` uses the last lexical endpoint instead.
- Missing final, unconsumed input or an outstanding preview leave `complete=false` and `incomplete_reasons`. `early_receipts` counts callbacks preceding scheduled availability of their own input, distinct from negative word latency. CLI exit 1 keeps diagnostic JSON for incomplete or early runs; exit 2 rejects malformed timelines, changed text, an explicit non-paced clock or a mismatched recorded `reference_sha256`. The CLI also respects replay `status` and `complete`. This does not certify packet integrity, deadlines or a quality pass.

## Paired uncertainty

`bench.word_score.paired(baseline, candidate)` takes two mappings from independent speaker ID to a list of `score()` outputs. Defaults follow the [live study](../manifests/live-study.json): four complete repeats, seed 20261227, 10,000 paired speaker draws. Check the full planned roster, PCM hashes, schedule and eligibility separately. `reference_key` binds source spellings, ends and sample count, **not** audio bytes. Do not add the single long meeting to the speaker sample.

The helper refuses unmatched keys or references, missing repeats, changed alignments within an arm, early receipts and untimed or incomplete sessions. It takes a median per timed word over repeats, then pools each arm's own exact endpoints; inspect `common_endpoints`, coverage and omissions alongside p95. Corpus WER counts each speaker once. `paired_95` contains percentile intervals for `p95_saving_ms` (baseline minus candidate) and `wer_delta` (candidate minus baseline, a fraction). `reduction` and `speedup` are only defined for positive p95s. No win is inferred.

[CPU tests](../tests/test_word_score.py) use synthetic records only, including a 1,600-word alignment with all three edit types. They do not establish model accuracy, streaming performance or hardware qualification.


## Explaining slow words (post-study, local records only)

```bash
python3 -BS -m bench.word_clock "$SOAK/0/attempt.json.gz" "$VOX_CORPUS/ami-EN2002d-C.json"
```

This **does not change the score**. It rechecks the original packet, tick and event clocks, then splits each original matched word at the nominal time of the last audio sample required by its commit decision. The first interval includes model delay, predictions, nonprinting tokens, the boundary rule and annotation error. The other includes packetization and scheduling, inference and the synchronous callback. A drain uses the real sample count. Signed times, incomplete words and the original edit path stay intact. The first interval is not a pure acoustic measurement; the second is not pure GPU time. Percentiles of these intervals cannot be added.

Two diagnostic flags help explain unusually long waits. `ambiguous` asks whether any **equally good** lexical alignment (same minimum edits, then maximum exact matches) pairs that reference word differently. The suffix/forward passes consider all tied edges without looking at times; no word is reassigned or removed. `preview` records a prior partial only when its full text exactly matches the delivered delta. It counts intervening streaming padding IDs and records whether the following word marker triggered the commit. An identical preview in hindsight wasn't a guaranteed word at the time. The 1,200 ms diagnostic split is the existing capacity threshold, not an outlier filter. The additional one-second preview flag is descriptive, not a registration or selection rule.

For separate rendering of the original results see [scorecards](scorecard.md); for the different network protocol see [wire checks](wire-audit.md).

## Secondary intervals for pooled delivery tails

After the original data checks, `python3 -BS -m bench.delivery_intervals "$STUDY" --delay 480` reconstructs the word saving interval and additionally resamples the pooled scheduled-to-delivery p95 for a local two-arm block. `python3 -BS -m bench.delivery_intervals "$VOX_WIRE_ROOT" --network` does the corresponding **wire ordinal** comparison after its own audit. These descriptive intervals are post-study checks, not a replacement decision rule. Each of 10,000 draws chooses 27 speakers with replacement and applies the **same multiplicities to both arms**. Keep every tick of every repetition for each sampled speaker, take the pooled nearest-rank p95 per arm, then the difference and 1 − candidate/baseline. Do not resample individual ticks. For the separate acoustic-word calculation, take each matched word's four-repeat median before sampling. The independent order-statistic implementation must reproduce the registered p95 difference and original word interval.
