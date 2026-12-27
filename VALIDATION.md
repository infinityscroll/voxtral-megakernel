# Voxtral Realtime research status · 2026-12-27

CPU foundation only. No model weights downloaded, GPU launched or real-transcription claim made. The measured Whisper runs in a separate project do not validate this one.

| Milestone | Status | Evidence and next gate |
|---|---|---|
| Prior-art review | PASS | [Pinned sources and limitations](docs/prior-art.md). No world-first inference. |
| Model metadata | PASS | Four pinned JSON hashes verified using `python3 -B -m vox.contract --verify-dir /tmp/wmk-voxtral/contract` per [contract](docs/contract.md). No tensor validation. |
| CPU math, rolling cache, statistics, synthetic trace rejection | PASS | `python3 -B -m unittest discover -s tests -v`; `python3 -B -m vox.oracle`; `python3 -B -m vox.stream --demo`. No timed ASR result. |
| Native build / tiny BF16 fixture | BLOCKED | [Proposed smoke procedure](cuda/README.md). Needs separately authorized Linux SM 120 hardware. |
| Real weights, prefill, correctness, direct-launch proof | NOT RUN | Validate all four arms, cache wraps, full logits and emitted control IDs. |
| Full vs tuned CUDA Graph, WER, sustained 80-ms deadlines | NOT RUN | [Experiment and acceptance rules](docs/experiment.md). No conclusion on speed. |
