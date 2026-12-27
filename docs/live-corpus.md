# Live speech inputs: three separate workloads

These are **inputs, not engine results**. The [frozen manifest](../manifests/live-corpus.json) adds no audio to Git and does not change either historical LibriSpeech study. Select by `group`, not by globbing the output directory.

| Group | Use | Source and target | Delivered seconds | Timed lexical items | Normalized words |
|---|---|---|---:|---:|---:|
| `accented` | Evaluation, human-corrected word ends | 27 English VoxPopuli excerpts, 27 speaker IDs, 11 source accent labels | 409.22875 | 1,001 | 1,004 |
| `meeting` | Evaluation, continuous headset feed through KV wrap | `ami-EN2002d-C`, speaker MEE071, headset 2 | 900 | 1,341 | 1,354 |
| `development` | Smoke, tuning and tracing **only** | `ami-IN1001-A`, speaker MIO024, headset 0 | 900 | 1,464 | 1,468 |

Do not pool the groups. The meeting is one natural conversation, not 1,341 independent experiments. Its word times are **forced-alignment estimates**, not human-labeled acoustic boundaries. Preserve pauses and microphone bleed. Score the target headset speaker only, not the whole meeting. A single meeting cannot supply a population confidence interval. The short recordings support pairing by speaker; they are not a 15-minute stream.

## Prepare and verify

From the checkout, using Python 3.12 and only the standard library:

```sh
LIVE="$HOME/.cache/vox-live-v1"
python3 -B -m bench.live_corpus --prepare "$LIVE"
python3 -B -m bench.live_corpus --check "$LIVE"   # offline
python3 -BS -m unittest -v tests.test_live_corpus  # synthetic fixtures, no download
```

Add `--group development`, `--group accented` or `--group meeting` to either corpus command to restrict it. All groups together transfer about 95 MB and leave 70,907,106 bytes in 29 WAV/JSON pairs. The [tool](../bench/live_corpus.py) pins the manifest SHA-256 `2255cc1ddbc8a3faf8b0f5f8fb8bfadec988fa526d0e41f400dc45f69428ec79`. It checks downloaded hashes before parsing, requests only the two required AMI WAV prefixes, and refuses an ignored byte range. Retry a network failure with the same command. Existing pairs must verify; move a corrupt or partial pair aside rather than changing the lock. Don't replace a missing speaker.

Each `<id>.wav` is signed PCM16 mono at 16 kHz. Divide samples by **32768** without clipping or gain; `pcm_f32le_sha256` covers the resulting little-endian float32 bytes, excluding the header. Each `<id>.json` is a list of `{"word": str, "end_sample": int}` in transcript order. Offsets are **exclusive**, relative to the first sample of the delivered WAV. Convert decimal source seconds to samples by rounding to nearest, ties to even. Reject a missing, non-finite or non-positive interval, non-increasing end, empty lexical item or out-of-bounds cut. Never sort, interpolate or infer ends from the recognizer.

Use [English normalization](../bench/metrics.py) symmetrically for WER. Keep all normalized pieces of a compound for WER, but only the last has a supplied end. Count untimed pieces and omissions explicitly; don't assign the same end to every piece. Example check: `clip_001` has 153,809 samples, 41 items and first/last ends 7,893 and 148,580. The two AMI channels have long lead-ins: first target word ends at 70.84 s (evaluation) and 78.22 s (development).

On the GPU host, prepare there or copy the pairs to `$LIVE` and rerun `--check` from the same revision. With the pinned client environment active, verify the actual loader **before** timing. The example also identifies a 16 s development-only shape check containing 45 target lexical items; it is neither a continuous-session result nor the historical burst. Don't use these references for decoder input or endpoint detection.

```sh
python3 -B - "$LIVE" <<'PY'
import hashlib, json, sys
from pathlib import Path
import soundfile as sf
from bench.live_corpus import corpus
root = Path(sys.argv[1])
row, = corpus(root, group="development")
x, rate = sf.read(root / row["file"], dtype="float32")
assert rate == 16000 and x.shape == (row["samples"],)
assert hashlib.sha256(x.astype("<f4", copy=False)).hexdigest() == row["pcm_f32le_sha256"]
start, stop = 368 * rate, 384 * rate
assert hashlib.sha256(x[start:stop].astype("<f4", copy=False)).hexdigest() == "cea1b292485ddc970ed011726e34554a1bee934cee892db7b84e62e5a6aadfe4"
refs = json.loads((root / row["reference"]).read_bytes())
print(stop - start, "samples,", sum(start < r["end_sample"] <= stop for r in refs), "items")
PY
```

CPU loader check, 2026-12-27: SoundFile 0.14.0 (libsndfile 1.2.2) matched all 29 float32 hashes. The sibling Whisper `wmk.audio.load_pcm` (PyAV 15.1.0) matched all 27 `accented` WAVs and rejected both 900 s files as over 30 s. No inference was run. An exploratory Whisper endpoint evaluation can reuse the short WAVs in place. Keep it separate from the frozen test-clean comparison; distinguish the last lexical end from EOF and the application endpoint.

## Selection and alignment audit

- **Short:** take *all* VoxPopuli accented-English items in [AlignBench v1.0](https://huggingface.co/datasets/descript/alignbench/tree/acd5f1fda6ae5e5da29bf23bba474a0899d6ffb2), not the other corpora or its `asr/` or prediction files. Match `attribution.csv` segment IDs to `session_id + "-" + id_` in the [source test metadata](https://dl.fbaipublicfiles.com/voxpopuli/annotations/asr/asr_en_accented.tsv.gz); require the gold-transcript flag, matching speaker and accent, and distinct IDs. Match `alignment.txt` words to whitespace-split `transcript.txt` and all three files to the publisher's checksums. The publisher reports three independent corrections of jittered machine drafts followed by consensus. Residual draft bias and annotation uncertainty remain. The [publisher](https://huggingface.co/datasets/descript/alignbench/blob/acd5f1fda6ae5e5da29bf23bba474a0899d6ffb2/README.md) designates this a test set; do not train, fine-tune or select settings on it.
- **Long:** use non-scenario AMI [Full-corpus-ASR](https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml) test EN2002b/d (avoid a/c, flagged in the annotation README) and, separately, the [French-accented discussion](https://groups.inf.ed.ac.uk/ami/corpus/nonscenariomeetings.shtml) training pool IN1001/1008/1009 for development. For each headset, take the prefix to the first integer second in 900–910 with no lexical interval within 100 ms of the cut. Require at least 200 timed items and a gap of at least 2 s between target words. Within each pool take the most timed words, breaking ties by meeting ID then channel. Both chosen cuts are 900 s. Participant rosters are disjoint. Only RIFF and data lengths change; no looping, splicing or trimming at the start.
- Verify `corpusResources/meetings.xml` channel/agent/global ID, then take `w` elements excluding `punc="true"` in `words/<meeting>.<agent>.words.xml`. Keep fillers, disfluencies represented as words, original spelling and compounds. Non-word events and gaps have no invented transcript. [AMI describes](https://groups.inf.ed.ac.uk/ami/corpus/transcription.shtml) manual transcription with automatic word timings. The [download](https://groups.inf.ed.ac.uk/ami/download/) labels the archive 1.6.2; its bundled README says 1.7. Use the pinned bytes.
- **Observed, CPU only:** all 29 pairs verified against the prepared hashes, including a separate float32 conversion. The evaluation/development recordings have 39/31 inter-word gaps of at least 2 s. Excluding 0.5 s at each gap edge, pooled residual RMS was −49.8/−41.5 dBFS (`20 log10` of RMS after division by 32768). This includes room sound, other talkers and nonlexical sounds; it is not calibrated noise or SNR. Three evaluation samples already equal −32768 in the source. The conversion preserves them as −1. No ASR or model-based selection was used. Disjointness is by published corpus IDs; cross-corpus identity and model training overlap are unknown.

## Attribution

- [Vaidya et al., *FuseAlign: Forced Alignment in the Wild*](https://arxiv.org/abs/2609.33650), Descript, AlignBench v1.0 annotations and metadata, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We select excerpts and convert reference timing to samples. See [per-clip credits and upstream modifications](https://huggingface.co/datasets/descript/alignbench/blob/acd5f1fda6ae5e5da29bf23bba474a0899d6ffb2/attribution.csv), including AAC round-trip and 16 kHz decoding.
- [Wang et al., VoxPopuli](https://aclanthology.org/2021.acl-long.80/), Meta AI, [data](https://huggingface.co/datasets/facebook/voxpopuli) published as [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). © European Union, 2009–2020 – Source: European Parliament. See the [original material notice](https://www.europarl.europa.eu/legal-notice/en/). Keep source URLs and acknowledgments with any excerpts.
- Carletta et al., *The AMI Meeting Corpus: A Pre-Announcement*, University of Edinburgh / AMI Consortium, [signals and transcripts](https://groups.inf.ed.ac.uk/ami/corpus/) under [CC BY 4.0](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml). Keep these credits, license and changes with derived data. Repository licensing does not relicense recordings.
