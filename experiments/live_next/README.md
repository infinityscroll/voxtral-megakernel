# A separate application experiment, not a replacement score

[Registered design](protocol.json) · [independent sender](PACKETS.md) · [append-only separator consumer](WORDS.md) · [driver](trial.py)

The [15-minute comparison](../../docs/meeting.md) separates a 7.5 ms quantization wait from a much larger problem: an immutable-looking preview is not necessarily a completed word. This pilot changes **no model, inference code, delay, chunk of speech or GPU binary**. It deliberately changes the producer phase and/or client policy. Do not pool it with any registered primary or wire result.

- Normal vs aligned: deliver consecutive 320-sample packets, or one packet ending at the first steady window phase (200 samples), then 320-sample packets. Clip the last packet. Both senders release each packet only after its final sample. Nominal steady wait is 7.5 vs 0 ms; actual receipt includes jitter. Prefill rounding changes from 17.5 to 10 ms. This requires control over audio packetization, not access to future samples.
- Marker vs separators: either retain ordinary application commits, or let an additional synchronous consumer forward previously unsent bytes at irreversible literal punctuation. Never use silence, elapsed time, future IDs or partials as commits. These are **application text deltas**, not necessarily a completed name or abbreviation. Both arms log the incoming callbacks and separately timestamp the final downstream sink. The full final transcript, all IDs, stop and alignment edits must match. Only the new emitted text events are scored; CPU replay of old logs cannot measure the new receipt time.

## Evidence and future execution

**GPU status (28 Dec 2026): not run.** The pre-reserved time for a full trial was unavailable after required archival. Both the 16 s pilot and the conditional 900 s extension remain prospective. The sender and separator unit tests and the real earlier recording analysis are not measurements of this new application path.

```bash
# In this checkout
python3 -BS -m unittest tests.test_live_boundaries tests.test_offset_source tests.test_delivery_probe
# Repeat with the optional CPU dependencies for real spawned synthetic PCM clocks.
python -B -m unittest tests.test_live_boundaries tests.test_offset_source tests.test_delivery_probe
```

For a separate, authorized PRO validation use V5's exact qualifying checkout, binary, graph evidence, full lock and the [prepared **development** group](../../docs/live-corpus.md). The extension is never substituted or rebuilt by this driver. Set `EXTRA` to an absolute copy of this checkout retaining `experiments/live_next`, `VOX_STUDY` to the V5 study directory and `VOX_CORPUS` to the prepared public data. Use an empty destination and reserve at least 5–7 minutes. A different GPU/build requires a new, separately pinned protocol, not a changed historical digest.

```bash
cd "$V5"
export VOX_ROLE=development VOX_DATA=/absolute/vox-cache VOX_FACTOR=3 VOX_PHASES=0 VOX_FILE_POLICY=3
source scripts/env.sh
export PYTHONPATH="$EXTRA:$PYTHONPATH"
python -Bu -m experiments.live_next.trial --lock "$VOX_STUDY/lock.json" \
    --corpus "$VOX_CORPUS" --out "$NEW_DIR"
# Rebuild offline using only the logs and matching sources:
python -BS -m experiments.live_next.trial --lock "$VOX_STUDY/lock.json" --out "$NEW_DIR" --check
```

One public warm burst, then a separate paced smoke on a 3.1 s debug FLAC. If successful, four balanced Williams rows, 16 s of AMI IN1001 A per visit, only the registered [development excerpt](../../docs/live-corpus.md) at 368–384 s. One arm has four repeats of the **same** utterance, not four speakers. These are pilot observations, not a 900 s result or a population interval. Attribution: University of Edinburgh / AMI Consortium, [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), word ends converted to exclusive samples relative to the excerpt. No served speech, microphone, external engine or model data is embedded.

## Conditional continuous confirmation

The [separate extension design](extended.json) is for one 900 s session on the **development** channel only, not EN2002d or one of the 27 accented speakers. It requires every pilot cell to pass integrity, zero revisions, no late or lost input, and ≥80% usable reference coverage; **both** aligned cells must also have p99 below 15 ms. The trial may only start if sufficient approved time remains for the unshortened recording and verified archival.

```bash
# Same V5 environment as above, a new directory, and a finished, reviewed pilot
python -BS -m experiments.live_next.extended --lock "$VOX_STUDY/lock.json" \
    --pilot "$NEW_DIR" --out "$LONG" --admit-only
python -Bu -m experiments.live_next.extended --lock "$VOX_STUDY/lock.json" \
    --pilot "$NEW_DIR" --out "$LONG" --corpus "$VOX_CORPUS"
python -BS -m experiments.live_next.extended --lock "$VOX_STUDY/lock.json" \
    --pilot "$NEW_DIR" --out "$LONG" --check
```

The two word clocks in the extension are **two sequential taps of a single inference**, first on the incoming marker event and then on the downstream client. They do not time two servers, two sender phases, two recordings or two speakers. Report missed words and the unchanged recognition error rate even if p99 clears. No interoperation with the vLLM comparator or change to the session's original `get_result` is implied.
