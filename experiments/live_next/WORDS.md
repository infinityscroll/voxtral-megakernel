# Publish decoded separators, not silence

`Boundaries` is an opt-in Python `on_text` consumer, not a change to the live client, decoder or benchmark. [Voxtral Realtime §3.1 and §6.2](https://arxiv.org/abs/2602.11298v3) describe `[W]` as the **onset** of a group; several words can share it. `[P]` can occur while a word is incomplete. Neither a run of pads nor its duration proves that a displayed preview is finished. This separator heuristic is an experiment, not a recommendation from the paper.

```python
from experiments.live_next.boundaries import Boundaries
from vox.live import Session

sink = Boundaries(downstream, cancelled=lambda: session.stop_reason == "cancelled")
with Session(backend, on_text=sink) as session:
    session.accept_audio(pcm)
    session.decode()
    result = session.finish()
    # Before another stream: session.reset(); sink.reset(); reset downstream display.
```

For an uncancellable stream, `Boundaries(downstream)` suffices. `downstream` receives ordinary `Update` objects: append commit deltas and clear the preview, replace the preview on partials, and treat final as a snapshot, **not** a delta. Use this event view, not a mix of its commits and `Session.get_result().partial`. Session's own snapshots keep the original policy.

## Which prefixes qualify?

* On each growing `Words` partial, find the last **new** literal `!` or `?`, or `. , ; :` immediately after an ASCII letter. The commit includes the separator. This deliberately misses some genuine boundaries, e.g. `café.`. Neither leading decimal points nor dots/commas following digits (including non-ASCII digits) qualify. Apostrophes, compatibility characters, combining marks and case transitions do not trigger. `Words` already withholds incomplete UTF-8.
* The frozen `bench.metrics.normalize` applies NFKC, case folding, a curly-apostrophe mapping and `[^\W_]+(?:'[^\W_]+)*`. These ASCII separators remain non-word characters, cannot join an apostrophe contraction, and block normalization across the cut. **Only new cuts** certify a closed prefix of normalized tokens. We never normalize the delivered spelling. An upstream `[W]` commit can still split a word; an added delta may be punctuation alone or a fragment of a name, URL or abbreviation. There is no linguistic or acoustic completeness guarantee.
* Commit only the portion not sent yet, then preview any suffix in the same callback. The corresponding upstream commit must start with the previous preview's full raw tail; subtract the already sent prefix once. This preserves whitespace and makes the visible text after each callback identical on successful streams. The first partial can disappear or be later, never earlier. Metadata comes from the current update, including `id_ns` (decision availability, **not** client receipt). A real consumer must timestamp its own receipts.
* No history rescan on partials or commits. The separator scan covers only appended characters; validating a cumulative partial and slicing the residual can cost the size of that update. The adapter keeps the current tail and references to upstream commit strings for one linear exact check at final, then releases the list. It does not promise constant memory. A changed prefix, malformed kind, final mismatch or event after final raises; reset after failure, with no rollback of callback effects.

## Cancellation is not a successful final

`Session._stop("cancelled")` discards the tail, including anything already published early. Exact cancelled-final parity and irreversible early display are incompatible. With the explicit callback above, a cancelled stream retains all published deltas, clears any remaining preview with an empty partial, and **does not forward a final**. The caller must observe the stop reason and exclude cancelled attempts from complete recognitions. Even here the incoming final must equal the stripped upstream commits. Without an explicit cancellation signal an unflushed tail at final raises; cancellation with no tail is indistinguishable from success in `Update` alone. Reset both objects before reuse.

## Synthetic check

Run `python3 -BS -m unittest -v tests.test_live_boundaries` at repository root. On ` Hel`, `lo!`, 40 pads, `[W]`, the commit moves from decision 42 to 1, before the first pad; an unfinished ` World` through another 40 pads remains a preview through `ly` until flush. This is a constructed decision-index difference, **not measured latency or evidence of frequency**. Tests check split bytes, mixed Unicode, duplicate suppression, cancellation, frozen normalization and event accounting, plus identical synthetic session windows, layout, IDs and result. No recognition quality, real-time overhead or eligibility result is inferred.
