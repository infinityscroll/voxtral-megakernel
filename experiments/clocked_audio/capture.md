# Pull aligned audio into one live session

Use [capture.py](capture.py) only when **the producer can release a different first block**. It asks for 200 samples first (12.5 ms), then 320 at a time (20 ms). This lines up with the 480 ms layout's steady window ends. Splitting an already delivered 20 ms packet at the receiver cannot make its samples arrive earlier. This synchronous example is not a microphone latency measurement or the independent clock used in the [experiment](README.md).

```python
from experiments.clocked_audio.capture import capture

# engine is an existing live engine. The application owns the source and session.
def stream(engine, read, rate, append_text):
    def receive(update):
        if update.kind == "commit":       # append-only delta, not the final snapshot
            append_text(update.text)

    with engine.create_streaming_session(on_text=receive) as session:
        return capture(session, read, sample_rate=rate)
```

With an isolated engine environment, copy just `capture.py` beside your application and import `from capture import capture`. The helper adds no dependencies.

**Source contract:** `read(limit)` blocks for up to `limit` samples and returns `(first_sample, pcm, eof)`. Use one continuous 16,000 Hz clock: `first_sample` is the zero-based integer position of this block's first frame, **not** a wall time or byte offset. Supply a one-dimensional finite mono float32 buffer (e.g. `array('f')`) and a boolean EOF flag. Raise on overrun, disconnect or clock reset; never treat an overflow flag as EOF. Do not manufacture continuity from a count of delivered frames if the device can silently lose frames.

Short reads go directly to `Session.accept_audio`; only the remainder of that packet is requested next. `decode()` runs at each packet end and at a short tail. Set `eof=True` on the last block or explicitly return an empty float32 buffer with EOF. Only then does `finish()` drain the model. No padding, polling, sleeps or second PCM queue in the adapter.

For a concrete file source using the existing SoundFile dependency, with `f` an open mono `soundfile.SoundFile`:

```python
def read(limit):
    start = f.tell()
    pcm = f.read(limit, dtype="float32")
    return start, pcm, f.tell() == f.frames

result = stream(engine, read, f.samplerate, append_text)
```

A file runs as fast as it is read. A live source must handle backpressure while inference or a text callback runs, and provide its own way to interrupt a blocking read. Use a fresh session with the default capacity (at least 9,160 samples). Input gaps, insufficient space, cancellation, early model stop before source EOF and unconsumed samples fail the call; close the stream rather than treating those as successful completion. The model's position limit still applies. There is no automatic rollover.

CPU tests from the repository root: `python -BS -m unittest -v experiments.clocked_audio.test_capture`. For the optional public FLAC equivalence test, set `VOX_DATA` to the verified data root and omit `-S` so SoundFile and NumPy are available. Tests compare real Session windows and callbacks with a deterministic stub backend, not recognition quality.
