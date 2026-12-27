# Stream Voxtral text to RealtimeSTT

This [local example](../examples/realtimestt_live.py) implements RealtimeSTT's [streaming session and result types](https://github.com/infinityscroll/RealtimeSTT/blob/7228262e97f30063027695345395497ea49e8013/RealtimeSTT/transcription_engines/base.py#L12-L117). It is **not** the [final-utterance proposal](https://github.com/KoljaB/RealtimeSTT/pull/364). It neither changes RealtimeSTT nor registers a new built-in engine.

## Replay a public recording

Use a trusted [prepared Voxtral installation](install.md) with weights, debug audio and the checked factor-3 vector build. Keep `VOX_DATA` absolute and `VOX_ROLE=release` for the desktop target or `development` for an authorized PRO development build. Run the matching doctor first. The host uses SoundFile **0.13.1**; the [worker](../vox/live_worker.py) uses the installation's **0.14.0** via `scripts/dist-python.sh`. Do not install the recorder inside the GPU environment.

```bash
src=/absolute/path/to/voxtral-megakernel  # full source with the example
app="$src"                             # or a separate prepared installation
work=$(mktemp -d)
git clone --no-checkout https://github.com/infinityscroll/RealtimeSTT "$work/rt"
git -C "$work/rt" checkout --detach 7228262e97f30063027695345395497ea49e8013
uv venv --python 3.12 "$work/host"
host="$work/host/bin/python"
uv pip install --python "$host" numpy==2.2.6 soundfile==0.13.1
cd "$work"
export PYTHONPATH="$src:$work/rt"
"$host" -BP "$src/examples/realtimestt_live.py" --root "$app" --require-commit \
  "$VOX_DATA/audio/174-84280-0009.flac"
```

This uses the host's actual RealtimeSTT classes, not a microphone. The model stays in a separate process: BF16, 480 ms, processor frontend, eager incremental audio, direct full decoder. Watch JSON lines as the host supplies 20 ms chunks. `partial` replaces the **uncommitted tail**; append `commit` deltas once, preserving spaces. `final` contains the complete string. `summary` reports completion, stop reason, unread samples and the SHA-256 of submitted little-endian float32 PCM. `--require-commit` fails without a nonempty commit before the last input chunk; omit it for silence or short clips. `--burst` disables pacing.

The demonstration now warms on synthetic silence, resets, and checks paced commits against the last scheduled sample, not just the number of samples fed. `--cold` omits that warmup. This synchronous integration demonstration is not the independent-sender benchmark.

## Attach a streaming lane

In a full recorder environment, pass `realtime_transcription_executor=engine`, `enable_realtime_transcription=True`, `use_main_model_for_realtime=False`, `sample_rate=16000` and `language=""` to `AudioToTextRecorder`. Keep the recorder inside the executor's lifetime. This lane does not supply the separate final model. The [recorder loop](https://github.com/infinityscroll/RealtimeSTT/blob/7228262e97f30063027695345395497ea49e8013/RealtimeSTT/core/realtime.py#L672-L850) polls snapshots and may stabilize text itself. Use `on_text` for Voxtral's own commits, including drain events.

```python
from examples.realtimestt_live import VoxtralExecutor

with VoxtralExecutor(app, on_text=print) as engine:
    session = engine.create_streaming_session()
    try:
        for block in mono_float32_blocks:
            session.accept_audio(block, sample_rate=16000)
            session.decode()
            current = session.get_result()  # RealtimeSTT TranscriptionResult
            if current.metadata["final"]:
                break
        final = session.finish()
        print(final.text, final.metadata)
    finally:
        session.close()
```

- `.text` is a snapshot. `.metadata` carries `committed`, `partial`, `final`, `stop_reason`, `samples`, `decisions` and `unconsumed_samples`. Check for early EOS and unread input. No language is forced or detected.
- One active session per worker, one synchronous call at a time. Audio is float32 mono, 16 kHz. The 32,000-sample pending queue includes overlap; `BufferError` means **nothing** was accepted. Decode, split into smaller chunks and retry. A local socket carries length-prefixed requests and bounded UTF-8 JSON replies (1 MiB each), not pickle. Slow callbacks apply backpressure; do not reenter the session from a callback.
- Between calls, `cancel()` drops provisional text without draining, `finish()` drains once and `reset()` starts clean. `close()` releases the session; closing the executor reaps the worker. A failed decoder, callback, broken connection or timeout (180 s startup, 30 s default socket I/O) ends the worker. Create a new executor; never replay an ambiguous request automatically.

## What the clocks mean

`audio_samples` is a consumed PCM offset, not an aligned word end. `id_ns` is worker-side host ID availability. `sent_ns` precedes serialization; `received_ns` follows parsing in the recorder process. Their difference includes the socket, scheduling and parsing, **not** model service. `elapsed_ms` starts after setup. This feedback-coupled replay is not an independent sender, latency benchmark or real-time qualification.

## CPU checks

From the source root run `python3.12 -B -m unittest tests.test_live_host`. Repeat with the host interpreter and `PYTHONPATH` above for the real result class. The default tests use a scripted backend and, if RealtimeSTT is absent, a minimal envelope. They exercise the actual launcher, socket and `vox.live.Session` without downloads.

On macOS arm64 (Python 3.12.9), both variants passed seven tests. A separate CPU probe ran the pinned RealtimeSTT `run_realtime_worker` with recorder state supplied in memory, plus paced and burst replay through the two interpreters. It checked every input window against the debug FLAC and replayed the [49 archived decisions](../results/retest/demo/full.json) with the real tokenizer. In 320-sample chunks the first partial arrived after 19,520 samples fed and the first commit after 23,360 of 49,600. This verifies delivery and conversion, **not new inference**, microphone capture or a latency result.
