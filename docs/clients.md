# Use the resident Voxtral transcriber

Use a source checkout in the [tested Linux GPU environment](reproduction.md#clean-gpu-path). This is a complete-utterance adapter, not the continuous PCM harness. It uses the original processor, one offline encoder pass, the 39-position prefill, and the full BF16 text decoder with a fresh request for each call. The published measurements belong to the [recorded revisions](source-map.md), not this newer wrapper or another frontend.

## Prepare a worker

In a fresh checkout with the pinned PyTorch base environment and one supported GPU visible:

```bash
export VOX_RUN="$PWD/.runs/client-check"
scripts/setup.sh
source scripts/env.sh
source scripts/selected.sh
python -m vox.assets model
VOX_FILE_POLICY=3 scripts/build.sh
python -m bench.device_smoke
```

Keep this shell's `python` and `PYTHONPATH`. If using a different data location, set `VOX_DATA` to an absolute path before sourcing the environment. The source tree, manifests, build directory and hash-verified weights must remain available. The client does not provision a device, fetch weights, install a package or fall back to another implementation.

## Compare a file with its PCM samples

```bash
python - /absolute/path/to/short.flac <<'PY'
from sys import argv
import soundfile as sf
from vox.transcriber import Transcriber

engine = Transcriber()
path = argv[1]
samples, rate = sf.read(path, dtype="float32")
text = engine.transcribe(samples, sample_rate=rate)
assert text == engine.transcribe_file(path)
print(text)
PY
```

Provide nonempty **mono 16 kHz** audio. `transcribe` takes a one-dimensional NumPy float32 array with finite normalized samples. `transcribe_file` reads a local recording with SoundFile. This client explicitly rejects over 480,000 samples (30 seconds), rather than truncating. It returns a string; errors propagate. There is no language hint or detected-language probability. The model transcribes the source language; the measured speech pilots were English. The fixed model delay is six 80 ms ticks, not a claim about file latency.

## Try a client integration

These examples point to the exact proposed changes. Check each PR for upstream status rather than assuming the published package includes it.

| Host | What to try | Upstream |
|---|---|---|
| RealtimeSTT | [Create `voxtral_megakernel` and transcribe the bundled WAV](https://github.com/infinityscroll/RealtimeSTT/blob/7228262e97f30063027695345395497ea49e8013/docs/engines/megakernel.md) | [PR 364](https://github.com/KoljaB/RealtimeSTT/pull/364) |
| UltraEval-Audio | [Evaluate `voxtral-mini-4b-realtime-2602-megakernel` with a local JSONL file and `VOX_ROOT`](https://github.com/infinityscroll/UltraEval-Audio/blob/af08c094711f2bf2f01a58fedf37c27e792ee528/docs/megakernel-asr.md) | [PR 75](https://github.com/OpenBMB/UltraEval-Audio/pull/75) |
| SpeechRecognition | [Install the shared project-owned PCM plug-in](https://github.com/infinityscroll/whisper-megakernel/blob/main/docs/host-integrations.md#speechrecognition) | [Upstream requested external distribution](https://github.com/Uberi/speech_recognition/pull/939#issuecomment-8123686924) |

The [isolated GPU checks](../results/live/board-b/hosts/) exercise the two pinned PRs and the separately installed plugin. These upstream proposals are not proof of adoption. Earlier CPU checks used substitute inference. See [application validation](live.md) for separately labeled CUDA results.

## Worker lifetime

Keep one instance per GPU worker. Its lock protects the shared request workspace across synchronous calls. Construct it in the worker after spawning: loading the model configures process-wide PyTorch precision options. Do not fork a CUDA-initialized parent or treat one workspace as multiple concurrent streams. The [separate paced test](report.md#sustained-online-service) preserved continuous encoder state instead of resetting at utterance boundaries. Its timings do not apply to repeated `transcribe` calls. The CPU tests use test doubles; the above parity check is opt-in on a supported CUDA host.
