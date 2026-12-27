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

Keep one instance per GPU worker. Its lock protects the shared request workspace across synchronous calls. Construct it in the worker after spawning: loading the model configures process-wide PyTorch precision options. Do not fork a CUDA-initialized parent or treat one workspace as multiple concurrent streams. The [separate paced test](report.md#sustained-online-service) preserved continuous encoder state instead of resetting at utterance boundaries. Its timings do not apply to repeated `transcribe` calls. The CPU tests use test doubles; the above parity check is opt-in on a supported CUDA host.
