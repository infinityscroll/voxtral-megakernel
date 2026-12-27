# Use Voxtral from outside a checkout

Ship **source**, not a prebuilt wheel. Build on the target host. The client keeps `vox/`, the CUDA sources, required manifests, build scripts and notices together. `scripts/dist.py` reads a literal allowlist of regular Git blobs at one `HEAD`, not your working files. It adds `.revision`; no Git history, model, recording, credentials, environment, benchmark results or binaries travel with it. Do not move the installation **after** setup: the venv, build link and library paths are host-local.

The full checkout's `docs/live.md` and `docs/live-candidate.md` contain the measured outside-checkout transcripts and benchmark evidence. Those reports and data are deliberately not bundled. Each receipt identifies the exact archive tested, not every subsequent revision.

## Make the archive

From the desired committed revision, in Bash:

```bash
set -euo pipefail
work=$(mktemp -d)
python3.12 scripts/dist.py "$work/vox.tar.gz" > "$work/vox.tar.gz.sha256"
cd "$work"
```

For another machine transfer just those two files and start in their new, empty directory. Check the checksum against a trusted copy. Use `shasum -a 256 -c` on macOS.

```bash
sha256sum -c vox.tar.gz.sha256
tar xzf vox.tar.gz
app="$PWD/voxtral-megakernel"
export VOX_DATA="$PWD/vox-cache" VOX_ROLE=release VOX_FILE_POLICY=3 VOX_FACTOR=3 VOX_PHASES=0
mkdir caller && cd caller
```

**CPU import only**, in a disposable extraction: `python3.12 -m venv --without-pip "$app/.venv"` then `"$app/scripts/doctor.sh" --import-only`. This imports the lightweight final-client and session contracts (not the torch-backed `vox.online` module), reads manifests and prints their locations without torch, CUDA, downloads or model access. Do not reuse this venv for GPU setup.

**CPU evidence (2026-12-27):** the source layout imported from a separate caller directory in an empty Python 3.12.7 venv on macOS arm64. `python3.12 -B -m unittest tests.test_doctor` covers offline relocation and rejection cases. This is not Linux or CUDA evidence.

## Build and check on an authorized desktop 5090

Use a **fresh extraction**, one visible `NVIDIA GeForce RTX 5090`, Linux x86-64, proposed driver 595.71.05. The proposed base is `docker.io/pytorch/pytorch@sha256:3878fcd85c416d8a837aca22f6b3382a4dd9e77111da4ad6d3612fc354912321` (`2.15.0-cuda13.2-cudnn9-devel`, linux/amd64). No Docker CLI is needed inside it. Provide Python 3.12 with the image's torch 2.15.0+cu132, CUDA 13.2.2 (nvcc 13.2.86), cuDNN 9, `nvidia-smi`, `cuobjdump`, `nsys` 2025.6.3.541, GNU C++20, `timeout` and `uv` (0.13.6). Budget 32 GiB host RAM and 45 GB free after the image as planning allowances. Use a writable path without spaces and no activated project environment.

```bash
# Still in caller/, after extracting on the target. Keep the exports above.
"$app/scripts/setup.sh"
"$app/scripts/build.sh"
"$app/scripts/doctor.sh" --build-only > build.json
"$app/scripts/dist-python.sh" -m vox.assets model
"$app/scripts/dist-python.sh" -m vox.assets audio
"$app/scripts/doctor.sh" > doctor.json
"$app/scripts/doctor.sh" --transcribe | tee first-file.json
"$app/scripts/doctor.sh" --stream | tee first-stream.json
```

`--build-only` checks the loaded `_vox.Plan(3)`, not the environment label. The ordinary doctor additionally hashes all pinned checkpoint files in `$VOX_DATA/model`. The setup uses `manifests/linux.lock` (including SoundFile 0.14.0); use a separate worker for incompatible hosts. The audio command retrieves public LibriSpeech dev-clean. Only the 3.1 s debug clip `174-84280-0009` is transcribed. File and PCM strings must agree. The separate unpaced, 20 ms chunk stream uses the processor, eager incremental SDPA audio, direct full decoder and 480 ms delay; it must deliver a nonempty commit before EOF and finish. Both checks compare words to the public reference ignoring case and punctuation. This is not a WER study or a paced latency test.

`doctor_to_first_text_ms` runs from diagnostic entry through the first synchronized **final** text, including preflight and model verification, excluding interpreter startup, installation and downloads. `load_verify_ms` and `first_request_ms` are subintervals. The stream also reports the first commit. Peak PyTorch allocated/reserved bytes and process RSS include the checks; whole-device memory after them is a snapshot, not a peak. Keep the JSON with build logs. A successful import does **not** establish CUDA correctness, speed or release eligibility.

## Separate PRO development checks

Only for an authorized **RTX PRO 6000 Blackwell Server Edition**, in another fresh extraction and output directory. Use the same Linux image, tools and explicit vector settings; record the observed host driver instead of applying the 5090 driver pin. Change both the export and the requested doctor role. Do **not** reuse these results as desktop qualification.

```bash
export VOX_ROLE=development  # retain absolute VOX_DATA, policy 3, factor 3, phases 0
"$app/scripts/setup.sh"
"$app/scripts/build.sh"
"$app/scripts/doctor.sh" --role development --build-only > pro-build.json
"$app/scripts/dist-python.sh" -m vox.assets model
"$app/scripts/dist-python.sh" -m vox.assets audio
"$app/scripts/doctor.sh" --role development --transcribe | tee pro-file.json
"$app/scripts/doctor.sh" --role development --stream | tee pro-stream.json
```

## PRO resident speech path

Keep the same `caller/` directory and absolute `$app`, role and cache variables. For the lower-latency development configuration, build the additional BF16 operators. The archive includes the isolated sanity test, not the full research suite. The `--stream` doctor check above uses the eager baseline; it does not silently switch to this path. The application factory checks the detected device, build, policy, dependency stack and selected extensions before loading the model.

```bash
"$app/scripts/audio-ops.sh" build
VOX_RUN="$PWD/ops-check" "$app/scripts/audio-ops.sh" check --trials 32
"$app/scripts/dist-python.sh" "$app/examples/live_pcm.py" --require-commit "$VOX_DATA/audio/174-84280-0009.flac"
```

In a worker launched with `"$app/scripts/dist-python.sh" /absolute/path/to/worker.py`, call `from vox.application import load_live; engine = load_live()`. For the verified PRO role with default 480 ms delay and direct decoder this chooses `fused` audio and `cached` features. The example prints both in its `ready` record. The untested GeForce role, other decoders and different delays start from the original eager audio and processor; supplying either audio or frontend explicitly also leaves the other at its original default. Reuse a warmed session with `reset()` between utterances. There is an upfront capture cost for the 150 exact widths. To reproduce the simpler baseline, explicitly select `audio="eager", frontend="processor"`. The fused path must fail if the auxiliary extension is missing or stale. It is not a 5090 qualification or an assurance of meeting-room accuracy.

## Run your own worker on the desktop build

```bash
"$app/scripts/dist-python.sh" - <<'PY'
from vox.doctor import diagnose
from vox.transcriber import Transcriber
from vox.assets import cases
diagnose()  # strict build gate, once outside the hot path
engine = Transcriber()
for clip, path in cases('debug'):
    print(clip['id'], engine.transcribe_file(path))
PY
```

The same launcher accepts `/absolute/path/to/your_worker.py`. It keeps the caller's working directory, uses the local interpreter and `.build/current`, and ignores caller `PYTHONPATH`, cwd imports and the user site. Keep `VOX_DATA` absolute and use a separate process for `vox.online.LiveTranscriber`.

**If it stops:** missing model or clip → run the two explicit fetch steps; checksum mismatch → move the bad file aside first. The desktop gate rejects PRO boards, laptops, extra devices, trial aliases, phase builds, default file policy `-1`, changed digests and insufficient residency. Use the exact exports above, remove `VOX_TRIAL` and compiler overrides, and rebuild in a new extraction. Never rename an old binary, lower the factor or edit the archive evidence to pass. The desktop build and real transcripts remain unverified until run on that hardware.
