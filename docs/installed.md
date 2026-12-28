# Clean install: first words on the checked live path

**Six nonempty commits arrived before the 3.1 s recording ended.** On 28 Dec 2026 UTC, the separately built application chose `fused` audio, `cached` CPU features, `full` direct decoding and 480 ms. After loading the model, session setup and a one-second silence warmup took 3.398 s. Replay used a fresh monotonic source clock. First partial **1,230.91 ms**, first commit **1,470.49 ms** from replay origin, final callback **3,257.67 ms**. These are not acoustic word-end timings.

> We never planned to meet, and when we met,

The [actual events](../results/live/board-b/installed/stream.jsonl) account for 49 decisions, `audio-cap`, and all 49,600 input samples. The [original file and PCM APIs](../results/live/board-b/installed/file.json) separately agreed, including the final comma. The input is the public `174-84280-0009` debug clip, not a microphone. [LibriSpeech, Vassil Panayotov](https://www.openslr.org/12/) (CC BY 4.0); [hash and provenance](../manifests/audio.json). No audio ships in the source archive.

## Tested installation

- NVIDIA RTX PRO 6000 Blackwell Server Edition, board B. One visible SM120 device, Linux x86-64, driver 620.70.10, torch 2.15.0+cu132, CUDA toolkit 13.2.2. This is a deployment check, not desktop qualification or a second latency study. A **new** directory, venv and compilation were used, with offline dependency caches and already verified public model and speech inputs. Independent file transfers could affect startup. No Internet-download time is included.
- [Source](https://github.com/infinityscroll/voxtral-megakernel/commit/18dde929363219fc8ff23c7dd5bac05616c955ae) packaged with `scripts/dist.py`, 43 regular members including `.revision`. SHA-256 `fc68e28e474657d2e9cf9e5a804114f2d24581187e483d56f606bb463f2eef78`.
- [Loaded plan and flags](../results/live/board-b/installed/doctor.json): 188 SMs detected, 564 blocks of 256 threads, three legal resident blocks per SM. `_vox` SHA-256 `88a6f85316d88027996b003804805780c88dce02ec798653e458332e3a1b5556`. [Audio ops](../results/live/board-b/installed/ops.json) SHA-256 `7925535a0176eadb4724dab94d459f1deafa966deb7cb7fd53ea86fb85815668`, 32 direct comparisons, 32 graph replays, 65,280 finite BF16 gate codes, seven negative controls. These are **rebuilt** binaries, not the ones named in the [original measurement and launch proofs](live-candidate.md).
- [Elapsed milestones](../results/live/board-b/installed/times.txt), **cumulative** from before extraction: setup 9.62 s, build and audio checks 48.63 s, build diagnostic 53.29 s, paced process returned **73.53 s**, independent file/PCM diagnostic returned 86.82 s. The paced-process boundary is an upper bound to a first working transcript, not the exact first callback. The separate file diagnostic measured 11.61 s from diagnostic entry to first file output and 15.83 GiB peak PyTorch reserved. This is not the live graph bank's peak; see the [live session evidence](meeting.md).

## Repeat on the same kind of development host

From the full checkout in Bash, with a fresh destination and the [pinned environment and prepared cache](install.md). Keep the wrapper in a caller directory outside the install. A different commit changes `.revision` and the archive hash; record new digests, never edit old ones. To regenerate the historical package, first use the source revision above in a separate worktree. A dry import or `--help` is not a transcript.

```bash
set -euo pipefail
export VOX_DATA=/absolute/path/to/verified-vox-cache
export VOX_ROLE=development VOX_FILE_POLICY=3 VOX_FACTOR=3 VOX_PHASES=0
unset PYTHON PYTHONPATH VOX_TRIAL
work=$(mktemp -d)
python3.12 scripts/dist.py "$work/vox.tgz" > "$work/vox.sha256"
cd "$work"; sha256sum -c vox.sha256; tar xzf vox.tgz
app="$work/voxtral-megakernel"; export VOX_RUN="$work/ops"
mkdir caller; cd caller
"$app/scripts/setup.sh"
"$app/scripts/build.sh"
"$app/scripts/audio-ops.sh" build
"$app/scripts/audio-ops.sh" check --trials 32
"$app/scripts/doctor.sh" --role development --build-only > doctor.json
"$app/scripts/dist-python.sh" "$app/examples/live_pcm.py" --require-commit \
  "$VOX_DATA/audio/174-84280-0009.flac" | tee stream.jsonl
"$app/scripts/doctor.sh" --role development --transcribe > file.json
```

Use `from vox.application import load_live; engine = load_live()` **once** in a long-lived worker. Reuse a warmed session serially with `reset()` between turns. Build a separate workspace for every simultaneous session; there is no certified capacity count. Do not substitute a different host role if the diagnostic fails. On a GeForce card, start with the [separate 5090 instructions](install.md#build-and-check-on-an-authorized-desktop-5090), not the measured PRO schedule. From the full checkout `python3 -BS scripts/check-live.py` checks [receipt integrity](../results/live/board-b/installed-index.json) without a GPU.
