# audio.cpp: local Voxtral Realtime 2602 control

**Separate policy; not eligible for the matched BF16 live comparison.** This runs the unmodified [v0.9.9 CLI](https://github.com/0xShug0/audio.cpp/releases/tag/v0.9.9), commit `488cdc6f4b2e16ce01f000c5d93e717e70c0ff76`, on one GPU. It measures delivery of **text deltas through a local pipe**, not host IDs or committed words. CPU fixtures and source checks only here; CUDA build, real conversion, replay, wrap, quality and latency remain unverified. No server or account is needed.

## Authorized Linux host only

From this checkout, use the [project environment](reproduction.md) (Python 3.12, CUDA 13.2.2, NumPy 2.2.6, SoundFile 0.14.0), GCC/G++ 13, Git, GNU `stdbuf`, `nvidia-smi`, CMake and Ninja. One visible RTX 5090; the RTX PRO 6000 Blackwell Server Edition is **development only**. Budget about 20 GB free beyond the existing model for the build and second ~8.9 GB weight file, and 32 GB host RAM for four compile jobs (planning estimates). Use fresh directories on a large disk. Nothing below rents hardware.

```bash
set -euo pipefail
source scripts/env.sh
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
python -m vox.assets model    # verifies or downloads the pinned HF layout
python -m vox.assets audio    # verified LibriSpeech development fixtures
D=$(mktemp -d "${TMPDIR:-/tmp}/vox-ac.XXXXXXXX"); echo "$D"
# Isolate build tools; skip these three lines if already supplied by the host.
uv venv --python 3.12 "$D/tools"
uv pip install --python "$D/tools/bin/python" cmake==3.31.6 ninja==1.11.1.4
export PATH="$PATH:$D/tools/bin"
W=$D/ac
python -B -m integrations.audio_cpp.build "$W" --jobs 4
sha256sum "$W/build.json" "$W/build/bin/"audiocpp_{cli,gguf} "$W/voxtral-bf16.gguf"
```

[Builder](../integrations/audio_cpp/build.py): checks all six [model files](../vox/assets.py), fetches the exact [source pin and inspected hashes](../manifests/competitors.json), and builds just the `voxtral_realtime` composite, CLI and converter. Release, deployment specs, CUDA and CUDA graphs enabled; [upstream changes 120 to 120a](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/CMakeLists.txt#L341-L363). Flags are **not proof of CUDA graph replay**. `build.log` and `build.json` record commands, compiler/device, conversion time, inspection and hashes. Check `ldd` for a mixed toolkit. Use a new `W` after failure.

Conversion uses `audiocpp_gguf --input "$VOX_DATA/model/model.safetensors" --family voxtral_realtime --type bf16` with an explicit pinned spec and a `--root` containing only the five verified JSON files. The [converter](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/framework/assets/tensor_source.cpp#L2225-L2259) embeds sidecars and source paths. The builder compares the GGUF logical names, shapes, BF16 types and every tensor's bytes to the original. No Q8 upcast or third-party GGUF. Keep weights, audio and private logs out of Git. The [original model](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/tree/8160ae27f7475eb76809dc4ac296817a05fc60e8) and [audio.cpp](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/LICENSE) are Apache-2.0; vendored ggml is MIT. Preserve upstream notices if redistributing.

## One process per trial

```bash
A=$VOX_DATA/audio/174-84280-0009.flac  # 3.10 s public debug clip
ac() { python -B -m integrations.audio_cpp.run "$A" --work "$W" --timeout 180 "$@"; }
# Short instrumented smoke first. Stop on error and retain its logs.
ac --clock upload --tail layout --diagnostic --out "$D/check"
# Clean trials; never pool clocks or endpoints.
ac --clock paced  --tail layout --out "$D/paced"
ac --clock paced  --tail native --out "$D/native"
ac --clock upload --tail layout --out "$D/upload"
```

`--timeout` includes load, pacing and finalization; allow e.g. 1200 s for 900 s audio. Each [trial](../integrations/audio_cpp/run.py) rehashes the CLI and GGUF before launching, checks CUDA device 0, and saves `trace.json`, raw `stdout.log` and `stderr.log`. `--diagnostic` also captures `engine.log` and checks actual aggregate [session](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/voxtral_realtime/session.cpp#L351-L365) and [cached decoder](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/voxtral_realtime/text_decoder.cpp#L1111-L1226) counts, prefill and cache size. Inspect prefill and cached totals separately. Do not use this instrumented run as clean latency. No counter is fabricated from duration or text. For the two [debug clips](../manifests/audio.json), `debug_score` is normalized final-text WER, not an evaluation corpus.

- **Paced:** after the CLI's flushed PCM header, the [independent sender](../bench/live_replay.py) releases at most 320 mono float32 samples at their scheduled end, every 20 ms at 16 kHz. No consumer acknowledgements. The 256-packet queue is bounded; gaps, drops, early input, checksum mismatch, timeout and nonzero exit fail the trial. `packets` logs due, ready, dequeued and actual pipe writes. **Upload** starts from decoded PCM in memory and writes as fast as the pipe allows. It is neither a paced run nor per-tick service time.
- **Receipt:** a dedicated reader timestamps complete binary lines with the host monotonic clock. `line_ns` maps to `stdout.log`. The [CLI flushes redirected `partial_text=` deltas](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/app/cli/main.cpp#L560-L642); no terminal or whole-output `communicate()`. Require exact concatenation to `text_output=`; ambiguous multiline or snapshot output fails. `ms.first_visible_delta` and `ms.final_line` start at the PCM origin, not process launch. The final line includes any CLI buffering (`stdbuf -oL` requested). `PIPE_COMPLETE` certifies the transport, **not** recognition of every sample.
- **Startup:** `ms.process_to_ready` measures a fresh process through load, session construction and preparation, before first inference. `ms.process_to_final_line` also includes sender setup and playback. File verification can warm the page cache. [Batch input is offline-only](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/app/cli/main.cpp#L1003-L1010); another invocation is **not** a warm resident request.

## Why keep it separate?

| Difference | Consequence |
|---|---|
| BF16 matmul weights, [F32 text KV and host logits](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/voxtral_realtime/text_decoder.cpp#L713-L736), [F16 encoder KV](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/voxtral_realtime/audio_encoder.cpp#L513-L540) | Not BF16 throughout. Request greedy, 8,192 text slots instead of 1,024, batch one and the [fixed 480 ms prompt](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/voxtral_realtime/tokenizer_text.cpp#L142-L168). |
| [Blocking stdin reads](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/app/streaming/pcm_source.cpp#L78-L96) follow the [session policy](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/voxtral_realtime/session.cpp#L245-L253) | [Windows](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/voxtral_realtime/frontend.cpp#L280-L306): first 9,000 samples, then 1,680 advancing 1,280 (80 ms). CLI **reads 1,680** (105 ms) at a time. Prefill needs six full reads, i.e. at least 640 ms on a 20 ms sender before EOF. Multiple deltas can arrive together. |
| [`finalize` only consumes complete windows; EOS feeds back](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/voxtral_realtime/session.cpp#L320-L521) | `--tail native` can omit speech at the end; reject clips shorter than prefill. `--tail layout` appends `(-N % 1280) + 21760` zeros **only after EOF** per [Layout](../vox/live.py), excluded from speech duration. It cannot restore natural EOS, expose token 33, or time commits, hidden IDs or deadline misses. |
| [Published streaming TTFT](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/discussions/48) used multipart upload | Neither that nor the [chunked HTTP/SSE live route](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/docs/models/voxtral_realtime.md#L101-L125) is this local pipe. No cross-transport win. |

**Offline checks:** `python3 -BS -m unittest -v integrations.audio_cpp.test_runner` (stdlib, synthetic child and tiny binary fixtures). A separate CPU check with the public clip above sent 155 packets in each clock/tail combination, identical real PCM SHA-256 `3cb0969c9a99f0124d8f9a7eacfaedbc3ed641dfbffc29a176e039caa680d086`, zero drops and 22,080 added samples only for `layout`. The receiver checked bytes, not speech.


## Measured control on the RTX PRO 6000 Blackwell Server Edition

2026-12-27 UTC, one card (B). [Build receipt](../results/live/board-b/audio-cpp/build.json) and [run index](../results/live/board-b/cpp-index.json). v0.9.9, GCC 13.3, native SM120a with CUDA graphs compiled in, 711 BF16 tensors verified. No inference about actual graph execution from build flags. The CLI was started anew in each row; this is not a warm resident API median or a matched precision result. The input is the 3.10-second dev clip `174-84280-0009`, except for the last row.

| Clock and tail | PCM start to first visible delta, ms | PCM start to final line, ms | Word edits |
|---|---:|---:|---:|
| [Paced, native EOF](../results/live/board-b/audio-cpp/a-native.json) | 1273 | 3123 | 2/9 |
| [Paced, explicit layout drain](../results/live/board-b/audio-cpp/a-paced.json) | 1274 | 3321 | 0/9 |
| [Accelerated upload, explicit drain](../results/live/board-b/audio-cpp/a-upload.json) | 585 | 1060 | 0/9 |
| [Paced AMI development slice, explicit drain](../results/live/board-b/audio-cpp/a-slice.json) | 2873 | 16214 | not scored in this driver |

Native EOF ended at “and when” instead of “and when we met”. The faster final line dropped words. Explicit drain fed an extra 22,080 zero samples **after** the final real FLAC sample. The instrumented [check](../results/live/board-b/audio-cpp/a-check.json) is separate. All rows are marked `eligible=false`; neither native EOF nor a precision change can win the matched BF16 experiment. Only the public data and hashed receipts are included, not the converted checkpoint or physical card identifier.
