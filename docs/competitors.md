# External controls for Voxtral Mini 4B Realtime 2602

**Start with vLLM's decode graphs, not just its published piecewise preset.** [PRO application measurements and eligibility](live.md) are separate from desktop coverage. As of 2026-12-27 this is a source review, not a ranking. No new RTX 5090 run, build, conversion, failure or win is recorded here. [Manifest](../manifests/competitors.json): immutable revisions, inspected file hashes, release links, licenses and proposed settings. [Earlier evidence](prior-art.md) is not a matched client comparison.

| Path | Admission to the 480 ms BF16 comparison |
|---|---|
| [vLLM 0.36.0](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) | Untested on desktop. [PRO loopback, matched drain and commits](wire-results.md): native p95 words 6.15 ms earlier, vLLM one fewer error. No matched-quality win, server-ID evidence or vLLM rollover test. [Worker replay](../results/live/board-b/vllm/worker-trace/nodes.json) observed separately. |
| [audio.cpp 0.9.9](https://github.com/0xShug0/audio.cpp/releases/tag/v0.9.9) | Untested desktop BF16 **weight** control. PRO CUDA build and 711 converted tensors checked. Different KV precision and termination; report separately unless matched. |
| [ExecuTorch 1.7.0](https://pypi.org/project/executorch/1.7.0/) | Untested CUDA AOTInductor alternative. A streaming prompt/frontend bridge is required. Pin the 1.7.0 source tag; GitHub's latest-release API still returned 1.6.0. |
| [Transformers 5.27.1](https://github.com/huggingface/transformers/tree/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/models/voxtral_realtime) | Reference via [the existing model path](../vox/runtime.py); earlier file and tick-to-ID measurements are historical. |
| [voicet](https://github.com/Liddo-kun/voicet/blob/54ab59799bc8b94cffd584b21ba2095a9e95a1f8/src/decoder.rs#L22), [CrispASR](https://github.com/CrispStrobe/CrispASR/blob/1c8cfaab997d4bec962faa0079798219f3af62b8/models/convert-voxtral4b-to-gguf.py#L366-L398), [HorizonXP CUDA](https://github.com/HorizonXP/voxtral.c/blob/1d574d66188e99ad4f29cdd711b496aca6446ec9/voxtral_cuda.c#L1762-L1769) | Incompatible as inspected: 2,048-position text window, F16/F32 conversion, or FP16/FP32 text KV, respectively. Not evidence of poor speed. |

## Stage one control at a time

Suggested commands, **not run**. Use Bash from this checkout on an authorized Linux x86-64 5090 host with `git`, `jq`, GNU coreutils, `uv`, Python 3.12 and the [build prerequisites](reproduction.md). Choose a fresh work directory on a large disk. `check_src NAME` also works offline against an existing checkout at `$D/NAME`; it checks HEAD, tracked changes and inspected bytes, not binary provenance. Keep competitor environments out of this project's virtualenv.

```bash
set -euo pipefail
M=$PWD/manifests/competitors.json; D=$(mktemp -d)
check_src() (
  cd "$D/$1"
  test "$(git rev-parse HEAD)" = "$(jq -er --arg k "$1" '.sources[$k].revision' "$M")"
  git diff --quiet HEAD --
  jq -er --arg k "$1" '.sources[$k].source_sha256 | to_entries[] | "\(.value)  \(.key)"' "$M" | sha256sum -c -
)
fetch_src() {
  local url rev
  read -r url rev < <(jq -er --arg k "$1" '.sources[$k] | [.repo,.revision] | @tsv' "$M")
  mkdir "$D/$1"; git init -q "$D/$1"; git -C "$D/$1" fetch -q --depth=1 "$url.git" "$rev"
  git -C "$D/$1" checkout -q --detach FETCH_HEAD; check_src "$1"
}
# After project setup; verified HF layout for audio.cpp. Native layout adds ~8.9 GB.
(source scripts/env.sh; python -m vox.assets model)
HF=${VOX_DATA:-$PWD/.data}/model; N=$D/native; mkdir "$N"
cp "$HF"/{params,tekken}.json "$N/"
base=$(jq -er '.contract | "https://huggingface.co/\(.model)/resolve/\(.revision)"' "$M")
curl -fL "$base/consolidated.safetensors" -o "$N/consolidated.safetensors"
(cd "$N"; jq -r '.checkpoint.sha256 | del(."model.safetensors") | to_entries[] | "\(.value)  \(.key)"' "$M" | sha256sum -c -)
```

[Same Apache-2.0 model revision](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/tree/8160ae27f7475eb76809dc4ac296817a05fc60e8), **different layouts**: don't rename `model.safetensors` to [Mistral's `consolidated.safetensors`](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/model_loader/default_loader.py#L175-L204). Check remapped tensors, tied head, tokenizer, prompt, conditioning and own-cache decisions before timing. Never edit the verified originals.

## vLLM: strongest supported mode must be measured

```bash
uv venv --python 3.12 "$D/v"
wheel=$(jq -er '.sources.vllm.distribution | .url+"#sha256="+.sha256' "$M")
uv pip install --python "$D/v/bin/python" "vllm[audio] @ $wheel" 'mistral-common[audio]==1.13.1' transformers==5.27.1 websockets==16.0
uv pip freeze --python "$D/v/bin/python" > "$D/vllm.freeze"
VLLM_DISABLE_COMPILE_CACHE=1 "$D/v/bin/vllm" serve "$N" --host 127.0.0.1 --port 8000 \
  --served-model-name vox-rt --config-format mistral --load-format mistral --tokenizer-mode mistral \
  --dtype bfloat16 --kv-cache-dtype auto --max-model-len 16384 --max-num-seqs 1 \
  --no-enable-prefix-caching --performance-mode interactivity \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' --cudagraph-metrics
```

- The [recipe](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/recipes/models/mistralai/Voxtral-Mini-4B-Realtime-2602.yaml#L21-L31) sets `PIECEWISE`. The [model](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/voxtral_realtime.py#L239-L260) and [tests](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/tests/models/multimodal/generation/test_voxtral_realtime.py#L206-L230) also allow `FULL_DECODE_ONLY` and `FULL_AND_PIECEWISE`, **not** pure `FULL`. Compare all three on development speakers. Confirm BF16 KV, attention backend, actual runtime mode, padding and [replay, not just capture](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/compilation/cuda_graph.py#L238-L370) with worker-side CUDA graph launches and child nodes in an independent Nsight/CUPTI trace. Count eager fallbacks. Repeat without metrics/tracing for latency. Never equate one graph with one kernel.
- [WebSocket protocol](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/speech_to_text/realtime/connection.py#L112-L277): connect `ws://127.0.0.1:8000/v1/realtime`, wait for `session.created`, send `session.update` with `model: "vox-rt"`, then `input_audio_buffer.commit`. Independently pace `input_audio_buffer.append` with base64 mono s16le at 16 kHz. End once with `input_audio_buffer.commit` and `final: true`. Concurrently drain `transcription.delta` through `transcription.done`; require exact concatenation. These are deltas, not committed words. The [file example](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/examples/speech_to_text/realtime/openai_realtime_client.py#L32-L98) uploads before receiving and scales by 32767; **not paced**. For wire parity derive all PCM from the same int16 bytes divided by 32768. For a float32 local control use [the async audio generator and ID-feedback queue](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/entrypoints/speech_to_text/realtime/serving.py#L55-L97), not an HTTP file round trip.
- The [buffer](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/voxtral_realtime.py#L192-L230) stops at `max_model_len`, distinct from the 8,192 text window. Allow prefix and drain beyond 11,250 ticks. Fail on context cutoff, missing real frames, [zero-substituted embeddings](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/voxtral_realtime.py#L329-L349) or unbounded backlog. Delay comes from [Mistral Common](https://github.com/mistralai/mistral-common/blob/6b5ca46f7324be39d0c1e9c011d641e39bc187fc/src/mistral_common/tokens/tokenizers/audio.py#L491-L513), not the socket. For shorter-delay studies pin new `tekken.json` copies, reload, recheck all [contract](contract.md) fields and match delay **within** each comparison.
- Compare [interactivity vs balanced](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/vllm.py#L559-L564); add `throughput` for capacity only after one stream passes. Tune `--max-num-seqs`, `--max-num-batched-tokens` and capture sizes with synchronized and staggered sources at 1, 2, 4, 8, 16, 32; stop at the first failed load. Separately evaluate open [fixed-delay scale folding](https://github.com/vllm-project/vllm/pull/67046) and [incremental scheduler metadata](https://github.com/vllm-project/vllm/pull/58334) proposals against their own bases, not as released behavior.

**Upload smoke only:** in another shell with the same paths and helpers, `fetch_src vllm` then `"$D/v/bin/python" "$D/vllm/examples/speech_to_text/realtime/openai_realtime_client.py" --model vox-rt --host 127.0.0.1 --audio_path "$WAV"`.

**Live adapter:** reuse [the independent sender](../bench/live_replay.py) (320 samples). Capture `output.outputs[0].token_ids` before socket serialization and pass the original IDs to [Words](../vox/live.py). Text-only deltas lose hidden word marker 33; use an identical text-only commit rule for both network arms or keep them unmatched.

**CPU check, no inference:** isolated release `VoxtralRealtimeBuffer` with the pinned tokenizer, zero PCM in ≤320-sample packets and synthetic non-EOS feedback. [vLLM adds](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/model_executor/models/voxtral_realtime.py#L276-L306) [fixed padding computed at length zero](https://github.com/mistralai/mistral-common/blob/6b5ca46f7324be39d0c1e9c011d641e39bc187fc/src/mistral_common/tokens/tokenizers/audio.py#L697-L746). With a 9,000-sample first call after left padding and 21,760 trailing zeros, **39 of 1,280** tested lengths yielded one fewer call than `Layout`: e.g. 11 vs 12 at 1,281 samples. Explicitly rounding up **after EOF only** before that padding matched all counts. Record this as an adapter; do not include zeros in speech duration. Offline arithmetic check:

```bash
python3 -B - <<'PY'
from vox.live import Layout
ns = range(1280, 2560)
count = lambda n: 1 + (n + 21760 - 9000) // 1280
assert [n % 1280 for n in ns if count(n) != Layout().decisions(n)] == list(range(1, 40))
assert all(count(n + (-n % 1280)) == Layout().decisions(n) for n in ns)
PY
```

## audio.cpp: control the file, the cache and the endpoint

[Discussion 48](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/discussions/48) reports CLI and multipart-upload TTFT; its headline uses **Q8_0**, not BF16 or paced word latency. The [HF directory](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/b0cc520b36ebcf0434a97184224a670677379895/Voxtral-Mini-4B-Realtime-2602-GGUF) lists BF16 despite its README saying quantized only. Prefer the verified HF directory or [convert locally](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/docs/gguf.md#L259-L303). Do not upcast the default Q8 package. Use GCC 13+, CUDA 13.2.2; [CMake](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/CMakeLists.txt#L341-L363) upgrades `120` to `120a`. Set `F32` to a raw mono 16 kHz float32 little-endian fixture. This redirection is an **unpaced smoke**.

```bash
fetch_src audio-cpp
cmake -S "$D/audio-cpp" -B "$D/ac" -DCMAKE_BUILD_TYPE=Release -DENGINE_ENABLE_CUDA=ON \
  -DENGINE_ENABLE_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DAUDIOCPP_DEPLOYMENT_BUILD=ON
cmake --build "$D/ac" --parallel 4 --target audiocpp_cli audiocpp_gguf
"$D/ac/bin/audiocpp_gguf" --family voxtral_realtime --input "$HF/model.safetensors" \
  --root "$HF" --type bf16 --output "$D/rt.gguf"
sha256sum "$D/rt.gguf"; "$D/ac/bin/audiocpp_gguf" --inspect "$D/rt.gguf"
"$D/ac/bin/audiocpp_cli" --task asr --family voxtral_realtime --model "$D/rt.gguf" --backend cuda \
  --mode streaming --do-sample false --audio - --input-format f32le --input-rate 16000 --input-channels 1 \
  --session-option voxtral_realtime.weight_type=bf16 --session-option voxtral_realtime.stream_decode_cache_steps=8192 \
  --session-option voxtral_realtime.stream_batch_tokens=1 < "${F32:?raw PCM path}" > "$D/stream.log"
```

[Session defaults](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/docs/models/voxtral_realtime.md#L212-L225) retain only 1,024 steps. Batching delays partials. [Prompt](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/voxtral_realtime/tokenizer_text.cpp#L142-L168) hard-codes 480 ms. [Text KV](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/voxtral_realtime/text_decoder.cpp#L713-L736) is F32 and [encoder KV](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/voxtral_realtime/audio_encoder.cpp#L513-L540) F16. In a resident [session](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/voxtral_realtime/session.cpp#L256-L519) set the stream event sink before `process_audio_chunk` or risk missing intermediate deltas. EOS feeds back; `finalize` processes available complete chunks, not a reference drain. Verify end padding and account for every input sample. The [live HTTP route](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/docs/models/voxtral_realtime.md#L100-L125) is chunked PCM/SSE, not multipart.

## Independent CUDA export: ExecuTorch

In a fresh Python 3.12 environment with CMake ≥3.26, use the [source install](https://github.com/pytorch/executorch/blob/4cf3601e4004596aa520e0e4d48de8c2d84a5208/docs/source/using-executorch-building-from-source.md). Do **not** copy the example's INT4 flags. `WAV` is an absolute mono 16 kHz WAV path. This smoke feeds the WAV as fast as possible.

```bash
fetch_src executorch
(cd "$D/executorch"; git submodule update --init --recursive
 uv venv --python 3.12 --seed "$D/et"; source "$D/et/bin/activate"
 ./install_executorch.sh; python -m pip install safetensors==0.8.0; make voxtral_realtime-cuda
 E=$D/export; mkdir "$E"
 python -m executorch.extension.audio.mel_spectrogram --feature_size 128 --streaming --output_file "$E/preprocessor.pte"
 python examples/models/voxtral_realtime/export_voxtral_rt.py --model-path "$N" --backend cuda --dtype bf16 \
   --streaming --delay-tokens 6 --max-enc-len 750 --sliding-window 8192 --output-dir "$E"
 cmake-out/examples/models/voxtral_realtime/voxtral_realtime_runner --model_path "$E/model.pte" \
   --data_path "$E/aoti_cuda_blob.ptd" --preprocessor_path "$E/preprocessor.pte" --tokenizer_path "$N/tekken.json" \
   --temperature 0 --streaming --audio_path "${WAV:?absolute WAV path}")
```

For paced stdin use `--mic --mic_chunk_ms 80` instead of `--streaming --audio_path …`. Wait for `Listening` because [startup drains buffered stdin](https://github.com/pytorch/executorch/blob/4cf3601e4004596aa520e0e4d48de8c2d84a5208/examples/models/voxtral_realtime/main.cpp#L170-L237). The [runner](https://github.com/pytorch/executorch/blob/4cf3601e4004596aa520e0e4d48de8c2d84a5208/examples/models/voxtral_realtime/voxtral_realtime_runner.cpp#L444-L697) starts at BOS and samples per audio step, not the forced 39-position prefill; [mel clamping](https://github.com/pytorch/executorch/blob/4cf3601e4004596aa520e0e4d48de8c2d84a5208/extension/audio/mel_spectrogram.py#L168-L181) uses the input maximum instead of [the fixed 1.5 reference](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/models/voxtral_realtime/feature_extraction_voxtral_realtime.py#L94-L105). Match these and tail padding before admission. Keep modified drivers distinct from stock.

**[Decision rule](../manifests/live-study.json):** freeze on development data. Record actual commands, dependencies, export/binary hashes, clocks, memory, temperature, omissions, WER and measured receipt times. Require drop-free ≥15-minute runs through wrap, <0.1% late ticks and a fresh-process repeat. Keep failures and timeouts visible. Missing competitors are not wins.

## Additional primary-source audit · 28 Dec 2026

- **[anomalyco/transcribe.cpp](https://github.com/anomalyco/transcribe.cpp/tree/5700f127e38dd53c4735ea23ef743b4b538eacd4)** (MIT) is not audio.cpp. Its [BF16 GGUF](https://huggingface.co/handy-computer/Voxtral-Mini-4B-Realtime-2602-gguf/tree/7fd3d424fc558edca2c53808578b0541ef52a81a) is a weight format. The [streaming cache](https://github.com/anomalyco/transcribe.cpp/blob/5700f127e38dd53c4735ea23ef743b4b538eacd4/src/arch/voxtral_realtime/model.cpp#L1922-L1950) is F32 for the encoder and F16/F32 for the decoder. The [default update throttle](https://github.com/anomalyco/transcribe.cpp/blob/5700f127e38dd53c4735ea23ef743b4b538eacd4/src/arch/voxtral_realtime/model.cpp#L1198-L1239) is 1,000 ms even at six delay ticks; a future separate control should choose `min_decode_interval_ms=0` and meter every input independently. Its [three-snapshot prefix agreement](https://github.com/anomalyco/transcribe.cpp/blob/5700f127e38dd53c4735ea23ef743b4b538eacd4/src/transcribe-asr.cpp#L510-L550) is not a word receipt or proof of graph replay. Untimed, mixed precision. The [ExecuTorch CUDA recipe](https://github.com/pytorch/executorch/tree/main/examples/models/voxtral_realtime) documents 4- or 8-bit weights, a different experiment.
- **Blank tokens.** [Voxtral Realtime §3.1](https://arxiv.org/html/2602.11298) explicitly uses `[P]` for both silence and incomplete speech; `[W]` begins a group. The [vLLM blank-run report](https://github.com/vllm-project/vllm/issues/47614) includes a 256-token window override, and the reporter explained that penalizing blanks did not restore text. That is not evidence of the same fault in an 8,192-slot decoder. Do not apply a logit penalty or an arbitrary endpoint timer to claim a win. [Mistral's service](https://docs.mistral.ai/studio/audio/speech-to-text/transcribe-in-realtime) also distinguishes append-only deltas from explicit flushing. This service was not benchmarked here.
- **Latency vs completeness.** [Aligned Word Emission Delay](https://arxiv.org/html/2609.18333) separates perceived delay from the configured lookahead. [X2Streaming-ASR](https://arxiv.org/html/2609.08672) separates when to commit from what to emit. [Conversational endpointing](https://arxiv.org/html/2505.17070) discusses the risk of treating transducer blanks as trailing silence and uses a trained end-of-word signal. The proposed systems change training or the model; their numbers are not controls. Our [post-study probe](../experiments/live_next/README.md) tests only controllable packet phase and already-emitted irreversible text, with no model or inference modification.
