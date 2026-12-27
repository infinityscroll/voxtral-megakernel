# Cached-step contract

## Authority and limits

Target `mistralai/Voxtral-Mini-4B-Realtime-2602` at revision **`8160ae27f7475eb76809dc4ac296817a05fc60e8`**, not Voxtral Mini 3B, TTS or the NVFP4 variant. The [native parameters][params], [converted config][cfg] and [paper table 1][table] agree on **26 decoder blocks, 32 encoder blocks**. The [model API][model-api] reports 4,429,679,360 BF16 parameters across the model; the config declares `bfloat16`. Those source-level checks were followed by an independent [711-tensor metadata check](../results/index.json) and real checkpoint verification on the GPU. `vox.assets.check_model()` hashes every pinned file before loading the model. See the [actual execution contract](native.md) and [measured environment](../results/pro/environment.json).

The numerical target is the **converted HF `model.safetensors` layout**, greedy batch one, no padding mask inside a live stream. The executable definitions linked below are separately pinned, not inferred from the config's `transformers_version`. Native `consolidated.safetensors` cannot be treated as the same row layout: e.g. [vLLM permutes native Q and K rows][permute] for half-split rotary. Validate every packing transform against the stock model and never apply a conversion twice.

For an optional, metadata-only recheck from the repository root (four small JSON files, no tokenizer or weights):

```sh
base=https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/resolve/8160ae27f7475eb76809dc4ac296817a05fc60e8
mkdir -p /tmp/wmk-voxtral/contract
for f in config.json params.json generation_config.json processor_config.json; do
  curl -fsSL --max-filesize 65536 "$base/$f" -o "/tmp/wmk-voxtral/contract/$f" || exit 1
done
python3 -B -m vox.contract --verify-dir /tmp/wmk-voxtral/contract
```

`verify_configs` checks SHA-256 over the original bytes of all four files, then compares shape and key semantic fields with the CPU contract. Other sources, including the [Tekken v7 tokenizer][tekken], were inspected separately; the tokenizer's config and special-token/audio metadata are near the beginning and end of the file.

## Audio and token clock

- 16 kHz mono, 128 mel bands, 400-sample window, hop 160, 100 mel frames/s ([frontend][processor], [native settings][params]). Two [causal convolutions][conv], stride 1 then 2, produce 50 encoder positions/s. The encoder is width 1,280, 32 layers, 32 heads of 64, causal attention window 750. Maintain its conv history and attention state separately. Despite `use_cache:false` inside native encoder settings, [the executable HF streaming path propagates encoder and padding caches][exhaustion].
- [Stack four encoder rows][stack] → [5,120 → GELU → 3,072-width projector][adapter] (two biasless linears, 5,120→3,072→3,072). **One new row per 1,280 samples = 8 mel hops = 80 ms**, not necessarily a 1,280-sample input buffer. [vLLM][chunks] uses configured 52.5 ms look-back and 2.5 ms look-ahead. [HF][hf-chunk] distinguishes first/continuation chunks and STFT overlap. Keep the same frontend, overlap and drain for every arm. Audio is added to the previous-token embedding **at every position**, not supplied via decoder cross-attention ([HF][sum], [vLLM][vsum]).
- [Token settings][tekken]: BOS 1, EOS 2, ordinary pad 11, `[STREAMING_PAD]` 32 and `[STREAMING_WORD]` 33. The last two are control tokens, **not EOS**. `text_config.pad_token_id` is null but [generation settings][gen] specify pad 11. Tekken's 150,000 raw vocabulary candidates are not the logit count; the default vocabulary and output axis are 131,072. Keep the complete emitted ID stream for parity, even when no visible text results. Decode with the pinned tokenizer, excluding control symbols from rendered text, not from feedback or timing.
- [Default delay][card] is 480 ms = **6 ticks**, not a 480 ms service deadline. [Streaming prefix][prefix] is `BOS + [32] × (32 + delay)`; [HF adds left silence][online]. At the default there are 39 prompt positions 0…38; the prefill's last logits sample the first generated ID. The first cached call consumes that ID plus projected audio row **39**, appends position 39, and returns the next ID ([slice alignment][slice]). Use `p` for absolute consumed position, not the visible word count. A delay change requires fresh prefix, scales and history.
- [Mistral Common padding][pad] adds 32 ticks of left silence. Offline it rounds the audio up to 1,280 samples per tick then adds `delay + 1 + 10` right ticks ([buffer][buffer]); HF online chunk processing does not itself apply the same offline tail. [vLLM][tail] explicitly appends padding from `get_padding_audio()` when its input closes. Choose a single endpoint policy per comparison. Do not time artificial silence as extra real audio.
- [Offline HF][cap] caps **prompt plus generated** length at `ceil(mel_frames / 8)` or an earlier user cap ([clamp][clamp]); normal EOS stopping still applies. The [generator path][exhaustion] consumes new audio until exhaustion, not that offline cap. Respect engine/model limits (configured 131,072 positions; [vLLM guard][chunks]). `vox.contract.can_generate` models the offline decision, not a WebSocket service. The model card's one-hour example has a decimal typo: `3600 / 0.08 = 45,000` ticks before prefix/tail allowances.

## One text step

Tensor sizes: batch/sequence `(1,1)`; residual `D=3072`; `H=32` query heads, `G=8` KV heads; head dimension `R=128`; `Q=4096`, `K=1024`; `F=9216`; tied vocabulary `V=131072`. **Q is wider than the residual.** All text projections are biasless; do not use the encoder attention biases. In `[out, in]` row-major convention:

1. `x = embed[previous_id] + audio[p]`. For each block, [pre-attention RMSNorm][norm] with learned gain, epsilon `1e-5`. [Project][attn] Q `[4096,D]`, K and V each `[1024,D]`.
2. [RoPE][freq] rotates Q and K only, on the [two halves][rotate] of each head. Angle for pair `(j,j+64)` is `p × 1,000,000^(-2j/128)`. Never rotate using the modulo slot. Cache **rotated** K and unrotated V. Append at `p % 8192`, then read `max(0,p-8191)…p` inclusive. [Mask][mask] is `k > p-8192` and causal; [absolute length][length] advances beyond the ring. An HF [dynamic cache][cache] may retain only 8,191 *previous* rows between updates. The logical attended set is the same. One ring per layer per stream.
3. Query head `h` uses KV head `h // 4`; [stable softmax][softmax] on scores scaled by `1/sqrt(128)` over visible positions. Join the 32 outputs; `r = x + O[3072,4096] @ context`.
4. [Time embedding][time] is independent of RoPE: for delay **in ticks** `d`, set `a_i = d × 10000^(-i/1536)`; concatenate all `cos(a_i)` then all `sin(a_i)`. The [per-layer delay MLP][ada] is `3072→32→3072` with exact GELU and no bias. Precompute each `scale = 1 + W2 @ GELU(W1 @ time)` once per fixed model, delay, dtype and device. This changes scheduling, not the formula. Compare scales with stock **before** reuse.
5. [Modulate only the post-attention, pre-MLP normalized branch][order]: `h = RMSNorm(r) * scale`. `x = r + down @ (SiLU(gate @ h) * (up @ h))`. `gate,up` each `[9216,3072]`, `down` `[3072,9216]`. Do not scale the residual, attention input or final RMSNorm. [vLLM agrees][vmod] even though it carries the residual separately.
6. [Final RMSNorm][length] → [tied][tied] [biasless head][head] → all V logits and greedy argmax (lowest ID on equal finite logits). No top-k-only shortcut. ID 2 triggers stopping in the controller.

**Precision contract:** BF16 weights, activations, scales, rotated cache, value cache and logits; FP32 dot reductions, RMS variance and softmax, with the eager probability cast back to BF16. No FP8 cache, INT8 head, TF32, quantization, or silent precision substitution. The Python reference explicitly rounds BF16 boundaries and accumulates dots in FP32. Python transcendentals, reduction order, libraries and kernel choices can differ. Its small fixture is a unit test, not a numerical oracle for the real model. Before any comparisons, trace dtype boundaries and record attention/version flags for all runners; segregate mismatches rather than quietly relaxing the contract.

## Useful bytes, not hardware counters

Convention in `traffic(p)` (decimal GB):

| Payload | BF16 bytes per cached step |
|---|---:|
| Q/K/V/O plus gate/up/down, one read per coefficient: `2 × 26 × D × (2Q + 2K + 3F)` | 6,052,380,672 |
| Tied head once: `2 × V × D` | 805,306,368 |
| K and V read once per **unique KV head**, including current row | `106,496 × min(p+1,8192)` |
| Append K and V across 26 blocks | 106,496 |
| **At p=39 / full window** | **6,862,053,376 / 7,730,208,768** |

The read term at saturation is **872,415,232 bytes** (832 MiB), also the two full BF16 ring allocations together. The numerator excludes norms/scales, the previous-ID row, audio input, logits write, intermediates, and the session-only delay MLP. It counts the current KV read even if forwarded, and does not multiply by four for GQA reuse. It is a fixed useful-payload convention, **not** a bound on physical device DRAM traffic. The prototype may reread KV; cache hits, extra loads and spills need hardware counters. An illustrative 45,000-step sweep starting at 39 totals **344.32 TB** logical payload. At a full window, finishing the decoder alone in 80 ms would require 96.63 logical GB/s; encoder, host time and queueing reduce that budget. Neither calculation predicts a hardware latency or a speedup.

[params]: https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/blob/8160ae27f7475eb76809dc4ac296817a05fc60e8/params.json
[cfg]: https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/blob/8160ae27f7475eb76809dc4ac296817a05fc60e8/config.json
[processor]: https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/blob/8160ae27f7475eb76809dc4ac296817a05fc60e8/processor_config.json
[gen]: https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/blob/8160ae27f7475eb76809dc4ac296817a05fc60e8/generation_config.json
[tekken]: https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/blob/8160ae27f7475eb76809dc4ac296817a05fc60e8/tekken.json
[card]: https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/blob/8160ae27f7475eb76809dc4ac296817a05fc60e8/README.md#L74-L83
[model-api]: https://huggingface.co/api/models/mistralai/Voxtral-Mini-4B-Realtime-2602/revision/8160ae27f7475eb76809dc4ac296817a05fc60e8
[table]: https://arxiv.org/html/2602.11298v3#S2.T1
[permute]: https://github.com/vllm-project/vllm/blob/876053251e7975543fc3351feb03ab3f447cf9b9/vllm/model_executor/models/mistral.py#L310-L338
[chunks]: https://github.com/vllm-project/vllm/blob/876053251e7975543fc3351feb03ab3f447cf9b9/vllm/model_executor/models/voxtral_realtime.py#L142-L218
[tail]: https://github.com/vllm-project/vllm/blob/876053251e7975543fc3351feb03ab3f447cf9b9/vllm/model_executor/models/voxtral_realtime.py#L276-L306
[vsum]: https://github.com/vllm-project/vllm/blob/876053251e7975543fc3351feb03ab3f447cf9b9/vllm/model_executor/models/voxtral_realtime.py#L372-L406
[vmod]: https://github.com/vllm-project/vllm/blob/876053251e7975543fc3351feb03ab3f447cf9b9/vllm/model_executor/models/mistral.py#L174-L216
[prefix]: https://github.com/mistralai/mistral-common/blob/9db9a26128ca9956cede7d59a5d5d37ae4fea330/src/mistral_common/tokens/tokenizers/audio.py#L752-L765
[pad]: https://github.com/mistralai/mistral-common/blob/9db9a26128ca9956cede7d59a5d5d37ae4fea330/src/mistral_common/tokens/tokenizers/audio.py#L689-L731
[buffer]: https://github.com/mistralai/mistral-common/blob/9db9a26128ca9956cede7d59a5d5d37ae4fea330/src/mistral_common/tokens/tokenizers/audio.py#L541-L565
[hf-chunk]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/processing_voxtral_realtime.py#L105-L124
[online]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/processing_voxtral_realtime.py#L165-L207
[mask]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/masking_utils.py#L91-L139
[cache]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/cache_utils.py#L249-L285
[conv]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L421-L436
[stack]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L922-L937
[adapter]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L862-L875
[sum]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L976-L1010
[slice]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L1139-L1159
[exhaustion]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L1183-L1213
[cap]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L1277-L1298
[clamp]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L1323-L1330
[norm]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L253-L267
[attn]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L631-L688
[freq]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L199-L214
[rotate]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L273-L303
[length]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L812-L842
[softmax]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L306-L339
[time]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L846-L859
[ada]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L617-L627
[order]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L691-L750
[tied]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L1031-L1039
[head]: https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/voxtral_realtime/modeling_voxtral_realtime.py#L1110-L1112
