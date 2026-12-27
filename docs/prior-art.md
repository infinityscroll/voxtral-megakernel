# Evidence audit: what counted as one launch?

**Finding, 2026-12-27:** the paths below do not establish one direct CUDA launch for a cached Voxtral Realtime text step. This is a bounded source review, not evidence of nonexistence. No benchmark was rerun. All reported hardware numbers here belong to their authors, not this repository.

A qualifying result needs a device kernel covering **all 26 blocks**, current-frame attention and KV updates, final RMSNorm and the entire tied vocabulary projection. This project also requires the audio/text sum and greedy ID on device. Tokenizer, encoder, adapter, prefill and inter-tick streaming are separate. None of the negative findings below depends merely on the stricter ID/sum requirement. For a positive result we want code, a complete trace of the boundary and numerical checks, not a function name.

## Inspected paths

| Project | What the evidence actually shows | Why it is not proof |
|---|---|---|
| [HorizonXP PR](https://github.com/antirez/voxtral.c/pull/7) | [Pinned run notes][hz-results]: RTX 3080 Ti, 180 s recording, 2,261 steps. Default 34.5 → fast preset 13.7 ms/step; optional INT8-head variant 12.6. The fast preset changes more than graphing; [separate graph comparison][hz-graph] is on different audio. | [Capture body][hz-body] loops over blocks, launching norms, GEMMs, rotary and attention work. [Replay][hz-launch] calls `cuGraphLaunch`. A single host graph launch is not a single device kernel. Best-ID-only is also a different output contract. |
| [0xSufi PR](https://github.com/antirez/voxtral.c/pull/12) | [Commit message][sf-results]: RTX 3090, **3.6 s** clip, 12.3 ms/step. Its reference to a monolithic step refers to a host function. | [Pinned step][sf-body] explicitly launches RMSNorm, RoPE, attention, elementwise operations and GEMMs inside the loop, then copies logits back and waits once. The originally circulated line range has moved. |
| antirez upstream | [README][metal-readme] describes an FP16 Metal command buffer per token. | [`vox_metal_decoder_full_step`][metal-body] issues separate Metal dispatches. Neither the API nor the dispatch count meets the claim. |
| MaryML | [M4 Max table][mary-table]: quiet 80-frame half-precision run, 55/57 ms p50/p95 including encoder submission and argmax sync. [Discussion][mary-note] attributes about 47 ms and 155 GB/s to decode and **speculates** about halving frame time. | The note explicitly defers it. But do not infer no later CUDA work: [fast path][mary-fast] iterates layers and projects logits separately; [projection][mary-gemv], [SwiGLU][mary-swiglu] and NVFP4 paths exist. [`voxtral_persist`][mary-persist] concerns persistent **storage**, not a persistent decoder kernel. |
| lspohn / Idana | [Pinned SM120 report][nvfp4]: RTX 5070 Ti, 1/2/4/8 clients, throughput ratios 1.312/1.348/1.418/1.426×. NVFP4 on the 78 MLP projections, BF16 activations and protected matrices, FP8 instead of BF16 KV. | Serving throughput with changed precision and concurrency, not a matched decoder latency A/B. [Evaluation][nvfp4-eval] also documents long-stream failures at higher concurrency. No single-kernel trace established. |
| Official vLLM | [Recipe][recipe] selects `PIECEWISE`. **Important qualification:** [later implementation][modes] allows `FULL_DECODE_ONLY` and `FULL_AND_PIECEWISE` for eligible batches, not pure `FULL` with prefill. Eligibility does not show which mode an actual streamed update took. | [Realtime forward][vf] invokes the language model, [decoder layer][vm] performs attention and modulated MLP, and [logits][vl] are a separate model-interface call. Neither recipe nor graph coverage proves all work compiled to one kernel. Trace rather than guessing from graph mode. |
| Starling (additional lead) | [An apparently relevant commit][star-commit] mentions both megakernels and Voxtral. Its megakernels are for **ARK**. [Voxtral Python][star-py] uses an eager loop with cached conditioning; [native path][star-cpp] calls a shared ggml step. | The Python source calls graphing future work. A shared native function call is not device launch evidence. [PR validation](https://github.com/sims1253/starling/pull/55) distinguishes tiny CPU tests from GPU parity. |

The authors’ [Voxtral Realtime paper, v3 §4](https://arxiv.org/html/2602.11298v3#S4) discusses paged KV with two rates, resumable scheduling and a streaming endpoint. It does not demonstrate one device kernel. Even “one-token decoder step” says **how many tokens**, not how many launches.

## The progressive slowdown is a separate experiment

[Issue 58324](https://github.com/vllm-project/vllm/issues/58324) concerns vLLM **0.29.0**, an RTX 3090 and four Ryzen 7 2700 vCPUs. The reporter used spacing between WebSocket deltas with audio sent in a burst, **not** CUDA events. The 25/50/61 ms p50 and 116 ms p99 come from the profiled session; the separate tabulated run goes from 26.4 to 58.9 ms p50 by minute 11–12. The fitted +2.99 ms/min and separate paced +2.9 ms/min single-stream report are not universal constants.

- In that profile the inclusive scheduler share rose from 16.9% to 55.9%. KV usage plateaued near the window boundary without a corresponding break in slope. This supports a host explanation for that setup, not a complete exclusion of GPU cost in general.
- In the **reported release**, [scheduler][sched29] → [NewRequestData][out29] → [strip_covered_mm_data][strip29] maps over the feature list, replacing eligible covered items. The [newer caller][out-new] and [helper][strip-new] inspected still contain that path. This does **not** prove every configuration calls it every tick or still has the same regression.
- At one new feature per 80 ms, a hypothetical always-rescan path visits `1+…+11250 = 63,286,875` features in 15 minutes versus 11,250 newly appended ones. Counts assume no prefix/preemption, not measured allocations. The feature count and attention window are different state variables.
- [One proposed fix](https://github.com/vllm-project/vllm/pull/58389) was closed unmerged; [another](https://github.com/vllm-project/vllm/pull/58334) was open at review ([head](https://github.com/gokay-ai/vllm/commit/897fde664c4e4a333bddf4349167d9ae40e1cc2c)). Test incremental metadata handling separately from fusion. Do not assume a released fix or present this issue as current measured performance.

GitHub issue bodies and PR states are mutable. The issue body returned by the public API at review had SHA-256 `512e57141db4b1c2882f8a0e29fead7ee0b19483bcef44db665b7d5a17af8be3` (UTF-8 `body`, unmodified). Source links and the benchmark excerpts cited as commits are pinned independently.

## Search limits

Checked cited projects, upstream PRs and public GitHub [repository/README](https://github.com/search?q=voxtral+megakernel+in%3Areadme&type=repositories), [commit](https://github.com/search?q=%22voxtral%22+%22megakernel%22&type=commits) and [issue](https://github.com/search?q=%22voxtral%22+%22megakernel%22&type=issues) leads. Variants included `mega-kernel`, `persistent kernel`, `single launch`, `single kernel`, `fused decoder` and CUDA. OpenAlex searches for [Voxtral + megakernel](https://api.openalex.org/works?search=%22Voxtral%22%20AND%20%22megakernel%22) and [Voxtral + persistent kernel](https://api.openalex.org/works?search=%22Voxtral%22%20AND%20%22persistent%20kernel%22) returned zero indexed matches at review. Search indexes and ranking change; source reads were targeted, not a global code enumeration. An unindexed project, different terminology, private work or an uninspected backend could change this conclusion.

[hz-results]: https://github.com/HorizonXP/voxtral.c/blob/1d574d66188e99ad4f29cdd711b496aca6446ec9/PR_NOTES_CUDA_WSL2.md#L252-L291
[hz-graph]: https://github.com/HorizonXP/voxtral.c/blob/1d574d66188e99ad4f29cdd711b496aca6446ec9/PR_NOTES_CUDA_WSL2.md#L106-L130
[hz-body]: https://github.com/HorizonXP/voxtral.c/blob/1d574d66188e99ad4f29cdd711b496aca6446ec9/voxtral_cuda.c#L5485-L5549
[hz-launch]: https://github.com/HorizonXP/voxtral.c/blob/1d574d66188e99ad4f29cdd711b496aca6446ec9/voxtral_cuda.c#L5788-L5796
[sf-results]: https://github.com/0xSufi/voxtral.c/commit/9b8144fc8a9e7611dc9e13a82e2856276dd802af
[sf-body]: https://github.com/0xSufi/voxtral.c/blob/9b8144fc8a9e7611dc9e13a82e2856276dd802af/voxtral_cuda.cu#L870-L970
[metal-readme]: https://github.com/antirez/voxtral.c/blob/134d366c24d20c64b614a3dcc8bda2a6922d077d/README.md#L326
[metal-body]: https://github.com/antirez/voxtral.c/blob/134d366c24d20c64b614a3dcc8bda2a6922d077d/voxtral_metal.m#L2443-L2613
[mary-table]: https://github.com/erlkonig-ai/maryml/blob/fa5454de2bcf285a267369cf0573c9e2ae9d29d1/docs/VOXTRAL_ARCH.md#L195-L217
[mary-note]: https://github.com/erlkonig-ai/maryml/blob/fa5454de2bcf285a267369cf0573c9e2ae9d29d1/docs/VOXTRAL_ARCH.md#L241-L246
[mary-fast]: https://github.com/erlkonig-ai/maryml/blob/fa5454de2bcf285a267369cf0573c9e2ae9d29d1/src/models/voxtral/fast.rs#L1062-L1089
[mary-gemv]: https://github.com/erlkonig-ai/maryml/blob/fa5454de2bcf285a267369cf0573c9e2ae9d29d1/src/models/voxtral/fast.rs#L255-L283
[mary-swiglu]: https://github.com/erlkonig-ai/maryml/blob/fa5454de2bcf285a267369cf0573c9e2ae9d29d1/src/models/voxtral/fast.rs#L819-L831
[mary-persist]: https://github.com/erlkonig-ai/maryml/blob/fa5454de2bcf285a267369cf0573c9e2ae9d29d1/src/bin/voxtral_persist.rs#L1-L17
[nvfp4]: https://huggingface.co/lspohn/Voxtral-Mini-4B-Realtime-2602-NVFP4-vLLM-SM120/blob/527b679244b48a8f964b7cfe37749cdc41ed78be/README.md#L23-L53
[nvfp4-eval]: https://huggingface.co/lspohn/Voxtral-Mini-4B-Realtime-2602-NVFP4-vLLM-SM120/blob/527b679244b48a8f964b7cfe37749cdc41ed78be/EVALUATION.md#L85-L96
[recipe]: https://github.com/vllm-project/recipes/blob/03585da390ee7c6610abfe189fe4601d7f5d1e8e/models/mistralai/Voxtral-Mini-4B-Realtime-2602.yaml#L18-L31
[modes]: https://github.com/vllm-project/vllm/blob/876053251e7975543fc3351feb03ab3f447cf9b9/vllm/model_executor/models/voxtral_realtime.py#L239-L253
[vf]: https://github.com/vllm-project/vllm/blob/876053251e7975543fc3351feb03ab3f447cf9b9/vllm/model_executor/models/voxtral_realtime.py#L372-L406
[vm]: https://github.com/vllm-project/vllm/blob/876053251e7975543fc3351feb03ab3f447cf9b9/vllm/model_executor/models/mistral.py#L193-L216
[vl]: https://github.com/vllm-project/vllm/blob/876053251e7975543fc3351feb03ab3f447cf9b9/vllm/model_executor/models/voxtral.py#L418-L422
[star-commit]: https://github.com/sims1253/starling/commit/a1ef70e1b9f3d202bb4a436f4b5f34771b38e853
[star-py]: https://github.com/sims1253/starling/blob/52b94fd94edc4ea1e0a5bfbca3db2cd02954455e/src/starling/voxtral/pipeline.py#L1-L26
[star-cpp]: https://github.com/sims1253/starling/blob/52b94fd94edc4ea1e0a5bfbca3db2cd02954455e/cpp/voxtral/llm.cpp#L130-L146
[sched29]: https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/v1/core/sched/scheduler.py#L1242-L1264
[out29]: https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/v1/core/sched/output.py#L54-L69
[strip29]: https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/multimodal/utils.py#L215-L248
[out-new]: https://github.com/vllm-project/vllm/blob/876053251e7975543fc3351feb03ab3f447cf9b9/vllm/v1/core/sched/output.py#L65-L88
[strip-new]: https://github.com/vllm-project/vllm/blob/876053251e7975543fc3351feb03ab3f447cf9b9/vllm/multimodal/utils.py#L250-L282
