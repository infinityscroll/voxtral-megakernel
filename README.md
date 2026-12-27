# Voxtral Realtime: one decoder launch versus a captured graph

**No implementation in the [public paths audited](docs/prior-art.md) establishes a single CUDA kernel executing the whole cached step. Whether that beats a tuned graph is open.** This is not a priority claim or a benchmark. One graph replay, Metal command buffer or CPU wait can enclose many device kernels.

The [pinned Voxtral Mini 4B Realtime 2602 config](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/blob/8160ae27f7475eb76809dc4ac296817a05fc60e8/config.json) confirms **26 text blocks**, not the 32 audio blocks. At batch one, the BF16 decoder matrices and tied vocabulary head alone account for **6.858 GB per step**; reading one full window of unique KV adds **0.872 GB**. Fusion cannot eliminate that useful work. The question is whether it saves enough launch gaps and intermediate traffic to offset grid barriers and any reduction in bandwidth.

**Scope:** one projected audio row + previous ID → embedding sum → all 26 blocks including delay conditioning and KV writes → final norm → all 131,072 logits and greedy ID. One direct cooperative launch **per tick**, not one for an utterance. Audio frontend, encoder, adapter, prompt prefill and detokenization are outside this boundary but inside serving measurements.

## Run locally — Python 3.10+, standard library, CPU only

```sh
python3 -B -m unittest discover -s tests -v
python3 -B -m vox.contract --position 8191 --minutes 15
python3 -B -m vox.oracle
python3 -B -m vox.stream --demo
```

- `vox.contract` computes **logical** bytes, not DRAM bandwidth, and feature-visit counts, not measured vLLM time. [Model contract and config verification](docs/contract.md).
- `vox.oracle` compares every logit across a tiny rolling KV cache and layer-major prefix recomputation. Eleven synthetic teacher-forced steps cross two wraps. They share math routines; this is not a Transformers or real-weight match.
- `vox.stream` shows why a **20 ms** service can miss its **80 ms** deadline behind another frame. The demo has **2 misses in 4 ticks** on purpose. [JSONL, WER and four-arm experiment](docs/experiment.md).
- `vox.paired` computes a context-stratified paired-block confidence interval on full/graph latency ratios. No measured pairs are included.
- `vox.trace` checks direct cooperative launches in a constrained Nsight SQLite schema. CPU tests reject a one-node graph replay as well as multiple kernels under one sync. No real GPU trace has been collected.

## What is blocked

[CUDA source and tiny fixture checker](cuda/README.md) are **uncompiled and unrun**. The source expresses both full-step and layer-at-a-time schedules. It is not an ASR engine. A verified weight packer, real stock and tuned graph runners, end-to-end integration, GPU correctness, launch proof, WER and all speed results remain **BLOCKED**. No checkpoint, GPU access, uploads or vendor source are required for the CPU checks. Hardware work requires separate approval.

The most important control is a strong graph: [current vLLM code](https://github.com/vllm-project/vllm/blob/876053251e7975543fc3351feb03ab3f447cf9b9/vllm/model_executor/models/voxtral_realtime.py#L245-L253) permits full graphs for decode-only batches even though the recipe selects piecewise replay. Separately, [the long-session report](https://github.com/vllm-project/vllm/issues/58324) implicates repeated **host** work; a fused kernel alone cannot remove it.

[Validation status](VALIDATION.md) · [MIT license for original code](LICENSE). No vendor source or checkpoint is included.
