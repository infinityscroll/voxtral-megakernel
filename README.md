# Voxtral Megakernel

**One launch won the decoder test. A CUDA Graph won the file test.** On one NVIDIA RTX PRO 6000 Blackwell Server Edition, the BF16 kernel ran all 26 Voxtral Realtime text layers, updated the KV cache, wrote all 131,072 logits and selected the next token in one direct cooperative launch. At matched output it reduced paired decoder latency **0.70%** versus the graph selected before evaluation (95% interval **0.66–0.72%**). Most of the much larger improvement over stock came from changing the implementation, not removing layer boundaries.

[Interactive results](docs/explorer.html) · [Full report](docs/report.md) · [Launch proof](docs/trace.md) · [How it works](docs/native.md) · [Optimization log](docs/optimization.md) · [Reproduce](docs/reproduction.md) · [Status](VALIDATION.md)

## First frozen experiment

Voxtral Mini 4B Realtime 2602, batch one, greedy, BF16, one six-token delay, one device. Lower is better. The first three columns are pooled CUDA-event medians in milliseconds per cached step. The last column is the median across 32 warm per-file medians in milliseconds.

| Engine | Positions 39–138 | 1,023–1,122 | 8,192–8,291 | File to text |
|---|---:|---:|---:|---:|
| Stock HF eager text | 10.679 | 10.633 | 14.497 | 1,026.29 |
| 159-node graph | 4.893 | 5.013 | 5.913 | **471.50** |
| Captured 26 kernels | 4.919 | 5.003 | 5.805 | 475.64 |
| 26 direct launches | 4.959 | 5.043 | 5.843 | 480.77 |
| **One direct launch** | **4.880** | **4.971** | **5.762** | 474.07 |

- **Measurement:** 30,000 event timings, 20 randomized paired blocks of 100 advancing positions per engine per context. Longer prefixes repeat real speech features and teacher IDs. The primary statistic uses matched block-median ratios, not ratios of the rounded numbers above. The selected graph captured the 26 cooperative ranges. Both graphs were measured.
- **Quality:** 480 timed transcriptions, one English dev-clean clip per validation speaker, three passes per engine after warmup. Same decisions (including controls), raw text and normalized WER in all five arms: **21 edits / 727 words = 2.89%**. This is the same original causal encoder in an offline file driver, not a timed comparison against a network service or the high-level `generate()` API.
- **End to end:** one launch reduced median latency by 53.81% versus stock, but **0.55% slower** than the 159-node graph, which won 23/32 files. On the short tape the single launch won all 20 block medians against that graph and lost all 20 sums of step times. [Why those differ](docs/positions.svg).
- **Proof:** Nsight and a separate direct CUPTI activity capture each recorded 48 cooperative `vox_step` kernels for 48 cached positions on real speech, versus 1,248 direct layer launches or 7,632 ordinary graph nodes. See the [profiler-version warning and independent checks](docs/trace.md). Every logged hidden state, new key, value and logit matched the pinned reference numerically in 124 replay records and 32 consecutive steps. Earlier failures are preserved, not averaged in.

![The savings associated with one cooperative launch](docs/decoder.svg)

The result is specific to this board, version stack and workload. It is not an RTX 5090 measurement, a first-in-the-world claim, or evidence that a single launch always beats graphs. All five 15-minute paced runs met all 56,250 scheduled deadlines with no drops and identical decisions. One launch and the selected graph had similar tick-to-ID medians (18.97 and 18.99 ms), with p99 of 22.01 and 21.56 ms. These runs do not establish a serving win. [Timeline and methods](docs/report.md#sustained-online-service). A separate, [preregistered control experiment](docs/file-retest-design.md) addresses the file loss without altering this comparison.

## Run it

**Offline audit, Python 3.12 standard library:**

```bash
scripts/cpu.sh
python3 -B -m vox.oracle
python3 -B -m bench.report --check
```

**On a prepared Linux NVIDIA host** (SM 120, native CUDA 13.2.2, PyTorch 2.15.0+cu132, Python 3.12, profiling permissions):

```bash
export VOX_RUN="$PWD/.runs/independent"
scripts/reproduce.sh
```

The wrapper downloads roughly 9.3 GB of public inputs, builds and qualifies the extension, runs both comparisons and schedules four 15-minute paced streams. It does not provision hardware. For setup, a single clip, individual stages, evidence verification, versions and limitations, use [the detailed commands](docs/reproduction.md). To view the self-contained interactive report, open `docs/explorer.html` in a browser.

**Sample from the real checkpoint:** “We never planned to meet, and when we met,” ([49 decisions, including nonprinting tokens](results/pro/demo/full.json)). Prefill supplies the first ID. Each later tick consumes one projected audio row and the previous ID; it is not a single launch for an entire utterance. Audio encoding, prefill, input staging and detokenization remain outside the kernel. See [the data contract](docs/contract.md).

[MIT license for original code](LICENSE) · [Models, data and dependencies](THIRD_PARTY.md) · [Prior art and its limits](docs/prior-art.md) · [Evidence map](results/README.md)
