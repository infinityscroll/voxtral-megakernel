# Short attention: test the sum, not just the median

The [first study](report.md) found a timing reversal at short contexts. The [file retest](file-retest.md) changed the kernel and host binding together. The diagnostic below asks whether a specific symptom persisted. Both panels use the same advancing teacher tape on one RTX PRO 6000 Blackwell Server Edition. They are **not** times from the two different file cohorts. The five-arm decoder replay did not include the compact graph or old binary alongside the new one; both appear in the seven-arm file comparison.

![Per-position time saved against the 159-node graph](short-attention.svg)

## How costly were consecutive steps?

Each run paired the two schedules in 20 blocks of 100 advancing steps, starting at 39. A block win uses a strict inequality. The sum is the sum of 100 GPU event durations, not the wall time to process a file. The final column is the median of the per-position differences at the 42 strided positions with odd key counts 45, 47, …, 127. Positive means one launch was faster. These are exploratory summaries, not new selection criteria.

| Run | Median wins | Sum wins | Median 100-step sum: one launch | 159-node graph | Strided position saving |
|---|---:|---:|---:|---:|---:|
| Original | 20/20 | 0/20 | 489.613 ms | 489.170 ms | -108.06 µs |
| Retest | 20/20 | 20/20 | 478.230 ms | 488.721 ms | +107.21 µs |

For those keys, the original schedule passed 16 partials through 16 ordered shuffles per score. The retest writes partials to **17-float shared rows** and assigns one thread per key to read and add the 16 terms in the same order. The padding separates bank addresses. This uses spare space above the live scores and one CTA barrier, not a second launch. Contiguous dots request eight BF16 elements per 128-bit vector load. The [CUDA source](../cuda/attention.cuh) preserves the observed association and rounding. The two runs had different binaries and were not interleaved. These data cannot separate the effects of compiler code generation, frequency, the transpose or the packed reads.

## What about CPU submission?

Median duration of 48 **instrumented CPU** `vox.step.p` ranges per arm, positions 39–86 on one speech clip. Units: microseconds. Nsight instrumentation can affect this interval. It includes dispatch and checks for a direct call, not completion of the GPU work. Do **not** add it to the CUDA event times or subtract it from file latency.

| Run | One launch | 26 calls | 26-node graph | 159-node graph | 133-node graph |
|---|---:|---:|---:|---:|---:|
| Original | 26.875 | 101.825 | 7.860 | 13.825 | not run |
| Retest | 5.120 | 78.110 | 7.685 | 13.050 | 12.380 |

The retest kept the tensor validation but performed it through the native PyTorch metadata interface. Graphs still replay already-validated, fixed storage. [Per-range data](../results/diagnostic/) are bound to the corresponding [trace inventories](trace.md). To reproduce from the private profiles, use `python3 -B -m bench.submit <trace-directory> <matching-results-directory>` for each binary. To rebuild these diagnostics from the shipped summaries and event records, run `python3 -B -m bench.short_replay --check`.
