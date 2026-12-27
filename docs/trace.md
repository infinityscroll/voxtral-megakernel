# Evidence for one physical launch

On the **RTX PRO 6000 Blackwell Server Edition**, speech clip `174-84280-0009` produced 49 decisions on the release extension. The first was predicted by the 39-position prefill. This leaves **48 cached ticks, positions 39…86**. PAD/word-boundary decisions are real feedback, not empty trials.

| Mode | CPU submission per cached tick | Recorded device kernels per tick | 48-tick total |
|---|---|---:|---:|
| `full` | One direct `cudaLaunchCooperativeKernel` | 1 × `vx::vox_step` | 48 |
| `layerwise` | 26 direct cooperative launches | 26 × `vx::vox_step` | 1,248 |
| `graph-layer` | One `cudaGraphLaunch` | 26 replayed range kernels | 1,248 |
| `graph` | One `cudaGraphLaunch` | 159 ordinary phase nodes | 7,632 |

The same [token log](../results/pro/demo/full.json), build identity, clip hash and positions are bound across all four traces. The [control inventory](../results/pro/control-inventory.json) records GPU, context, stream, physical node order and report hashes. The [independent repeat](../results/pro/cupti.json) records counts and durations per tick. A replayed cooperative range can be marked `REGULAR` by the activity exporter: it is the graph provenance and node identities that matter, not an inference from a missing cooperative flag.

## How the count was obtained

1. Use an uninstrumented warmup, synchronize, start the profiler after prefill and before the cached loop. Bracket each submission with `vox.step.<absolute position>`. No per-layer or per-step synchronization was inserted into that NVTX range. Stop only after completing the final output readback. This uses `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node` with the CUDA profiler API capture range.
2. Attribute CPU APIs by process, host thread and containment in the NVTX range. Match GPU activity by **process-scoped correlation ID** and check the actual context/stream, graph fields, symbols and execution order. A GPU kernel can finish long after its host range has closed. Counting by GPU timestamps inside a CPU launch range is wrong. Nested wrappers cannot double-count the same launch.
3. Require the exact staging sequence around every step: one 6,144-byte D2D projected row, the intended launch or replay, one 4-byte D2H greedy ID and the matching synchronization. No hidden copies, resets, extra kernels, child launches, shifted work or extra streams within the step are allowed. Check the 26 repetitions of phases 1…6 in the 159-node plan, plus the entry, head and selection. Graph work can have a distinct internal stream from the staging stream. Require it to stay fixed and ordered.
4. The strict direct-only test must reject each non-direct control for its expected reason. Rejection by itself is **not** a positive count. The separate inventory and CUPTI program must agree on each physical count, not just their totals. The numerical gate verifies the body, not just the name.

**Profiler caveat.** Nsight Systems 2025.6.3.541 exported schema 3.24.8. It warned that the installed driver exposes CUDA 13.5 while the tracing libraries support 13.2, and that not all CUDA/NVTX events might have been collected. The recorded event counts reconcile. We also repeated all 48 steps in each mode in a fresh process using the toolkit CUPTI activity API directly. Synchronized per-step drains reported zero dropped records, no uncorrelated kernels, no child launches, no copies or memsets within the step, and matching decisions. This is independent of the SQLite attribution and capture, **not** a second vendor implementation of the profiler. Neither diagnostic supplies the performance timings.

## Follow-up binary

The follow-up was qualified on the **same speech positions** with fresh [Nsight traces](../results/retest/control-inventory.json) and [CUPTI captures](../results/retest/cupti.json). Both reproduced all four counts above. A fifth graph, `graph-compact`, replayed **133** kernels per short tick (6,384 over 48 steps). It combines scoring and value aggregation in one node per layer while the history fits. Every traced demo position is in that short regime. The controller switches to the separately captured ordinary 159-node plan after 128 keys, tested by longer numerical replays. The compact trace alone does not demonstrate a 133-node plan for long contexts. Neither graph is counted as a single kernel.

## Recheck

In a fresh run, `scripts/qualify.sh` calls the following operations. The summary verifier and control inventory run offline with Python only; the latter can inspect the extension as data without loading it:

```bash
# After setting VOX_RUN to the absolute path of the complete evidence directory:
python3 -B -m bench.control_inventory "$VOX_RUN/traces" --binary .build/current/_vox*.so
python3 -B -m unittest tests.test_trace tests.test_control_inventory
```

`bench.trace_result.summarize(stem)` recomputes each direct gate, including the expected negative controls. The exporter checks the physical GPU UUID across device tables and traces, then omits it from the portable inventory. `session_uuid` identifies an Nsight capture, not a GPU or user account. The exported SQLite files, reports and binary are **not** in Git. The lab copy is archived separately with SHA-256 digests; use a new run for independent hardware reproduction. Raw Nsight reports may contain environment metadata and should not be redistributed without review.
