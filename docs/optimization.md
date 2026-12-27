# Which changes mattered?

**Development evidence only.** Voxtral Mini 4B Realtime 2602, BF16, batch one on a single NVIDIA RTX PRO 6000 Blackwell Server Edition. Each cell is the pooled median of 5 blocks × 20 CUDA event spans on calibration speaker `84-121123-0026`. Starting text positions: 39, 1,023 and 8,192. The longer prefixes are forced repeats, not natural transcripts. These are diagnostic samples, not the [frozen experiment](report.md).

The tables are generated from the linked raw measurements with `python3 -m bench.report`. Compare rows **from the same file** to isolate a change. Clocks were not locked. Other rows show the search history, not additive attributions. Variant suffixes such as `:3` refer to the requested CTA count per SM, checked at runtime. Earlier measurements used then-current math and must not be claimed as matched-quality evidence.

## Step 1: a fast answer that did not qualify

The first [long-context failure](../results/failed/v8-numeric.json) at absolute position 16,383, delay 6, was shared by all native schedules. The hidden-state relative error was 0.03401, above 0.02, despite an unchanged ID. Reducing 32 value partials instead of eight fixed that case. That version passed a [combined K/V check](../results/v32/correctness.json) but this was too weak to establish separate value accuracy.

| Calibration observation | Variant in file | Short ms | Medium ms | Full window ms |
|---|---|---:|---:|---:|
| [First complete scalar implementation after V32](../results/initial/occupancy.json) | `base:3` | 5.547 | 5.798 | 8.286 |
| [Force four resident CTAs](../results/initial/occupancy.json) | `cta4:4` | 5.685 | 5.959 | 8.131 |
| [Force five resident CTAs](../results/initial/occupancy.json) | `cta5:5` | 5.801 | 6.122 | 8.208 |
| [Prefetch in three barriers](../results/initial/hints.json) | `split3:3` | 5.348 | 5.805 | 8.430 |
| [Stage the upcoming projection over three releases](../results/initial/overlap.json) | `pipe2:3` | 5.274 | 5.650 | 8.288 |
| [Eight-column V stripes, deeper unroll](../results/initial/phase-release.json) | `striped6u:3` | 5.134 | 5.352 | 7.190 |
| [Reuse Q and stage residual inputs](../results/initial/reuse.json) | `hoist-shared:3` | 5.011 | 5.154 | 6.632 |
| [Standard matrix loads](../results/initial/policies.json) | `matched:3` | 5.009 | 5.154 | 6.628 |
| [CUDA 13 shared spilling requested](../results/initial/policies.json) | `spill:3` | 5.009 | 5.153 | 6.639 |
| [Evict-first weight loads](../results/initial/policies.json) | `cs:3` | 4.932 | 5.074 | 6.542 |
| [No-allocate weight loads](../results/initial/policies.json) | `noalloc:3` | 4.893 | 5.034 | 6.474 |
| [Spread the last FFN tile over CTAs](../results/initial/tail.json) | `swizzle:3` | 4.799 | 4.958 | 6.340 |

Nsight Compute showed high DRAM utilization alongside long-scoreboard and barrier stalls. We inspected emitted SASS, not just PTX syntax. `ld.global.L1::no_allocate.v4.b32` produced `LDG.E.NA.128`. L2 hints produced `CCTL.E.PF2`. Requesting [shared-memory register spilling](https://developer.nvidia.com/blog/how-to-improve-cuda-kernel-performance-with-shared-memory-register-spilling/) did not remove the observed local loads/stores in that trial. More nominal occupancy was not a win by itself.

The first fast candidate **failed** when we measured K and V separately: the peak V-only relative error was 2.267%. The [rejected build](../results/failed/locked-values.json) and the subsequent [failed alternatives](../results/failed/) are retained. Neither the teacher nor the thresholds were relaxed. An exact ID on a prompt is not proof that the cached state is accurate.

## Step 2: derive the arithmetic, then restore bandwidth

The cuBLASLt shapes differed even at the same input width. Changing the scalar sum tree, using a generic BF16 MMA, or merely matching the split count did not reproduce the teacher. In a separate instrumented run, the destinations of `HMMA.16816.F32.BF16` and the following FP32 additions exposed a rotation between 16-row fragments. Interleaving 64-wide K tiles and accumulating the observed chains matched the original hidden projections on independent random inputs. Only the corresponding diagonal dot products of our Tensor Core tiles are retained. The [packet implementation](../cuda/packet.cuh) computes paired rows in registers and reversibly interleaves the load layout. No batched inputs, quantization or library sublaunch are used.

On actual speech, the first difference at p=39 in a [diagnostic version](../results/initial/teacher-attention.json) occurred in the second block. Its scores matched, but 81 attended values differed. The [warp-softmax correction](../results/initial/teacher-soft2.json) eliminated these 81 differences; it was not by itself sufficient. The value kernel processes four **consecutive** positions per worker group with one serial FFMA chain, not four independent sums. Finally, the pinned library uses a warp softmax through 2,048 positions; treating 1,024 as the upper boundary left 1,022 synthetic attended elements different. The [final length test](../results/pro/ops.json) covers all 8,192 lengths, using one independent generated query per length and the same generated KV tape. See [native.md](native.md) for the layouts and ownership.

| Calibration observation | Variant in file | Short ms | Medium ms | Full window ms |
|---|---|---:|---:|---:|
| [Matched hidden matrix order, unpacked](../results/initial/packet-timing.json) | `layout:3` | 5.735 | 5.854 | 6.879 |
| [Packetized pairs, one residual row](../results/initial/packet-timing.json) | `pack1:3` | 4.952 | 5.174 | 6.117 |
| [Packetized pairs, two residual rows](../results/initial/packet-timing.json) | `pack2:3` | 4.993 | 5.221 | 6.182 |
| [Match the eight-way vocabulary order](../results/initial/local-time.json) | `ht:3` | 4.954 | 5.144 | 6.120 |
| [Short row local to the V tile](../results/initial/local-time.json) | `fuse:3` | 4.776 | 5.131 | 6.112 |
| [Additional four-way V rotation](../results/initial/local-time.json) | `both:3` | 4.778 | 5.134 | 6.170 |
| [Match length-specific arithmetic](../results/initial/arules-time.json) | `rules:3` | 4.787 | 5.238 | 6.120 |
| [Stage a shared V panel](../results/initial/vload-time.json) | `panel:3` | 4.785 | 5.244 | 7.242 |
| [Pipeline four V packets](../results/initial/vload-time.json) | `pipeline4:3` | 4.784 | 5.138 | 5.786 |
| [One warp handles all exponentials](../results/initial/butterfly.json) | `butter:3` | 4.791 | 5.504 | 5.785 |
| [Parallel exponentials, one warp sums](../results/initial/butterfly.json) | `leader:3` | 4.790 | 5.138 | 5.775 |
| [Vector reads and half-sized medium prefetch](../results/initial/share-time.json) | `joined:3` | 4.778 | 5.065 | 5.760 |
| [Share K between two queries](../results/initial/share-time.json) | `g2:3` | 4.778 | 5.011 | 5.758 |
| [Share K across all four queries](../results/initial/share-time.json) | `g4:3` | 4.778 | 4.979 | 5.758 |
| [Selected code with unused trials removed](../results/initial/specialize-time.json) | `clean:3` | 4.778 | 4.980 | 5.760 |

Reversible packing recovered the performance lost to exact association. Moving the first 128-key attention rows into CTA-local storage traded repeated dot products for a removed global synchronization. Reducing weight cache pollution helped; additionally rotating V and staging a larger V panel did not. Odd-length histories exposed a remaining slow strided QK path. Sharing one K load across the four sibling heads removed part of that cost without changing their independent sums.

## Step 3: improve the control as well

| Calibration observation | Variant in file | Short ms | Medium ms | Full window ms |
|---|---|---:|---:|---:|
| [Ordinary graph, 159 nodes](../results/initial/fast-graph.json) | `graph-rules:3` | 4.906 | 5.159 | 6.204 |
| [Extra 133-node short-context capture](../results/initial/fast-graph.json) | `graph-sg:3` | 4.911 | 5.159 | 6.206 |
| [Ordinary graph, selected code](../results/initial/specialize-time.json) | `graph-clean:3` | 4.895 | 5.022 | 5.912 |
| [Captured 26 layers, selected code](../results/initial/specialize-time.json) | `captured-layers-clean:3` | 4.816 | 5.016 | 5.804 |
| [Direct 26 layers, selected code](../results/initial/specialize-time.json) | `direct-layers-clean:3` | 4.859 | 5.060 | 5.841 |
| [Direct single launch, selected code](../results/initial/specialize-time.json) | `clean:3` | 4.778 | 4.980 | 5.760 |

An ordinary short graph with a fused local score/value node was tried **without** a dummy node: 133 captured nodes for short cases and 159 for longer ones, both captured before replay. It did not improve short latency in this sample. Independent ordinary kernels retained direct activation loads where they were faster, and the cooperative controls share the same weights, hints, short-attention branch and numerics as `full`. The 159-node graph and 26-kernel captured control both enter the frozen test. A tiny lead in calibration was not the acceptance criterion.

## Audit trail

The frozen build has 124 real replay records plus 32 consecutive own-cache steps. The raw files under `results/initial/` contain development runs. For dynamically loaded trial binaries the top-level revision identifies the **harness**, the top-level binary identifies the base module, and each `variants` entry names the actual candidate hash and resource settings. The diagnostic selection field picks a latency leader within a trial, **not** a correctness decision. Some earlier fixtures do not have a secondary hash and are not final evidence. The historical trial framework remains recoverable from Git at `eef524b`; the release is specialized to a single validated policy. The raw build reports, instrumented traces and helper sources are retained off Git in a checksum-indexed device archive.
