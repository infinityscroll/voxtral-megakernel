"""Rebuild the development tables. Never promote calibration samples to the held-out test."""

from statistics import median

from .evidence import ROOT, STUDY, load, require

DEV = ROOT / "results/initial"
FAIL = ROOT / "results/failed"


def sample(file, label):
    r = load(DEV / f"{file}.json")
    require(r["status"] == "PASS" and r["clip_id"] == "84-121123-0026", "bad calibration identity")
    values = []
    for bucket in STUDY["buckets"]:
        blocks = [x for x in r["measurements"] if x["bucket"] == bucket and x["label"] == label]
        require(
            sorted(x["rep"] for x in blocks) == list(range(5))
            and all(len(x["ms"]) == 20 for x in blocks),
            "incomplete tuning trial",
        )
        values.append(median(v for x in blocks for v in x["ms"]))
    return values


def row(title, file, label):
    cells = " | ".join(f"{x:.3f}" for x in sample(file, label))
    return f"| [{title}](../results/initial/{file}.json) | `{label}` | {cells} |"


def table(cases):
    return "\n".join(
        [
            "| Calibration observation | Variant in file | Short ms | Medium ms | Full window ms |",
            "|---|---|---:|---:|---:|",
            *(row(*v) for v in cases),
        ]
    )


def render():
    original = load(FAIL / "v8-numeric.json")
    v8 = next(
        r for r in original["records"] if r.get("delay") == 6 and r["p"] == 16383 and r["mode"] == "full"
    )
    locked = load(FAIL / "locked-values.json")
    auth = load(ROOT / "results/pro/correctness.json")
    early = table(
        [
            ("First complete scalar implementation after V32", "occupancy", "base:3"),
            ("Force four resident CTAs", "occupancy", "cta4:4"),
            ("Force five resident CTAs", "occupancy", "cta5:5"),
            ("Prefetch in three barriers", "hints", "split3:3"),
            ("Stage the upcoming projection over three releases", "overlap", "pipe2:3"),
            ("Eight-column V stripes, deeper unroll", "phase-release", "striped6u:3"),
            ("Reuse Q and stage residual inputs", "reuse", "hoist-shared:3"),
            ("Standard matrix loads", "policies", "matched:3"),
            ("CUDA 13 shared spilling requested", "policies", "spill:3"),
            ("Evict-first weight loads", "policies", "cs:3"),
            ("No-allocate weight loads", "policies", "noalloc:3"),
            ("Spread the last FFN tile over CTAs", "tail", "swizzle:3"),
        ]
    )
    late = table(
        [
            ("Matched hidden matrix order, unpacked", "packet-timing", "layout:3"),
            ("Packetized pairs, one residual row", "packet-timing", "pack1:3"),
            ("Packetized pairs, two residual rows", "packet-timing", "pack2:3"),
            ("Match the eight-way vocabulary order", "local-time", "ht:3"),
            ("Short row local to the V tile", "local-time", "fuse:3"),
            ("Additional four-way V rotation", "local-time", "both:3"),
            ("Match length-specific arithmetic", "arules-time", "rules:3"),
            ("Stage a shared V panel", "vload-time", "panel:3"),
            ("Pipeline four V packets", "vload-time", "pipeline4:3"),
            ("One warp handles all exponentials", "butterfly", "butter:3"),
            ("Parallel exponentials, one warp sums", "butterfly", "leader:3"),
            ("Vector reads and half-sized medium prefetch", "share-time", "joined:3"),
            ("Share K between two queries", "share-time", "g2:3"),
            ("Share K across all four queries", "share-time", "g4:3"),
            ("Selected code with unused trials removed", "specialize-time", "clean:3"),
        ]
    )
    graph = table(
        [
            ("Ordinary graph, 159 nodes", "fast-graph", "graph-rules:3"),
            ("Extra 133-node short-context capture", "fast-graph", "graph-sg:3"),
            ("Ordinary graph, selected code", "specialize-time", "graph-clean:3"),
            ("Captured 26 layers, selected code", "specialize-time", "captured-layers-clean:3"),
            ("Direct 26 layers, selected code", "specialize-time", "direct-layers-clean:3"),
            ("Direct single launch, selected code", "specialize-time", "clean:3"),
        ]
    )
    bad = max(x["value"]["rel_l2"] for x in locked["chain"] + locked["records"])
    return f"""# Which changes mattered?

**Development evidence only.** Voxtral Mini 4B Realtime 2602, BF16, batch one on a single NVIDIA RTX PRO 6000 Blackwell Server Edition. Each cell is the pooled median of 5 blocks × 20 CUDA event spans on calibration speaker `84-121123-0026`. Starting text positions: 39, 1,023 and 8,192. The longer prefixes are forced repeats, not natural transcripts. These are diagnostic samples, not the [frozen experiment](report.md).

The tables are generated from the linked raw measurements with `python3 -m bench.report`. Compare rows **from the same file** to isolate a change. Clocks were not locked. Other rows show the search history, not additive attributions. Variant suffixes such as `:3` refer to the requested CTA count per SM, checked at runtime. Earlier measurements used then-current math and must not be claimed as matched-quality evidence.

## Step 1: a fast answer that did not qualify

The first [long-context failure](../results/failed/v8-numeric.json) at absolute position 16,383, delay 6, was shared by all native schedules. The hidden-state relative error was {v8['hidden']['rel_l2']:.5f}, above 0.02, despite an unchanged ID. Reducing 32 value partials instead of eight fixed that case. That version passed a [combined K/V check](../results/v32/correctness.json) but this was too weak to establish separate value accuracy.

{early}

NSight Compute showed high DRAM utilization alongside long-scoreboard and barrier stalls. We inspected emitted SASS, not just PTX syntax. `ld.global.L1::no_allocate.v4.b32` produced `LDG.E.NA.128`. L2 hints produced `CCTL.E.PF2`. Requesting [shared-memory register spilling](https://developer.nvidia.com/blog/how-to-improve-cuda-kernel-performance-with-shared-memory-register-spilling/) did not remove the observed local loads/stores in that trial. More nominal occupancy was not a win by itself.

The first fast candidate **failed** when we measured K and V separately: the peak V-only relative error was {100*bad:.3f}%. The [rejected build](../results/failed/locked-values.json) and the subsequent [failed alternatives](../results/failed/) are retained. Neither the teacher nor the thresholds were relaxed. An exact ID on a prompt is not proof that the cached state is accurate.

## Step 2: derive the arithmetic, then restore bandwidth

The cuBLASLt shapes differed even at the same input width. Changing the scalar sum tree, using a generic BF16 MMA, or merely matching the split count did not reproduce the teacher. In a separate instrumented run, the destinations of `HMMA.16816.F32.BF16` and the following FP32 additions exposed a rotation between 16-row fragments. Interleaving 64-wide K tiles and accumulating the observed chains matched the original hidden projections on independent random inputs. Only the corresponding diagonal dot products of our Tensor Core tiles are retained. The [packet implementation](../cuda/packet.cuh) computes paired rows in registers and reversibly interleaves the load layout. No batched inputs, quantization or library sublaunch are used.

On actual speech, the first difference at p=39 in a [diagnostic version](../results/initial/teacher-attention.json) occurred in the second block. Its scores matched, but 81 attended values differed. The [warp-softmax correction](../results/initial/teacher-soft2.json) eliminated these 81 differences; it was not by itself sufficient. The value kernel processes four **consecutive** positions per worker group with one serial FFMA chain, not four independent sums. Finally, the pinned library uses a warp softmax through 2,048 positions; treating 1,024 as the upper boundary left 1,022 synthetic attended elements different. The [final length test](../results/pro/ops.json) covers all 8,192 lengths, using one independent generated query per length and the same generated KV tape. See [native.md](native.md) for the layouts and ownership.

{late}

Reversible packing recovered the performance lost to exact association. Moving the first 128-key attention rows into CTA-local storage traded repeated dot products for a removed global synchronization. Reducing weight cache pollution helped; additionally rotating V and staging a larger V panel did not. Odd-length histories exposed a remaining slow strided QK path. Sharing one K load across the four sibling heads removed part of that cost without changing their independent sums.

## Step 3: improve the control as well

{graph}

An ordinary short graph with a fused local score/value node was tried **without** a dummy node: 133 captured nodes for short cases and 159 for longer ones, both captured before replay. It did not improve short latency in this sample. Independent ordinary kernels retained direct activation loads where they were faster, and the cooperative controls share the same weights, hints, short-attention branch and numerics as `full`. The 159-node graph and 26-kernel captured control both enter the frozen test. A tiny lead in calibration was not the acceptance criterion.

## Audit trail

The frozen build has {len(auth['records'])} real replay records plus {len(auth['chain'])} consecutive own-cache steps. The raw files under `results/initial/` contain development runs. For dynamically loaded trial binaries the top-level revision identifies the **harness**, the top-level binary identifies the base module, and each `variants` entry names the actual candidate hash and resource settings. The diagnostic selection field picks a latency leader within a trial, **not** a correctness decision. Some earlier fixtures do not have a secondary hash and are not final evidence. The historical trial framework remains recoverable from Git at `eef524b`; the release is specialized to a single validated policy. The raw build reports, instrumented traces and helper sources are retained off Git in a checksum-indexed device archive.
""".replace(
        "NSight", "Nsight"
    )
